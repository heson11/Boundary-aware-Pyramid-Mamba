"""Full fine tuning on training scenes. Only Area 30 selects an EMA checkpoint."""
import argparse
import copy
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from sam2_seg.datasets.vaihingen import SIZE, BATCH, SceneCrops, SEED, STEPS, TRAIN_IDS
from sam2_seg.presets import resolve_variant
from sam2_seg.models import build, WEIGHTS
from sam2_seg.optimizers.adamw import optimizer, ENCODER_LR, DECODER_LR
from sam2_seg.datasets.common import ROOT, DATA, save, sha
from sam2_seg.losses.segmentation import EpochLoss, segmentation_loss

from sam2_seg.losses.segmentation import schedule

STORE = Path(os.environ["O"])
HERE = Path(__file__).resolve().parent
EPOCHS = int(os.environ["EPOCHS"])

def config(name):
    checks = {str(p.relative_to(HERE.parent)):sha(p) for p in sorted(HERE.parent.rglob("*.py"))}
    if resolve_variant(os.environ["VARIANT"]) != "A3":
        for path in (HERE.parent.parent / "ablations").glob("*.py"):
            checks["ablations/" + path.name] = sha(path)
    digest = sha(WEIGHTS[name])
    if digest != "7442e4e9b732a508f80e141e7c2913437a3610ee0c77381a66658c3a445df87b":
        raise ValueError("Expected SAM 2.0 Hiera-L checkpoint")
    train_ids, val = TRAIN_IDS,[30]
    if os.environ["DATASET"]=="potsdam":
        from sam2_seg.datasets.potsdam import SPLIT
        train_ids,val=SPLIT["train"],SPLIT["validation"]
    rate=.5 if os.environ["RECIPE"]=="half" else 1.
    cfg=dict(encoder=name, decoder=os.environ["VARIANT"], weights=str(WEIGHTS[name]),
                sha256=digest, source=checks, train=train_ids, validation=val, seed=SEED,
                epochs=EPOCHS, min_epochs=int(os.environ["MIN_EPOCHS"]), patience=int(os.environ["PATIENCE"]), monitor="EMA single same native window",dataset=os.environ["DATASET"],recipe=os.environ["RECIPE"],overlap=.25,fusion="mean logits",
                steps_per_epoch=STEPS, batch=BATCH, input=SIZE, val_size=SIZE,fixed_window=1024, mosaic=.25, car_crop=.25,
                scale=[.8, 1., 1., 1., 1.25], d4=True, brightness_contrast_probability=.5,
                lr_encoder=rate*ENCODER_LR[name], lr_decoder=rate*DECODER_LR, stage_decay=.75,
                optimizer="AdamW", wd=.01, warmup=5, power=.9, clip_norm=1., ema=.995,
                loss="smoothed CE .05 + present-class Dice .05", ignore=6,
                torch=str(torch.__version__), opencv=cv2.__version__, amp="bf16")

    if cfg["recipe"]=="cosine":
        cfg["power"]=None
    return cfg

@torch.no_grad()
def average(shadow, model, step):
    decay = min(.995, (step-1) / step)
    torch._foreach_lerp_(list(shadow.parameters()), list(model.parameters()), 1-decay)
    # Only update BN statistics. Static attention buffers are identical at construction.
    for old, new in zip(shadow.modules(), model.modules()):
        if isinstance(old, torch.nn.BatchNorm2d):
            old.running_mean.lerp_(new.running_mean, 1-decay)
            old.running_var.lerp_(new.running_var, 1-decay)
            old.num_batches_tracked.copy_(new.num_batches_tracked)


def update(net, shadow, opt, batch, step, losses):
    opt.zero_grad(set_to_none=True)
    schedule(opt, step, STEPS, EPOCHS)
    if os.environ["RECIPE"]=="cosine" and step>=5*STEPS:
        factor=.5*(1+np.cos(np.pi*(step-5*STEPS)/((EPOCHS-5)*STEPS)))
        for group in opt.param_groups:
            group["lr"]=float(group["peak"]*factor)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = net(batch["img"].cuda())
    objective=segmentation_loss
    assert logits.shape == (BATCH, 6, SIZE, SIZE)
    ce, dice, valid = objective(logits, batch["gt_semantic_seg"].cuda())
    loss = (ce + dice)[valid].mean()
    if not valid.all() or not torch.isfinite(loss):
        raise FloatingPointError("Non-finite loss or empty crop")
    loss.backward()
    if step == 0:
        for module in (net.backbone, net.classifier):
            assert any(p.grad is not None and p.grad.norm().item() > 0 for p in module.parameters())
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    average(shadow, net, step + 1)
    losses.add(ce, dice, valid)
