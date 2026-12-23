"""Best-only training. Epoch CSV is a journal, not an optimizer checkpoint."""
import csv
import os
import random
import copy
import json
import time
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from sam2_seg.engine.protocol import config, update, build, optimizer, STORE, SEED, BATCH, SIZE, STEPS, EPOCHS
from sam2_seg.losses.segmentation import EpochLoss
from sam2_seg.datasets.vaihingen import SceneCrops
from sam2_seg.datasets.common import save
from sam2_seg.evaluation.windows import Area30, SIZES, table, atomic


def prefix(key, pairs):
    return {key+k:v for k,v in pairs.items()}


def clean(score):
    return {k:(v if np.isfinite(v) else None) for k,v in score.items()}


def chosen(rows, field):
    return max(rows,key=lambda r:r[field])


def main():
    STORE.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    name="SAM2L"
    path=STORE/"best.pth"
    if (STORE/"complete.json").exists():
        assert path.exists()
        return
    if path.exists() or (STORE/"epochs.csv").exists():
        raise RuntimeError("Best-only interrupted run. Start a separate attempt, never overwrite it.")
    cfg=config(name)
    save(STORE/"config.json",cfg)
    domain=os.environ["DATASET"]
    if domain=="potsdam":
        from sam2_seg.datasets.potsdam import Validation,Training
        scene,data=Validation(),Training()
    else:
        scene,data=Area30(),SceneCrops()
    metric="miou5"
    train=DataLoader(data,batch_size=BATCH,num_workers=3,shuffle=False)
    assert len(train)==STEPS
    model=build(name).cuda()
    shadow=copy.deepcopy(model).requires_grad_(False).eval()
    opt=optimizer(model,name)
    rows=[]
    events=[]
    opt.register_step_post_hook(lambda *args: events.append(1))
    started=time.monotonic()
    for epoch in range(1,EPOCHS+1):
        start=time.monotonic()
        data.epoch=epoch
        torch.manual_seed(SEED+epoch)
        losses=EpochLoss()
        model.train()
        torch.cuda.reset_peak_memory_stats()
        valid=total=0
        for i,batch in enumerate(train):
            y=batch["gt_semantic_seg"]
            total+=y.numel()
            valid+=int((y<(6)).sum())
            update(model,shadow,opt,batch,len(events),losses)
            if i%48==0:
                print("train",SIZE,epoch,i+1,losses.averages(),flush=True)
        assert len(events)==epoch*STEPS and 0<valid<=total==STEPS*BATCH*SIZE**2
        assert valid==total
        torch.cuda.synchronize()
        train_s=time.monotonic()-start
        peak=torch.cuda.max_memory_allocated()/2**30
        a=scene.score(shadow,SIZE)
        b=a if SIZE==1024 else scene.score(shadow,1024)
        improved=not rows or a[metric]>chosen(rows,"same_"+metric)["same_"+metric]
        if improved:
            if shutil.disk_usage(STORE).free < 1200*2**20:
                raise OSError("Insufficient room for atomic best replacement")
            atomic(path,lambda f:torch.save(shadow.state_dict(),f))
        row=dict(epoch=epoch,train_size=SIZE,batch=BATCH,steps=len(events),
                 valid=valid,total=total,valid_ratio=valid/total,
                 cumulative_valid=valid+sum(r["valid"] for r in rows),
                 train_s=train_s,train_peak_GiB=peak,
                 total_peak_GiB=torch.cuda.max_memory_allocated()/2**30,
                 epoch_s=time.monotonic()-start,wall_s=time.monotonic()-started,
                 new_best=improved,**prefix("train_",losses.averages()),
                 **prefix("same_",a),**prefix("fixed_",b),
                 **{"lr_"+str(g["level"]):g["lr"] for g in opt.param_groups})
        rows.append(row)
        table(STORE/"epochs.csv",rows)
        winner=chosen(rows,"same_"+metric)
        print("epoch",epoch,"same",a[metric],"fixed",b[metric],"best",winner["epoch"],flush=True)
        if epoch>=cfg["min_epochs"] and epoch-winner["epoch"]>=cfg["patience"]:
            break
    del model,opt
    torch.cuda.empty_cache()
    shadow.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
    windows=SIZES if os.environ["STAGE"]=="1" else (sorted({SIZE,1024}))
    scores=[scene.score(shadow,n) for n in windows]
    for score in scores:
        if score["window"] in (SIZE,1024):
            field="same_"+metric if score["window"]==SIZE else "fixed_"+metric
            assert abs(score[metric]-winner[field])<1e-4
    table(STORE/"cross.csv",[dict(train_size=SIZE,epoch=winner["epoch"],**s) for s in scores])
    fixed=chosen(rows,"fixed_"+metric)
    save(STORE/"complete.json",dict(selection="same_window_ema_"+metric,epoch=winner["epoch"],
        size=SIZE,batch=BATCH,best=winner["same_"+metric],fixed_at_same=winner["fixed_"+metric] if fixed else None,
        fixed_peak_metrics_only=fixed["fixed_"+metric] if fixed else None,fixed_peak_epoch=fixed["epoch"] if fixed else None,
        epochs=len(rows),steps=len(events),valid=rows[-1]["cumulative_valid"],
        train_s=sum(r["train_s"] for r in rows),wall_s=rows[-1]["wall_s"],
        peak_GiB=max(r["train_peak_GiB"] for r in rows),cross=[clean(s) for s in scores]))


if __name__=="__main__":
    main()
