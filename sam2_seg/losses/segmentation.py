import numpy as np
import torch
import torch.nn.functional as F

NUM_CLASSES = IGNORE_INDEX = 6


def metrics(cm):
    tp = np.diag(cm).astype(float)
    sums = cm.sum(0) + cm.sum(1)
    with np.errstate(invalid="ignore"):
        iou = tp / (sums - tp)
        f1 = 2 * tp / sums
    return dict(iou=iou.tolist(), f1=f1.tolist(), miou_5=float(np.nanmean(iou[:5])),
                miou_6=float(np.nanmean(iou)), mf1_5=float(np.nanmean(f1[:5])),
                oa_6=float(tp.sum() / cm.sum()))


def segmentation_loss(logits, labels):
    """Return per-image losses and a mask indicating images with valid supervision.

    CE uses label smoothing. Soft Dice averages classes that occur in that image.
    Both terms exclude ignored pixels. Train and validation use the same function.
    """
    logits = logits.float()
    valid_pixels = labels != IGNORE_INDEX
    pixel_counts = valid_pixels.sum(dim=(1, 2))
    ce = F.cross_entropy(logits, labels, reduction="none", ignore_index=IGNORE_INDEX,
                         label_smoothing=0.05)
    ce = ce.sum(dim=(1, 2)) / pixel_counts.clamp_min(1)

    safe_labels = labels.masked_fill(~valid_pixels, 0)
    targets = F.one_hot(safe_labels, NUM_CLASSES).permute(0, 3, 1, 2)
    targets = targets.to(logits.dtype) * valid_pixels.unsqueeze(1)
    probabilities = logits.softmax(dim=1) * valid_pixels.unsqueeze(1)
    target_area = targets.sum(dim=(2, 3))
    predicted_area = probabilities.sum(dim=(2, 3))
    overlap = (probabilities * targets).sum(dim=(2, 3))
    dice_score = (2 * overlap + 0.05) / (predicted_area + target_area + 0.05)
    present = target_area > 0
    dice_loss = ((1 - dice_score) * present).sum(1) / present.sum(1).clamp_min(1)
    return ce, dice_loss, pixel_counts > 0


class EpochLoss:
    """Average both objectives over valid images, independent of loader batch size."""

    def __init__(self):
        self.ce = 0.0
        self.dice = 0.0
        self.count = 0

    def add(self, ce, dice, has_labels):
        self.ce += ce.detach().sum().item()
        self.dice += dice.detach().sum().item()
        self.count += has_labels.sum().item()

    def averages(self):
        if self.count == 0:
            raise ValueError("Epoch contains no labeled image")
        ce = self.ce / self.count
        dice = self.dice / self.count
        return {"ce": ce, "dice": dice, "total": ce + dice}


def schedule(opt,step,batches,epochs):
    warm = 5*batches
    factor = (step+1)/warm if step<warm else (1-(step-warm)/(epochs*batches-warm))**.9
    for group in opt.param_groups:
        group["lr"] = group["peak"]*factor
