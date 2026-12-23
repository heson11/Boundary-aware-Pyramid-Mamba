"""Area 30 only. Single native scale, 25% overlap and uniform logit fusion."""
import csv
import os
from pathlib import Path
import time

import numpy as np
import torch

from sam2_seg.datasets.common import DATA, MEAN, STD, rgb, decode
from sam2_seg.losses.segmentation import metrics, segmentation_loss

SIZES = (256, 512, 768, 1024)
CLASSES = ("surface", "building", "lowveg", "tree", "car", "clutter")


def atomic(path, writer):
    path = Path(path)
    temp = path.with_name(path.name + ".part")
    with temp.open("wb") as stream:
        writer(stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def table(path, rows):
    import io
    stream = io.StringIO()
    out = csv.DictWriter(stream, fieldnames=list(rows[0]))
    out.writeheader()
    out.writerows(rows)
    atomic(path, lambda f: f.write(stream.getvalue().encode()))


def starts(length, n):
    step = n * 3 // 4
    count = max(0, (length - n + step - 1) // step)
    return range(0, count * step + 1, step)


class Area30:
    def __init__(self):
        folder = DATA / "validation"
        stem = "top_mosaic_09cm_area30"
        x = rgb(folder / "raw_images" / (stem + ".tif"))
        (mask,) = (folder / "raw_masks").glob(stem + "_*.tif")
        y = decode(rgb(mask))
        self.h, self.w = y.shape
        assert x.shape[:2] == y.shape and (y < 6).sum() == 4456263
        self.y = torch.from_numpy(y.astype(np.int64))[None]
        self.x = torch.from_numpy(((x.astype(np.float32)/255.-MEAN.astype(np.float32))
                                   / STD.astype(np.float32))).permute(2,0,1).contiguous()
        self.zero = torch.tensor(-MEAN/STD, dtype=torch.float32)[:,None,None]

    def windows(self, n):
        for i in starts(self.h,n):
            for j in starts(self.w,n):
                a = self.x[:,i:i+n,j:j+n]
                h,w = a.shape[1:]
                if h != n or w != n:
                    tile = self.zero.expand(3,n,n).clone()
                    tile[:,:h,:w] = a
                    a = tile
                yield a[None], (slice(i,i+h),slice(j,j+w)), h,w

    @torch.inference_mode()
    def score(self, model, n):
        model.eval()
        torch.cuda.synchronize()
        start = time.monotonic()
        votes = torch.zeros((6,self.h,self.w),device="cuda")
        count = torch.zeros((self.h,self.w),device="cuda")
        tiles = 0
        for x,region,h,w in self.windows(n):
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits = model(x.contiguous().cuda())
            assert logits.shape == (1,6,n,n)
            votes[:,region[0],region[1]].add_(logits[0,:,:h,:w].float())
            count[region].add_(1)
            tiles += 1
        assert count.min() >= 1
        logits = votes.div_(count)[None]
        torch.cuda.synchronize()
        elapsed = time.monotonic()-start
        y = self.y.cuda()
        keep = y < 6
        pairs = y[keep]*6 + logits.argmax(1)[keep]
        cm = torch.bincount(pairs,minlength=36).view(6,6).cpu().numpy()
        assert cm.sum() == int(keep.sum())
        result = metrics(cm)
        if self.h<=3000:
            ce,dice,_ = segmentation_loss(logits,y)
            loss = (ce+dice).item()
        else:
            # Equivalent scene-level CE and Dice in bounded-memory strips.
            ce=0.
            pred=truth=inter=0.
            for j in range(0,self.h,192):
                a=logits[:,:,j:j+192]
                b=y[:,j:j+192]
                ce+=torch.nn.functional.cross_entropy(a,b,ignore_index=6,label_smoothing=.05,reduction="sum")
                prob=a.softmax(1)*(b!=6)[:,None]
                mask=torch.stack([b==k for k in range(6)],1)
                pred=pred+prob.sum((0,2,3))
                truth=truth+mask.sum((0,2,3))
                inter=inter+(prob*mask).sum((0,2,3))
            loss=(ce/keep.sum()+(1-(2*inter+.05)/(truth+pred+.05))[truth>0].mean()).item()
        assert np.isfinite([loss,result["miou_5"],*result["iou"][:5]]).all()
        return dict(window=n,tiles=tiles,inference_s=elapsed,loss=loss,
                    miou5=result["miou_5"],miou6=result["miou_6"],
                    mf1=result["mf1_5"],oa=result["oa_6"],
                    **{"iou_"+k:v for k,v in zip(CLASSES,result["iou"])})


def preflight():
    area = Area30()
    for n in SIZES:
        hits = torch.zeros_like(area.y[0])
        for x,region,h,w in area.windows(n):
            assert torch.equal(x[0,:,:h,:w],area.x[:,region[0],region[1]])
            hits[region] += 1
        assert hits.min() == 1 and hits.max() == 4
        print(n,"valid",int(((hits>0)&(area.y[0]<6)).sum()),"max overlap",hits.max().item())


if __name__ == "__main__":
    torch.set_num_threads(2)
    preflight()
