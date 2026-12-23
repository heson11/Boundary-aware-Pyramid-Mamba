"""Sample full-support tile pairs directly from the audited 15 training scenes."""
import json
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from sam2_seg.datasets.common import DATA, ROOT, MEAN, STD, rgb, decode

TRAIN_IDS = [1, 3, 5, 7, 11, 13, 15, 17, 21, 23, 26, 28, 32, 34, 37]
import os
SIZE = int(os.getenv("CROP", "512"))
BATCH = {256:32, 512:8, 768:4, 1024:2}[SIZE]
STEPS = int(os.getenv("STEPS_PER_EPOCH", "192"))
SEED = int(os.getenv("SEED", "42"))


class SceneCrops(Dataset):
    def __init__(self):
        split = json.loads((ROOT / "split.json").read_text())
        assert sorted(split["train"]) == TRAIN_IDS and split["validation"] == [30]
        self.scenes = []
        for area in TRAIN_IDS:
            stem = f"top_mosaic_09cm_area{area}.tif"
            src = DATA / "train/raw_images" / stem
            gt = DATA / "train/raw_masks" / stem
            image, label = rgb(src), decode(rgb(gt))
            assert image.shape[:2] == label.shape and label.max() < 6
            cars = np.flatnonzero(label == 4)
            self.scenes.append((image, label, cars))
        self.epoch = 0

    def __len__(self):
        return BATCH * STEPS

    def region(self, rng, h, w):
        image, label, cars = self.scenes[rng.integers(len(self.scenes))]
        height, width = label.shape
        scale = rng.choice([.8, 1., 1., 1., 1.25])
        ch, cw = round(h / scale), round(w / scale)
        assert ch <= height and cw <= width
        if len(cars) and rng.random() < .25:
            y, x = divmod(int(rng.choice(cars)), width)
            top = rng.integers(max(0, y-ch+1), min(y, height-ch)+1)
            left = rng.integers(max(0, x-cw+1), min(x, width-cw)+1)
        else:
            top = rng.integers(height-ch+1)
            left = rng.integers(width-cw+1)
        window = np.s_[top:top+ch, left:left+cw]
        x, y = image[window], label[window]
        if (ch, cw) != (h, w):
            x = cv2.resize(x, (w, h), interpolation=cv2.INTER_LINEAR)
            y = cv2.resize(y, (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
        return x, y

    def __getitem__(self, index):
        # Identical crop stream for both encoders, also after an epoch restart.
        rng = np.random.default_rng([SEED, self.epoch, index])
        mosaic = rng.random() < .25
        if mosaic:
            cy, cx = rng.integers(SIZE//4, 3*SIZE//4+1, size=2)
            x = np.empty((SIZE, SIZE, 3), dtype=np.uint8)
            y = np.full((SIZE, SIZE), 6, dtype=np.uint8)
            for a, b in [(0, cy), (cy, SIZE)]:
                for c, d in [(0, cx), (cx, SIZE)]:
                    x[a:b,c:d], y[a:b,c:d] = self.region(rng, b-a, d-c)
        else:
            x, y = self.region(rng, SIZE, SIZE)
        k = rng.integers(4)
        x, y = np.rot90(x, k), np.rot90(y, k)
        if rng.random() < .5:
            x, y = x[:, ::-1], y[:, ::-1]
        assert x.shape[:2] == y.shape == (SIZE, SIZE) and y.max() < 6
        x = x.astype(np.float32) / 255.
        if rng.random() < .5:
            x = np.clip(x * rng.uniform(.9, 1.1) + rng.uniform(-.04, .04), 0, 1)
        x = (x - MEAN.astype(np.float32)) / STD.astype(np.float32)
        return dict(img=torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1),
                    gt_semantic_seg=torch.from_numpy(y.copy()).long(), mosaic=mosaic)
