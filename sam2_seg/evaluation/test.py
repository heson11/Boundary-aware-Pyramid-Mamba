"""Native-resolution test on TIFF pairs with the supplied NoBoundary masks."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from sam2_seg.datasets.common import MEAN, STD, decode, rgb
from sam2_seg.losses.segmentation import metrics
from sam2_seg.evaluation.windows import Area30


@torch.inference_mode()
def predict(model, image, size, tta):
    scene = object.__new__(Area30)
    scene.h, scene.w = image.shape[:2]
    scene.x = torch.tensor((image.astype(np.float32)/255 - MEAN.astype(np.float32))
                           / STD.astype(np.float32)).permute(2, 0, 1).contiguous()
    scene.zero = torch.tensor(-MEAN/STD, dtype=torch.float32)[:, None, None]
    votes = torch.zeros((6, scene.h, scene.w), device="cuda")
    counts = torch.zeros((scene.h, scene.w), device="cuda")
    for tile, region, h, w in scene.windows(size):
        tile = tile.cuda()
        for view in range(8 if tta else 1):
            k = view % 4
            x = tile.rot90(k, (-2, -1))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model((x.flip(-1) if view >= 4 else x).contiguous()).float()
            if view >= 4:
                logits = logits.flip(-1)
            restored = logits.rot90(-k, (-2, -1))
            votes[:, region[0], region[1]] += restored[0, :, :h, :w]
            counts[region] += 1
    assert counts.min() > 0
    return votes.div_(counts).argmax(0).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--size", type=int, default=512, choices=[256, 512, 768, 1024])
    args = parser.parse_args()
    cfg = json.loads((args.run / "config.json").read_text())
    from sam2_seg.models import build
    model = build(variant=cfg["decoder"])
    model.load_state_dict(torch.load(args.run / "best.pth", map_location="cpu", weights_only=True))
    model.cuda().eval()
    split = "split.json" if cfg["dataset"] == "vai" else "potsdam_reference_split.json"
    ids = json.loads((Path(__file__).resolve().parents[2] / "configs" / "datasets" / split).read_text())["test"]
    cm = np.zeros((6, 6), dtype=np.int64)
    for area in ids:
        image = rgb(args.test / "images" / f"{area}.tif")
        mask = decode(rgb(args.test / "masks" / f"{area}.tif"))
        assert mask.shape == image.shape[:2]
        pred = predict(model, image, args.size, args.tta)
        valid = mask < 6
        cm += np.bincount(mask[valid]*6 + pred[valid], minlength=36).reshape(6, 6)
    print(json.dumps(dict(metrics(cm), valid=int(cm.sum()), confusion_matrix=cm.tolist()), indent=2))


if __name__ == "__main__":
    main()
