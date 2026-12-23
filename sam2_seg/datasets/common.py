"""Audit the GeoSeg export and mask padding before any online transform."""
import hashlib
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2] / "configs" / "datasets"
DATA = Path(os.getenv("VAI_DATA_ROOT","data"))
SIZE = 1024
COLORS = np.array([[255,255,255], [0,0,255], [0,255,255], [0,255,0],
                   [255,255,0], [255,0,0], [0,0,0]], dtype=np.uint8)
MEAN = np.array([.485, .456, .406])
STD = np.array([.229, .224, .225])


def sha(path):
    with open(path, "rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False))
    tmp.replace(path)


def rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"))


def decode(image):
    ids = np.full(image.shape[:2], 255, np.uint8)
    for i, color in enumerate(COLORS):
        ids[(image == color).all(-1)] = i
    assert ids.max() <= 6, np.unique(image[ids == 255], axis=0)
    return ids
