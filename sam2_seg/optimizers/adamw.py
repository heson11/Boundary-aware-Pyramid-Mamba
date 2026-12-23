import re
import os
import torch

ENCODER_LR = {"SAM2L": float(os.getenv("LR_ENCODER","2e-5"))}
DECODER_LR = float(os.getenv("LR_DECODER","4e-4"))


def lr_level(model_name, key):
    """Group the ViT blocks into four bands, or use Hiera's native stages."""
    if not key.startswith("backbone."):
        return 4
    match = re.search(r"blocks\.(\d+)", key)
    if match:
        index = int(match[1])
        if model_name == "SAM2L":
            return sum(index >= start for start in (2, 8, 44))
        return index // 6
    return 3 if ".norm." in key else 0


def optimizer(model, name):
    groups = {}
    for key, param in model.named_parameters():
        level = lr_level(name, key)
        peak = DECODER_LR if level == 4 else ENCODER_LR[name] * .75 ** (3-level)
        decay = 0. if param.ndim < 2 or "relative_position_bias" in key else .01
        group = groups.setdefault((level, decay), dict(params=[], peak=peak, lr=peak,
                                                       level=level, weight_decay=decay))
        group["params"].append(param)
    assert {level for level, _ in groups} == set(range(5))
    if os.environ["RECIPE"]=="half":
        for group in groups.values():
            group["peak"]*=.5
            group["lr"]*=.5
    return torch.optim.AdamW(list(groups.values()))
