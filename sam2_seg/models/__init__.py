"""Build the main model. Other architectures are imported only on request."""
import os
from pathlib import Path

from sam2_seg.presets import resolve_variant
from .boundary_aware_pyramid_mamba import BoundaryAwarePyramidMamba, HieraPyramid

WEIGHTS = {"SAM2L": Path(os.getenv("SAM2_WEIGHTS", "sam2_hiera_large.pt"))}


def build(name="SAM2L", variant=None):
    key = resolve_variant(variant or os.getenv("VARIANT", "A3"))
    if key == "A3":
        return BoundaryAwarePyramidMamba(WEIGHTS[name])

    from ablations.variants import ablation
    return ablation(HieraPyramid(WEIGHTS[name]), key)
