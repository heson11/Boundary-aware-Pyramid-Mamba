# Boundary-aware Pyramid Mamba

Boundary-aware Pyramid Mamba is a decoder for aerial semantic segmentation.
This PyTorch implementation combines multi-scale skip features from a SAM 2 Hiera-L encoder. The full decoder uses cascaded ASPP for context
and boundary-guided fusion for fine spatial detail.

We adapt [Pyramid Fusion Mamba (PFM)](https://doi.org/10.1016/j.jag.2025.104884)
to the skip connections. The decoder pools features at strides 4, 8 and 16 onto
a common grid, projects and concatenates them, then applies a Mamba block.
The resulting correction is upsampled and added to the stride-4 features
after boundary-guided fusion.

Experiments cover six-class segmentation on ISPRS Vaihingen and Potsdam.

[Dataset splits and tile IDs](configs/datasets/README.md)

## Model

[Complete model in one Python file](sam2_seg/models/boundary_aware_pyramid_mamba.py)
includes the Hiera-L wrapper, pyramid attention, cascaded ASPP, boundary-guided
fusion, PFM and classifier. It requires PyTorch, SAM 2 and mamba-ssm.

```python
from sam2_seg.models import BoundaryAwarePyramidMamba

model = BoundaryAwarePyramidMamba("sam2_hiera_large.pt", num_classes=6)
```

## Quick start

Run from the repository root. The first command checks the configuration using Python only.
[Optional ablations](ablations/) are separate from the main training path.

    python tools/train.py configs/vaihingen/boundary_aware_pyramid_mamba.json --dry-run
    python tools/train.py configs/vaihingen/boundary_aware_pyramid_mamba.json --seed 42
    python tools/train.py configs/potsdam/boundary_aware_pyramid_mamba.json
    python tools/test.py runs/vai_boundary_aware_pyramid_mamba_512_42_poly test --tta

See [data layout and evaluation](docs/experiments.md) before training.
Use --crop to override the crop size and --cross-windows to evaluate all four
window sizes after training. The half recipe halves both configured peak rates.

## Environment

Use Linux with a CUDA GPU supporting BF16. The training environment used PyTorch
2.1.2 with CUDA 12.1 and mamba-ssm 1.2.0.post1. Install matching PyTorch,
torchvision and CUDA build tools first. Install compatible causal-conv1d and
[mamba-ssm](https://github.com/state-spaces/mamba). Put the
[official SAM 2](https://github.com/facebookresearch/sam2) checkout on PYTHONPATH
with its imports available. Use the original Hiera-L image backbone implementation.
Install remaining packages with `pip install -r requirements.txt`.
Supply the original SAM 2.0 checkpoint as `sam2_hiera_large.pt` or set
`SAM2_WEIGHTS`. Training verifies its SHA-256 in sam2_seg/engine/protocol.py.
