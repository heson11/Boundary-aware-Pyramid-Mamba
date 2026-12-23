## Data

Use the [ISPRS benchmark](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/Default.aspx)
under its distribution terms. Image data and weights are excluded.
The JSON split files specify the original tiles. Set VAI_DATA_ROOT to the data
directory (default `data/`). For Vaihingen use these paths for each area N.

    train/raw_images/top_mosaic_09cm_areaN.tif
    train/raw_masks/top_mosaic_09cm_areaN.tif
    validation/raw_images/top_mosaic_09cm_area30.tif
    validation/raw_masks/top_mosaic_09cm_area30_noBoundary.tif

Training uses full colour masks. For Potsdam use
`data/Potsdam.zip` containing nested archives under `Potsdam/` named
`3_Ortho_IRRG.zip`, `5_Labels_for_participants.zip` and `5_Labels_all_noBoundary.zip`.
The three-band product is read in stored order (NIR, green, blue in our archive).

## Training and evaluation

Run from the repository root. Each command below starts an independent run.

    python tools/train.py configs/vaihingen/boundary_aware_pyramid_mamba.json
    python tools/train.py ablations/configs/vaihingen/bottleneck_pfm.json
    python tools/train.py configs/potsdam/boundary_aware_pyramid_mamba.json

The full decoder mixes pooled skip features. The bottleneck variant mixes ASPP
branches instead. See the [ablation guide](../ablations/) for all alternatives. Supported crop
sizes are 256, 512, 768 and 1024. The default recipe runs 192 updates per epoch
for 20 to 50 epochs with patience 10. Only the best EMA state is retained.
Use a new output directory via `--output` for a fresh attempt.

For testing, place each original three-band image and its colour NoBoundary mask
in `test/images/ID.tif` and `test/masks/ID.tif` using IDs from the test split
(e.g. 2 or 2_13). Use a separate test directory per city.

    python tools/test.py runs/vai_boundary_aware_pyramid_mamba_512_42_poly test
    python tools/test.py runs/vai_boundary_aware_pyramid_mamba_512_42_poly test --tta

Native windows overlap by 25%. Average aligned logits before counting each valid
pixel once. TTA uses four rotations and their reflections. Class order is
impervious surface, building, low vegetation, tree, car and clutter. Black mask
pixels are ignored. The five-class mean excludes clutter from averaging while
retaining its confusion counts. Metrics are fractions.

## Scope

This release packages the experimental model and adapts data paths, configuration
and evaluation for standalone use. It excludes the private experiment scheduler,
training logs and unpublished manuscript. External dependencies retain their own
licences. The pyramid mixer builds on [PyramidMamba](https://doi.org/10.1016/j.jag.2025.104884).
