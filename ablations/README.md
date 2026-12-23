# Decoder ablations

The [full decoder](../sam2_seg/models/boundary_aware_pyramid_mamba.py) applies Pyramid Fusion Mamba (PFM) to pooled skip features.

| Configuration | Decoder design |
| --- | --- |
| pyramid_attention | Pyramid attention with additive skip connections |
| cascaded_aspp | Add cascaded ASPP to pyramid attention |
| without_pfm | Retain cascaded ASPP and boundary-guided fusion without the skip mixer |
| parallel_aspp | Replace the cascade with parallel dilated convolutions in the additive decoder |
| concat_fusion | Replace boundary guidance with concatenation in the decoder without PFM |
| convolution_mixer | Replace Mamba with a spatial convolution |
| transformer_mixer | Replace Mamba with a Transformer encoder layer |
| bottleneck_pfm | Apply PFM to ASPP branches at the bottleneck |

Run from the repository root.

    python tools/train.py ablations/configs/vaihingen/transformer_mixer.json
    python tools/train.py ablations/configs/potsdam/bottleneck_pfm.json
