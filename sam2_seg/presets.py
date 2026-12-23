"""Resolve descriptive names and legacy experiment identifiers."""

LEGACY_IDS = {
    "pyramid_attention": "A0",
    "cascaded_aspp": "A1",
    "without_pfm": "A2",
    "boundary_aware_pyramid_mamba": "A3",
    "parallel_aspp": "B1",
    "concat_fusion": "B2",
    "convolution_mixer": "B3",
    "transformer_mixer": "B4",
    "bottleneck_pfm": "B5"
}


def resolve_variant(name):
    return LEGACY_IDS.get(name, name)
