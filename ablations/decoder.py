import torch
from torch import nn
import torch.nn.functional as F


from sam2_seg.models.boundary_aware_pyramid_mamba import (
    BoundaryGuidedFusion, CascadedASPP,
)


class PyramidTransformer(nn.Module):
    """输入 [B,C,H,W]，返回与输入同尺寸的逐像素类别 logits。"""

    def __init__(
        self, num_classes, img_size=384, in_chans=3, pretrained=True,
        width=128, heads=8, variant="boundary_aspp", pretrained_path=None, backbone=None,
    ):
        super().__init__()
        self.variant = variant
        self.backbone = backbone
        channels = backbone.output_channels
        # 最深层 x3 用于查询；三个池化网格为所有位置提供上下文。
        self.deep = nn.Conv2d(channels[-1], width, 1)
        self.query_norm = nn.LayerNorm(width)
        self.context_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 4 * width),
            nn.GELU(), nn.Linear(4 * width, width),
        )

        # lateral 与 refine 都按解码顺序排列：1/16 → 1/8 → 1/4。
        self.lateral = nn.ModuleList(
            nn.Conv2d(in_channels, width, 1) for in_channels in reversed(channels[:-1])
        )
        self._build_decoder_stages(variant, width, heads)
        self.classifier = nn.Conv2d(width, num_classes, 1)

    def _build_decoder_stages(self, variant, width, heads):
        """把每种组合的模块放入对应尺度；baseline 采用普通卷积细化。"""
        self.bottleneck = nn.Identity()
        self.stride16_lsk = nn.Identity()
        stride8_refine = self.conv_refinement(width)
        self.bottleneck = CascadedASPP(width)
        self.boundary_fusion = BoundaryGuidedFusion(width)
        self.refine = nn.ModuleList([
            self.conv_refinement(width), stride8_refine, self.conv_refinement(width),
        ])

    @staticmethod
    def conv_refinement(width):
        return nn.Sequential(nn.Conv2d(width, width, 3, padding=1, bias=False),
                             nn.BatchNorm2d(width), nn.ReLU(inplace=True))

    def _pyramid_attention(self, deepest_feature):
        """每个 x3 位置查询 1×1、2×2 和 4×4 网格，共 21 个上下文 token。"""
        deep = self.deep(deepest_feature)
        tokens = deep.flatten(2).transpose(1, 2)
        pooled_tokens = []
        for grid_size in (1, 2, 4):
            grid = F.adaptive_avg_pool2d(deep, grid_size)
            pooled_tokens.append(grid.flatten(2).transpose(1, 2))
        context = self.context_norm(torch.cat(pooled_tokens, dim=1))
        update, _ = self.attention(self.query_norm(tokens), context, context, need_weights=False)
        tokens = tokens + update
        tokens = tokens + self.ffn(tokens)
        return tokens.transpose(1, 2).reshape_as(deep)

    def _decode(self, decoded, x2, x1, x0):
        """每次先上采样，再融合相同尺度的跳连，最后细化融合结果。"""
        skip16 = self.lateral[0](x2)
        skip8 = self.lateral[1](x1)
        skip4 = self.lateral[2](x0)
        skip16 = self.stride16_lsk(skip16)
        decoded = self.refine[0](self.upsample(decoded, skip16.shape[-2:]) + skip16)
        decoded = self.refine[1](self.upsample(decoded, skip8.shape[-2:]) + skip8)
        decoded = self.upsample(decoded, skip4.shape[-2:])
        if self.variant == "boundary_aspp":
            decoded = self.boundary_fusion(skip4, decoded)
        else:
            decoded = decoded + skip4
        return self.refine[2](decoded)

    @staticmethod
    def upsample(features, size):
        return F.interpolate(features, size=size, mode="bilinear", align_corners=False)

    def forward(self, image):
        # HieraPyramid 输出为 NHWC，下面的卷积使用 NCHW。
        x0, x1, x2, x3 = [stage.permute(0, 3, 1, 2) for stage in self.backbone(image)]
        context = self._pyramid_attention(x3)
        context = self.bottleneck(context)
        decoded = self._decode(context, x2, x1, x0)
        logits = self.classifier(decoded)
        return self.upsample(logits, image.shape[-2:])


class PositionComparison(PyramidTransformer):
    """Both placements preserve the cascaded ASPP, boundary gate and lateral paths."""

    def __init__(self, position, backbone, img_size, num_classes):
        if position not in ("aspp_end_pfm", "skip_fusion_pfm"):
            raise ValueError(f"Unknown PFM position: {position}")
        width = 128
        super().__init__(num_classes, img_size=img_size, width=width,
                         variant="boundary_aspp", backbone=backbone)
        from mamba_ssm import Mamba

        self.position = position
        self.token_norm = nn.LayerNorm(width)
        self.mixer = Mamba(d_model=width, d_state=16, d_conv=4, expand=2)
        if position == "aspp_end_pfm":
            # The four ASPP branches contain 32 channels each.
            self.align_aspp = nn.Conv2d(width, width, 1)
        else:
            # All 128 channels from each level contribute. Together these three
            # projections have exactly as many parameters as one 128 -> 128 map.
            self.align_skips = nn.ModuleList(
                nn.Conv2d(width, output, 1) for output in (43, 43, 42)
            )

    def _mix(self, aligned):
        tokens = aligned.flatten(2).transpose(1, 2).contiguous()
        mixed = self.mixer(self.token_norm(tokens))
        return mixed.transpose(1, 2).reshape_as(aligned)

    def _mix_aspp_branches(self, context):
        aspp = self.bottleneck
        base = aspp.reduce(context)
        branches = [base]
        for stage in aspp.stages:
            branches.append(base + stage(branches[-1]))
        joined = torch.cat(branches, dim=1)
        correction = self._mix(self.align_aspp(joined))
        return context + aspp.merge(joined + correction)

    def _decode_with_skip_mixer(self, context, x2, x1, x0):
        grid = context.shape[-2:]
        skip16, skip8, skip4 = [
            lateral(feature) for lateral, feature in zip(self.lateral, (x2, x1, x0))
        ]
        aligned = [
            project(F.adaptive_avg_pool2d(skip, grid))
            for project, skip in zip(self.align_skips, (skip16, skip8, skip4))
        ]
        correction = self._mix(torch.cat(aligned, dim=1))

        decoded = self.refine[0](self.upsample(context, skip16.shape[-2:]) + skip16)
        decoded = self.refine[1](self.upsample(decoded, skip8.shape[-2:]) + skip8)
        decoded = self.boundary_fusion(skip4, self.upsample(decoded, skip4.shape[-2:]))
        return self.refine[2](decoded + self.upsample(correction, skip4.shape[-2:]))

    def forward(self, image):
        x0, x1, x2, x3 = [stage.permute(0, 3, 1, 2) for stage in self.backbone(image)]
        context = self._pyramid_attention(x3)
        if self.position == "aspp_end_pfm":
            decoded = self._decode(self._mix_aspp_branches(context), x2, x1, x0)
        else:
            decoded = self._decode_with_skip_mixer(self.bottleneck(context), x2, x1, x0)
        return self.upsample(self.classifier(decoded), image.shape[-2:])
