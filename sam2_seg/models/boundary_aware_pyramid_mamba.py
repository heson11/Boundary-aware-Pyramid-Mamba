"""Boundary-aware Pyramid Mamba | SAM 2.0 Hiera-L.

依赖 PyTorch、Meta SAM 2 和 mamba-ssm。无需导入项目内的其他文件。
输入为已按训练配置归一化的三通道影像，默认输出六类原始 logits。
示例（CUDA，512 x 512）：
    model = BoundaryAwarePyramidMamba("sam2_hiera_large.pt")
    model.load_state_dict(torch.load("best.pth", map_location="cpu", weights_only=True))
    model = model.cuda().eval()
    with torch.inference_mode():
        logits = model(torch.randn(1, 3, 512, 512, device="cuda"))
训练新模型时跳过加载 best.pth 的步骤。
"""

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from sam2.modeling.backbones.hieradet import Hiera
from mamba_ssm import Mamba


class CheckpointBlock(torch.nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x):
        if self.training and torch.is_grad_enabled():
            return checkpoint(self.block, x, use_reentrant=False)
        return self.block(x)


class HieraPyramid(torch.nn.Module):
    output_channels = (144, 288, 576, 1152)

    def __init__(self, path):
        super().__init__()
        self.trunk = Hiera(embed_dim=144, num_heads=2, stages=(2, 6, 36, 4),
                           global_att_blocks=(23, 33, 43), window_spec=(8, 4, 16, 8),
                           window_pos_embed_bkg_spatial_size=(7, 7))
        state = torch.load(str(path), map_location="cpu", weights_only=True)
        prefix = "image_encoder.trunk."
        weights = {k[len(prefix):]: v for k, v in state.get("model", state).items()
                   if k.startswith(prefix)}
        self.trunk.load_state_dict(weights, strict=True)
        self.trunk.blocks = torch.nn.ModuleList(CheckpointBlock(b) for b in self.trunk.blocks)

    def forward(self, image):
        levels = self.trunk(image)
        assert tuple(x.shape[1] for x in levels) == self.output_channels
        return [x.permute(0, 2, 3, 1) for x in levels]


class CascadedASPP(nn.Module):
    """让后一层空洞卷积同时接收基础特征和上一层的输出。"""

    def __init__(self, width):
        super().__init__()
        branch_width = max(1, width // 4)
        self.reduce = nn.Conv2d(width, branch_width, 1)
        self.stages = nn.ModuleList(
            nn.Sequential(nn.Conv2d(branch_width, branch_width, 3, padding=rate,
                                    dilation=rate, bias=False),
                          nn.GroupNorm(1, branch_width), nn.GELU())
            for rate in (1, 2, 3)
        )
        self.merge = nn.Conv2d(4 * branch_width, width, 1)

    def forward(self, x):
        base = self.reduce(x)
        outputs = [base]
        state = base
        for stage in self.stages:
            state = base + stage(state)
            outputs.append(state)
        return x + self.merge(torch.cat(outputs, dim=1))


class BoundaryGuidedFusion(nn.Module):
    """用浅层特征相对邻域均值的差异引导融合；训练只需要分割标签。"""

    def __init__(self, width):
        super().__init__()
        self.edge_gate = nn.Conv2d(width, 1, 3, padding=1)
        self.detail_proj = nn.Conv2d(width, width, 1, bias=False)

    def forward(self, skip, decoded):
        smooth = F.avg_pool2d(skip, 3, stride=1, padding=1, count_include_pad=False)
        detail = skip - smooth
        gate = self.edge_gate(detail.abs()).sigmoid()
        return decoded + skip + gate * self.detail_proj(detail)


class BoundaryAwarePyramidMamba(nn.Module):
    """完整模型。保留原版模块名与初始化顺序，兼容训练得到的权重。"""

    def __init__(self, sam2_weights="sam2_hiera_large.pt", num_classes=6):
        super().__init__()
        self.backbone = HieraPyramid(sam2_weights)
        channels = self.backbone.output_channels
        width, heads = 128, 8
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

        stride8_refine = self.conv_refinement(width)
        self.bottleneck = CascadedASPP(width)
        self.boundary_fusion = BoundaryGuidedFusion(width)
        self.refine = nn.ModuleList([
            self.conv_refinement(width), stride8_refine, self.conv_refinement(width),
        ])

        self.classifier = nn.Conv2d(width, num_classes, 1)

        # PFM 将三路跳连投影到 43 + 43 + 42 = 128 个通道。
        self.token_norm = nn.LayerNorm(width)
        self.mixer = Mamba(d_model=width, d_state=16, d_conv=4, expand=2)
        self.align_skips = nn.ModuleList(
            nn.Conv2d(width, output, 1) for output in (43, 43, 42)
        )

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

    @staticmethod
    def upsample(features, size):
        return F.interpolate(features, size=size, mode="bilinear", align_corners=False)

    def _mix(self, aligned):
        tokens = aligned.flatten(2).transpose(1, 2).contiguous()
        mixed = self.mixer(self.token_norm(tokens))
        return mixed.transpose(1, 2).reshape_as(aligned)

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
        context = self.bottleneck(context)
        decoded = self._decode_with_skip_mixer(context, x2, x1, x0)
        return self.upsample(self.classifier(decoded), image.shape[-2:])
