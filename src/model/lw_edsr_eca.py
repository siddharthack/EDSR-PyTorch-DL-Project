"""
Lightweight EDSR with Efficient Channel Attention (LW-EDSR-ECA).

Architecture:
  RGB -> MeanShift -> Head Conv
  -> N x [Conv -> ReLU -> Conv -> ECA -> residual addition]
  -> Body Conv + long skip
  -> PixelShuffle upsampler -> RGB Conv -> inverse MeanShift

Default lightweight configuration: 8 residual blocks, 32 feature channels.
"""
import torch
import torch.nn as nn

from . import common


class ECALayer(nn.Module):
    """Efficient Channel Attention (ECA).

    Global average pooling produces one descriptor per channel. A small
    1D convolution models local cross-channel interaction, and sigmoid
    produces channel gates. No dimensionality-reduction MLP is used.
    """

    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("ECA kernel_size must be a positive odd integer.")

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            bias=False,
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [B,C,H,W] -> [B,C,1,1] -> [B,1,C]
        y = self.avg_pool(x).squeeze(-1).transpose(-1, -2)
        # Local interaction between neighboring channel descriptors.
        y = self.conv(y)
        # [B,1,C] -> [B,C,1,1]
        y = self.sigmoid(y.transpose(-1, -2).unsqueeze(-1))
        return x * y.expand_as(x)


class ECALightweightResidualBlock(nn.Module):
    """Two-convolution residual block with ECA on the residual branch."""

    def __init__(
        self,
        n_feats: int,
        kernel_size: int = 3,
        res_scale: float = 1.0,
        eca_kernel_size: int = 3,
    ):
        super().__init__()
        self.conv1 = common.default_conv(n_feats, n_feats, kernel_size)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = common.default_conv(n_feats, n_feats, kernel_size)
        self.eca = ECALayer(n_feats, eca_kernel_size)
        self.res_scale = float(res_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.conv1(x)
        residual = self.relu(residual)
        residual = self.conv2(residual)
        residual = self.eca(residual)
        return x + residual * self.res_scale


def make_model(args, parent=False):
    return LightweightEDSRECA(args)


class LightweightEDSRECA(nn.Module):
    """LW-EDSR-ECA model compatible with this repository's EDSR conventions."""

    def __init__(self, args):
        super().__init__()

        n_resblocks = getattr(args, "n_resblocks", 8)
        n_feats = getattr(args, "n_feats", 32)
        n_colors = getattr(args, "n_colors", 3)
        rgb_range = getattr(args, "rgb_range", 255)
        res_scale = getattr(args, "res_scale", 1.0)
        eca_kernel_size = getattr(args, "eca_kernel_size", 3)
        scale_arg = args.scale
        scale = scale_arg[0] if isinstance(scale_arg, (list, tuple)) else int(scale_arg)

        if n_resblocks < 1 or n_feats < 1:
            raise ValueError("n_resblocks and n_feats must be positive.")
        if scale not in (2, 3, 4):
            raise ValueError("Supported upscaling factors are 2, 3, and 4.")

        self.scale = scale
        self.n_resblocks = n_resblocks
        self.n_feats = n_feats
        self.eca_kernel_size = eca_kernel_size

        self.sub_mean = common.MeanShift(rgb_range)
        self.add_mean = common.MeanShift(rgb_range, sign=1)

        self.head = nn.Sequential(
            common.default_conv(n_colors, n_feats, 3)
        )

        self.body = nn.Sequential(
            *[
                ECALightweightResidualBlock(
                    n_feats=n_feats,
                    kernel_size=3,
                    res_scale=res_scale,
                    eca_kernel_size=eca_kernel_size,
                )
                for _ in range(n_resblocks)
            ],
            common.default_conv(n_feats, n_feats, 3),
        )

        self.tail = nn.Sequential(
            common.Upsampler(
                common.default_conv,
                scale,
                n_feats,
                act=False,
            ),
            common.default_conv(n_feats, n_colors, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.sub_mean(x)
        head = self.head(x)
        body = self.body(head)
        features = body + head
        output = self.tail(features)
        return self.add_mean(output)
