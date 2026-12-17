"""Attention U-Net for 2D images, adapted from the authors' PyTorch code.

Oktay et al. (MIDL 2018), https://arxiv.org/abs/1804.03999
https://github.com/ozan-oktay/Attention-Gated-Networks
Commit eee4881fdc31920efd873773e0b744df8dacbfb6
Sources: models/networks/unet_CT_{single,multi}_att_dsv_3D.py,
models/layers/grid_attention_layer.py, models/networks/utils.py and
models/networks_other.py. The MIT license below applies to the adaptation.

MIT License

Copyright (c) 2018 Ozan Oktay

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import torch
from torch import nn
from torch.nn import functional as F


def _conv_bn_relu(in_channels, out_channels, kernel_size):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class _DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = _conv_bn_relu(in_channels, out_channels, 3)
        self.conv2 = _conv_bn_relu(out_channels, out_channels, 3)

    def forward(self, x):
        return self.conv2(self.conv1(x))


def _resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class GridAttentionBlock2D(nn.Module):
    """2D concatenation mode of the original grid attention layer (Eqs. 1–2)."""

    def __init__(self, in_channels, gating_channels):
        super().__init__()
        # The CT models set the intermediate width equal to the skip width.
        self.W = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1),
            nn.BatchNorm2d(in_channels),
        )
        self.theta = nn.Conv2d(in_channels, in_channels, 2, stride=2, bias=False)
        self.phi = nn.Conv2d(gating_channels, in_channels, 1)
        self.psi = nn.Conv2d(in_channels, 1, 1)

    def forward(self, x, g):
        theta_x = self.theta(x)
        phi_g = _resize(self.phi(g), theta_x.shape[-2:])
        scores = self.psi(F.relu(theta_x + phi_g, inplace=True))
        alpha = _resize(torch.sigmoid(scores), x.shape[-2:])
        return self.W(x * alpha), alpha


class _AttentionSkip(nn.Module):
    """One or two independent spatial gates followed by the authors' fusion."""

    def __init__(self, channels, gate_channels, num_gates):
        super().__init__()
        self.gate_block_1 = GridAttentionBlock2D(channels, gate_channels)
        self.gate_block_2 = (
            GridAttentionBlock2D(channels, gate_channels) if num_gates == 2 else None
        )
        self.combine_gates = _conv_bn_relu(channels * num_gates, channels, 1)

    def forward(self, skip, context):
        features, alpha = self.gate_block_1(skip, context)
        if self.gate_block_2 is not None:
            other, beta = self.gate_block_2(skip, context)
            features = torch.cat((features, other), dim=1)
            alpha = torch.cat((alpha, beta), dim=1)
        return self.combine_gates(features), alpha


class _Up(nn.Module):
    def __init__(self, coarse_channels, skip_channels):
        super().__init__()
        self.conv = _DoubleConv(coarse_channels + skip_channels, skip_channels)

    def forward(self, skip, coarse):
        # Target the actual skip grid, including odd and rectangular inputs.
        up = _resize(coarse, skip.shape[-2:])
        return self.conv(torch.cat((skip, up), dim=1))


def _initialize(module):
    # Kaiming initialization from models/networks_other.py using current torch APIs.
    if isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight, a=0, mode="fan_in")
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, mean=1.0, std=0.02)
        nn.init.zeros_(module.bias)


class AttentionUNet(nn.Module):
    """2D port of the single/multi attention CT U-Net with fused side outputs.

    The standard call returns raw logits of shape [B, out_channels, H, W].
    Pass return_attention=True to also obtain skip coefficients at native scales.
    Use model.eval() and torch.inference_mode() when collecting visualizations.
    """

    def __init__(self, in_channels=1, out_channels=1, base_channels=16, num_gates=2):
        super().__init__()
        for key, value in (
            ("in_channels", in_channels), ("out_channels", out_channels),
            ("base_channels", base_channels), ("num_gates", num_gates),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{key} must be a positive integer, got {value!r}")
        if num_gates not in (1, 2):
            raise ValueError("num_gates must be 1 (single) or 2 (multi).")
        self.in_channels = in_channels
        self.num_gates = num_gates
        c1, c2, c3, c4, c5 = [base_channels * (2 ** i) for i in range(5)]

        self.conv1 = _DoubleConv(in_channels, c1)
        self.conv2 = _DoubleConv(c1, c2)
        self.conv3 = _DoubleConv(c2, c3)
        self.conv4 = _DoubleConv(c3, c4)
        self.center = _DoubleConv(c4, c5)
        self.pool = nn.MaxPool2d(2)
        self.gating = _conv_bn_relu(c5, c5, 1)

        self.attentionblock2 = _AttentionSkip(c2, c3, num_gates)
        self.attentionblock3 = _AttentionSkip(c3, c4, num_gates)
        self.attentionblock4 = _AttentionSkip(c4, c5, num_gates)
        self.up_concat4 = _Up(c5, c4)
        self.up_concat3 = _Up(c4, c3)
        self.up_concat2 = _Up(c3, c2)
        self.up_concat1 = _Up(c2, c1)

        self.dsv4 = nn.Conv2d(c4, out_channels, 1)
        self.dsv3 = nn.Conv2d(c3, out_channels, 1)
        self.dsv2 = nn.Conv2d(c2, out_channels, 1)
        self.dsv1 = nn.Conv2d(c1, out_channels, 1)
        self.final = nn.Conv2d(4 * out_channels, out_channels, 1)
        self.apply(_initialize)

    def forward(self, x, *, return_attention=False):
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected [B, {self.in_channels}, H, W], got {tuple(x.shape)}. "
                "Check model.in_channels and early_fusion.enabled."
            )
        size = x.shape[-2:]
        if min(size) < 16:
            raise ValueError("Both image dimensions must be >= 16 for four poolings.")
        if self.training and x.shape[0] * (size[0] // 16) * (size[1] // 16) == 1:
            raise ValueError("BatchNorm needs a larger image or batch during training.")

        c1 = self.conv1(x)
        c2 = self.conv2(self.pool(c1))
        c3 = self.conv3(self.pool(c2))
        c4 = self.conv4(self.pool(c3))
        center = self.center(self.pool(c4))

        # Context progresses from the bottleneck to each coarser decoder level.
        g4, a4 = self.attentionblock4(c4, self.gating(center))
        up4 = self.up_concat4(g4, center)
        g3, a3 = self.attentionblock3(c3, up4)
        up3 = self.up_concat3(g3, up4)
        g2, a2 = self.attentionblock2(c2, up3)
        up2 = self.up_concat2(g2, up3)
        up1 = self.up_concat1(c1, up2)  # The first, finest skip stays ungated.

        # All four predictions contribute to one loss through a learned 1x1 fusion.
        levels = (
            self.dsv1(up1),
            _resize(self.dsv2(up2), size),
            _resize(self.dsv3(up3), size),
            _resize(self.dsv4(up4), size),
        )
        logits = self.final(torch.cat(levels, dim=1))
        if return_attention:
            return logits, {"att2": a2, "att3": a3, "att4": a4}
        return logits
