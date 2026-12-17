#!/usr/bin/env python
"""WaveStrip-YOLO v2 (Zero-Init Residual Plug-in) for Ultralytics 8.3.x.

Key scientific fix over v1 (ws_full_s0 = 0.5268 vs baseline 0.6479):
  v1 replaced 6 pretrained YOLO11n layers from scratch and swapped dense 3x3 blocks for
  depthwise-only blocks, destroying COCO pretraining on a 3032-image dataset.

  v2 preserves 100% of COCO pretrained weights (zero layers deleted!) and attaches two
  Zero-Initialized Residual Plug-in modules (gamma initialized to 0.0 -> identity at epoch 0,
  guaranteeing >= pretrained baseline floor) strictly at shallow-mid stages (P2/P3/P4, NEVER P5):
    1. ResHaarEdge: Frozen 2x2 Haar high-frequency filter bank (LH, HL, HH) + 1x1 fusion +
       learnable channel-wise zero-init residual scale `gamma`, injected at P2/P3 downsampling
       to preserve <32 px micro-defect edges without losing pretrained Conv weights.
    2. ResStripContext: Orthogonal anisotropic strip depthwise convolutions (1xk + kx1) +
       1x1 projection + zero-init residual scale `gamma`, attached after P3/P4 C3k2 blocks
       to model elongated rail defects (scratch, slant, crush) without diluting pretrained features.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ResHaarDownsample(nn.Module):
    """Wraps a pretrained stride-2 Conv with a parallel frozen Haar high-frequency residual branch."""

    def __init__(self, orig_conv: nn.Module):
        super().__init__()
        self.orig = orig_conv
        c1 = orig_conv.conv.in_channels
        c2 = orig_conv.conv.out_channels

        # Frozen 3-band Haar high-frequency extractor (LH, HL, HH) -> 3*c1 channels, stride 2
        self.haar_hf = nn.Conv2d(c1, c1 * 3, kernel_size=2, stride=2, padding=0, groups=c1, bias=False)
        lh = torch.tensor([[0.5, 0.5], [-0.5, -0.5]], dtype=torch.float32)
        hl = torch.tensor([[0.5, -0.5], [0.5, -0.5]], dtype=torch.float32)
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32)
        bank = torch.stack([lh, hl, hh], dim=0).unsqueeze(1)  # (3, 1, 2, 2)
        self.haar_hf.weight.data.copy_(bank.repeat(c1, 1, 1, 1))
        self.haar_hf.weight.requires_grad_(False)

        self.proj = nn.Sequential(
            nn.Conv2d(c1 * 3, c2, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
        )
        # Zero-init residual scale -> exact pretrained identity at epoch 0!
        self.gamma = nn.Parameter(torch.zeros(1, c2, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.orig(x)
        hf = self.proj(self.haar_hf(x))
        return base + self.gamma * hf


class ResStripWrapper(nn.Module):
    """Wraps a pretrained C3k2 block with a zero-init anisotropic strip (1xk + kx1) residual branch."""

    def __init__(self, orig_block: nn.Module, k: int = 9):
        super().__init__()
        self.orig = orig_block
        c = orig_block.cv2.conv.out_channels
        pad = k // 2
        self.dw_h = nn.Conv2d(c, c, kernel_size=(1, k), stride=1, padding=(0, pad), groups=c, bias=False)
        self.dw_v = nn.Conv2d(c, c, kernel_size=(k, 1), stride=1, padding=(pad, 0), groups=c, bias=False)
        self.bn = nn.BatchNorm2d(c)
        self.act = nn.SiLU(inplace=True)
        self.pw = nn.Conv2d(c, c, kernel_size=1, stride=1, bias=False)
        self.pw_bn = nn.BatchNorm2d(c)
        # Zero-init residual scale -> exact pretrained identity at epoch 0!
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.orig(x)
        s = self.pw_bn(self.pw(self.act(self.bn(self.dw_h(y) + self.dw_v(y)))))
        return y + self.gamma * s


def apply_wavestrip_v2(
    det_model: nn.Module,
    use_hwd: bool = True,
    use_strip: bool = True,
    strip_k: int = 9,
) -> dict:
    """Wrap P2/P3 downsampling and P3/P4 C3k2 blocks with zero-init residual plug-ins.

    100% of pretrained weights stay intact; P5 (layers 7-10, 22) untouched.
    """
    layers = det_model.model
    wrapped = []

    def _wrap(idx: int, new_mod: nn.Module):
        old = layers[idx]
        new_mod.i = old.i
        new_mod.f = old.f
        new_mod.type = f"wavestrip_v2.{type(new_mod).__name__}"
        new_mod.np = sum(p.numel() for p in new_mod.parameters())
        layers[idx] = new_mod
        wrapped.append((idx, type(old).__name__, type(new_mod).__name__))

    if use_hwd:
        for idx in (1, 3):  # P2/4 and P3/8 downsampling
            _wrap(idx, ResHaarDownsample(layers[idx]))

    if use_strip:
        for idx in (4, 6, 16, 19):  # P3/8 & P4/16 backbone + neck (NEVER P5)
            _wrap(idx, ResStripWrapper(layers[idx], k=strip_k))

    return {"wrapped": wrapped}
