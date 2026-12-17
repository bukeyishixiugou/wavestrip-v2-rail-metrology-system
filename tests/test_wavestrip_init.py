#!/usr/bin/env python3
"""Deterministic InitMaxDiff == 0.0 unit test for WaveStrip-v2 (Paper 2)."""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

import torch
import torch.nn as nn

SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC))

from wavestrip_v2_core import ResHaarDownsample, ResStripWrapper  # noqa: E402


class _MockConv(nn.Module):
    """Minimal Ultralytics-compatible Conv wrapper with `.conv` attribute."""

    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 2):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, kernel_size=k, stride=s, padding=k // 2, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class _MockC3k2(nn.Module):
    """Minimal Ultralytics-compatible C3k2 wrapper with `.cv2.conv` attribute."""

    def __init__(self, c: int):
        super().__init__()
        self.cv1 = _MockConv(c, c, k=1, s=1)
        self.cv2 = _MockConv(c, c, k=1, s=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv2(self.cv1(x))


class TestWaveStripZeroInit(unittest.TestCase):
    def test_res_haar_downsample_exact_identity(self):
        torch.manual_seed(0)
        orig = _MockConv(16, 32, k=3, s=2).eval()
        wrapped = ResHaarDownsample(copy.deepcopy(orig)).eval()
        x = torch.randn(2, 16, 64, 64)
        with torch.no_grad():
            max_diff = (orig(x) - wrapped(x)).abs().max().item()
        self.assertEqual(max_diff, 0.0, f"Expected InitMaxDiff == 0.0, got {max_diff}")
        self.assertFalse(wrapped.haar_hf.weight.requires_grad, "Haar bank must remain frozen")

    def test_res_strip_wrapper_exact_identity(self):
        torch.manual_seed(0)
        orig = _MockC3k2(64).eval()
        wrapped = ResStripWrapper(copy.deepcopy(orig), k=9).eval()
        x = torch.randn(2, 64, 32, 32)
        with torch.no_grad():
            max_diff = (orig(x) - wrapped(x)).abs().max().item()
        self.assertEqual(max_diff, 0.0, f"Expected InitMaxDiff == 0.0, got {max_diff}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
