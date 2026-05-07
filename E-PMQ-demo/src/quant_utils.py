"""
Lightweight CLIP quantization utilities for the demo package.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .packed_linear import PackedInt4Linear, PackedInt8Linear


def get_model_size_mb(model: nn.Module) -> float:
    """Estimate model size in MB."""
    visited: set[int] = set()
    size_bytes = 0

    for mod in model.modules():
        if isinstance(mod, PackedInt8Linear):
            size_bytes += mod.qweight.nelement() * mod.qweight.element_size()
            size_bytes += mod.scales.nelement() * mod.scales.element_size()
            if mod.bias is not None:
                size_bytes += mod.bias.nelement() * mod.bias.element_size()
            for buf in (mod.qweight, mod.scales, mod.bias):
                if buf is not None:
                    visited.add(buf.data_ptr())
        elif isinstance(mod, PackedInt4Linear):
            size_bytes += mod.qweight.nelement() * 4
            size_bytes += mod.scales.nelement() * mod.scales.element_size()
            if mod.bias is not None:
                size_bytes += mod.bias.nelement() * mod.bias.element_size()
            for buf in (mod.qweight, mod.scales, mod.bias):
                if buf is not None:
                    visited.add(buf.data_ptr())

    for p in model.parameters():
        if p.data_ptr() not in visited:
            size_bytes += p.nelement() * p.element_size()
            visited.add(p.data_ptr())
    for b in model.buffers():
        if b.data_ptr() not in visited:
            size_bytes += b.nelement() * b.element_size()
            visited.add(b.data_ptr())

    return size_bytes / (1024**2)
