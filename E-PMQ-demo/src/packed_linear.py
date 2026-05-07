"""
PackedInt4Linear: real INT4 weight-only quantized linear layer.

Stores weights as packed INT4 (8 values per int32) with per-row-per-group
FP16 scales.  Forward pass dequantizes to FP16 on-the-fly, then does FP16
matmul.  This gives ~4x memory reduction over FP32 and uses faster FP16
compute on GPU.

Quantization scheme:
  - Symmetric: zero_point = 0
  - Per-row-per-group: each (1, group_size) slice has its own scale
  - 4-bit range: [-8, 7]  (stored as unsigned [0, 15] for packing)
  - 8 INT4 values packed into 1 int32
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PackedInt4Linear(nn.Module):
    """Linear layer with INT4 packed weights and FP16 group scales.

    Buffers:
        qweight:  (out_features, in_features // 8) int32 -- packed INT4
        scales:   (out_features, n_groups) float16 -- per-row-per-group
        bias:     (out_features,) float16 or None
    """

    def __init__(self, in_features: int, out_features: int,
                 group_size: int = 128, bias: bool = True,
                 device: torch.device | None = None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.bits = 4

        pack_factor = 32 // self.bits  # 8
        assert in_features % pack_factor == 0, (
            f"in_features ({in_features}) must be divisible by {pack_factor}"
        )

        n_groups = (in_features + group_size - 1) // group_size

        self.register_buffer(
            "qweight",
            torch.zeros(out_features, in_features // pack_factor,
                        dtype=torch.int32, device=device),
        )
        self.register_buffer(
            "scales",
            torch.zeros(out_features, n_groups,
                        dtype=torch.float16, device=device),
        )
        if bias:
            self.register_buffer(
                "bias",
                torch.zeros(out_features, dtype=torch.float16, device=device),
            )
        else:
            self.bias = None

    # ------------------------------------------------------------------
    # Packing / unpacking
    # ------------------------------------------------------------------

    @staticmethod
    def _pack_int4(int4_tensor: torch.Tensor) -> torch.Tensor:
        """Pack a tensor of unsigned 4-bit values ([0,15]) into int32.

        Args:
            int4_tensor: (*, K) with K divisible by 8, dtype int8/int32,
                         values in [0, 15].
        Returns:
            (*, K // 8) int32 tensor.
        """
        flat = int4_tensor.reshape(-1, 8).to(torch.int32)
        packed = torch.zeros(flat.shape[0], dtype=torch.int32,
                             device=flat.device)
        for i in range(8):
            packed |= (flat[:, i] & 0xF) << (i * 4)
        return packed.reshape(*int4_tensor.shape[:-1],
                              int4_tensor.shape[-1] // 8)

    @staticmethod
    def _unpack_int4(packed: torch.Tensor, out_cols: int) -> torch.Tensor:
        """Unpack int32 → signed 4-bit values in [-8, 7] as float16.

        Args:
            packed: (*, K // 8) int32.
            out_cols: original number of columns K.
        Returns:
            (*, K) float16 tensor with values in [-8, 7].
        """
        flat = packed.reshape(-1)
        result = torch.zeros(flat.numel() * 8, dtype=torch.int8,
                             device=packed.device)
        for i in range(8):
            result[i::8] = ((flat >> (i * 4)) & 0xF).to(torch.int8)
        result = result - 8
        shape = (*packed.shape[:-1], out_cols)
        return result.reshape(shape).to(torch.float16)

    # ------------------------------------------------------------------
    # Construction from float
    # ------------------------------------------------------------------

    @classmethod
    def from_float(
        cls,
        linear: nn.Linear,
        quantized_weight: torch.Tensor | None = None,
        group_size: int = 128,
    ) -> "PackedInt4Linear":
        """Create a PackedInt4Linear from an nn.Linear.

        Args:
            linear: original FP32 linear layer.
            quantized_weight: optional calibrated weight tensor.  If ``None``,
                ``linear.weight`` is packed deterministically via nearest rounding.
            group_size: quantization group size.

        Returns:
            PackedInt4Linear with INT4-packed weights.
        """
        w = (quantized_weight if quantized_weight is not None
             else linear.weight.data).float()
        out_f, in_f = w.shape
        has_bias = linear.bias is not None

        layer = cls(in_f, out_f, group_size=group_size, bias=has_bias)

        qmax = 7  # 2^(4-1) - 1
        n_groups = (in_f + group_size - 1) // group_size
        scales = torch.zeros(out_f, n_groups, dtype=torch.float32)
        int4_vals = torch.zeros(out_f, in_f, dtype=torch.int32)

        for g in range(n_groups):
            gs = g * group_size
            ge = min(gs + group_size, in_f)
            block = w[:, gs:ge]
            scale = block.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax
            scales[:, g] = scale.squeeze(1)
            quantized = torch.clamp(torch.round(block / scale), -8, 7)
            int4_vals[:, gs:ge] = quantized.to(torch.int32)

        unsigned = (int4_vals + 8).clamp(0, 15)
        layer.qweight.copy_(cls._pack_int4(unsigned))
        layer.scales.copy_(scales.half())
        if has_bias:
            layer.bias.copy_(linear.bias.data.half())

        return layer

    @classmethod
    def from_pre_quantized(
        cls,
        int4_weight: torch.Tensor,
        scales: torch.Tensor,
        bias: torch.Tensor | None = None,
        group_size: int = 128,
    ) -> "PackedInt4Linear":
        """Create directly from pre-computed INT4 integer values + scales.

        No re-quantization is performed.  Use this when the caller (e.g. GPTQ)
        has already determined optimal integer values and scales.

        Args:
            int4_weight: (out_f, in_f) int tensor with values in [-8, 7].
            scales:      (out_f, n_groups) float tensor.
            bias:        optional (out_f,) float tensor.
            group_size:  must match the group_size used to compute *scales*.
        """
        out_f, in_f = int4_weight.shape
        layer = cls(in_f, out_f, group_size=group_size, bias=bias is not None)

        unsigned = (int4_weight.to(torch.int32) + 8).clamp(0, 15)
        layer.qweight.copy_(cls._pack_int4(unsigned))
        layer.scales.copy_(scales.half())
        if bias is not None:
            layer.bias.copy_(bias.half())

        return layer

    # ------------------------------------------------------------------
    # Dequantize
    # ------------------------------------------------------------------

    def dequantize(self) -> torch.Tensor:
        """Unpack INT4 weights and dequantize to FP16.

        Returns:
            (out_features, in_features) float16 weight tensor.
        """
        signed = self._unpack_int4(self.qweight, self.in_features)

        weight = torch.zeros(self.out_features, self.in_features,
                             dtype=torch.float16, device=self.qweight.device)
        n_groups = self.scales.shape[1]
        for g in range(n_groups):
            gs = g * self.group_size
            ge = min(gs + self.group_size, self.in_features)
            weight[:, gs:ge] = signed[:, gs:ge] * self.scales[:, g:g+1]

        return weight

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.dequantize()
        out_dtype = x.dtype
        out = F.linear(x.to(weight.dtype), weight, self.bias)
        # Match surrounding FP32 modules (e.g. CLIP attention: Q int4 vs K/V still Linear).
        return out.to(out_dtype)

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"bits={self.bits}, group_size={self.group_size}, "
                f"bias={self.bias is not None}")


class PackedInt8Linear(nn.Module):
    """Linear layer with int8 weight storage and FP16 per-row-per-group scales.

    Same grouping scheme as :class:`PackedInt4Linear`; forward dequantizes to
    FP16 then uses ``F.linear``.  Weights are stored as plain ``int8`` (no
    bit packing), so lower bit-widths use fewer quantization levels but the
    same storage container.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int = 128,
        bias: bool = True,
        bits: int = 8,
        device: torch.device | None = None,
    ):
        super().__init__()
        if bits < 2 or bits > 8:
            raise ValueError(f"bits must be in [2, 8], got {bits}")
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.bits = int(bits)

        n_groups = (in_features + group_size - 1) // group_size
        self.register_buffer(
            "qweight",
            torch.zeros(out_features, in_features, dtype=torch.int8, device=device),
        )
        self.register_buffer(
            "scales",
            torch.zeros(out_features, n_groups, dtype=torch.float16, device=device),
        )
        if bias:
            self.register_buffer(
                "bias",
                torch.zeros(out_features, dtype=torch.float16, device=device),
            )
        else:
            self.bias = None

    @classmethod
    def from_pre_quantized(
        cls,
        int8_weight: torch.Tensor,
        scales: torch.Tensor,
        bias: torch.Tensor | None = None,
        group_size: int = 128,
        bits: int = 8,
    ) -> "PackedInt8Linear":
        """Build from GPTQ integer weights and group scales."""
        out_f, in_f = int8_weight.shape
        layer = cls(
            in_f,
            out_f,
            group_size=group_size,
            bias=bias is not None,
            bits=bits,
        )
        layer.qweight.copy_(int8_weight.to(torch.int8))
        layer.scales.copy_(scales.half())
        if bias is not None:
            layer.bias.copy_(bias.half())
        return layer

    @classmethod
    def from_float(
        cls,
        linear: nn.Linear,
        quantized_weight: torch.Tensor | None = None,
        group_size: int = 128,
        bits: int = 8,
    ) -> "PackedInt8Linear":
        """Deterministic nearest-round pack from FP32 ``nn.Linear``."""
        bits = int(bits)
        if bits < 2 or bits > 8:
            raise ValueError(f"bits must be in [2, 8], got {bits}")
        w = (
            quantized_weight
            if quantized_weight is not None
            else linear.weight.data
        ).float()
        out_f, in_f = w.shape
        has_bias = linear.bias is not None
        qmax = 2 ** (bits - 1) - 1

        layer = cls(in_f, out_f, group_size=group_size, bias=has_bias, bits=bits)
        n_groups = (in_f + group_size - 1) // group_size
        scales = torch.zeros(out_f, n_groups, dtype=torch.float32)

        for g in range(n_groups):
            gs = g * group_size
            ge = min(gs + group_size, in_f)
            block = w[:, gs:ge]
            scale = block.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax
            scales[:, g] = scale.squeeze(1)
            quantized = torch.clamp(torch.round(block / scale), -qmax - 1, qmax)
            layer.qweight[:, gs:ge] = quantized.to(torch.int8)

        layer.scales.copy_(scales.half())
        if has_bias:
            layer.bias.copy_(linear.bias.data.half())

        return layer

    def dequantize(self) -> torch.Tensor:
        signed = self.qweight.to(torch.float16)
        weight = torch.zeros(
            self.out_features,
            self.in_features,
            dtype=torch.float16,
            device=self.qweight.device,
        )
        n_groups = self.scales.shape[1]
        for g in range(n_groups):
            gs = g * self.group_size
            ge = min(gs + self.group_size, self.in_features)
            weight[:, gs:ge] = signed[:, gs:ge] * self.scales[:, g : g + 1]
        return weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.dequantize()
        out_dtype = x.dtype
        out = F.linear(x.to(weight.dtype), weight, self.bias)
        return out.to(out_dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bits={self.bits}, group_size={self.group_size}, "
            f"bias={self.bias is not None}"
        )


# ----------------------------------------------------------------------
# Utility: replace nn.Linear layers in a module subtree
# ----------------------------------------------------------------------

def replace_linear_with_int4(
    module: nn.Module,
    quantized_weights: dict[str, torch.Tensor] | None = None,
    group_size: int = 128,
    prefix: str = "",
) -> None:
    """Replace all nn.Linear layers inside *module* with PackedInt4Linear.

    Args:
        module: root module whose children will be replaced in-place.
        quantized_weights: optional dict mapping dotted layer names relative to
            *module* to calibrated weight tensors.  Missing layers fall back to
            nearest-round packing from the original floats.
        group_size: INT4 group size.
        prefix: internal, used for recursion.
    """
    if quantized_weights is None:
        quantized_weights = {}

    for name, child in list(module.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name
        if isinstance(child, nn.Linear):
            qw = quantized_weights.get(full_name)
            packed = PackedInt4Linear.from_float(child, qw, group_size)
            setattr(module, name, packed)
        else:
            replace_linear_with_int4(child, quantized_weights,
                                     group_size, full_name)


def replace_linear_with_packed(
    module: nn.Module,
    quantized_weights: dict[str, torch.Tensor] | None = None,
    *,
    group_size: int = 128,
    bits: int = 4,
    prefix: str = "",
) -> None:
    """Replace ``nn.Linear`` subtrees with INT4 or low-bit INT8 packed storage."""
    if quantized_weights is None:
        quantized_weights = {}
    bits = int(bits)
    if bits not in (3, 4, 6, 8):
        raise ValueError(f"bits must be one of 3, 4, 6, or 8, got {bits}")

    for name, child in list(module.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name
        if isinstance(child, nn.Linear):
            qw = quantized_weights.get(full_name)
            if bits == 4:
                packed = PackedInt4Linear.from_float(child, qw, group_size)
            else:
                packed = PackedInt8Linear.from_float(
                    child, qw, group_size, bits=bits,
                )
            setattr(module, name, packed)
        else:
            replace_linear_with_packed(
                child,
                quantized_weights,
                group_size=group_size,
                bits=bits,
                prefix=full_name,
            )
