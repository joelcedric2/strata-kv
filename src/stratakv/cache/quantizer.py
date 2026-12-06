"""Vectorized KIVI asymmetric KV quantizer and Shannon rate-distortion water-filling.

Implements pure-PyTorch (zero-Triton, Pascal sm_61 safe) bit-packed quantization:
- Keys quantized per-channel along the token axis (group size G=32).
- Values quantized per-token along the channel axis (group size G=32).
- True uint8 bit-packing for 4-bit (2 values/byte) and 2-bit (4 values/byte).
- Discrete {2, 4}-bit Shannon water-filling allocation across KV heads.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import torch


SUPPORTED_BITS = (16, 4, 2)


@dataclass
class QuantizedBlock:
    """Bit-packed representation of quantized Key or Value pages.

    Leading dimensions are ``[num_pages, batch, num_heads, ...]`` so contiguous
    page slices transfer over PCIe DMA in a single bulk operation.
    """

    bits: int
    axis: str  # "per_channel" (keys) or "per_token" (values)
    group_size: int
    page_size: int
    head_dim: int
    dtype: torch.dtype
    packed: torch.Tensor
    scale: torch.Tensor | None = None
    zero: torch.Tensor | None = None

    @property
    def nbytes(self) -> int:
        total = self.packed.numel() * self.packed.element_size()
        if self.scale is not None:
            total += self.scale.numel() * self.scale.element_size()
        if self.zero is not None:
            total += self.zero.numel() * self.zero.element_size()
        return int(total)

    @property
    def num_pages(self) -> int:
        return int(self.packed.shape[0])

    def to(self, device: torch.device | str, non_blocking: bool = False) -> "QuantizedBlock":
        return QuantizedBlock(
            bits=self.bits,
            axis=self.axis,
            group_size=self.group_size,
            page_size=self.page_size,
            head_dim=self.head_dim,
            dtype=self.dtype,
            packed=self.packed.to(device, non_blocking=non_blocking),
            scale=self.scale.to(device, non_blocking=non_blocking) if self.scale is not None else None,
            zero=self.zero.to(device, non_blocking=non_blocking) if self.zero is not None else None,
        )


def _validate_bits(bits: int) -> None:
    if bits not in SUPPORTED_BITS:
        raise ValueError(f"Unsupported bit-width {bits}; expected one of {SUPPORTED_BITS}.")


def _pack_uint8(q: torch.Tensor, bits: int, pack_dim: int) -> torch.Tensor:
    """Pack uint8 values in [0, 2^bits - 1] along ``pack_dim`` into uint8 bytes."""
    if bits == 4:
        pack_factor = 2
    elif bits == 2:
        pack_factor = 4
    else:
        raise ValueError(f"_pack_uint8 only supports 2 or 4 bits, got {bits}.")

    dim = pack_dim if pack_dim >= 0 else q.ndim + pack_dim
    size = q.shape[dim]
    if size % pack_factor != 0:
        raise ValueError(f"Dimension {dim} size {size} must be divisible by {pack_factor}.")

    new_shape = q.shape[:dim] + (size // pack_factor, pack_factor) + q.shape[dim + 1 :]
    q_grouped = q.reshape(new_shape)
    sub_dim = dim + 1

    if bits == 4:
        lo = q_grouped.select(sub_dim, 0)
        hi = q_grouped.select(sub_dim, 1)
        return (lo | (hi << 4)).contiguous()

    b0 = q_grouped.select(sub_dim, 0)
    b1 = q_grouped.select(sub_dim, 1)
    b2 = q_grouped.select(sub_dim, 2)
    b3 = q_grouped.select(sub_dim, 3)
    return (b0 | (b1 << 2) | (b2 << 4) | (b3 << 6)).contiguous()


def _unpack_uint8(packed: torch.Tensor, bits: int, pack_dim: int) -> torch.Tensor:
    """Unpack uint8 bytes along ``pack_dim`` back to uint8 values in [0, 2^bits - 1]."""
    dim = pack_dim if pack_dim >= 0 else packed.ndim + pack_dim
    if bits == 4:
        q0 = packed & 0x0F
        q1 = packed >> 4
        stacked = torch.stack((q0, q1), dim=dim + 1)
    elif bits == 2:
        q0 = packed & 0x03
        q1 = (packed >> 2) & 0x03
        q2 = (packed >> 4) & 0x03
        q3 = packed >> 6
        stacked = torch.stack((q0, q1, q2, q3), dim=dim + 1)
    else:
        raise ValueError(f"_unpack_uint8 only supports 2 or 4 bits, got {bits}.")

    out_shape = packed.shape[:dim] + (packed.shape[dim] * (8 // bits),) + packed.shape[dim + 1 :]
    return stacked.reshape(out_shape)


def _compute_asym_params(
    x: torch.Tensor,
    reduce_dim: int,
    bits: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute FP16 (scale, zero) and uint8 quantized codes along ``reduce_dim``."""
    qmax = float((1 << bits) - 1)
    x_f = x.float()
    z_f = x_f.amin(dim=reduce_dim, keepdim=True)
    max_f = x_f.amax(dim=reduce_dim, keepdim=True)
    scale_f = (max_f - z_f) / qmax

    scale = scale_f.to(torch.float16)
    zero = z_f.to(torch.float16)

    s_q = scale.float()
    z_q = zero.float()
    inv_s = torch.where(s_q > 0.0, 1.0 / s_q, torch.zeros_like(s_q))
    q = torch.clamp(torch.round((x_f - z_q) * inv_s), 0.0, qmax).to(torch.uint8)
    return q, scale, zero


def quantize_keys_pages(
    keys: torch.Tensor,
    bits: int,
    page_size: int = 32,
    group_size: int = 32,
) -> QuantizedBlock:
    """Quantize key tensor ``[B, H, T, D]`` per-channel along the token axis.

    Requires ``T % page_size == 0`` and ``page_size % group_size == 0``.
    When ``page_size == group_size == 32``, each page has 1 group per channel.
    """
    _validate_bits(bits)
    if keys.ndim != 4:
        raise ValueError(f"Expected 4D keys [B, H, T, D], got {tuple(keys.shape)}.")
    bsz, n_heads, seq_len, head_dim = keys.shape
    if seq_len % page_size != 0:
        raise ValueError(f"seq_len {seq_len} must be divisible by page_size {page_size}.")
    if page_size % group_size != 0:
        raise ValueError(f"page_size {page_size} must be divisible by group_size {group_size}.")

    num_pages = seq_len // page_size
    # [num_pages, B, H, P, D]
    pages = keys.reshape(bsz, n_heads, num_pages, page_size, head_dim).permute(2, 0, 1, 3, 4).contiguous()

    if bits == 16:
        return QuantizedBlock(
            bits=16,
            axis="per_channel",
            group_size=group_size,
            page_size=page_size,
            head_dim=head_dim,
            dtype=keys.dtype,
            packed=pages,
        )

    num_groups = page_size // group_size
    # [num_pages, B, H, num_groups, G, D]
    grouped = pages.reshape(num_pages, bsz, n_heads, num_groups, group_size, head_dim)
    q, scale, zero = _compute_asym_params(grouped, reduce_dim=-2, bits=bits)
    packed = _pack_uint8(q, bits=bits, pack_dim=-2)

    if num_groups == 1:
        packed = packed.squeeze(3)  # [num_pages, B, H, G // pack, D]
        scale = scale.squeeze(3)    # [num_pages, B, H, 1, D]
        zero = zero.squeeze(3)      # [num_pages, B, H, 1, D]

    return QuantizedBlock(
        bits=bits,
        axis="per_channel",
        group_size=group_size,
        page_size=page_size,
        head_dim=head_dim,
        dtype=keys.dtype,
        packed=packed.contiguous(),
        scale=scale.contiguous(),
        zero=zero.contiguous(),
    )


def dequantize_keys_pages(
    block: QuantizedBlock,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Dequantize a ``QuantizedBlock`` of keys back to ``[B, H, T, D]``."""
    dtype = out_dtype or block.dtype
    if block.bits == 16:
        num_pages, bsz, n_heads, page_size, head_dim = block.packed.shape
        p = block.packed if block.packed.dtype == dtype else block.packed.to(dtype)
        return p.permute(1, 2, 0, 3, 4).reshape(bsz, n_heads, num_pages * page_size, head_dim)

    assert block.scale is not None and block.zero is not None
    ks = block.scale if block.scale.dtype == dtype else block.scale.to(dtype)
    kz = block.zero if block.zero.dtype == dtype else block.zero.to(dtype)
    num_groups = block.page_size // block.group_size
    if num_groups == 1:
        num_pages, bsz, n_heads, _, head_dim = block.packed.shape
        q = _unpack_uint8(block.packed, bits=block.bits, pack_dim=-2).to(dtype)
        out5 = torch.addcmul(kz, q, ks)
        return out5.permute(1, 2, 0, 3, 4).reshape(bsz, n_heads, num_pages * block.page_size, head_dim)

    num_pages, bsz, n_heads, _, _, head_dim = block.packed.shape
    q = _unpack_uint8(block.packed, bits=block.bits, pack_dim=-2).to(dtype)
    out6 = torch.addcmul(kz, q, ks).reshape(num_pages, bsz, n_heads, block.page_size, head_dim)
    return out6.permute(1, 2, 0, 3, 4).reshape(bsz, n_heads, num_pages * block.page_size, head_dim)


def quantize_values_pages(
    values: torch.Tensor,
    bits: int,
    page_size: int = 32,
    group_size: int = 32,
) -> QuantizedBlock:
    """Quantize value tensor ``[B, H, T, D]`` per-token along the channel axis.

    Requires ``T % page_size == 0`` and ``D % group_size == 0``.
    """
    _validate_bits(bits)
    if values.ndim != 4:
        raise ValueError(f"Expected 4D values [B, H, T, D], got {tuple(values.shape)}.")
    bsz, n_heads, seq_len, head_dim = values.shape
    if seq_len % page_size != 0:
        raise ValueError(f"seq_len {seq_len} must be divisible by page_size {page_size}.")
    if head_dim % group_size != 0:
        raise ValueError(f"head_dim {head_dim} must be divisible by group_size {group_size}.")

    num_pages = seq_len // page_size
    pages = values.reshape(bsz, n_heads, num_pages, page_size, head_dim).permute(2, 0, 1, 3, 4).contiguous()

    if bits == 16:
        return QuantizedBlock(
            bits=16,
            axis="per_token",
            group_size=group_size,
            page_size=page_size,
            head_dim=head_dim,
            dtype=values.dtype,
            packed=pages,
        )

    num_groups_d = head_dim // group_size
    # [num_pages, B, H, P, num_groups_d, G]
    grouped = pages.reshape(num_pages, bsz, n_heads, page_size, num_groups_d, group_size)
    q, scale, zero = _compute_asym_params(grouped, reduce_dim=-1, bits=bits)
    packed = _pack_uint8(q, bits=bits, pack_dim=-1)

    return QuantizedBlock(
        bits=bits,
        axis="per_token",
        group_size=group_size,
        page_size=page_size,
        head_dim=head_dim,
        dtype=values.dtype,
        packed=packed.contiguous(),
        scale=scale.contiguous(),
        zero=zero.contiguous(),
    )


def dequantize_values_pages(
    block: QuantizedBlock,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Dequantize a ``QuantizedBlock`` of values back to ``[B, H, T, D]``."""
    dtype = out_dtype or block.dtype
    if block.bits == 16:
        num_pages, bsz, n_heads, page_size, head_dim = block.packed.shape
        p = block.packed if block.packed.dtype == dtype else block.packed.to(dtype)
        return p.permute(1, 2, 0, 3, 4).reshape(bsz, n_heads, num_pages * page_size, head_dim)

    assert block.scale is not None and block.zero is not None
    num_pages, bsz, n_heads, page_size, _, _ = block.packed.shape
    vs = block.scale if block.scale.dtype == dtype else block.scale.to(dtype)
    vz = block.zero if block.zero.dtype == dtype else block.zero.to(dtype)
    q = _unpack_uint8(block.packed, bits=block.bits, pack_dim=-1).to(dtype)
    out6 = torch.addcmul(vz, q, vs).reshape(num_pages, bsz, n_heads, page_size, block.head_dim)
    return out6.permute(1, 2, 0, 3, 4).reshape(bsz, n_heads, num_pages * page_size, block.head_dim)


def compression_ratio_vs_fp16(
    bits: int,
    page_size: int = 32,
    head_dim: int = 128,
    group_size: int = 32,
) -> float:
    """Exact theoretical compression ratio of K+V storage relative to FP16."""
    _validate_bits(bits)
    if bits == 16:
        return 1.0
    fp16_kv_bytes = 2 * page_size * head_dim * 2
    pack_factor = 8 // bits
    k_groups = page_size // group_size
    k_bytes = (page_size // pack_factor) * head_dim + 2 * k_groups * head_dim * 2
    v_groups = head_dim // group_size
    v_bytes = page_size * v_groups * (group_size // pack_factor) + 2 * page_size * v_groups * 2
    return float(fp16_kv_bytes) / float(k_bytes + v_bytes)


def water_fill_bit_allocation(
    variances: torch.Tensor | Sequence[float],
    target_avg_bits: float = 3.0,
    palette: tuple[int, int] = (2, 4),
) -> tuple[list[int], list[float], float]:
    """Shannon Rate-Distortion water-filling projected onto a discrete bit palette.

    Solves for water-level ``lambda`` via bisection over:
        R_extra_j(lambda) = 0.5 * log2(sigma_j^2 / min(lambda, sigma_j^2))
    such that ``base_bits + mean(R_extra) == target_avg_bits``, then assigns the
    higher bit-width to the highest-rate (highest-variance) heads to hit the
    discrete budget while strictly preserving monotonicity in ``sigma_j^2``.

    Returns:
        (discrete_bits, continuous_rates, water_level_lambda)
    """
    low_bit, high_bit = sorted(palette)
    if not (low_bit <= target_avg_bits <= high_bit):
        raise ValueError(f"target_avg_bits={target_avg_bits} must lie in [{low_bit}, {high_bit}].")

    if isinstance(variances, torch.Tensor):
        sigma2 = variances.detach().float().reshape(-1).tolist()
    else:
        sigma2 = [float(v) for v in variances]

    n = len(sigma2)
    if n == 0:
        return [], [], 0.0

    sigma2 = [max(v, 1e-12) for v in sigma2]
    delta_target = float(target_avg_bits - low_bit)

    if delta_target <= 0.0:
        return [low_bit] * n, [float(low_bit)] * n, max(sigma2)
    if target_avg_bits >= high_bit:
        return [high_bit] * n, [float(high_bit)] * n, 0.0

    hi_lam = max(sigma2)
    lo_lam = hi_lam * (2.0 ** (-2.0 * (high_bit - low_bit) - 16.0))
    for _ in range(48):
        mid = 0.5 * (lo_lam + hi_lam)
        mean_extra = sum(0.5 * math.log2(v / mid) for v in sigma2 if v > mid) / n
        if mean_extra > delta_target:
            lo_lam = mid
        else:
            hi_lam = mid
    lam = 0.5 * (lo_lam + hi_lam)
    rates = [low_bit + (0.5 * math.log2(v / lam) if v > lam else 0.0) for v in sigma2]

    num_high = int(round((target_avg_bits - low_bit) / float(high_bit - low_bit) * n))
    num_high = max(0, min(n, num_high))

    order = sorted(range(n), key=lambda idx: (rates[idx], sigma2[idx], -idx), reverse=True)
    bits_out = [low_bit] * n
    for idx in order[:num_high]:
        bits_out[idx] = high_bit

    return bits_out, rates, lam


class KiviQuantizer:
    """Stateless helper wrapping KIVI asymmetric page quantization and dequantization."""

    def __init__(self, bits: int = 4, page_size: int = 32, group_size: int = 32) -> None:
        _validate_bits(bits)
        if page_size % group_size != 0:
            raise ValueError(f"page_size {page_size} must be divisible by group_size {group_size}.")
        self.bits = bits
        self.page_size = page_size
        self.group_size = group_size

    def quantize_keys(self, keys: torch.Tensor, bits: int | None = None) -> QuantizedBlock:
        return quantize_keys_pages(
            keys,
            bits=self.bits if bits is None else bits,
            page_size=self.page_size,
            group_size=self.group_size,
        )

    def dequantize_keys(self, block: QuantizedBlock, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        return dequantize_keys_pages(block, out_dtype=out_dtype)

    def quantize_values(self, values: torch.Tensor, bits: int | None = None) -> QuantizedBlock:
        return quantize_values_pages(
            values,
            bits=self.bits if bits is None else bits,
            page_size=self.page_size,
            group_size=self.group_size,
        )

    def dequantize_values(self, block: QuantizedBlock, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        return dequantize_values_pages(block, out_dtype=out_dtype)
