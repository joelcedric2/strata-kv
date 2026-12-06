"""Tiered fixed-page KV-cache block allocator (Tier 0 VRAM + Tier 1 Pinned RAM).

Supports four single-variable ablation modes on fixed page_size=32 blocks:
- ``fp16_offload``: Tier 0 VRAM sinks (S=16) + residual (R=128) + FP16 Tier 1 Pinned RAM.
- ``kivi_4bit``: Tier 0 VRAM sinks + residual + KIVI 4-bit Tier 1 Pinned RAM.
- ``kivi_2bit``: Tier 0 VRAM sinks + residual + KIVI 2-bit Tier 1 Pinned RAM.
- ``h_cd1_stratified``: Athy age-stratification (FP16[R=128] -> shallow[16k] -> deep[2-bit])
  combined with Shannon water-filling {2, 4}-bit per-head variance allocation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence

import torch

from stratakv.cache.quantizer import (
    QuantizedBlock,
    dequantize_keys_pages,
    dequantize_values_pages,
    quantize_keys_pages,
    quantize_values_pages,
    water_fill_bit_allocation,
)


VALID_MODES = ("fp16_offload", "kivi_4bit", "kivi_2bit", "h_cd1_stratified")


def _alloc_host_tensor(
    shape: tuple[int, ...],
    dtype: torch.dtype,
    pin_memory: bool,
) -> torch.Tensor:
    use_pin = bool(pin_memory and torch.cuda.is_available())
    return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=use_pin)


class HostQuantSlab:
    """Contiguous pinned-RAM FIFO slab of quantized (or FP16) KV pages.

    Pages are stored with page index as dim 0 so ``[head:tail]`` is always a
    contiguous memory slice transferable over PCIe H2D DMA in one bulk copy.
    """

    def __init__(
        self,
        bits: int,
        batch_size: int,
        num_heads: int,
        page_size: int,
        head_dim: int,
        group_size: int,
        dtype: torch.dtype,
        pin_memory: bool = True,
        initial_capacity: int = 64,
    ) -> None:
        self.bits = bits
        self.batch_size = batch_size
        self.num_heads = num_heads
        self.page_size = page_size
        self.head_dim = head_dim
        self.group_size = group_size
        self.dtype = dtype
        self.pin_memory = pin_memory

        self._cap = 0
        self._head = 0
        self._tail = 0

        self.k_packed: torch.Tensor | None = None
        self.k_scale: torch.Tensor | None = None
        self.k_zero: torch.Tensor | None = None
        self.v_packed: torch.Tensor | None = None
        self.v_scale: torch.Tensor | None = None
        self.v_zero: torch.Tensor | None = None
        self._gather_pin_bufs: dict[str, torch.Tensor] = {}

        self._allocate(max(1, initial_capacity))

    @property
    def num_pages(self) -> int:
        return self._tail - self._head

    @property
    def num_tokens(self) -> int:
        return self.num_pages * self.page_size

    @property
    def active_bytes(self) -> int:
        n = self.num_pages
        if n <= 0:
            return 0
        assert self.k_packed is not None and self.v_packed is not None
        return n * self._per_page_bytes()

    def _per_page_bytes(self) -> int:
        assert self.k_packed is not None and self.v_packed is not None
        total = (
            self.k_packed[0].numel() * self.k_packed.element_size()
            + self.v_packed[0].numel() * self.v_packed.element_size()
        )
        if self.k_scale is not None:
            total += self.k_scale[0].numel() * self.k_scale.element_size() * 2
        if self.v_scale is not None:
            total += self.v_scale[0].numel() * self.v_scale.element_size() * 2
        return int(total)

    def _allocate(self, new_cap: int) -> None:
        b, h, p, d, g = self.batch_size, self.num_heads, self.page_size, self.head_dim, self.group_size
        old_n = self.num_pages

        if self.bits == 16:
            kp = _alloc_host_tensor((new_cap, b, h, p, d), self.dtype, self.pin_memory)
            vp = _alloc_host_tensor((new_cap, b, h, p, d), self.dtype, self.pin_memory)
            ks = kz = vs = vz = None
        else:
            pack = 8 // self.bits
            k_groups = p // g
            v_groups = d // g
            if k_groups == 1:
                kp = _alloc_host_tensor((new_cap, b, h, g // pack, d), torch.uint8, self.pin_memory)
                ks = _alloc_host_tensor((new_cap, b, h, 1, d), torch.float16, self.pin_memory)
                kz = _alloc_host_tensor((new_cap, b, h, 1, d), torch.float16, self.pin_memory)
            else:
                kp = _alloc_host_tensor((new_cap, b, h, k_groups, g // pack, d), torch.uint8, self.pin_memory)
                ks = _alloc_host_tensor((new_cap, b, h, k_groups, 1, d), torch.float16, self.pin_memory)
                kz = _alloc_host_tensor((new_cap, b, h, k_groups, 1, d), torch.float16, self.pin_memory)
            vp = _alloc_host_tensor((new_cap, b, h, p, v_groups, g // pack), torch.uint8, self.pin_memory)
            vs = _alloc_host_tensor((new_cap, b, h, p, v_groups, 1), torch.float16, self.pin_memory)
            vz = _alloc_host_tensor((new_cap, b, h, p, v_groups, 1), torch.float16, self.pin_memory)

        if old_n > 0 and self.k_packed is not None:
            kp[:old_n].copy_(self.k_packed[self._head : self._tail])
            vp[:old_n].copy_(self.v_packed[self._head : self._tail])
            if ks is not None and self.k_scale is not None:
                ks[:old_n].copy_(self.k_scale[self._head : self._tail])
                kz[:old_n].copy_(self.k_zero[self._head : self._tail])
            if vs is not None and self.v_scale is not None:
                vs[:old_n].copy_(self.v_scale[self._head : self._tail])
                vz[:old_n].copy_(self.v_zero[self._head : self._tail])

        self.k_packed, self.k_scale, self.k_zero = kp, ks, kz
        self.v_packed, self.v_scale, self.v_zero = vp, vs, vz
        self._cap = new_cap
        self._head = 0
        self._tail = old_n

    def _shift_to_front(self) -> None:
        if self._head == 0:
            return
        n = self.num_pages
        if n > 0:
            assert self.k_packed is not None and self.v_packed is not None
            self.k_packed[:n].copy_(self.k_packed[self._head : self._tail].clone())
            self.v_packed[:n].copy_(self.v_packed[self._head : self._tail].clone())
            if self.k_scale is not None and self.k_zero is not None:
                self.k_scale[:n].copy_(self.k_scale[self._head : self._tail].clone())
                self.k_zero[:n].copy_(self.k_zero[self._head : self._tail].clone())
            if self.v_scale is not None and self.v_zero is not None:
                self.v_scale[:n].copy_(self.v_scale[self._head : self._tail].clone())
                self.v_zero[:n].copy_(self.v_zero[self._head : self._tail].clone())
        self._head = 0
        self._tail = n

    def append(self, k_block: QuantizedBlock, v_block: QuantizedBlock) -> int:
        """Append quantized pages to Host RAM; returns D2H bytes copied."""
        n_new = k_block.num_pages
        if n_new == 0:
            return 0
        if self._tail + n_new > self._cap:
            n_cur = self.num_pages
            if self._head > 0 and n_cur + n_new <= self._cap:
                self._shift_to_front()
            else:
                new_cap = max(n_cur + n_new, min(self._cap * 2, self._cap + 256), 64)
                self._allocate(new_cap)

        s, e = self._tail, self._tail + n_new
        assert self.k_packed is not None and self.v_packed is not None
        self.k_packed[s:e].copy_(k_block.packed, non_blocking=False)
        self.v_packed[s:e].copy_(v_block.packed, non_blocking=False)
        if self.k_scale is not None and k_block.scale is not None and k_block.zero is not None:
            self.k_scale[s:e].copy_(k_block.scale, non_blocking=False)
            self.k_zero[s:e].copy_(k_block.zero, non_blocking=False)
        if self.v_scale is not None and v_block.scale is not None and v_block.zero is not None:
            self.v_scale[s:e].copy_(v_block.scale, non_blocking=False)
            self.v_zero[s:e].copy_(v_block.zero, non_blocking=False)

        self._tail = e
        return k_block.nbytes + v_block.nbytes

    def pop_front_blocks(self, n_pages: int) -> tuple[QuantizedBlock, QuantizedBlock]:
        """Remove and return the oldest ``n_pages`` pages as cloned QuantizedBlocks."""
        if n_pages <= 0 or n_pages > self.num_pages:
            raise ValueError(f"Cannot pop {n_pages} pages when slab has {self.num_pages}.")
        s, e = self._head, self._head + n_pages
        assert self.k_packed is not None and self.v_packed is not None

        k_block = QuantizedBlock(
            bits=self.bits,
            axis="per_channel",
            group_size=self.group_size,
            page_size=self.page_size,
            head_dim=self.head_dim,
            dtype=self.dtype,
            packed=self.k_packed[s:e].clone(),
            scale=self.k_scale[s:e].clone() if self.k_scale is not None else None,
            zero=self.k_zero[s:e].clone() if self.k_zero is not None else None,
        )
        v_block = QuantizedBlock(
            bits=self.bits,
            axis="per_token",
            group_size=self.group_size,
            page_size=self.page_size,
            head_dim=self.head_dim,
            dtype=self.dtype,
            packed=self.v_packed[s:e].clone(),
            scale=self.v_scale[s:e].clone() if self.v_scale is not None else None,
            zero=self.v_zero[s:e].clone() if self.v_zero is not None else None,
        )
        self._head = e
        if self._head >= 128 and self._head >= self.num_pages:
            self._shift_to_front()
        return k_block, v_block

    def active_blocks(self) -> tuple[QuantizedBlock, QuantizedBlock] | None:
        """Zero-copy view of all active pages ``[head:tail]`` in Host RAM."""
        if self.num_pages == 0:
            return None
        s, e = self._head, self._tail
        assert self.k_packed is not None and self.v_packed is not None
        k_block = QuantizedBlock(
            bits=self.bits,
            axis="per_channel",
            group_size=self.group_size,
            page_size=self.page_size,
            head_dim=self.head_dim,
            dtype=self.dtype,
            packed=self.k_packed[s:e],
            scale=self.k_scale[s:e] if self.k_scale is not None else None,
            zero=self.k_zero[s:e] if self.k_zero is not None else None,
        )
        v_block = QuantizedBlock(
            bits=self.bits,
            axis="per_token",
            group_size=self.group_size,
            page_size=self.page_size,
            head_dim=self.head_dim,
            dtype=self.dtype,
            packed=self.v_packed[s:e],
            scale=self.v_scale[s:e] if self.v_scale is not None else None,
            zero=self.v_zero[s:e] if self.v_zero is not None else None,
        )
        return k_block, v_block

    def clear(self) -> None:
        self._head = 0
        self._tail = 0

    def truncate_to_pages(self, n_pages: int) -> None:
        if n_pages < 0 or n_pages > self.num_pages:
            raise ValueError(f"Cannot truncate slab with {self.num_pages} pages to {n_pages}.")
        self._tail = self._head + n_pages

    def gather_pages(
        self,
        page_indices: Sequence[int],
        device: torch.device | str,
        non_blocking: bool = False,
    ) -> tuple[QuantizedBlock, QuantizedBlock, int]:
        """Gather arbitrary ``page_indices`` (relative to ``head``) and transfer to ``device``.

        Uses pinned host staging when transferring to CUDA so H2D uses DMA.
        Returns ``(k_block, v_block, h2d_bytes)``.
        """
        m = len(page_indices)
        if m == 0:
            raise ValueError("gather_pages requires non-empty page_indices.")
        assert self.k_packed is not None and self.v_packed is not None
        abs_idx = [self._head + int(p) for p in page_indices]
        idx_t = torch.tensor(abs_idx, dtype=torch.long, device="cpu")
        target_dev = torch.device(device)
        use_pin = bool(self.pin_memory and target_dev.type == "cuda")

        def _gather_to(key: str, src: torch.Tensor) -> torch.Tensor:
            if target_dev.type == "cpu":
                return torch.index_select(src, 0, idx_t)
            cached = self._gather_pin_bufs.get(key)
            if cached is None or cached.shape[0] < m or cached.shape[1:] != src.shape[1:] or cached.dtype != src.dtype:
                alloc_m = max(m, 64)
                cached = torch.empty((alloc_m,) + src.shape[1:], dtype=src.dtype, device="cpu", pin_memory=use_pin)
                self._gather_pin_bufs[key] = cached
            out_view = cached[:m]
            torch.index_select(src, 0, idx_t, out=out_view)
            return out_view.to(target_dev, non_blocking=non_blocking)

        kp = _gather_to("kp", self.k_packed)
        vp = _gather_to("vp", self.v_packed)
        ks = _gather_to("ks", self.k_scale) if self.k_scale is not None else None
        kz = _gather_to("kz", self.k_zero) if self.k_zero is not None else None
        vs = _gather_to("vs", self.v_scale) if self.v_scale is not None else None
        vz = _gather_to("vz", self.v_zero) if self.v_zero is not None else None

        k_block = QuantizedBlock(
            bits=self.bits,
            axis="per_channel",
            group_size=self.group_size,
            page_size=self.page_size,
            head_dim=self.head_dim,
            dtype=self.dtype,
            packed=kp,
            scale=ks,
            zero=kz,
        )
        v_block = QuantizedBlock(
            bits=self.bits,
            axis="per_token",
            group_size=self.group_size,
            page_size=self.page_size,
            head_dim=self.head_dim,
            dtype=self.dtype,
            packed=vp,
            scale=vs,
            zero=vz,
        )
        h2d_bytes = (k_block.nbytes + v_block.nbytes) if target_dev.type == "cuda" else 0
        return k_block, v_block, h2d_bytes


class PageMetadataBuffer:
    """Per-layer GPU VRAM metadata for Quest bounds (k_min, k_max) and FMM monopoles."""

    def __init__(
        self,
        enable_quest: bool = True,
        enable_fmm: bool = False,
    ) -> None:
        self.enable_quest = enable_quest
        self.enable_fmm = enable_fmm
        self.num_pages: int = 0
        self.capacity_pages: int = 0
        self.k_min: torch.Tensor | None = None
        self.k_max: torch.Tensor | None = None
        self.k_mean: torch.Tensor | None = None
        self.v_mean: torch.Tensor | None = None

    def _ensure_capacity(
        self,
        needed_pages: int,
        bsz: int,
        n_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        if needed_pages <= self.capacity_pages and self.k_min is not None:
            return
        new_cap = max(needed_pages, min(self.capacity_pages * 2, self.capacity_pages + 512), 128)
        new_cap = ((new_cap + 63) // 64) * 64
        shape = (new_cap, bsz, n_heads, head_dim)

        def _grow(old: torch.Tensor | None) -> torch.Tensor:
            buf = torch.empty(shape, dtype=dtype, device=device)
            if old is not None and self.num_pages > 0:
                buf[: self.num_pages].copy_(old[: self.num_pages])
            return buf

        if self.enable_quest:
            self.k_min = _grow(self.k_min)
            self.k_max = _grow(self.k_max)
        if self.enable_fmm:
            self.k_mean = _grow(self.k_mean)
            self.v_mean = _grow(self.v_mean)
        self.capacity_pages = new_cap

    def append_pages(
        self,
        k_flush: torch.Tensor,
        v_flush: torch.Tensor,
        page_size: int,
    ) -> None:
        if not (self.enable_quest or self.enable_fmm):
            return
        bsz, n_heads, flush_tokens, head_dim = k_flush.shape
        n_new = flush_tokens // page_size
        if n_new == 0:
            return
        self._ensure_capacity(
            self.num_pages + n_new,
            bsz=bsz,
            n_heads=n_heads,
            head_dim=head_dim,
            dtype=k_flush.dtype,
            device=k_flush.device,
        )
        kp = k_flush.reshape(bsz, n_heads, n_new, page_size, head_dim).permute(2, 0, 1, 3, 4)
        s, e = self.num_pages, self.num_pages + n_new
        if self.enable_quest:
            assert self.k_min is not None and self.k_max is not None
            self.k_min[s:e].copy_(kp.amin(dim=-2))
            self.k_max[s:e].copy_(kp.amax(dim=-2))
        if self.enable_fmm:
            vp = v_flush.reshape(bsz, n_heads, n_new, page_size, head_dim).permute(2, 0, 1, 3, 4)
            assert self.k_mean is not None and self.v_mean is not None
            self.k_mean[s:e].copy_(kp.float().mean(dim=-2).to(k_flush.dtype))
            self.v_mean[s:e].copy_(vp.float().mean(dim=-2).to(v_flush.dtype))
        self.num_pages = e

    def ensure_fmm_from_slab(self, slab: HostQuantSlab, device: torch.device, dtype: torch.dtype) -> None:
        """Backfill FMM monopoles from Host RAM slab if enabled after prefill."""
        self.enable_fmm = True
        n = slab.num_pages
        if n == 0:
            return
        if self.k_mean is not None and self.k_mean.shape[0] >= n and self.num_pages >= n:
            return
        self._ensure_capacity(
            n,
            bsz=slab.batch_size,
            n_heads=slab.num_heads,
            head_dim=slab.head_dim,
            dtype=dtype,
            device=device,
        )
        views = slab.active_blocks()
        assert views is not None and self.k_mean is not None and self.v_mean is not None
        kb, vb = views
        chunk_p = 256
        for p0 in range(0, n, chunk_p):
            p1 = min(n, p0 + chunk_p)
            kb_s = QuantizedBlock(
                kb.bits, kb.axis, kb.group_size, kb.page_size, kb.head_dim, kb.dtype,
                kb.packed[p0:p1].to(device),
                kb.scale[p0:p1].to(device) if kb.scale is not None else None,
                kb.zero[p0:p1].to(device) if kb.zero is not None else None,
            )
            vb_s = QuantizedBlock(
                vb.bits, vb.axis, vb.group_size, vb.page_size, vb.head_dim, vb.dtype,
                vb.packed[p0:p1].to(device),
                vb.scale[p0:p1].to(device) if vb.scale is not None else None,
                vb.zero[p0:p1].to(device) if vb.zero is not None else None,
            )
            kt = dequantize_keys_pages(kb_s, out_dtype=dtype).reshape(
                slab.batch_size, slab.num_heads, p1 - p0, slab.page_size, slab.head_dim
            ).permute(2, 0, 1, 3, 4)
            vt = dequantize_values_pages(vb_s, out_dtype=dtype).reshape(
                slab.batch_size, slab.num_heads, p1 - p0, slab.page_size, slab.head_dim
            ).permute(2, 0, 1, 3, 4)
            self.k_mean[p0:p1].copy_(kt.float().mean(dim=-2).to(dtype))
            self.v_mean[p0:p1].copy_(vt.float().mean(dim=-2).to(dtype))
        self.num_pages = n

    def truncate(self, n_pages: int) -> None:
        self.num_pages = min(self.num_pages, max(0, n_pages))

    def clear(self) -> None:
        self.num_pages = 0

    @property
    def vram_bytes(self) -> int:
        total = 0
        for t in (self.k_min, self.k_max, self.k_mean, self.v_mean):
            if t is not None:
                total += t.numel() * t.element_size()
        return int(total)


@dataclass
class StagedBucket:
    """Reusable GPU staging buffer for one QuantizedBlock pair (K, V)."""

    capacity_pages: int = 0
    k_packed: torch.Tensor | None = None
    k_scale: torch.Tensor | None = None
    k_zero: torch.Tensor | None = None
    v_packed: torch.Tensor | None = None
    v_scale: torch.Tensor | None = None
    v_zero: torch.Tensor | None = None

    active_pages: int = 0
    bits: int = 16
    group_size: int = 32
    page_size: int = 32
    head_dim: int = 128
    dtype: torch.dtype = torch.float16

    def ensure_capacity(self, slab: HostQuantSlab, device: torch.device, preserve_active: bool = False) -> None:
        n = slab.num_pages
        assert slab.k_packed is not None and slab.v_packed is not None
        shape_matches = (
            self.k_packed is not None
            and self.k_packed.device == device
            and self.k_packed.shape[1:] == slab.k_packed.shape[1:]
        )
        if n <= self.capacity_pages and shape_matches:
            return
        base_cap = self.capacity_pages if shape_matches else 0
        new_cap = max(n, min(base_cap * 2, base_cap + 512), 64)
        # Round up to multiple of 64 to prevent CUDA allocator fragmentation.
        new_cap = ((new_cap + 63) // 64) * 64

        old_n = self.active_pages if (preserve_active and shape_matches) else 0
        if old_n == 0:
            self.k_packed = self.k_scale = self.k_zero = None
            self.v_packed = self.v_scale = self.v_zero = None
        kp = torch.empty((new_cap,) + slab.k_packed.shape[1:], dtype=slab.k_packed.dtype, device=device)
        vp = torch.empty((new_cap,) + slab.v_packed.shape[1:], dtype=slab.v_packed.dtype, device=device)
        if slab.k_scale is not None and slab.k_zero is not None:
            ks = torch.empty((new_cap,) + slab.k_scale.shape[1:], dtype=slab.k_scale.dtype, device=device)
            kz = torch.empty((new_cap,) + slab.k_zero.shape[1:], dtype=slab.k_zero.dtype, device=device)
        else:
            ks = kz = None
        if slab.v_scale is not None and slab.v_zero is not None:
            vs = torch.empty((new_cap,) + slab.v_scale.shape[1:], dtype=slab.v_scale.dtype, device=device)
            vz = torch.empty((new_cap,) + slab.v_zero.shape[1:], dtype=slab.v_zero.dtype, device=device)
        else:
            vs = vz = None

        if old_n > 0:
            assert self.k_packed is not None and self.v_packed is not None
            kp[:old_n].copy_(self.k_packed[:old_n])
            vp[:old_n].copy_(self.v_packed[:old_n])
            if ks is not None and kz is not None and self.k_scale is not None and self.k_zero is not None:
                ks[:old_n].copy_(self.k_scale[:old_n])
                kz[:old_n].copy_(self.k_zero[:old_n])
            if vs is not None and vz is not None and self.v_scale is not None and self.v_zero is not None:
                vs[:old_n].copy_(self.v_scale[:old_n])
                vz[:old_n].copy_(self.v_zero[:old_n])

        self.k_packed, self.k_scale, self.k_zero = kp, ks, kz
        self.v_packed, self.v_scale, self.v_zero = vp, vs, vz
        self.capacity_pages = new_cap

    def stage_from_slab(
        self,
        slab: HostQuantSlab,
        device: torch.device,
        non_blocking: bool,
        incremental: bool = False,
    ) -> int:
        n = slab.num_pages
        can_incremental = (
            incremental
            and self.k_packed is not None
            and slab.k_packed is not None
            and self.k_packed.device == device
            and self.k_packed.shape[1:] == slab.k_packed.shape[1:]
            and self.bits == slab.bits
            and self.active_pages <= n
        )
        start = self.active_pages if can_incremental else 0
        self.bits = slab.bits
        self.group_size = slab.group_size
        self.page_size = slab.page_size
        self.head_dim = slab.head_dim
        self.dtype = slab.dtype
        if n == 0:
            self.active_pages = 0
            return 0
        if start == n:
            return 0

        views = slab.active_blocks()
        assert views is not None
        k_src, v_src = views
        self.ensure_capacity(slab, device, preserve_active=can_incremental)
        assert self.k_packed is not None and self.v_packed is not None
        self.k_packed[start:n].copy_(k_src.packed[start:n], non_blocking=non_blocking)
        self.v_packed[start:n].copy_(v_src.packed[start:n], non_blocking=non_blocking)
        if self.k_scale is not None and k_src.scale is not None and k_src.zero is not None:
            self.k_scale[start:n].copy_(k_src.scale[start:n], non_blocking=non_blocking)
            self.k_zero[start:n].copy_(k_src.zero[start:n], non_blocking=non_blocking)
        if self.v_scale is not None and v_src.scale is not None and v_src.zero is not None:
            self.v_scale[start:n].copy_(v_src.scale[start:n], non_blocking=non_blocking)
            self.v_zero[start:n].copy_(v_src.zero[start:n], non_blocking=non_blocking)

        self.active_pages = n
        per_page = slab._per_page_bytes()
        return (n - start) * per_page

    @property
    def allocated_bytes(self) -> int:
        if self.k_packed is None or self.v_packed is None:
            return 0
        total = (
            self.k_packed.numel() * self.k_packed.element_size()
            + self.v_packed.numel() * self.v_packed.element_size()
        )
        if self.k_scale is not None and self.k_zero is not None:
            total += self.k_scale.numel() * self.k_scale.element_size() * 2
        if self.v_scale is not None and self.v_zero is not None:
            total += self.v_scale.numel() * self.v_scale.element_size() * 2
        return int(total)

    def slice_blocks(self, p_start: int, p_end: int) -> tuple[QuantizedBlock, QuantizedBlock]:
        assert self.k_packed is not None and self.v_packed is not None
        k_b = QuantizedBlock(
            bits=self.bits,
            axis="per_channel",
            group_size=self.group_size,
            page_size=self.page_size,
            head_dim=self.head_dim,
            dtype=self.dtype,
            packed=self.k_packed[p_start:p_end],
            scale=self.k_scale[p_start:p_end] if self.k_scale is not None else None,
            zero=self.k_zero[p_start:p_end] if self.k_zero is not None else None,
        )
        v_b = QuantizedBlock(
            bits=self.bits,
            axis="per_token",
            group_size=self.group_size,
            page_size=self.page_size,
            head_dim=self.head_dim,
            dtype=self.dtype,
            packed=self.v_packed[p_start:p_end],
            scale=self.v_scale[p_start:p_end] if self.v_scale is not None else None,
            zero=self.v_zero[p_start:p_end] if self.v_zero is not None else None,
        )
        return k_b, v_b

    def clear(self) -> None:
        self.active_pages = 0


class LayerStagingSlot:
    """One slot of the double-buffered Tier 0 VRAM staging ring."""

    def __init__(self) -> None:
        self.layer_idx: int | None = None
        self.tier1_version: int = -1
        self.layout_epoch: int = -1
        self.buckets: dict[str, StagedBucket] = {}

    def get_bucket(self, key: str) -> StagedBucket:
        if key not in self.buckets:
            self.buckets[key] = StagedBucket()
        return self.buckets[key]

    @property
    def allocated_bytes(self) -> int:
        return sum(b.allocated_bytes for b in self.buckets.values())

    def reset(self) -> None:
        self.layer_idx = None
        self.tier1_version = -1
        self.layout_epoch = -1
        for b in self.buckets.values():
            b.clear()


class LayerPagedState:
    """Tiered KV state for a single transformer layer."""

    def __init__(
        self,
        layer_idx: int,
        mode: str,
        page_size: int,
        sink_tokens: int,
        residual_tokens: int,
        shallow_horizon_tokens: int,
        group_size: int,
        pin_memory: bool,
        local_window_tokens: int = 512,
        enable_quest_metadata: bool = True,
        enable_fmm_metadata: bool = False,
    ) -> None:
        self.layer_idx = layer_idx
        self.mode = mode
        self.page_size = page_size
        self.sink_tokens = sink_tokens
        self.residual_tokens = residual_tokens
        self.shallow_horizon_tokens = shallow_horizon_tokens
        self.group_size = group_size
        self.pin_memory = pin_memory
        self.local_window_tokens = local_window_tokens

        self.is_initialized = False
        self.device: torch.device = torch.device("cpu")
        self.dtype: torch.dtype = torch.float16
        self.batch_size: int = 0
        self.num_kv_heads: int = 0
        self.head_dim: int = 0
        self.total_tokens: int = 0
        self.tier1_version: int = 0
        self.layout_epoch: int = 0

        self.sink_k: torch.Tensor | None = None
        self.sink_v: torch.Tensor | None = None
        self.local_k: torch.Tensor | None = None
        self.local_v: torch.Tensor | None = None
        self.res_k: torch.Tensor | None = None
        self.res_v: torch.Tensor | None = None
        self._res_k_buf: torch.Tensor | None = None
        self._res_v_buf: torch.Tensor | None = None

        self.meta = PageMetadataBuffer(enable_quest=enable_quest_metadata, enable_fmm=enable_fmm_metadata)
        self.head_entropy: torch.Tensor | None = None

        self.slabs: dict[str, HostQuantSlab] = {}

        self.head_variances: torch.Tensor | None = None
        self.shallow_head_bits: list[int] = []
        self.heads_4bit: list[int] = []
        self.heads_2bit: list[int] = []

        self.pcie_d2h_bytes: int = 0

    def lazy_init(self, key_states: torch.Tensor) -> None:
        bsz, n_heads, _, head_dim = key_states.shape
        self.batch_size = bsz
        self.num_kv_heads = n_heads
        self.head_dim = head_dim
        self.dtype = key_states.dtype
        self.device = key_states.device
        self.is_initialized = True

        self.sink_k = torch.empty((bsz, n_heads, 0, head_dim), dtype=self.dtype, device=self.device)
        self.sink_v = torch.empty((bsz, n_heads, 0, head_dim), dtype=self.dtype, device=self.device)
        self.local_k = torch.empty((bsz, n_heads, 0, head_dim), dtype=self.dtype, device=self.device)
        self.local_v = torch.empty((bsz, n_heads, 0, head_dim), dtype=self.dtype, device=self.device)
        self.res_k = torch.empty((bsz, n_heads, 0, head_dim), dtype=self.dtype, device=self.device)
        self.res_v = torch.empty((bsz, n_heads, 0, head_dim), dtype=self.dtype, device=self.device)

        if self.mode == "fp16_offload":
            self.slabs["main"] = HostQuantSlab(
                16, bsz, n_heads, self.page_size, head_dim, self.group_size, self.dtype, self.pin_memory
            )
        elif self.mode == "kivi_4bit":
            self.slabs["main"] = HostQuantSlab(
                4, bsz, n_heads, self.page_size, head_dim, self.group_size, self.dtype, self.pin_memory
            )
        elif self.mode == "kivi_2bit":
            self.slabs["main"] = HostQuantSlab(
                2, bsz, n_heads, self.page_size, head_dim, self.group_size, self.dtype, self.pin_memory
            )
        elif self.mode == "h_cd1_stratified":
            self.shallow_head_bits = [4] * n_heads
            self._rebuild_head_groups()
            self.slabs["deep_2"] = HostQuantSlab(
                2, bsz, n_heads, self.page_size, head_dim, self.group_size, self.dtype, self.pin_memory
            )
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def _rebuild_head_groups(self) -> None:
        self.heads_4bit = [h for h, b in enumerate(self.shallow_head_bits) if b == 4]
        self.heads_2bit = [h for h, b in enumerate(self.shallow_head_bits) if b == 2]
        if self.heads_4bit:
            existing4 = self.slabs.get("shallow_4")
            if existing4 is None or existing4.num_heads != len(self.heads_4bit):
                self.slabs["shallow_4"] = HostQuantSlab(
                    4,
                    self.batch_size,
                    len(self.heads_4bit),
                    self.page_size,
                    self.head_dim,
                    self.group_size,
                    self.dtype,
                    self.pin_memory,
                )
        else:
            self.slabs.pop("shallow_4", None)

        if self.heads_2bit:
            existing2 = self.slabs.get("shallow_2")
            if existing2 is None or existing2.num_heads != len(self.heads_2bit):
                self.slabs["shallow_2"] = HostQuantSlab(
                    2,
                    self.batch_size,
                    len(self.heads_2bit),
                    self.page_size,
                    self.head_dim,
                    self.group_size,
                    self.dtype,
                    self.pin_memory,
                )
        else:
            self.slabs.pop("shallow_2", None)

    def _update_head_variance(self, k_chunk: torch.Tensor, v_chunk: torch.Tensor) -> None:
        with torch.no_grad():
            k_var = k_chunk.float().var(dim=-2, unbiased=False).mean(dim=(0, -1))
            v_var = v_chunk.float().var(dim=-1, unbiased=False).mean(dim=(0, -1))
            cur_var = 0.5 * (k_var + v_var)
            if self.head_variances is None:
                self.head_variances = cur_var.detach().cpu()
            else:
                self.head_variances = 0.9 * self.head_variances + 0.1 * cur_var.detach().cpu()

    def set_shallow_head_bits(self, new_bits: Sequence[int]) -> None:
        """Apply calibrated {2, 4}-bit allocation; re-compact any existing shallow pages."""
        new_list = [int(b) for b in new_bits]
        if new_list == self.shallow_head_bits:
            return
        if len(new_list) != self.num_kv_heads or any(b not in (2, 4) for b in new_list):
            raise ValueError(f"Invalid shallow head bits {new_list} for H_kv={self.num_kv_heads}.")

        shallow_pages = self._shallow_page_count()
        if shallow_pages > 0:
            k_full, v_full = self._dequantize_shallow_all(device=torch.device("cpu"))
            if "shallow_4" in self.slabs:
                self.slabs["shallow_4"].clear()
            if "shallow_2" in self.slabs:
                self.slabs["shallow_2"].clear()
            self.shallow_head_bits = new_list
            self._rebuild_head_groups()
            self._append_shallow_pages(k_full, v_full, count_d2h=False)
            self.tier1_version += 1
            self.layout_epoch += 1
        else:
            self.shallow_head_bits = new_list
            self._rebuild_head_groups()

    def _shallow_page_count(self) -> int:
        if "shallow_4" in self.slabs and self.slabs["shallow_4"].num_pages > 0:
            return self.slabs["shallow_4"].num_pages
        if "shallow_2" in self.slabs and self.slabs["shallow_2"].num_pages > 0:
            return self.slabs["shallow_2"].num_pages
        return 0

    def _deep_page_count(self) -> int:
        return self.slabs["deep_2"].num_pages if "deep_2" in self.slabs else 0

    def _append_shallow_pages(self, k_pages: torch.Tensor, v_pages: torch.Tensor, count_d2h: bool = True) -> None:
        if self.heads_4bit:
            k4 = k_pages[:, self.heads_4bit, :, :].contiguous()
            v4 = v_pages[:, self.heads_4bit, :, :].contiguous()
            kb4 = quantize_keys_pages(k4, bits=4, page_size=self.page_size, group_size=self.group_size)
            vb4 = quantize_values_pages(v4, bits=4, page_size=self.page_size, group_size=self.group_size)
            d2h = self.slabs["shallow_4"].append(kb4, vb4)
            if count_d2h:
                self.pcie_d2h_bytes += d2h
        if self.heads_2bit:
            k2 = k_pages[:, self.heads_2bit, :, :].contiguous()
            v2 = v_pages[:, self.heads_2bit, :, :].contiguous()
            kb2 = quantize_keys_pages(k2, bits=2, page_size=self.page_size, group_size=self.group_size)
            vb2 = quantize_values_pages(v2, bits=2, page_size=self.page_size, group_size=self.group_size)
            d2h = self.slabs["shallow_2"].append(kb2, vb2)
            if count_d2h:
                self.pcie_d2h_bytes += d2h

    def _dequantize_shallow_all(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        n_pages = self._shallow_page_count()
        t_len = n_pages * self.page_size
        k_out = torch.empty((self.batch_size, self.num_kv_heads, t_len, self.head_dim), dtype=self.dtype, device=device)
        v_out = torch.empty((self.batch_size, self.num_kv_heads, t_len, self.head_dim), dtype=self.dtype, device=device)
        if self.heads_4bit:
            views = self.slabs["shallow_4"].active_blocks()
            assert views is not None
            kb, vb = views
            k_out[:, self.heads_4bit, :, :] = dequantize_keys_pages(kb.to(device), out_dtype=self.dtype)
            v_out[:, self.heads_4bit, :, :] = dequantize_values_pages(vb.to(device), out_dtype=self.dtype)
        if self.heads_2bit:
            views = self.slabs["shallow_2"].active_blocks()
            assert views is not None
            kb, vb = views
            k_out[:, self.heads_2bit, :, :] = dequantize_keys_pages(kb.to(device), out_dtype=self.dtype)
            v_out[:, self.heads_2bit, :, :] = dequantize_values_pages(vb.to(device), out_dtype=self.dtype)
        return k_out, v_out

    def _compact_shallow_to_deep(self) -> None:
        if self.mode != "h_cd1_stratified":
            return
        assert self.res_k is not None
        res_len = self.res_k.shape[-2]
        n_shallow = self._shallow_page_count()
        if n_shallow == 0:
            return
        max_shallow_pages = max(0, (self.shallow_horizon_tokens - res_len) // self.page_size)
        n_compact = n_shallow - max_shallow_pages
        if n_compact <= 0:
            return

        t_compact = n_compact * self.page_size
        if not self.heads_4bit:
            kb2, vb2 = self.slabs["shallow_2"].pop_front_blocks(n_compact)
            self.slabs["deep_2"].append(kb2, vb2)
            self.layout_epoch += 1
            return

        comp_device = self.device if self.device.type == "cuda" else torch.device("cpu")
        k_cmp = torch.empty((self.batch_size, self.num_kv_heads, t_compact, self.head_dim), dtype=self.dtype, device=comp_device)
        v_cmp = torch.empty((self.batch_size, self.num_kv_heads, t_compact, self.head_dim), dtype=self.dtype, device=comp_device)
        kb4, vb4 = self.slabs["shallow_4"].pop_front_blocks(n_compact)
        k_cmp[:, self.heads_4bit, :, :] = dequantize_keys_pages(kb4.to(comp_device), out_dtype=self.dtype)
        v_cmp[:, self.heads_4bit, :, :] = dequantize_values_pages(vb4.to(comp_device), out_dtype=self.dtype)
        if self.heads_2bit:
            kb2, vb2 = self.slabs["shallow_2"].pop_front_blocks(n_compact)
            k_cmp[:, self.heads_2bit, :, :] = dequantize_keys_pages(kb2.to(comp_device), out_dtype=self.dtype)
            v_cmp[:, self.heads_2bit, :, :] = dequantize_values_pages(vb2.to(comp_device), out_dtype=self.dtype)

        kb_deep = quantize_keys_pages(k_cmp, bits=2, page_size=self.page_size, group_size=self.group_size)
        vb_deep = quantize_values_pages(v_cmp, bits=2, page_size=self.page_size, group_size=self.group_size)
        self.slabs["deep_2"].append(kb_deep, vb_deep)
        self.layout_epoch += 1

    def append(self, key_states: torch.Tensor, value_states: torch.Tensor, allow_flush: bool = True) -> None:
        """Append new tokens ``[B, H_kv, q_len, D]`` to Tier 0 VRAM and optionally flush full pages."""
        if not self.is_initialized:
            self.lazy_init(key_states)

        q_len = int(key_states.shape[-2])
        if q_len == 0:
            return

        self.total_tokens += q_len
        if self.mode == "h_cd1_stratified":
            self._update_head_variance(key_states, value_states)

        assert self.sink_k is not None and self.sink_v is not None
        assert self.res_k is not None and self.res_v is not None

        sink_cur = int(self.sink_k.shape[-2])
        if sink_cur < self.sink_tokens:
            take = min(q_len, self.sink_tokens - sink_cur)
            self.sink_k = torch.cat([self.sink_k, key_states[:, :, :take, :]], dim=-2)
            self.sink_v = torch.cat([self.sink_v, value_states[:, :, :take, :]], dim=-2)
            key_states = key_states[:, :, take:, :]
            value_states = value_states[:, :, take:, :]

        if key_states.shape[-2] > 0:
            self._append_residual(key_states, value_states)

        if allow_flush:
            self.flush_residual_pages()

    def _append_residual(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        """Append tokens into a bounded residual buffer (zero torch.cat during 1-tok decode)."""
        assert self.res_k is not None and self.res_v is not None
        cur_len = int(self.res_k.shape[-2])
        add_len = int(key_states.shape[-2])
        new_len = cur_len + add_len
        max_decode_cap = self.residual_tokens + self.page_size + 32
        if add_len > 1 or new_len > max_decode_cap:
            self._res_k_buf = None
            self._res_v_buf = None
            self.res_k = torch.cat([self.res_k, key_states], dim=-2)
            self.res_v = torch.cat([self.res_v, value_states], dim=-2)
            return
        if self._res_k_buf is None or self._res_v_buf is None or self._res_k_buf.shape[-2] < max_decode_cap:
            new_kb = torch.empty((self.batch_size, self.num_kv_heads, max_decode_cap, self.head_dim), dtype=self.dtype, device=self.device)
            new_vb = torch.empty((self.batch_size, self.num_kv_heads, max_decode_cap, self.head_dim), dtype=self.dtype, device=self.device)
            if cur_len > 0:
                new_kb[:, :, :cur_len, :].copy_(self.res_k)
                new_vb[:, :, :cur_len, :].copy_(self.res_v)
            self._res_k_buf = new_kb
            self._res_v_buf = new_vb
        self._res_k_buf[:, :, cur_len:new_len, :].copy_(key_states)
        self._res_v_buf[:, :, cur_len:new_len, :].copy_(value_states)
        self.res_k = self._res_k_buf[:, :, :new_len, :]
        self.res_v = self._res_v_buf[:, :, :new_len, :]

    def flush_residual_pages(self) -> None:
        """Flush complete ``page_size`` blocks while keeping ``>= residual_tokens`` in Tier 0 VRAM."""
        if not self.is_initialized or self.res_k is None or self.res_v is None:
            return
        res_len = int(self.res_k.shape[-2])
        excess = res_len - self.residual_tokens
        num_flush = excess // self.page_size if excess >= self.page_size else 0
        if num_flush <= 0:
            return

        flush_tokens = num_flush * self.page_size
        k_flush = self.res_k[:, :, :flush_tokens, :].contiguous()
        v_flush = self.res_v[:, :, :flush_tokens, :].contiguous()
        tail_len = res_len - flush_tokens
        if self._res_k_buf is not None and self._res_v_buf is not None:
            if tail_len > 0:
                k_tail = self.res_k[:, :, flush_tokens:, :].contiguous()
                v_tail = self.res_v[:, :, flush_tokens:, :].contiguous()
                self._res_k_buf[:, :, :tail_len, :].copy_(k_tail)
                self._res_v_buf[:, :, :tail_len, :].copy_(v_tail)
            self.res_k = self._res_k_buf[:, :, :tail_len, :]
            self.res_v = self._res_v_buf[:, :, :tail_len, :]
        else:
            self.res_k = self.res_k[:, :, flush_tokens:, :].contiguous()
            self.res_v = self.res_v[:, :, flush_tokens:, :].contiguous()

        if self.mode != "h_cd1_stratified":
            self.meta.append_pages(k_flush, v_flush, self.page_size)

        if self.local_window_tokens > 0 and self.local_k is not None and self.local_v is not None:
            keep_local = (self.local_window_tokens // self.page_size) * self.page_size
            if keep_local > 0:
                comb_k = torch.cat([self.local_k, k_flush], dim=-2)
                comb_v = torch.cat([self.local_v, v_flush], dim=-2)
                self.local_k = comb_k[:, :, -keep_local:, :].contiguous()
                self.local_v = comb_v[:, :, -keep_local:, :].contiguous()

        if self.mode == "fp16_offload":
            kb = quantize_keys_pages(k_flush, bits=16, page_size=self.page_size, group_size=self.group_size)
            vb = quantize_values_pages(v_flush, bits=16, page_size=self.page_size, group_size=self.group_size)
            self.pcie_d2h_bytes += self.slabs["main"].append(kb, vb)
        elif self.mode == "kivi_4bit":
            kb = quantize_keys_pages(k_flush, bits=4, page_size=self.page_size, group_size=self.group_size)
            vb = quantize_values_pages(v_flush, bits=4, page_size=self.page_size, group_size=self.group_size)
            self.pcie_d2h_bytes += self.slabs["main"].append(kb, vb)
        elif self.mode == "kivi_2bit":
            kb = quantize_keys_pages(k_flush, bits=2, page_size=self.page_size, group_size=self.group_size)
            vb = quantize_values_pages(v_flush, bits=2, page_size=self.page_size, group_size=self.group_size)
            self.pcie_d2h_bytes += self.slabs["main"].append(kb, vb)
        elif self.mode == "h_cd1_stratified":
            self._append_shallow_pages(k_flush, v_flush, count_d2h=True)
            self._compact_shallow_to_deep()
        self.tier1_version += 1

    def rollback_unflushed(self, n_tokens: int) -> None:
        """Roll back ``n_tokens`` trailing unflushed tokens from residual/sink buffers."""
        if n_tokens <= 0 or not self.is_initialized:
            return
        assert self.res_k is not None and self.res_v is not None
        assert self.sink_k is not None and self.sink_v is not None
        res_len = int(self.res_k.shape[-2])
        sink_len = int(self.sink_k.shape[-2])
        if n_tokens > res_len + sink_len:
            raise ValueError(f"Cannot roll back {n_tokens} unflushed tokens (only {res_len + sink_len} resident).")

        if n_tokens <= res_len:
            keep_res = res_len - n_tokens
            if self._res_k_buf is not None and self._res_v_buf is not None:
                self.res_k = self._res_k_buf[:, :, :keep_res, :]
                self.res_v = self._res_v_buf[:, :, :keep_res, :]
            else:
                self.res_k = self.res_k[:, :, :keep_res, :].contiguous()
                self.res_v = self.res_v[:, :, :keep_res, :].contiguous()
        else:
            rem = n_tokens - res_len
            if self._res_k_buf is not None and self._res_v_buf is not None:
                self.res_k = self._res_k_buf[:, :, :0, :]
                self.res_v = self._res_v_buf[:, :, :0, :]
            else:
                self.res_k = self.res_k[:, :, :0, :].contiguous()
                self.res_v = self.res_v[:, :, :0, :].contiguous()
            keep_sink = sink_len - rem
            self.sink_k = self.sink_k[:, :, :keep_sink, :].contiguous()
            self.sink_v = self.sink_v[:, :, :keep_sink, :].contiguous()
        self.total_tokens -= n_tokens

    @property
    def has_offloaded_pages(self) -> bool:
        return any(slab.num_pages > 0 for slab in self.slabs.values())

    @property
    def vram_resident_bytes(self) -> int:
        total = self.meta.vram_bytes
        for t in (self.sink_k, self.sink_v, self.local_k, self.local_v, self.res_k, self.res_v):
            if t is not None:
                total += t.numel() * t.element_size()
        return int(total)

    @property
    def offloaded_page_count(self) -> int:
        if "main" in self.slabs:
            return self.slabs["main"].num_pages
        return self._deep_page_count() + self._shallow_page_count()

    @property
    def local_window_pages(self) -> int:
        if self.local_k is None or self.local_window_tokens <= 0:
            return 0
        return int(self.local_k.shape[-2]) // self.page_size

    @property
    def candidate_page_count(self) -> int:
        return max(0, self.offloaded_page_count - self.local_window_pages)

    def snapshot_state(self) -> dict[str, object]:
        return {
            "total_tokens": self.total_tokens,
            "offloaded_pages": self.offloaded_page_count,
            "sink_len": int(self.sink_k.shape[-2]) if self.sink_k is not None else 0,
            "res_k": self.res_k.detach().cpu().clone() if self.res_k is not None else None,
            "res_v": self.res_v.detach().cpu().clone() if self.res_v is not None else None,
            "local_k": self.local_k.detach().cpu().clone() if self.local_k is not None else None,
            "local_v": self.local_v.detach().cpu().clone() if self.local_v is not None else None,
            "head_entropy": self.head_entropy.detach().cpu().clone() if self.head_entropy is not None else None,
            "pcie_d2h_bytes": self.pcie_d2h_bytes,
        }

    def restore_state(self, snap: dict[str, object]) -> None:
        self.total_tokens = int(snap["total_tokens"])
        n_pages = int(snap["offloaded_pages"])
        sink_len = int(snap["sink_len"])
        if "main" in self.slabs:
            self.slabs["main"].truncate_to_pages(n_pages)
        self.meta.truncate(n_pages)
        if self.sink_k is not None and self.sink_v is not None:
            self.sink_k = self.sink_k[:, :, :sink_len, :].contiguous()
            self.sink_v = self.sink_v[:, :, :sink_len, :].contiguous()
        rk = snap["res_k"]
        rv = snap["res_v"]
        lk = snap["local_k"]
        lv = snap["local_v"]
        he = snap["head_entropy"]
        self.res_k = rk.to(self.device) if isinstance(rk, torch.Tensor) else None
        self.res_v = rv.to(self.device) if isinstance(rv, torch.Tensor) else None
        self._res_k_buf = None
        self._res_v_buf = None
        self.local_k = lk.to(self.device) if isinstance(lk, torch.Tensor) else None
        self.local_v = lv.to(self.device) if isinstance(lv, torch.Tensor) else None
        self.head_entropy = he.to(self.device) if isinstance(he, torch.Tensor) else None
        self.pcie_d2h_bytes = int(snap["pcie_d2h_bytes"])
        self.tier1_version += 1
        self.layout_epoch += 1

    @property
    def ram_kv_bytes(self) -> int:
        return sum(slab.active_bytes for slab in self.slabs.values())

    @staticmethod
    def _bucket_key(name: str, slab: HostQuantSlab) -> str:
        return f"{name}_h{slab.num_heads}"

    def stage_to_slot(self, slot: LayerStagingSlot, non_blocking: bool) -> int:
        """Copy active Tier 1 Host RAM slabs for this layer into ``slot`` (incremental when valid)."""
        can_incremental = (
            slot.layer_idx == self.layer_idx
            and slot.layout_epoch == self.layout_epoch
        )
        slot.layer_idx = self.layer_idx
        slot.tier1_version = self.tier1_version
        slot.layout_epoch = self.layout_epoch
        h2d_bytes = 0
        active_keys: set[str] = set()
        for name, slab in self.slabs.items():
            key = self._bucket_key(name, slab)
            active_keys.add(key)
            bucket = slot.get_bucket(key)
            h2d_bytes += bucket.stage_from_slab(
                slab,
                self.device,
                non_blocking=non_blocking,
                incremental=can_incremental,
            )
        for key, bucket in slot.buckets.items():
            if key not in active_keys:
                bucket.clear()
        return h2d_bytes

    def iter_fp16_kv_tiles(
        self,
        slot: LayerStagingSlot | None,
        tile_size: int = 8192,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, int, int]]:
        """Yield FP16 ``(k_tile, v_tile, start_pos, end_pos)`` in chronological token order."""
        pos = 0
        if self.sink_k is not None and self.sink_v is not None and self.sink_k.shape[-2] > 0:
            s_len = int(self.sink_k.shape[-2])
            yield self.sink_k, self.sink_v, pos, pos + s_len
            pos += s_len

        pages_per_tile = max(1, tile_size // self.page_size)

        if self.mode != "h_cd1_stratified":
            main_slab = self.slabs.get("main")
            main_key = self._bucket_key("main", main_slab) if main_slab is not None else "main"
            if slot is not None and main_key in slot.buckets:
                bucket = slot.buckets[main_key]
                n_pages = bucket.active_pages
                for p0 in range(0, n_pages, pages_per_tile):
                    p1 = min(n_pages, p0 + pages_per_tile)
                    kb, vb = bucket.slice_blocks(p0, p1)
                    kt = dequantize_keys_pages(kb, out_dtype=self.dtype)
                    vt = dequantize_values_pages(vb, out_dtype=self.dtype)
                    t_len = int(kt.shape[-2])
                    yield kt, vt, pos, pos + t_len
                    pos += t_len
        else:
            deep_slab = self.slabs.get("deep_2")
            deep_key = self._bucket_key("deep_2", deep_slab) if deep_slab is not None else "deep_2"
            if slot is not None and deep_key in slot.buckets:
                deep_b = slot.buckets[deep_key]
                n_deep = deep_b.active_pages
                for p0 in range(0, n_deep, pages_per_tile):
                    p1 = min(n_deep, p0 + pages_per_tile)
                    kb, vb = deep_b.slice_blocks(p0, p1)
                    kt = dequantize_keys_pages(kb, out_dtype=self.dtype)
                    vt = dequantize_values_pages(vb, out_dtype=self.dtype)
                    t_len = int(kt.shape[-2])
                    yield kt, vt, pos, pos + t_len
                    pos += t_len

            if slot is not None:
                s4_slab = self.slabs.get("shallow_4")
                s2_slab = self.slabs.get("shallow_2")
                b4 = slot.buckets.get(self._bucket_key("shallow_4", s4_slab)) if s4_slab is not None else None
                b2 = slot.buckets.get(self._bucket_key("shallow_2", s2_slab)) if s2_slab is not None else None
                n4 = b4.active_pages if b4 is not None else 0
                n2 = b2.active_pages if b2 is not None else 0
                n_shallow = max(n4, n2)
                for p0 in range(0, n_shallow, pages_per_tile):
                    p1 = min(n_shallow, p0 + pages_per_tile)
                    t_len = (p1 - p0) * self.page_size
                    if n4 > 0 and n2 > 0:
                        assert b4 is not None and b2 is not None
                        kt = torch.empty(
                            (self.batch_size, self.num_kv_heads, t_len, self.head_dim),
                            dtype=self.dtype,
                            device=self.device,
                        )
                        vt = torch.empty_like(kt)
                        kb4, vb4 = b4.slice_blocks(p0, p1)
                        kb2, vb2 = b2.slice_blocks(p0, p1)
                        kt[:, self.heads_4bit, :, :] = dequantize_keys_pages(kb4, out_dtype=self.dtype)
                        vt[:, self.heads_4bit, :, :] = dequantize_values_pages(vb4, out_dtype=self.dtype)
                        kt[:, self.heads_2bit, :, :] = dequantize_keys_pages(kb2, out_dtype=self.dtype)
                        vt[:, self.heads_2bit, :, :] = dequantize_values_pages(vb2, out_dtype=self.dtype)
                    elif n4 > 0:
                        assert b4 is not None
                        kb4, vb4 = b4.slice_blocks(p0, p1)
                        kt = dequantize_keys_pages(kb4, out_dtype=self.dtype)
                        vt = dequantize_values_pages(vb4, out_dtype=self.dtype)
                    elif n2 > 0:
                        assert b2 is not None
                        kb2, vb2 = b2.slice_blocks(p0, p1)
                        kt = dequantize_keys_pages(kb2, out_dtype=self.dtype)
                        vt = dequantize_values_pages(vb2, out_dtype=self.dtype)
                    else:
                        continue
                    yield kt, vt, pos, pos + t_len
                    pos += t_len

        if self.res_k is not None and self.res_v is not None and self.res_k.shape[-2] > 0:
            r_len = int(self.res_k.shape[-2])
            yield self.res_k, self.res_v, pos, pos + r_len
            pos += r_len

    def page_precisions(self) -> list[dict[str, object]]:
        """Diagnostic breakdown of pages/tokens by tier and bit-width."""
        out: list[dict[str, object]] = []
        if self.sink_k is not None and self.sink_k.shape[-2] > 0:
            out.append({"stratum": "sink", "tier": "VRAM", "bits": 16, "tokens": int(self.sink_k.shape[-2])})
        if self.mode != "h_cd1_stratified":
            n = self.slabs["main"].num_pages if "main" in self.slabs else 0
            if n > 0:
                out.append(
                    {
                        "stratum": "offload",
                        "tier": "PINNED_RAM",
                        "bits": self.slabs["main"].bits,
                        "tokens": n * self.page_size,
                    }
                )
        else:
            nd = self._deep_page_count()
            if nd > 0:
                out.append({"stratum": "deep", "tier": "PINNED_RAM", "bits": 2, "tokens": nd * self.page_size})
            ns = self._shallow_page_count()
            if ns > 0:
                out.append(
                    {
                        "stratum": "shallow",
                        "tier": "PINNED_RAM",
                        "bits": list(self.shallow_head_bits),
                        "tokens": ns * self.page_size,
                    }
                )
        if self.res_k is not None and self.res_k.shape[-2] > 0:
            out.append({"stratum": "residual", "tier": "VRAM", "bits": 16, "tokens": int(self.res_k.shape[-2])})
        return out

    def reset(self) -> None:
        self.total_tokens = 0
        self.tier1_version += 1
        self.layout_epoch += 1
        self.pcie_d2h_bytes = 0
        self.head_variances = None
        self.head_entropy = None
        self.meta.clear()
        if self.is_initialized:
            self.sink_k = self.sink_k[:, :, :0, :] if self.sink_k is not None else None
            self.sink_v = self.sink_v[:, :, :0, :] if self.sink_v is not None else None
            self.local_k = self.local_k[:, :, :0, :] if self.local_k is not None else None
            self.local_v = self.local_v[:, :, :0, :] if self.local_v is not None else None
            self.res_k = self.res_k[:, :, :0, :] if self.res_k is not None else None
            self.res_v = self.res_v[:, :, :0, :] if self.res_v is not None else None
            self._res_k_buf = None
            self._res_v_buf = None
            for slab in self.slabs.values():
                slab.clear()


class PagedKVAllocator:
    """Coordinator for Tier 0 VRAM / Tier 1 Pinned RAM layers and double-buffered staging."""

    def __init__(
        self,
        mode: str = "h_cd1_stratified",
        page_size: int = 32,
        sink_tokens: int = 16,
        residual_tokens: int = 128,
        shallow_horizon_tokens: int = 16384,
        shallow_avg_bits: float = 3.0,
        group_size: int = 32,
        pin_memory: bool = True,
        local_window_tokens: int = 512,
        enable_quest_metadata: bool = True,
        enable_fmm_metadata: bool = False,
    ) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_MODES}.")
        if page_size <= 0 or page_size % group_size != 0:
            raise ValueError(f"page_size={page_size} must be a positive multiple of group_size={group_size}.")
        self.mode = mode
        self.page_size = page_size
        self.sink_tokens = sink_tokens
        self.residual_tokens = residual_tokens
        self.shallow_horizon_tokens = shallow_horizon_tokens
        self.shallow_avg_bits = shallow_avg_bits
        self.group_size = group_size
        self.pin_memory = pin_memory
        self.local_window_tokens = local_window_tokens
        self.enable_quest_metadata = enable_quest_metadata
        self.enable_fmm_metadata = enable_fmm_metadata

        self.layers: list[LayerPagedState] = []
        self.staging_slots: tuple[LayerStagingSlot, LayerStagingSlot] = (
            LayerStagingSlot(),
            LayerStagingSlot(),
        )
        self.pcie_h2d_bytes: int = 0
        self._water_fill_calibrated: bool = False

    def ensure_layer(self, layer_idx: int) -> LayerPagedState:
        while len(self.layers) <= layer_idx:
            self.layers.append(
                LayerPagedState(
                    layer_idx=len(self.layers),
                    mode=self.mode,
                    page_size=self.page_size,
                    sink_tokens=self.sink_tokens,
                    residual_tokens=self.residual_tokens,
                    shallow_horizon_tokens=self.shallow_horizon_tokens,
                    group_size=self.group_size,
                    pin_memory=self.pin_memory,
                    local_window_tokens=self.local_window_tokens,
                    enable_quest_metadata=self.enable_quest_metadata,
                    enable_fmm_metadata=self.enable_fmm_metadata,
                )
            )
        return self.layers[layer_idx]

    def ensure_fmm_metadata(self) -> None:
        self.enable_fmm_metadata = True
        for layer in self.layers:
            if layer.is_initialized and "main" in layer.slabs:
                layer.meta.ensure_fmm_from_slab(layer.slabs["main"], layer.device, layer.dtype)

    def clear_fmm_metadata(self) -> None:
        self.enable_fmm_metadata = False
        for layer in self.layers:
            layer.meta.enable_fmm = False
            layer.meta.k_mean = None
            layer.meta.v_mean = None

    def calibrate_water_filling(self) -> list[list[int]]:
        """Run global Shannon water-filling across all initialized KV heads."""
        if self.mode != "h_cd1_stratified":
            return []
        vars_flat: list[float] = []
        counts: list[int] = []
        for layer in self.layers:
            if layer.head_variances is None:
                return []
            v_list = layer.head_variances.tolist()
            vars_flat.extend(v_list)
            counts.append(len(v_list))

        bits_flat, _, _ = water_fill_bit_allocation(
            vars_flat,
            target_avg_bits=self.shallow_avg_bits,
            palette=(2, 4),
        )
        per_layer: list[list[int]] = []
        offset = 0
        for layer, cnt in zip(self.layers, counts):
            layer_bits = bits_flat[offset : offset + cnt]
            layer.set_shallow_head_bits(layer_bits)
            per_layer.append(layer_bits)
            offset += cnt
        self._water_fill_calibrated = True
        return per_layer

    def maybe_auto_calibrate(self, expected_num_layers: int | None = None) -> None:
        if self.mode != "h_cd1_stratified" or self._water_fill_calibrated:
            return
        if expected_num_layers is not None and len(self.layers) < expected_num_layers:
            return
        if len(self.layers) > 0 and all(l.head_variances is not None for l in self.layers):
            self.calibrate_water_filling()

    def stage_layer(self, layer_idx: int, slot_idx: int, non_blocking: bool) -> LayerStagingSlot:
        layer = self.layers[layer_idx]
        slot = self.staging_slots[slot_idx]
        if (
            slot.layer_idx == layer_idx
            and slot.tier1_version == layer.tier1_version
            and slot.layout_epoch == layer.layout_epoch
        ):
            return slot
        h2d = layer.stage_to_slot(slot, non_blocking=non_blocking)
        self.pcie_h2d_bytes += h2d
        return slot

    @property
    def vram_kv_bytes(self) -> int:
        resident = sum(l.vram_resident_bytes for l in self.layers)
        staged = sum(s.allocated_bytes for s in self.staging_slots)
        return resident + staged

    @property
    def ram_kv_bytes(self) -> int:
        return sum(l.ram_kv_bytes for l in self.layers)

    @property
    def pcie_d2h_bytes(self) -> int:
        return sum(l.pcie_d2h_bytes for l in self.layers)

    def reset(self) -> None:
        self.pcie_h2d_bytes = 0
        self._water_fill_calibrated = False
        for layer in self.layers:
            layer.reset()
        for slot in self.staging_slots:
            slot.reset()
