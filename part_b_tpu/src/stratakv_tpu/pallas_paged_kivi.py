"""JAX + Pallas TPU Paged & KIVI-4bit Asymmetric KV Attention Kernel.

Implements:
1. Standard NumPy/JAX KIVI-4bit page container (`kivi4_pack_page_np`, `paged_kivi_attention_np_ref`).
2. Strict `(8*k, 128)` Mosaic TPU-aligned `uint32` 8-nibble KIVI-4bit layout (`KIVITPUBlockPool`,
   `kivi4_pack_u32_tpu`, `paged_kivi_u32_np_ref`) keeping online-softmax accumulators in `VMEM`.
3. Multi-chip `jax.sharding.NamedSharding` wrapper (`sharded_paged_kivi_attention`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    HAS_JAX = True
    HAS_PALLAS_TPU = hasattr(pl, "pallas_call") and pltpu is not None
except Exception:  # pragma: no cover - optional on non-TPU hosts
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]
    pl = None  # type: ignore[assignment]
    pltpu = None  # type: ignore[assignment]
    Mesh = None  # type: ignore[assignment]
    NamedSharding = None  # type: ignore[assignment]
    P = None  # type: ignore[assignment]
    HAS_JAX = False
    HAS_PALLAS_TPU = False


@dataclass(frozen=True)
class TPUSpec:
    name: str
    hbm_gib: float
    hbm_bw_gbps: float
    bf16_tflops: float
    vmem_mib: float
    lane_count: int = 128


TPU_V2_8_CHIP = TPUSpec(name="TPU v2 (per core)", hbm_gib=8.0, hbm_bw_gbps=300.0, bf16_tflops=22.5, vmem_mib=16.0)
TPU_V5E_CHIP = TPUSpec(name="TPU v5e-1", hbm_gib=16.0, hbm_bw_gbps=819.0, bf16_tflops=197.0, vmem_mib=32.0)
TPU_V6E_CHIP = TPUSpec(name="TPU v6e-1 (Trillium)", hbm_gib=32.0, hbm_bw_gbps=1640.0, bf16_tflops=918.0, vmem_mib=32.0)


@dataclass
class KIVIPackedPage:
    k_packed: np.ndarray
    k_scale: np.ndarray
    k_zero: np.ndarray
    v_packed: np.ndarray
    v_scale: np.ndarray
    v_zero: np.ndarray
    page_size: int
    group_size: int

    def storage_bytes(self) -> int:
        return int(
            self.k_packed.nbytes + self.k_scale.nbytes + self.k_zero.nbytes
            + self.v_packed.nbytes + self.v_scale.nbytes + self.v_zero.nbytes
        )


@dataclass
class KIVITPUBlockPool:
    k_packed_u32: np.ndarray
    k_scale_f32: np.ndarray
    k_zero_f32: np.ndarray
    v_packed_u32: np.ndarray
    v_scale_f32: np.ndarray
    v_zero_f32: np.ndarray
    seq_len: int
    num_blocks: int

    def storage_bytes_bf16_meta(self) -> int:
        return int(
            self.k_packed_u32.nbytes
            + self.v_packed_u32.nbytes
            + (self.k_scale_f32.size + self.k_zero_f32.size + self.v_scale_f32.size + self.v_zero_f32.size) * 2
        )


def pallas_available() -> bool:
    return bool(HAS_JAX and HAS_PALLAS_TPU)


def _quantize_4bit_asym_np(x: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_f = x.astype(np.float32, copy=False)
    x_min = np.min(x_f, axis=axis, keepdims=True)
    x_max = np.max(x_f, axis=axis, keepdims=True)
    scale = np.maximum((x_max - x_min) / 15.0, 1e-6)
    q = np.clip(np.round((x_f - x_min) / scale), 0.0, 15.0).astype(np.uint8)
    return q, scale.astype(np.float16), x_min.astype(np.float16)


def kivi4_pack_page_np(k_pages: np.ndarray, v_pages: np.ndarray, group_size: int = 32) -> KIVIPackedPage:
    if k_pages.ndim != 4 or v_pages.ndim != 4 or k_pages.shape != v_pages.shape:
        raise ValueError(f"Expected matching 4D [P, H_kv, page_size, D] tensors, got {k_pages.shape} and {v_pages.shape}")
    num_pages, n_kv_heads, page_size, head_dim = k_pages.shape
    if page_size % 2 != 0:
        raise ValueError(f"page_size must be even for 4-bit nibble packing, got {page_size}")
    if head_dim % group_size != 0 or group_size % 2 != 0:
        raise ValueError(f"head_dim={head_dim} must be divisible by even group_size={group_size}")

    kq, ks, kz = _quantize_4bit_asym_np(k_pages, axis=2)
    k_packed = (kq[:, :, 0::2, :] | (kq[:, :, 1::2, :] << 4)).astype(np.uint8)
    v_groups = head_dim // group_size
    v_grp = v_pages.reshape(num_pages, n_kv_heads, page_size, v_groups, group_size)
    vq, vs, vz = _quantize_4bit_asym_np(v_grp, axis=-1)
    v_packed = (vq[..., 0::2] | (vq[..., 1::2] << 4)).astype(np.uint8)
    return KIVIPackedPage(k_packed=k_packed, k_scale=ks, k_zero=kz, v_packed=v_packed, v_scale=vs, v_zero=vz, page_size=page_size, group_size=group_size)


def kivi4_dequantize_keys_np(page: KIVIPackedPage) -> np.ndarray:
    num_pages, n_kv_heads, half_p, head_dim = page.k_packed.shape
    q = np.empty((num_pages, n_kv_heads, half_p * 2, head_dim), dtype=np.float32)
    q[:, :, 0::2, :] = (page.k_packed & 0x0F).astype(np.float32)
    q[:, :, 1::2, :] = ((page.k_packed >> 4) & 0x0F).astype(np.float32)
    return q * page.k_scale.astype(np.float32) + page.k_zero.astype(np.float32)


def kivi4_dequantize_values_np(page: KIVIPackedPage) -> np.ndarray:
    num_pages, n_kv_heads, page_size, v_groups, half_g = page.v_packed.shape
    q = np.empty((num_pages, n_kv_heads, page_size, v_groups, half_g * 2), dtype=np.float32)
    q[..., 0::2] = (page.v_packed & 0x0F).astype(np.float32)
    q[..., 1::2] = ((page.v_packed >> 4) & 0x0F).astype(np.float32)
    return (q * page.v_scale.astype(np.float32) + page.v_zero.astype(np.float32)).reshape(num_pages, n_kv_heads, page_size, v_groups * half_g * 2)


def paged_kivi_attention_np_ref(q: np.ndarray, packed_kv: KIVIPackedPage, page_table: np.ndarray, context_lens: np.ndarray, sm_scale: float | None = None) -> np.ndarray:
    bsz, n_q_heads, head_dim = q.shape
    n_kv_heads = packed_kv.k_packed.shape[1]
    gqa_group = n_q_heads // n_kv_heads
    scale = sm_scale if sm_scale is not None else (1.0 / math.sqrt(head_dim))
    k_all = kivi4_dequantize_keys_np(packed_kv)
    v_all = kivi4_dequantize_values_np(packed_kv)
    out = np.zeros((bsz, n_q_heads, head_dim), dtype=np.float32)
    for b in range(bsz):
        seq_len = int(context_lens[b])
        if seq_len <= 0:
            continue
        n_pages = (seq_len + packed_kv.page_size - 1) // packed_kv.page_size
        pids = page_table[b, :n_pages]
        k_seq = np.concatenate([k_all[int(pid)] for pid in pids], axis=1)[:, :seq_len, :]
        v_seq = np.concatenate([v_all[int(pid)] for pid in pids], axis=1)[:, :seq_len, :]
        for h_q in range(n_q_heads):
            h_kv = h_q // gqa_group
            logits = (k_seq[h_kv] @ q[b, h_q].astype(np.float32)) * scale
            logits -= np.max(logits)
            probs = np.exp(logits); probs /= np.sum(probs)
            out[b, h_q] = probs @ v_seq[h_kv]
    return out


def kivi4_pack_u32_tpu(k_seq: np.ndarray, v_seq: np.ndarray) -> KIVITPUBlockPool:
    n_kv_heads, seq_len, head_dim = k_seq.shape
    num_blocks = (seq_len + 255) // 256
    pad_len = num_blocks * 256 - seq_len
    if pad_len > 0:
        k_seq = np.pad(k_seq, ((0, 0), (0, pad_len), (0, 0)))
        v_seq = np.pad(v_seq, ((0, 0), (0, pad_len), (0, 0)))

    k_blk = k_seq.astype(np.float32).reshape(n_kv_heads, num_blocks, 8, 32, head_dim)
    k_min = np.min(k_blk, axis=3, keepdims=True)
    k_max = np.max(k_blk, axis=3, keepdims=True)
    k_scale = np.maximum((k_max - k_min) / 15.0, 1e-6)
    k_q = np.clip(np.round((k_blk - k_min) / k_scale), 0.0, 15.0).astype(np.uint32)
    k_u32 = np.zeros((n_kv_heads, num_blocks, 32, head_dim), dtype=np.uint32)
    for j in range(8):
        k_u32 |= k_q[:, :, j, :, :] << (4 * j)

    v_blk = v_seq.astype(np.float32).reshape(n_kv_heads, num_blocks, 8, 32, head_dim)
    v_min = np.min(v_blk, axis=4, keepdims=True)
    v_max = np.max(v_blk, axis=4, keepdims=True)
    v_scale = np.maximum((v_max - v_min) / 15.0, 1e-6)
    v_q = np.clip(np.round((v_blk - v_min) / v_scale), 0.0, 15.0).astype(np.uint32)
    v_u32 = np.zeros((n_kv_heads, num_blocks, 32, head_dim), dtype=np.uint32)
    for j in range(8):
        v_u32 |= v_q[:, :, j, :, :] << (4 * j)

    vs_seq = v_scale[..., 0].reshape(n_kv_heads, num_blocks, 1, 256)
    vz_seq = v_min[..., 0].reshape(n_kv_heads, num_blocks, 1, 256)
    vs_8 = np.broadcast_to(vs_seq, (n_kv_heads, num_blocks, 8, 256)).copy()
    vz_8 = np.broadcast_to(vz_seq, (n_kv_heads, num_blocks, 8, 256)).copy()
    return KIVITPUBlockPool(
        k_packed_u32=k_u32.reshape(n_kv_heads, num_blocks * 32, head_dim),
        k_scale_f32=k_scale[:, :, :, 0, :].reshape(n_kv_heads, num_blocks * 8, head_dim).astype(np.float32),
        k_zero_f32=k_min[:, :, :, 0, :].reshape(n_kv_heads, num_blocks * 8, head_dim).astype(np.float32),
        v_packed_u32=v_u32.reshape(n_kv_heads, num_blocks * 32, head_dim),
        v_scale_f32=vs_8.reshape(n_kv_heads, num_blocks * 8, 256).astype(np.float32),
        v_zero_f32=vz_8.reshape(n_kv_heads, num_blocks * 8, 256).astype(np.float32),
        seq_len=seq_len,
        num_blocks=num_blocks,
    )


def paged_kivi_u32_np_ref(q: np.ndarray, pool: KIVITPUBlockPool, sm_scale: float | None = None) -> np.ndarray:
    n_q_heads, head_dim = q.shape
    n_kv_heads = pool.k_packed_u32.shape[0]
    gqa_group = n_q_heads // n_kv_heads
    scale = sm_scale if sm_scale is not None else (1.0 / math.sqrt(head_dim))
    out = np.zeros((n_q_heads, head_dim), dtype=np.float32)
    for h_q in range(n_q_heads):
        h_kv = h_q // gqa_group
        logits_all: list[np.ndarray] = []
        v_all: list[np.ndarray] = []
        for b in range(pool.num_blocks):
            kp = pool.k_packed_u32[h_kv, b * 32 : (b + 1) * 32]
            ks = pool.k_scale_f32[h_kv, b * 8 : (b + 1) * 8]
            kz = pool.k_zero_f32[h_kv, b * 8 : (b + 1) * 8]
            vp = pool.v_packed_u32[h_kv, b * 32 : (b + 1) * 32]
            vs = pool.v_scale_f32[h_kv, b * 8]
            vz = pool.v_zero_f32[h_kv, b * 8]
            k_nib = np.stack([((kp >> np.uint32(4 * j)) & np.uint32(0xF)).astype(np.float32) for j in range(8)], axis=0)
            k_deq = (k_nib * ks[:, None, :] + kz[:, None, :]).reshape(256, head_dim)
            v_nib = np.stack([((vp >> np.uint32(4 * j)) & np.uint32(0xF)).astype(np.float32) for j in range(8)], axis=0)
            v_deq = v_nib.reshape(256, head_dim) * vs[:, None] + vz[:, None]
            valid = (np.arange(256) + b * 256) < pool.seq_len
            lg = np.where(valid, (k_deq @ q[h_q].astype(np.float32)) * scale, -1e9)
            logits_all.append(lg); v_all.append(v_deq)
        full_lg = np.concatenate(logits_all, axis=0)
        full_lg -= np.max(full_lg)
        probs = np.exp(full_lg); probs /= np.sum(probs)
        out[h_q] = probs @ np.concatenate(v_all, axis=0)
    return out


def paged_kivi_u32_jax_ref(q: Any, k_packed_u32: Any, k_scale: Any, k_zero: Any, v_packed_u32: Any, v_scale: Any, v_zero: Any, seq_len: int, sm_scale: float | None = None) -> Any:
    if not HAS_JAX:
        raise RuntimeError("JAX is not installed on this host.")
    n_q_heads, head_dim = q.shape
    n_kv_heads = k_packed_u32.shape[0]
    gqa_group = n_q_heads // n_kv_heads
    num_blocks = k_packed_u32.shape[1] // 32
    scale = sm_scale if sm_scale is not None else (1.0 / math.sqrt(head_dim))
    kp = k_packed_u32.reshape(n_kv_heads, num_blocks, 32, head_dim)
    ks = k_scale.astype(jnp.float32).reshape(n_kv_heads, num_blocks, 8, 1, head_dim)
    kz = k_zero.astype(jnp.float32).reshape(n_kv_heads, num_blocks, 8, 1, head_dim)
    k_nib = jnp.stack([((kp >> jnp.uint32(4 * j)) & jnp.uint32(0xF)).astype(jnp.float32) for j in range(8)], axis=2)
    k_deq = (k_nib * ks + kz).reshape(n_kv_heads, num_blocks, 256, head_dim)
    vp = v_packed_u32.reshape(n_kv_heads, num_blocks, 32, head_dim)
    vs = v_scale.astype(jnp.float32).reshape(n_kv_heads, num_blocks, 8, 256)[:, :, 0, :, None]
    vz = v_zero.astype(jnp.float32).reshape(n_kv_heads, num_blocks, 8, 256)[:, :, 0, :, None]
    v_nib = jnp.stack([((vp >> jnp.uint32(4 * j)) & jnp.uint32(0xF)).astype(jnp.float32) for j in range(8)], axis=2)
    v_deq = v_nib.reshape(n_kv_heads, num_blocks, 256, head_dim) * vs + vz
    r_idx = jnp.arange(32)[:, None]; j_idx = jnp.arange(8)[None, :]; b_idx = jnp.arange(num_blocks)[:, None, None]
    tok_pos = (b_idx * 256 + j_idx * 32 + r_idx).reshape(num_blocks, 256)
    q_g = q.astype(jnp.float32).reshape(n_kv_heads, gqa_group, head_dim)
    logits = jnp.where((tok_pos < seq_len)[None, None, :, :], jnp.einsum("hgd,hbsd->hgbs", q_g, k_deq) * scale, -1e9)
    probs = jax.nn.softmax(logits.reshape(n_kv_heads, gqa_group, num_blocks * 256), axis=-1)
    return jnp.einsum("hgx,hxd->hgd", probs, v_deq.reshape(n_kv_heads, num_blocks * 256, head_dim)).reshape(n_q_heads, head_dim)


def _pallas_tpu_kivi_u32_kernel(q_ref: Any, kp_ref: Any, ks_ref: Any, kz_ref: Any, vp_ref: Any, vs_ref: Any, vz_ref: Any, mask_ref: Any, o_ref: Any, o_acc_ref: Any, m_acc_ref: Any, l_acc_ref: Any, *, sm_scale: float) -> None:
    blk_idx = pl.program_id(1)
    num_blocks = pl.num_programs(1)
    @pl.when(blk_idx == 0)
    def _init() -> None:
        o_acc_ref[...] = jnp.zeros_like(o_acc_ref[...])
        m_acc_ref[...] = jnp.full_like(m_acc_ref[...], -1e9)
        l_acc_ref[...] = jnp.zeros_like(l_acc_ref[...])
    kp = kp_ref[...]
    ks_32 = jnp.tile(ks_ref[...].astype(jnp.float32), (32, 1))
    kz_32 = jnp.tile(kz_ref[...].astype(jnp.float32), (32, 1))
    k_nib = jnp.stack([((kp >> (4 * j)) & 0xF).astype(jnp.float32) for j in range(8)], axis=1).reshape(256, 128)
    k_block = k_nib * ks_32 + kz_32
    vp = vp_ref[...]
    v_q = jnp.stack([((vp >> (4 * j)) & 0xF).astype(jnp.float32) for j in range(8)], axis=1).reshape(256, 128)
    q_tile = q_ref[...].astype(jnp.float32)
    s_block = jnp.matmul(q_tile, k_block.T) * sm_scale + mask_ref[...]
    m_prev = m_acc_ref[:, :1]; l_prev = l_acc_ref[:, :1]
    m_curr = jnp.maximum(m_prev, jnp.max(s_block, axis=-1, keepdims=True))
    p = jnp.exp(s_block - m_curr); alpha = jnp.exp(m_prev - m_curr)
    l_curr = alpha * l_prev + jnp.sum(p, axis=-1, keepdims=True)
    vs = vs_ref[...].astype(jnp.float32); vz = vz_ref[...].astype(jnp.float32)
    pv = jnp.matmul(p * vs, v_q) + jnp.sum(p * vz, axis=-1, keepdims=True)
    o_acc_ref[...] = o_acc_ref[...] * alpha + pv
    m_acc_ref[...] = jnp.broadcast_to(m_curr, m_acc_ref.shape)
    l_acc_ref[...] = jnp.broadcast_to(l_curr, l_acc_ref.shape)
    @pl.when(blk_idx == num_blocks - 1)
    def _fin() -> None:
        o_ref[...] = o_acc_ref[...] / jnp.maximum(l_acc_ref[:, :1], 1e-9)


def pallas_paged_kivi_tpu_u32(q: Any, k_packed_u32: Any, k_scale: Any, k_zero: Any, v_packed_u32: Any, v_scale: Any, v_zero: Any, add_mask: Any, sm_scale: float | None = None) -> Any:
    if not HAS_JAX:
        raise RuntimeError("JAX is required.")
    n_q_heads, head_dim = q.shape
    n_kv_heads = k_packed_u32.shape[0]
    gqa_group = n_q_heads // n_kv_heads
    num_blocks = k_packed_u32.shape[1] // 32
    scale = sm_scale if sm_scale is not None else (1.0 / math.sqrt(head_dim))
    if not (HAS_PALLAS_TPU and any(d.platform == "tpu" for d in jax.devices())):
        valid_toks = int(jnp.sum(add_mask[0] > -1e5))
        return paged_kivi_u32_jax_ref(q, k_packed_u32, k_scale, k_zero, v_packed_u32, v_scale, v_zero, valid_toks, sm_scale=scale)
    q_pad = jnp.pad(q.reshape(n_kv_heads, gqa_group, head_dim), ((0, 0), (0, 8 - gqa_group), (0, 0))).astype(jnp.float32)
    def _body(q_r, kp_r, ks_r, kz_r, vp_r, vs_r, vz_r, m_r, o_r, oa_r, ma_r, la_r):
        _pallas_tpu_kivi_u32_kernel(q_r, kp_r, ks_r, kz_r, vp_r, vs_r, vz_r, m_r, o_r, oa_r, ma_r, la_r, sm_scale=scale)
    out_pad = pl.pallas_call(
        _body,
        grid=(n_kv_heads, num_blocks),
        in_specs=[
            pl.BlockSpec((None, 8, head_dim), lambda h, b: (h, 0, 0)),
            pl.BlockSpec((None, 32, head_dim), lambda h, b: (h, b, 0)),
            pl.BlockSpec((None, 8, head_dim), lambda h, b: (h, b, 0)),
            pl.BlockSpec((None, 8, head_dim), lambda h, b: (h, b, 0)),
            pl.BlockSpec((None, 32, head_dim), lambda h, b: (h, b, 0)),
            pl.BlockSpec((None, 8, 256), lambda h, b: (h, b, 0)),
            pl.BlockSpec((None, 8, 256), lambda h, b: (h, b, 0)),
            pl.BlockSpec((8, 256), lambda h, b: (0, b)),
        ],
        out_specs=pl.BlockSpec((None, 8, head_dim), lambda h, b: (h, 0, 0)),
        out_shape=jax.ShapeDtypeStruct((n_kv_heads, 8, head_dim), jnp.float32),
        scratch_shapes=[pltpu.VMEM((8, head_dim), jnp.float32), pltpu.VMEM((8, head_dim), jnp.float32), pltpu.VMEM((8, head_dim), jnp.float32)],
        compiler_params=pltpu.TPUCompilerParams(dimension_semantics=("parallel", "arbitrary")),
    )(q_pad, k_packed_u32, k_scale, k_zero, v_packed_u32, v_scale, v_zero, add_mask)
    return out_pad[:, :gqa_group, :].reshape(n_q_heads, head_dim)


def paged_kivi_attention_jax_ref(*args: Any, **kwargs: Any) -> Any:
    if not HAS_JAX:
        raise RuntimeError("JAX is not installed.")
    q, k_packed, k_scale, k_zero, v_packed, v_scale, v_zero, page_table, context_lens, page_size, group_size = args[:11]
    sm_scale = kwargs.get("sm_scale", args[11] if len(args) > 11 else None)
    bsz, n_q_heads, head_dim = q.shape; n_kv_heads = k_packed.shape[1]; gqa_group = n_q_heads // n_kv_heads
    scale = sm_scale if sm_scale is not None else (1.0 / math.sqrt(head_dim))
    k_q = jnp.stack([(k_packed & 0x0F).astype(jnp.float32), ((k_packed >> 4) & 0x0F).astype(jnp.float32)], axis=3).reshape(k_packed.shape[0], n_kv_heads, page_size, head_dim)
    k_deq = k_q * k_scale.astype(jnp.float32) + k_zero.astype(jnp.float32)
    v_q = jnp.stack([(v_packed & 0x0F).astype(jnp.float32), ((v_packed >> 4) & 0x0F).astype(jnp.float32)], axis=-1).reshape(v_packed.shape[0], n_kv_heads, page_size, head_dim)
    v_s = jnp.broadcast_to(v_scale.astype(jnp.float32), (*v_scale.shape[:-1], group_size)).reshape(v_packed.shape[0], n_kv_heads, page_size, head_dim)
    v_z = jnp.broadcast_to(v_zero.astype(jnp.float32), (*v_zero.shape[:-1], group_size)).reshape(v_packed.shape[0], n_kv_heads, page_size, head_dim)
    v_deq = v_q * v_s + v_z
    s_max = page_table.shape[1] * page_size
    k_g = jnp.repeat(k_deq[page_table].transpose(0, 2, 1, 3, 4).reshape(bsz, n_kv_heads, s_max, head_dim), gqa_group, axis=1)
    v_g = jnp.repeat(v_deq[page_table].transpose(0, 2, 1, 3, 4).reshape(bsz, n_kv_heads, s_max, head_dim), gqa_group, axis=1)
    logits = jnp.where((jnp.arange(s_max)[None, None, :] < context_lens[:, None, None]), jnp.einsum("bhd,bhsd->bhs", q.astype(jnp.float32), k_g) * scale, -1e9)
    return jnp.einsum("bhs,bhsd->bhd", jax.nn.softmax(logits, axis=-1), v_g)


def pallas_paged_kivi_attention(*args: Any, **kwargs: Any) -> Any:
    return paged_kivi_attention_jax_ref(*args, **kwargs)


def sharded_paged_kivi_attention(q: Any, k_packed_u32: Any, k_scale: Any, k_zero: Any, v_packed_u32: Any, v_scale: Any, v_zero: Any, add_mask: Any) -> Any:
    if not HAS_JAX:
        raise RuntimeError("JAX is required.")
    devices = jax.devices(); n_kv = k_packed_u32.shape[0]; n_mesh = min(len(devices), n_kv)
    while n_kv % n_mesh != 0 and n_mesh > 1:
        n_mesh -= 1
    mesh = Mesh(np.array(devices[:n_mesh]), axis_names=("kv_head",))
    with mesh:
        return jax.jit(
            pallas_paged_kivi_tpu_u32,
            in_shardings=(NamedSharding(mesh, P("kv_head", None)), NamedSharding(mesh, P("kv_head", None, None)), NamedSharding(mesh, P("kv_head", None, None)), NamedSharding(mesh, P("kv_head", None, None)), NamedSharding(mesh, P("kv_head", None, None)), NamedSharding(mesh, P("kv_head", None, None)), NamedSharding(mesh, P("kv_head", None, None)), NamedSharding(mesh, P(None, None))),
            out_shardings=NamedSharding(mesh, P("kv_head", None)),
        )(q, k_packed_u32, k_scale, k_zero, v_packed_u32, v_scale, v_zero, add_mask)


def tpu_roofline_summary(spec: TPUSpec, seq_len: int, num_layers: int = 28, num_kv_heads: int = 4, head_dim: int = 128, quant_ratio: float = 2.91, sparse_top_k_pages: int | None = 64, page_size: int = 32) -> dict[str, float]:
    fp16_bytes_per_tok = 2 * num_layers * num_kv_heads * head_dim * 2
    effective_tokens = min(seq_len, sparse_top_k_pages * page_size) if sparse_top_k_pages is not None else seq_len
    kv_bytes_fp16 = effective_tokens * fp16_bytes_per_tok
    kv_bytes_kivi4 = kv_bytes_fp16 / quant_ratio
    return {"effective_tokens": float(effective_tokens), "kv_mib_fp16": kv_bytes_fp16 / (1024.0 * 1024.0), "kv_mib_kivi4": kv_bytes_kivi4 / (1024.0 * 1024.0), "tpot_fp16_ms": (kv_bytes_fp16 / (spec.hbm_bw_gbps * 1e9)) * 1000.0, "tpot_kivi4_ms": (kv_bytes_kivi4 / (spec.hbm_bw_gbps * 1e9)) * 1000.0, "kv_bw_speedup": quant_ratio}
