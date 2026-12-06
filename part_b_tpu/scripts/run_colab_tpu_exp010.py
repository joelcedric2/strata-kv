"""EXP-010: Live Google Colab TPU Pallas KIVI-4bit + XProf + Q1/Q2 Benchmark.

Self-contained script designed to run on a Google Colab TPU VM via:
  colab run --tpu v5e1 --timeout 600 run_colab_tpu_exp010.py
"""

from __future__ import annotations

import glob
import json
import math
import os
import time
import traceback
from typing import Any

import numpy as np

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def kivi4_pack_u32_tpu_seq(k_seq: np.ndarray, v_seq: np.ndarray) -> dict[str, Any]:
    """Pack [H_kv, S, D] into strict (8*k, 128) Mosaic TPU uint32 KIVI-4bit blocks (256 tok/blk, sequential page order)."""
    n_kv_heads, seq_len, head_dim = k_seq.shape
    num_blocks = (seq_len + 255) // 256
    pad_len = num_blocks * 256 - seq_len
    if pad_len > 0:
        k_seq = np.pad(k_seq, ((0, 0), (0, pad_len), (0, 0)))
        v_seq = np.pad(v_seq, ((0, 0), (0, pad_len), (0, 0)))

    # Keys: per-channel per-32-tok page [H_kv, num_blocks, 8_pages, 32_tok, D]
    k_blk = k_seq.astype(np.float32).reshape(n_kv_heads, num_blocks, 8, 32, head_dim)
    k_min = np.min(k_blk, axis=3, keepdims=True)
    k_max = np.max(k_blk, axis=3, keepdims=True)
    k_scale = np.maximum((k_max - k_min) / 15.0, 1e-6)
    k_q = np.clip(np.round((k_blk - k_min) / k_scale), 0.0, 15.0).astype(np.uint32)

    k_u32 = np.zeros((n_kv_heads, num_blocks, 32, head_dim), dtype=np.uint32)
    for j in range(8):
        k_u32 |= k_q[:, :, j, :, :] << np.uint32(4 * j)

    # Values: per-token across D, stored in matching sequential [8_pages, 32_tok, D]
    v_blk = v_seq.astype(np.float32).reshape(n_kv_heads, num_blocks, 8, 32, head_dim)
    v_min = np.min(v_blk, axis=4, keepdims=True)
    v_max = np.max(v_blk, axis=4, keepdims=True)
    v_scale = np.maximum((v_max - v_min) / 15.0, 1e-6)
    v_q = np.clip(np.round((v_blk - v_min) / v_scale), 0.0, 15.0).astype(np.uint32)

    v_u32 = np.zeros((n_kv_heads, num_blocks, 32, head_dim), dtype=np.uint32)
    for j in range(8):
        v_u32 |= v_q[:, :, j, :, :] << np.uint32(4 * j)

    vs_seq = v_scale[..., 0].reshape(n_kv_heads, num_blocks, 1, 256)
    vz_seq = v_min[..., 0].reshape(n_kv_heads, num_blocks, 1, 256)
    vs_8 = np.broadcast_to(vs_seq, (n_kv_heads, num_blocks, 8, 256)).copy()
    vz_8 = np.broadcast_to(vz_seq, (n_kv_heads, num_blocks, 8, 256)).copy()

    return {
        "k_packed_u32": k_u32.reshape(n_kv_heads, num_blocks * 32, head_dim),
        "k_scale": k_scale[:, :, :, 0, :].reshape(n_kv_heads, num_blocks * 8, head_dim).astype(np.float32),
        "k_zero": k_min[:, :, :, 0, :].reshape(n_kv_heads, num_blocks * 8, head_dim).astype(np.float32),
        "v_packed_u32": v_u32.reshape(n_kv_heads, num_blocks * 32, head_dim),
        "v_scale": vs_8.reshape(n_kv_heads, num_blocks * 8, 256).astype(np.float32),
        "v_zero": vz_8.reshape(n_kv_heads, num_blocks * 8, 256).astype(np.float32),
        "seq_len": int(seq_len),
        "num_blocks": int(num_blocks),
    }


def dense_bf16_jax_ref(
    q: jax.Array,      # [H_q, D] bf16/f32
    k_bf16: jax.Array, # [H_kv, S_pad, D] bfloat16
    v_bf16: jax.Array, # [H_kv, S_pad, D] bfloat16
    add_mask: jax.Array, # [8, S_pad] float32 (valid=0.0, pad=-1e9)
    sm_scale: float,
) -> jax.Array:
    n_q_heads, head_dim = q.shape
    n_kv_heads = k_bf16.shape[0]
    gqa_group = n_q_heads // n_kv_heads
    q_g = q.astype(jnp.float32).reshape(n_kv_heads, gqa_group, head_dim)
    logits = jnp.einsum("hgd,hsd->hgs", q_g, k_bf16.astype(jnp.float32)) * sm_scale
    logits = logits + add_mask[:gqa_group, :][None, :, :]
    probs = jax.nn.softmax(logits, axis=-1)
    return jnp.einsum("hgs,hsd->hgd", probs, v_bf16.astype(jnp.float32)).reshape(n_q_heads, head_dim)


def paged_kivi_u32_jax_ref(
    q: jax.Array,
    k_packed_u32: jax.Array,
    k_scale: jax.Array,
    k_zero: jax.Array,
    v_packed_u32: jax.Array,
    v_scale: jax.Array,
    v_zero: jax.Array,
    add_mask: jax.Array,
    sm_scale: float,
) -> jax.Array:
    n_q_heads, head_dim = q.shape
    n_kv_heads = k_packed_u32.shape[0]
    gqa_group = n_q_heads // n_kv_heads
    num_blocks = k_packed_u32.shape[1] // 32

    kp = k_packed_u32.reshape(n_kv_heads, num_blocks, 32, head_dim)
    ks = k_scale.astype(jnp.float32).reshape(n_kv_heads, num_blocks, 8, 1, head_dim)
    kz = k_zero.astype(jnp.float32).reshape(n_kv_heads, num_blocks, 8, 1, head_dim)
    k_nib = jnp.stack([((kp >> jnp.uint32(4 * j)) & jnp.uint32(0xF)).astype(jnp.float32) for j in range(8)], axis=2)
    k_deq = (k_nib * ks + kz).reshape(n_kv_heads, num_blocks * 256, head_dim)

    vp = v_packed_u32.reshape(n_kv_heads, num_blocks, 32, head_dim)
    vs = v_scale.astype(jnp.float32).reshape(n_kv_heads, num_blocks, 8, 256)[:, :, 0, :, None]
    vz = v_zero.astype(jnp.float32).reshape(n_kv_heads, num_blocks, 8, 256)[:, :, 0, :, None]
    v_nib = jnp.stack([((vp >> jnp.uint32(4 * j)) & jnp.uint32(0xF)).astype(jnp.float32) for j in range(8)], axis=2)
    v_deq = (v_nib.reshape(n_kv_heads, num_blocks, 256, head_dim) * vs + vz).reshape(n_kv_heads, num_blocks * 256, head_dim)

    q_g = q.astype(jnp.float32).reshape(n_kv_heads, gqa_group, head_dim)
    logits = jnp.einsum("hgd,hsd->hgs", q_g, k_deq) * sm_scale
    logits = logits + add_mask[:gqa_group, :][None, :, :]
    probs = jax.nn.softmax(logits, axis=-1)
    return jnp.einsum("hgs,hsd->hgd", probs, v_deq).reshape(n_q_heads, head_dim)


def _pallas_tpu_kivi_u32_kernel(
    q_ref: Any,      # [8, 128] f32
    kp_ref: Any,     # [32, 128] u32
    ks_ref: Any,     # [8, 128] bf16
    kz_ref: Any,     # [8, 128] bf16
    vp_ref: Any,     # [32, 128] u32
    vs_ref: Any,     # [8, 256] bf16
    vz_ref: Any,     # [8, 256] bf16
    mask_ref: Any,   # [8, 256] f32
    o_ref: Any,      # [8, 128] f32
    o_acc_ref: Any,  # [8, 128] f32
    m_acc_ref: Any,  # [8, 128] f32
    l_acc_ref: Any,  # [8, 128] f32
    *,
    sm_scale: float,
) -> None:
    blk_idx = pl.program_id(1)
    num_blocks = pl.num_programs(1)

    @pl.when(blk_idx == 0)
    def _init() -> None:
        o_acc_ref[...] = jnp.zeros((8, 128), dtype=jnp.float32)
        m_acc_ref[...] = jnp.full((8, 128), -1e9, dtype=jnp.float32)
        l_acc_ref[...] = jnp.zeros((8, 128), dtype=jnp.float32)

    kp = kp_ref[...]
    ks = ks_ref[...].astype(jnp.float32)
    kz = kz_ref[...].astype(jnp.float32)
    ks_32 = jnp.repeat(ks, 32, axis=0)
    kz_32 = jnp.repeat(kz, 32, axis=0)
    k_nib = jnp.concatenate(
        [((kp >> jnp.uint32(4 * j)) & jnp.uint32(0xF)).astype(jnp.float32) for j in range(8)],
        axis=0,
    )
    k_block = k_nib * ks_32 + kz_32

    vp = vp_ref[...]
    v_q = jnp.concatenate(
        [((vp >> jnp.uint32(4 * j)) & jnp.uint32(0xF)).astype(jnp.float32) for j in range(8)],
        axis=0,
    )

    q_tile = q_ref[...].astype(jnp.float32)
    s_block = jnp.matmul(q_tile, k_block.T) * sm_scale + mask_ref[...]

    m_prev_2d = m_acc_ref[...]
    l_prev_2d = l_acc_ref[...]
    s_max_2d = jnp.broadcast_to(jnp.max(s_block, axis=-1, keepdims=True), (8, 128))
    m_curr_2d = jnp.maximum(m_prev_2d, s_max_2d)
    m_curr_256 = jnp.concatenate([m_curr_2d, m_curr_2d], axis=1)

    p = jnp.exp(s_block - m_curr_256)
    alpha_2d = jnp.exp(m_prev_2d - m_curr_2d)
    p_sum_2d = jnp.broadcast_to(jnp.sum(p, axis=-1, keepdims=True), (8, 128))
    l_curr_2d = alpha_2d * l_prev_2d + p_sum_2d

    vs = vs_ref[...].astype(jnp.float32)
    vz = vz_ref[...].astype(jnp.float32)
    pv_zero = jnp.broadcast_to(jnp.sum(p * vz, axis=-1, keepdims=True), (8, 128))
    pv = jnp.matmul(p * vs, v_q) + pv_zero

    o_acc_ref[...] = o_acc_ref[...] * alpha_2d + pv
    m_acc_ref[...] = m_curr_2d
    l_acc_ref[...] = l_curr_2d

    @pl.when(blk_idx == num_blocks - 1)
    def _fin() -> None:
        o_ref[...] = o_acc_ref[...] / jnp.maximum(l_acc_ref[...], 1e-9)


def pallas_paged_kivi_tpu_u32(
    q: jax.Array,            # [H_q, D]
    k_packed_u32: jax.Array, # [H_kv, B*32, D]
    k_scale: jax.Array,      # [H_kv, B*8, D]
    k_zero: jax.Array,       # [H_kv, B*8, D]
    v_packed_u32: jax.Array, # [H_kv, B*32, D]
    v_scale: jax.Array,      # [H_kv, B*8, 256]
    v_zero: jax.Array,       # [H_kv, B*8, 256]
    add_mask: jax.Array,     # [8, B*256]
    sm_scale: float,
) -> jax.Array:
    n_q_heads, head_dim = q.shape
    n_kv_heads = k_packed_u32.shape[0]
    gqa_group = n_q_heads // n_kv_heads
    num_blocks = k_packed_u32.shape[1] // 32

    q_pad = jnp.pad(
        q.reshape(n_kv_heads, gqa_group, head_dim),
        ((0, 0), (0, 8 - gqa_group), (0, 0)),
    ).astype(jnp.float32)

    compiler_params_cls = getattr(pltpu, "CompilerParams", getattr(pltpu, "TPUCompilerParams", None))
    compiler_kwargs: dict[str, Any] = {}
    if compiler_params_cls is not None:
        compiler_kwargs["compiler_params"] = compiler_params_cls(dimension_semantics=("parallel", "arbitrary"))

    def _body(q_r, kp_r, ks_r, kz_r, vp_r, vs_r, vz_r, m_r, o_r, oa_r, ma_r, la_r):
        _pallas_tpu_kivi_u32_kernel(
            q_r, kp_r, ks_r, kz_r, vp_r, vs_r, vz_r, m_r, o_r, oa_r, ma_r, la_r, sm_scale=sm_scale
        )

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
        scratch_shapes=[
            pltpu.VMEM((8, head_dim), jnp.float32),
            pltpu.VMEM((8, head_dim), jnp.float32),
            pltpu.VMEM((8, head_dim), jnp.float32),
        ],
        **compiler_kwargs,
    )(q_pad, k_packed_u32, k_scale, k_zero, v_packed_u32, v_scale, v_zero, add_mask)
    return out_pad[:, :gqa_group, :].reshape(n_q_heads, head_dim)


def bench_fn(fn: Any, args: tuple[Any, ...], warmup: int = 5, iters: int = 30) -> tuple[jax.Array, float, float]:
    out = fn(*args)
    jax.block_until_ready(out)
    for _ in range(warmup):
        out = fn(*args)
        jax.block_until_ready(out)
    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn(*args)
        jax.block_until_ready(out)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return out, float(np.median(times_ms)), float(np.mean(times_ms))


def run_q1_tpu_check(h_q: int = 28, h_kv: int = 4, head_dim: int = 128, seq_len: int = 32768) -> dict[str, Any]:
    """Q1 on TPU JAX: INT8 symmetric vs KIVI-4bit asymmetric vs Naive per-token 4-bit at 32k."""
    rng = np.random.default_rng(101)
    k = rng.normal(0.0, 0.35, size=(h_kv, seq_len, head_dim)).astype(np.float32)
    channel_bias = rng.normal(0.0, 1.8, size=(h_kv, 1, head_dim)).astype(np.float32)
    k = k + channel_bias
    v = rng.normal(0.0, 0.45, size=(h_kv, seq_len, head_dim)).astype(np.float32)
    q = rng.normal(0.0, 0.4, size=(h_q, head_dim)).astype(np.float32)
    sm_scale = 1.0 / math.sqrt(head_dim)

    def attn_jax(q_j: jax.Array, k_j: jax.Array, v_j: jax.Array) -> jax.Array:
        gqa = h_q // h_kv
        q_g = q_j.reshape(h_kv, gqa, head_dim)
        lg = jnp.einsum("hgd,hsd->hgs", q_g, k_j) * sm_scale
        pr = jax.nn.softmax(lg, axis=-1)
        out = jnp.einsum("hgs,hsd->hgd", pr, v_j).reshape(h_q, head_dim)
        return out, pr

    q_j = jnp.asarray(q)
    k_j = jnp.asarray(k)
    v_j = jnp.asarray(v)
    out_fp32, pr_fp32 = attn_jax(q_j, k_j, v_j)
    jax.block_until_ready(out_fp32)

    ks8 = jnp.maximum(jnp.max(jnp.abs(k_j), axis=-1, keepdims=True) / 127.0, 1e-6)
    vs8 = jnp.maximum(jnp.max(jnp.abs(v_j), axis=-1, keepdims=True) / 127.0, 1e-6)
    k_i8 = jnp.clip(jnp.round(k_j / ks8), -127.0, 127.0) * ks8
    v_i8 = jnp.clip(jnp.round(v_j / vs8), -127.0, 127.0) * vs8
    out_i8, pr_i8 = attn_jax(q_j, k_i8, v_i8)

    pool = kivi4_pack_u32_tpu_seq(k, v)
    add_mask = jnp.zeros((8, pool["num_blocks"] * 256), dtype=jnp.float32)
    out_kivi4 = paged_kivi_u32_jax_ref(
        q_j,
        jnp.asarray(pool["k_packed_u32"]),
        jnp.asarray(pool["k_scale"]),
        jnp.asarray(pool["k_zero"]),
        jnp.asarray(pool["v_packed_u32"]),
        jnp.asarray(pool["v_scale"]),
        jnp.asarray(pool["v_zero"]),
        add_mask,
        sm_scale,
    )
    k_blk = k.reshape(h_kv, pool["num_blocks"] * 8, 32, head_dim)
    k_min = np.min(k_blk, axis=2, keepdims=True)
    k_sc = np.maximum((np.max(k_blk, axis=2, keepdims=True) - k_min) / 15.0, 1e-6)
    k_deq_kivi = (np.clip(np.round((k_blk - k_min) / k_sc), 0, 15) * k_sc + k_min).reshape(h_kv, seq_len, head_dim)
    v_min = np.min(v, axis=-1, keepdims=True)
    v_sc = np.maximum((np.max(v, axis=-1, keepdims=True) - v_min) / 15.0, 1e-6)
    v_deq_kivi = np.clip(np.round((v - v_min) / v_sc), 0, 15) * v_sc + v_min
    _, pr_kivi4 = attn_jax(q_j, jnp.asarray(k_deq_kivi), jnp.asarray(v_deq_kivi))

    k_tmin = jnp.min(k_j, axis=-1, keepdims=True)
    k_tsc = jnp.maximum((jnp.max(k_j, axis=-1, keepdims=True) - k_tmin) / 15.0, 1e-6)
    k_naive4 = jnp.clip(jnp.round((k_j - k_tmin) / k_tsc), 0.0, 15.0) * k_tsc + k_tmin
    out_naive4, pr_naive4 = attn_jax(q_j, k_naive4, jnp.asarray(v_deq_kivi))

    def _metrics(out_test: jax.Array, pr_test: jax.Array) -> dict[str, float]:
        o_ref = np.asarray(out_fp32)
        o_t = np.asarray(out_test)
        p_ref = np.clip(np.asarray(pr_fp32), 1e-12, 1.0)
        p_t = np.clip(np.asarray(pr_test), 1e-12, 1.0)
        kl = float(np.mean(np.sum(p_ref * np.log(p_ref / p_t), axis=-1)))
        cos = float(np.mean(np.sum(o_ref * o_t, axis=-1) / (np.linalg.norm(o_ref, axis=-1) * np.linalg.norm(o_t, axis=-1) + 1e-9)))
        rel_l2 = float(np.linalg.norm(o_ref - o_t) / (np.linalg.norm(o_ref) + 1e-9))
        return {"kl_div": kl, "out_cosine": cos, "out_rel_l2": rel_l2}

    return {
        "seq_len": seq_len,
        "int8_sym": _metrics(out_i8, pr_i8),
        "kivi_4bit": _metrics(out_kivi4, pr_kivi4),
        "naive_4bit_pertoken_k": _metrics(out_naive4, pr_naive4),
    }


def run_q2_tpu_check(h_q: int = 28, h_kv: int = 4, head_dim: int = 128, seq_lens: list[int] = [32768, 65536, 100000], top_k_pages: int = 64, page_size: int = 32) -> list[dict[str, Any]]:
    """Q2 on TPU JAX: Quest Top-k=64 vs H-CD2 (Quest + FMM monopole mean-K/mean-V) vs Exact."""
    rng = np.random.default_rng(202)
    sm_scale = 1.0 / math.sqrt(head_dim)
    gqa = h_q // h_kv
    results: list[dict[str, Any]] = []

    for s_len in seq_lens:
        n_pages = (s_len + page_size - 1) // page_size
        pad_s = n_pages * page_size
        k_np = rng.normal(0.0, 0.35, size=(h_kv, pad_s, head_dim)).astype(np.float32)
        v_np = rng.normal(0.0, 0.45, size=(h_kv, pad_s, head_dim)).astype(np.float32)
        k_np[:, s_len // 3, :] += 1.9
        v_np[:, s_len // 3, 0] += 3.5
        q_np = rng.normal(0.0, 0.35, size=(h_q, head_dim)).astype(np.float32)
        q_np[:, :] += 0.25 * k_np[:, s_len // 3, :].repeat(gqa, axis=0)

        valid_mask = (np.arange(pad_s) < s_len)
        k_j = jnp.asarray(k_np)
        v_j = jnp.asarray(v_np)
        q_g = jnp.asarray(q_np).reshape(h_kv, gqa, head_dim)
        logits_exact = jnp.einsum("hgd,hsd->hgs", q_g, k_j) * sm_scale
        logits_exact = jnp.where(jnp.asarray(valid_mask)[None, None, :], logits_exact, -1e9)
        lse_exact = jax.nn.logsumexp(logits_exact, axis=-1, keepdims=True)
        pr_exact = jnp.exp(logits_exact - lse_exact)
        out_exact = jnp.einsum("hgs,hsd->hgd", pr_exact, v_j).reshape(h_q, head_dim)

        k_pages = k_np.reshape(h_kv, n_pages, page_size, head_dim)
        v_pages = v_np.reshape(h_kv, n_pages, page_size, head_dim)
        p_min = np.min(k_pages, axis=2)
        p_max = np.max(k_pages, axis=2)
        p_mean_k = np.mean(k_pages, axis=2)
        p_mean_v = np.mean(v_pages, axis=2)

        q_g_np = q_np.reshape(h_kv, gqa, head_dim)
        upper = np.maximum(q_g_np[:, :, None, :] * p_min[:, None, :, :], q_g_np[:, :, None, :] * p_max[:, None, :, :])
        page_scores = np.max(np.sum(upper, axis=-1), axis=1)
        page_valid = np.array([p * page_size < s_len for p in range(n_pages)])
        page_scores[:, ~page_valid] = -1e9

        k_sel = min(top_k_pages, int(np.sum(page_valid)))
        top_idx = np.argpartition(-page_scores, k_sel - 1, axis=1)[:, :k_sel]

        near_mask = np.zeros((h_kv, n_pages), dtype=bool)
        for h in range(h_kv):
            near_mask[h, top_idx[h]] = True
        near_tok_mask = np.repeat(near_mask, page_size, axis=1) & valid_mask[None, :]
        far_page_mask = (~near_mask) & page_valid[None, :]

        logits_quest = jnp.where(jnp.asarray(near_tok_mask)[:, None, :], logits_exact, -1e9)
        pr_quest = jax.nn.softmax(logits_quest, axis=-1)
        out_quest = jnp.einsum("hgs,hsd->hgd", pr_quest, v_j).reshape(h_q, head_dim)

        far_logits = jnp.einsum("hgd,hpd->hgp", q_g, jnp.asarray(p_mean_k)) * sm_scale
        far_logits = far_logits + jnp.log(float(page_size))
        far_logits = jnp.where(jnp.asarray(far_page_mask)[:, None, :], far_logits, -1e9)

        comb_logits = jnp.concatenate([logits_quest, far_logits], axis=-1)
        comb_probs = jax.nn.softmax(comb_logits, axis=-1)
        p_near = comb_probs[:, :, :pad_s]
        p_far = comb_probs[:, :, pad_s:]
        out_hcd2 = (
            jnp.einsum("hgs,hsd->hgd", p_near, v_j)
            + jnp.einsum("hgp,hpd->hgd", p_far, jnp.asarray(p_mean_v))
        ).reshape(h_q, head_dim)

        o_ex = np.asarray(out_exact)
        o_q = np.asarray(out_quest)
        o_h = np.asarray(out_hcd2)

        def _cos(a: np.ndarray, b: np.ndarray) -> float:
            return float(np.mean(np.sum(a * b, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9)))

        def _rel(a: np.ndarray, b: np.ndarray) -> float:
            return float(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-9))

        results.append({
            "seq_len": int(s_len),
            "top_k_pages": int(k_sel),
            "quest_out_cosine": _cos(o_ex, o_q),
            "quest_out_rel_l2": _rel(o_ex, o_q),
            "hcd2_out_cosine": _cos(o_ex, o_h),
            "hcd2_out_rel_l2": _rel(o_ex, o_h),
        })
    return results


def main() -> None:
    devices = jax.devices()
    print(f"JAX={jax.__version__} devices={devices}")
    assert devices[0].platform == "tpu", f"Expected TPU device, got {devices}"
    device_kind = getattr(devices[0], "device_kind", str(devices[0]))

    h_q, h_kv, head_dim = 28, 4, 128
    sm_scale = 1.0 / math.sqrt(head_dim)
    seq_lens = [8192, 32768, 65536, 100000]
    rng = np.random.default_rng(42)

    sweep_results: list[dict[str, Any]] = []
    pallas_compiled = False
    pallas_error: str | None = None
    xprof_info: dict[str, Any] = {}
    sharding_info: dict[str, Any] = {}

    for s_len in seq_lens:
        k_np = rng.normal(0.0, 0.4, size=(h_kv, s_len, head_dim)).astype(np.float32)
        v_np = rng.normal(0.0, 0.4, size=(h_kv, s_len, head_dim)).astype(np.float32)
        q_np = rng.normal(0.0, 0.5, size=(h_q, head_dim)).astype(np.float32)

        pool = kivi4_pack_u32_tpu_seq(k_np, v_np)
        n_blk = pool["num_blocks"]
        pad_s = n_blk * 256

        k_bf16_np = np.pad(k_np, ((0, 0), (0, pad_s - s_len), (0, 0)))
        v_bf16_np = np.pad(v_np, ((0, 0), (0, pad_s - s_len), (0, 0)))
        valid_1d = (np.arange(pad_s) < s_len).astype(np.float32)
        mask_1d = np.where(valid_1d > 0.5, 0.0, -1e9).astype(np.float32)
        add_mask_np = np.broadcast_to(mask_1d[None, :], (8, pad_s)).copy()

        q_j = jax.device_put(jnp.asarray(q_np, dtype=jnp.float32))
        k_bf16_j = jax.device_put(jnp.asarray(k_bf16_np, dtype=jnp.bfloat16))
        v_bf16_j = jax.device_put(jnp.asarray(v_bf16_np, dtype=jnp.bfloat16))
        kp_j = jax.device_put(jnp.asarray(pool["k_packed_u32"], dtype=jnp.uint32))
        ks_j = jax.device_put(jnp.asarray(pool["k_scale"], dtype=jnp.bfloat16))
        kz_j = jax.device_put(jnp.asarray(pool["k_zero"], dtype=jnp.bfloat16))
        vp_j = jax.device_put(jnp.asarray(pool["v_packed_u32"], dtype=jnp.uint32))
        vs_j = jax.device_put(jnp.asarray(pool["v_scale"], dtype=jnp.bfloat16))
        vz_j = jax.device_put(jnp.asarray(pool["v_zero"], dtype=jnp.bfloat16))
        mask_j = jax.device_put(jnp.asarray(add_mask_np, dtype=jnp.float32))

        jit_dense = jax.jit(lambda qq, kk, vv, mm: dense_bf16_jax_ref(qq, kk, vv, mm, sm_scale))
        jit_kivi_ref = jax.jit(
            lambda qq, kp, ks, kz, vp, vs, vz, mm: paged_kivi_u32_jax_ref(qq, kp, ks, kz, vp, vs, vz, mm, sm_scale)
        )

        out_dense, dense_med_ms, dense_mean_ms = bench_fn(jit_dense, (q_j, k_bf16_j, v_bf16_j, mask_j))
        out_ref, ref_med_ms, ref_mean_ms = bench_fn(jit_kivi_ref, (q_j, kp_j, ks_j, kz_j, vp_j, vs_j, vz_j, mask_j))

        bf16_bytes = int(2 * h_kv * s_len * head_dim * 2)
        kivi_bytes = int(
            pool["k_packed_u32"].nbytes
            + pool["v_packed_u32"].nbytes
            + (pool["k_scale"].size + pool["k_zero"].size + pool["v_scale"].size + pool["v_zero"].size) * 2
        )
        bf16_mb = bf16_bytes / (1024.0 * 1024.0)
        kivi_mb = kivi_bytes / (1024.0 * 1024.0)
        comp_ratio = bf16_bytes / kivi_bytes

        row: dict[str, Any] = {
            "seq_len": int(s_len),
            "num_blocks_256": int(n_blk),
            "bf16_mb": bf16_mb,
            "kivi_mb": kivi_mb,
            "compression_ratio": float(comp_ratio),
            "dense_bf16_median_ms": dense_med_ms,
            "dense_bf16_eff_gbps": float((bf16_bytes / 1e9) / (dense_med_ms / 1e3)),
            "kivi_jax_ref_median_ms": ref_med_ms,
            "kivi_jax_ref_eff_gbps": float((kivi_bytes / 1e9) / (ref_med_ms / 1e3)),
            "pallas_compiled": False,
        }

        try:
            jit_pallas = jax.jit(
                lambda qq, kp, ks, kz, vp, vs, vz, mm: pallas_paged_kivi_tpu_u32(
                    qq, kp, ks, kz, vp, vs, vz, mm, sm_scale=sm_scale
                )
            )
            out_pal, pal_med_ms, pal_mean_ms = bench_fn(jit_pallas, (q_j, kp_j, ks_j, kz_j, vp_j, vs_j, vz_j, mask_j))
            pallas_compiled = True

            o_d = np.asarray(out_dense)
            o_r = np.asarray(out_ref)
            o_p = np.asarray(out_pal)
            max_diff_ref = float(np.max(np.abs(o_p - o_r)))
            mean_err_dense = float(np.mean(np.abs(o_p - o_d)))
            cos_dense = float(
                np.mean(np.sum(o_p * o_d, axis=-1) / (np.linalg.norm(o_p, axis=-1) * np.linalg.norm(o_d, axis=-1) + 1e-9))
            )

            row.update({
                "pallas_compiled": True,
                "pallas_median_ms": pal_med_ms,
                "pallas_mean_ms": pal_mean_ms,
                "pallas_eff_gbps": float((kivi_bytes / 1e9) / (pal_med_ms / 1e3)),
                "pallas_vs_dense_speedup": float(dense_med_ms / pal_med_ms),
                "pallas_vs_jax_ref_speedup": float(ref_med_ms / pal_med_ms),
                "max_abs_diff_vs_jax_ref": max_diff_ref,
                "mean_abs_err_vs_bf16": mean_err_dense,
                "cosine_sim_vs_bf16": cos_dense,
            })

            if s_len == 65536:
                xprof_dir = "/tmp/xprof_stratakv"
                os.makedirs(xprof_dir, exist_ok=True)
                jax.profiler.start_trace(xprof_dir)
                for _ in range(10):
                    o_tr = jit_pallas(q_j, kp_j, ks_j, kz_j, vp_j, vs_j, vz_j, mask_j)
                    jax.block_until_ready(o_tr)
                jax.profiler.stop_trace()
                trace_files = sorted(glob.glob(os.path.join(xprof_dir, "**", "*"), recursive=True))
                trace_files = [f for f in trace_files if os.path.isfile(f)]
                xprof_info = {
                    "trace_dir": xprof_dir,
                    "num_files": len(trace_files),
                    "total_bytes": int(sum(os.path.getsize(f) for f in trace_files)),
                    "sample_files": [os.path.basename(f) for f in trace_files[:5]],
                }

                n_mesh = min(len(devices), h_kv)
                while h_kv % n_mesh != 0 and n_mesh > 1:
                    n_mesh -= 1
                mesh = Mesh(np.array(devices[:n_mesh]), axis_names=("kv_head",))
                with mesh:
                    sharded_fn = jax.jit(
                        lambda qq, kp, ks, kz, vp, vs, vz, mm: pallas_paged_kivi_tpu_u32(
                            qq, kp, ks, kz, vp, vs, vz, mm, sm_scale=sm_scale
                        ),
                        in_shardings=(
                            NamedSharding(mesh, P(None, None)),
                            NamedSharding(mesh, P("kv_head", None, None)),
                            NamedSharding(mesh, P("kv_head", None, None)),
                            NamedSharding(mesh, P("kv_head", None, None)),
                            NamedSharding(mesh, P("kv_head", None, None)),
                            NamedSharding(mesh, P("kv_head", None, None)),
                            NamedSharding(mesh, P("kv_head", None, None)),
                            NamedSharding(mesh, P(None, None)),
                        ),
                        out_shardings=NamedSharding(mesh, P(None, None)),
                    )
                    _, sh_med_ms, _ = bench_fn(sharded_fn, (q_j, kp_j, ks_j, kz_j, vp_j, vs_j, vz_j, mask_j), warmup=3, iters=15)
                sharding_info = {
                    "total_tpu_chips": len(devices),
                    "mesh_chips_used": int(n_mesh),
                    "seq_len": int(s_len),
                    "sharded_median_ms": sh_med_ms,
                }
        except Exception as exc:
            pallas_error = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            row["pallas_error"] = str(exc)
            print(f"[PALLAS ERROR @ S={s_len}]\n{pallas_error}")

        print(f"[S={s_len}] {json.dumps(row)}")
        sweep_results.append(row)

    q1_res = run_q1_tpu_check(h_q=h_q, h_kv=h_kv, head_dim=head_dim, seq_len=32768)
    q2_res = run_q2_tpu_check(h_q=h_q, h_kv=h_kv, head_dim=head_dim, seq_lens=[32768, 65536, 100000])

    payload = {
        "experiment": "EXP-010",
        "jax_version": jax.__version__,
        "device_kind": device_kind,
        "device_count": len(devices),
        "pallas_compiled": pallas_compiled,
        "pallas_error_traceback": pallas_error,
        "sweep": sweep_results,
        "xprof": xprof_info,
        "named_sharding": sharding_info,
        "q1_tpu_check": q1_res,
        "q2_tpu_check": q2_res,
    }
    print("=== STRATAKV_TPU_JSON_START ===")
    print(json.dumps(payload, indent=2))
    print("=== STRATAKV_TPU_JSON_END ===")


if __name__ == "__main__":
    main()
