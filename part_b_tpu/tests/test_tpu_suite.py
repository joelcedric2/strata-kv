"""Local unit tests for StrataKV Part B (Google Colab TPU Suite)."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import numpy as np

from stratakv_tpu import (
    fmm_far_field_monopole_np,
    kivi4_dequantize_keys_np,
    kivi4_dequantize_values_np,
    kivi4_pack_page_np,
    paged_kivi_attention_np_ref,
    quest_select_pages_np,
    score_multi_needle,
    sliding_window_perplexity_from_nll,
    tpu_roofline_summary,
)
from stratakv_tpu.pallas_paged_kivi import (
    TPU_V5E_CHIP,
    kivi4_pack_u32_tpu,
    paged_kivi_u32_np_ref,
)
from stratakv_tpu.quality_eval import build_multi_needle_prompt, compute_rouge_l_f1, compute_token_f1

PART_B_DIR = Path(__file__).resolve().parents[1]


def test_kivi4_pack_unpack_and_paged_attention_parity() -> None:
    rng = np.random.default_rng(123)
    num_pages, n_kv_heads, page_size, head_dim, group_size = 8, 2, 32, 64, 32
    k_raw = rng.normal(0.0, 0.5, size=(num_pages, n_kv_heads, page_size, head_dim)).astype(np.float32)
    v_raw = rng.normal(0.0, 0.5, size=(num_pages, n_kv_heads, page_size, head_dim)).astype(np.float32)
    packed = kivi4_pack_page_np(k_raw, v_raw, group_size=group_size)
    k_deq = kivi4_dequantize_keys_np(packed)
    v_deq = kivi4_dequantize_values_np(packed)
    assert k_deq.shape == k_raw.shape and v_deq.shape == v_raw.shape
    assert float(np.mean(np.abs(k_deq - k_raw))) < 0.15
    assert float(np.mean(np.abs(v_deq - v_raw))) < 0.15
    assert ((k_raw.size + v_raw.size) * 2) / packed.storage_bytes() > 2.8
    q = rng.normal(0.0, 0.5, size=(2, 6, head_dim)).astype(np.float32)
    out = paged_kivi_attention_np_ref(q, packed, np.array([[3, 1, 5, 0], [7, 2, 6, 4]], dtype=np.int32), np.array([100, 128], dtype=np.int32))
    assert out.shape == (2, 6, head_dim) and np.all(np.isfinite(out))


def test_mosaic_tpu_u32_packing_and_linear_identity() -> None:
    rng = np.random.default_rng(42)
    n_kv_heads, seq_len, head_dim, n_q_heads = 4, 600, 128, 28
    k_seq = rng.normal(0.0, 0.4, size=(n_kv_heads, seq_len, head_dim)).astype(np.float32)
    v_seq = rng.normal(0.0, 0.4, size=(n_kv_heads, seq_len, head_dim)).astype(np.float32)
    q = rng.normal(0.0, 0.4, size=(n_q_heads, head_dim)).astype(np.float32)
    pool = kivi4_pack_u32_tpu(k_seq, v_seq)
    assert pool.k_packed_u32.shape == (4, pool.num_blocks * 32, 128)
    assert pool.k_scale_f32.shape == (4, pool.num_blocks * 8, 128)
    assert pool.v_scale_f32.shape == (4, pool.num_blocks * 8, 256)
    assert (2 * seq_len * n_kv_heads * head_dim * 2) / pool.storage_bytes_bf16_meta() > 2.1
    out_u32 = paged_kivi_u32_np_ref(q, pool)
    gqa = n_q_heads // n_kv_heads
    scale = 1.0 / math.sqrt(head_dim)
    out_fp32 = np.zeros_like(out_u32)
    for h_q in range(n_q_heads):
        h_kv = h_q // gqa
        lg = (k_seq[h_kv] @ q[h_q]) * scale; lg -= np.max(lg)
        pr = np.exp(lg); pr /= np.sum(pr)
        out_fp32[h_q] = pr @ v_seq[h_kv]
    assert float(np.mean(np.abs(out_u32 - out_fp32))) < 0.02


def test_q1_q2_quality_metrics_and_fmm() -> None:
    ppl = sliding_window_perplexity_from_nll([1.0, 1.0, 1.0])
    assert abs(ppl - np.e) < 1e-6
    sample = build_multi_needle_prompt(total_tokens_approx=2000, num_needles=4, seed=9)
    assert len(sample.needles) == 4
    res_good = score_multi_needle(" ".join(f"{lbl}: {code}" for lbl, code in sample.needles), sample.needles)
    assert res_good["all_pass"] is True and res_good["recall"] == 1.0
    assert compute_rouge_l_f1("the quick brown fox", "the quick brown fox") == 1.0
    assert compute_token_f1("cat dog", "dog mouse") == 0.5
    rng = np.random.default_rng(7)
    k_pages = rng.normal(0.0, 0.3, size=(64, 32, 64)).astype(np.float32)
    v_pages = rng.normal(0.0, 0.3, size=(64, 32, 64)).astype(np.float32)
    q = rng.normal(0.0, 0.3, size=(64,)).astype(np.float32)
    assert len(quest_select_pages_np(q, np.min(k_pages, axis=1), np.max(k_pages, axis=1), top_k=8)) == 8
    fmm_out, stats = fmm_far_field_monopole_np(q, k_pages, v_pages, top_k=8)
    assert fmm_out.shape == (64,) and abs((stats["near_mass"] + stats["far_mass"]) - 1.0) < 1e-5


def test_tpu_roofline_and_notebooks_and_ast_valid() -> None:
    roof = tpu_roofline_summary(TPU_V5E_CHIP, seq_len=100000, num_layers=28, num_kv_heads=4)
    assert roof["kv_bw_speedup"] > 2.8 and roof["tpot_kivi4_ms"] < roof["tpot_fp16_ms"]
    for py_path in (PART_B_DIR / "src" / "stratakv_tpu").glob("*.py"):
        ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    nbs = sorted((PART_B_DIR / "notebooks").glob("*.ipynb"))
    assert len(nbs) == 2
    for nb_path in nbs:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4 and len(nb["cells"]) >= 4
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        assert len(code_cells) >= 2 and all("".join(c["source"]).strip() for c in code_cells)
