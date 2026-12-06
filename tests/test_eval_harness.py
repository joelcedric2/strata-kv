"""Fast unit tests for StrataKV roofline equations and NIAH prompt/scorer."""

from __future__ import annotations

import math
import pytest

from stratakv.eval.niah import (
    generate_niah_prompt,
    make_passkey,
    normalize_niah_prediction,
    score_niah,
)
from stratakv.eval.roofline import (
    DELL_GTX_1050_TI,
    QWEN25_3B_FP16,
    QWEN25_7B_FP16,
    achieved_bw_utilization,
    check_pcie_compute_overlap,
    decode_roofline,
    kv_bytes_per_token,
    total_kv_bytes,
)


def test_kv_bytes_per_token_matches_distilled_principles() -> None:
    # Qwen2.5-7B: L=28, H_kv=4, d_head=128, FP16 -> 56 KiB/token (57,344 B)
    bpt_7b = kv_bytes_per_token(
        QWEN25_7B_FP16.num_layers,
        QWEN25_7B_FP16.num_kv_heads,
        QWEN25_7B_FP16.head_dim,
        bytes_per_elem=2.0,
    )
    assert bpt_7b == 57_344.0
    assert total_kv_bytes(100_000, 28, 4, 128, 2.0) == 5_734_400_000.0

    # Qwen2.5-3B: L=36, H_kv=2, d_head=128, FP16 -> 36 KiB/token (36,864 B)
    bpt_3b = kv_bytes_per_token(
        QWEN25_3B_FP16.num_layers,
        QWEN25_3B_FP16.num_kv_heads,
        QWEN25_3B_FP16.head_dim,
        bytes_per_elem=2.0,
    )
    assert bpt_3b == 36_864.0
    assert total_kv_bytes(100_000, 36, 2, 128, 2.0) == 3_686_400_000.0


def test_kv_bytes_per_token_with_metadata_and_validation() -> None:
    bpt_4bit = kv_bytes_per_token(28, 2, 128, bytes_per_elem=0.5, metadata_bytes_per_token=896.0)
    assert bpt_4bit == 2 * 28 * 2 * 128 * 0.5 + 896.0

    with pytest.raises(ValueError):
        kv_bytes_per_token(0, 2, 128, 2.0)
    with pytest.raises(ValueError):
        total_kv_bytes(-1, 28, 2, 128, 2.0)


def test_decode_roofline_vram_vs_pcie_bottleneck() -> None:
    # 3.0 GB weights + 0.5 GB active KV at 112 GB/s => 3.5 / 112 s/tok = 31.25 ms -> 32 tok/s
    res = decode_roofline(
        weight_bytes=3.0e9,
        active_kv_bytes=0.5e9,
        vram_bw_bytes_per_s=DELL_GTX_1050_TI.vram_bw_bytes_per_s,
    )
    assert res.bottleneck == "vram_bw"
    assert math.isclose(res.tpot_min_s, 3.5 / 112.0, rel_tol=1e-9)
    assert math.isclose(res.max_tok_per_s, 32.0, rel_tol=1e-9)

    # Exposed PCIe stall dominates when pcie_exposed_s > tpot_vram_s
    stalled = decode_roofline(
        weight_bytes=3.0e9,
        active_kv_bytes=0.5e9,
        vram_bw_bytes_per_s=112.0e9,
        pcie_exposed_s=0.05,
    )
    assert stalled.bottleneck == "pcie_stall"
    assert math.isclose(stalled.max_tok_per_s, 20.0, rel_tol=1e-9)


def test_check_pcie_compute_overlap() -> None:
    # 12 MB @ 12 GB/s = 1.0 ms; compute = 1.5 ms -> hides cleanly
    ok = check_pcie_compute_overlap(
        pcie_bytes_next_layer=12.0e6,
        pcie_bw_bytes_per_s=DELL_GTX_1050_TI.pcie_bw_bytes_per_s,
        layer_compute_s=0.0015,
    )
    assert ok.can_hide is True
    assert ok.exposed_stall_s == 0.0
    assert math.isclose(ok.t_pcie_s, 0.001, rel_tol=1e-9)

    # 24 MB @ 12 GB/s = 2.0 ms > 1.5 ms -> 0.5 ms exposed stall
    stall = check_pcie_compute_overlap(
        pcie_bytes_next_layer=24.0e6,
        pcie_bw_bytes_per_s=12.0e9,
        layer_compute_s=0.0015,
    )
    assert stall.can_hide is False
    assert math.isclose(stall.exposed_stall_s, 0.0005, rel_tol=1e-9)


def test_achieved_bw_utilization() -> None:
    pct = achieved_bw_utilization(
        achieved_tok_per_s=16.0,
        weight_bytes=3.0e9,
        active_kv_bytes=0.5e9,
        vram_bw_bytes_per_s=112.0e9,
    )
    assert math.isclose(pct, 50.0, rel_tol=1e-9)


class _DummyWordTokenizer:
    """Fast deterministic word-level tokenizer for unit testing."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [idx for idx, _ in enumerate(text.split())]


@pytest.mark.parametrize("target_tokens", [2048, 8192, 100_000])
def test_niah_prompt_scales_and_is_deterministic(target_tokens: int) -> None:
    tok = _DummyWordTokenizer()
    s1 = generate_niah_prompt(target_tokens=target_tokens, needle_depth=0.5, seed=7, tokenizer=tok)
    s2 = generate_niah_prompt(target_tokens=target_tokens, needle_depth=0.5, seed=7, tokenizer=tok)

    assert s1 == s2
    assert s1.passkey == make_passkey(7, target_tokens, 0.5)
    assert s1.prompt.count(s1.passkey) == 1
    assert abs(s1.actual_tokens - target_tokens) <= 16
    assert 0.40 <= s1.needle_char_ratio <= 0.60


def test_niah_needle_depth_ordering() -> None:
    early = generate_niah_prompt(target_tokens=2048, needle_depth=0.1, seed=1)
    late = generate_niah_prompt(target_tokens=2048, needle_depth=0.9, seed=1)
    assert early.needle_char_ratio < 0.20
    assert late.needle_char_ratio > 0.80


def test_niah_scorer() -> None:
    assert normalize_niah_prediction('  "4829173". \n') == "4829173"

    exact = score_niah("4829173.", "4829173")
    assert exact.exact_match is True
    assert exact.contains_match is True

    chatty = score_niah("The secret passkey is 4829173.", "4829173")
    assert chatty.exact_match is False
    assert chatty.contains_match is True

    substring_trap = score_niah("948291730", "4829173")
    assert substring_trap.exact_match is False
    assert substring_trap.contains_match is False
