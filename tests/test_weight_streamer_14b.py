"""Phase 7 tests: page_size=64/pin_memory=False KV + Qwen2.5-14B-Instruct tiered 8k NIAH & 100k VRAM."""

from __future__ import annotations

import gc
from pathlib import Path

import psutil
import pytest
import torch
from transformers import Qwen2Config

from stratakv.cache import (
    StrataKVCache,
    compression_ratio_vs_fp16,
    dequantize_keys_pages,
    dequantize_values_pages,
    load_qwen_tiered_4bit,
    patch_qwen2_tiled_sdpa,
    quantize_keys_pages,
    quantize_values_pages,
)
from stratakv.eval.niah import generate_niah_prompt, score_niah

LIVE_14B_PATH = Path("/home/cedricjoel2/strata-kv/models/Qwen2.5-14B-Instruct")


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU.")
def test_page64_kivi4bit_no_pin_and_lru_no_truncation_cuda() -> None:
    """Verify page_size=64/group_size=32/pin_memory=False + assemble_sparse_kv handles miss > budget."""
    _cleanup_cuda()
    torch.manual_seed(17)
    device = torch.device("cuda:0")

    # 1. Quantizer roundtrip with page_size=64, group_size=32 (num_groups=2), H_kv=8
    assert compression_ratio_vs_fp16(4, page_size=64, head_dim=128, group_size=32) >= 3.0
    k = torch.randn(1, 8, 256, 128, device=device, dtype=torch.float16)
    v = torch.randn(1, 8, 256, 128, device=device, dtype=torch.float16)
    kb = quantize_keys_pages(k, bits=4, page_size=64, group_size=32)
    vb = quantize_values_pages(v, bits=4, page_size=64, group_size=32)
    assert kb.packed.shape == (4, 1, 8, 2, 16, 128)
    assert kb.scale is not None and kb.scale.shape == (4, 1, 8, 2, 1, 128)
    k_rec = dequantize_keys_pages(kb)
    v_rec = dequantize_values_pages(vb)
    assert k_rec.shape == k.shape and v_rec.shape == v.shape
    assert (k - k_rec).abs().mean().item() < 0.2
    assert (v - v_rec).abs().mean().item() < 0.2

    # 2. StrataKVCache with H_kv=8, L=48, page_size=64, pin_memory=False, LRU budget < top_k_pages
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=1024,
        intermediate_size=2048,
        num_hidden_layers=48,
        num_attention_heads=8,
        num_key_value_heads=8,
        max_position_embeddings=4096,
    )
    cache = StrataKVCache(
        mode="kivi_4bit",
        page_size=64,
        group_size=32,
        sink_tokens=16,
        local_window_tokens=512,
        residual_tokens=128,
        pin_memory=False,
        enable_async_prefetch=False,
        config=cfg,
        decode_policy="quest_lru",
        top_k_pages=32,
        dense_layers=0,
        early_layer_count=12,
        early_layer_top_k=32,
    )
    assert cache.lru_max_bytes == 128 * 1024 * 1024

    # Prefill 2688 tokens -> 32 offloaded pages on layer 0 (all pages have pin_memory=False)
    k_in = torch.randn(1, 8, 2688, 128, device=device, dtype=torch.float16)
    v_in = torch.randn(1, 8, 2688, 128, device=device, dtype=torch.float16)
    state0 = cache.allocator.ensure_layer(0)
    state0.append(k_in, v_in)
    assert state0.slabs["main"].pin_memory is False
    assert state0.slabs["main"].k_packed is not None and not state0.slabs["main"].k_packed.is_pinned()

    q = torch.randn(1, 8, 1, 128, device=device, dtype=torch.float16)
    k_step = torch.randn(1, 8, 1, 128, device=device, dtype=torch.float16)
    v_step = torch.randn(1, 8, 1, 128, device=device, dtype=torch.float16)
    tiles, _ = cache.prepare_sparse_decode(0, q, k_step, v_step, num_kv_groups=1, scaling=1.0 / (128**0.5))
    assert cache.lru is not None
    # 512 slots across 48 layers -> budget ~10-11/layer, yet top_k_pages=32 must NOT truncate miss pages!
    budget0 = cache.lru.layer_budgets[0]
    assert budget0 <= 12
    expected_tokens = (
        state0.sink_k.shape[-2]
        + min(32, state0.candidate_page_count) * 64
        + state0.local_k.shape[-2]
        + state0.res_k.shape[-2]
    )
    assert tiles[0][0].shape[-2] == expected_tokens

    cache.reset()
    del cache, k, v, k_in, v_in, q, k_step, v_step
    _cleanup_cuda()


@pytest.mark.skipif(
    not (torch.cuda.is_available() and LIVE_14B_PATH.exists()),
    reason="Requires live Qwen2.5-14B-Instruct weights and CUDA GPU on dell.",
)
def test_live_qwen25_14b_tiered_8k_niah_and_100k_vram_cuda() -> None:
    _cleanup_cuda()
    device = torch.device("cuda:0")
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)

    model, tokenizer, streamer = load_qwen_tiered_4bit(
        LIVE_14B_PATH,
        num_resident_layers="auto",
        use_yarn=True,
        reserve_vram_mib=1550.0,
        device=device,
    )
    load_vram_gib = torch.cuda.memory_allocated(device) / (1024.0**3)
    peak_load_vram_gib = torch.cuda.max_memory_allocated(device) / (1024.0**3)
    host_rss_gib = psutil.Process().memory_info().rss / (1024.0**3)

    assert load_vram_gib < 2.6, f"14B tiered load VRAM {load_vram_gib:.3f} GiB >= 2.6 GiB"
    assert peak_load_vram_gib < 2.6, f"14B tiered peak load VRAM {peak_load_vram_gib:.3f} GiB >= 2.6 GiB"
    assert host_rss_gib < 9.0, f"14B Host RSS {host_rss_gib:.3f} GiB >= 9.0 GiB"
    assert streamer.resident_layers >= 10 and streamer.offloaded_layers >= 34

    try:
        # 1. Live 8k NIAH exact match on Qwen2.5-14B-Instruct
        sample = generate_niah_prompt(target_tokens=8192, needle_depth=0.5, seed=42, tokenizer=tokenizer)
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": sample.prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        input_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)

        cache = StrataKVCache(
            mode="kivi_4bit",
            page_size=64,
            sink_tokens=16,
            residual_tokens=128,
            local_window_tokens=512,
            group_size=32,
            pin_memory=False,
            enable_async_prefetch=True,
            config=model.config,
            decode_policy="quest_lru",
            top_k_pages=32,
            dense_layers=0,
            early_layer_count=12,
            early_layer_top_k=64,
        )
        assert cache.lru_max_bytes == 128 * 1024 * 1024

        streamer.reset_telemetry()
        with patch_qwen2_tiled_sdpa(model, tile_size=1024), torch.inference_mode():
            for s in range(0, input_ids.shape[1], 512):
                out = model.model(input_ids=input_ids[:, s : s + 512], past_key_values=cache, use_cache=True)
            tok = model.lm_head(out.last_hidden_state[:, -1:, :]).squeeze(1).argmax(dim=-1, keepdim=True)
            del out
            ans_ids = [int(tok.item())]
            for _ in range(16):
                st = model(input_ids=tok, past_key_values=cache, use_cache=True, logits_to_keep=1)
                tok = st.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                ans_ids.append(int(tok.item()))
            del st

        pred = tokenizer.decode(ans_ids, skip_special_tokens=True)
        assert score_niah(pred, sample.passkey).contains_match, (
            f"14B NIAH mismatch: expected {sample.passkey}, got {pred!r}"
        )
        assert streamer.weight_pcie_h2d_bytes > 0

        cache.reset()
        del cache, input_ids
        _cleanup_cuda()

        # 2. Synthetic 100k context peak VRAM check (<= 3.65 GiB)
        torch.cuda.reset_peak_memory_stats(device)
        cache_100k = StrataKVCache(
            mode="kivi_4bit",
            page_size=64,
            sink_tokens=16,
            residual_tokens=128,
            local_window_tokens=512,
            group_size=32,
            pin_memory=False,
            enable_async_prefetch=True,
            config=model.config,
            decode_policy="quest_lru",
            top_k_pages=32,
            dense_layers=0,
            early_layer_count=12,
            early_layer_top_k=64,
        )
        k_blk = torch.randn(1, 8, 10000, 128, device=device, dtype=torch.float16)
        v_blk = torch.randn(1, 8, 10000, 128, device=device, dtype=torch.float16)
        for l_idx in range(model.config.num_hidden_layers):
            layer = cache_100k.allocator.ensure_layer(l_idx)
            for _ in range(10):
                layer.append(k_blk, v_blk)
        del k_blk, v_blk
        _cleanup_cuda()

        with patch_qwen2_tiled_sdpa(model, tile_size=1024), torch.inference_mode():
            step_tok = torch.tensor([[100]], device=device)
            for _ in range(3):
                st = model(input_ids=step_tok, past_key_values=cache_100k, use_cache=True, logits_to_keep=1)
                assert torch.isfinite(st.logits).all()
            del st

        peak_100k_gib = torch.cuda.max_memory_allocated(device) / (1024.0**3)
        assert peak_100k_gib <= 3.65, f"14B 100k peak VRAM {peak_100k_gib:.3f} GiB > 3.65 GiB!"
        cache_100k.reset()
        del cache_100k
    finally:
        streamer.detach()
        del model, streamer
        _cleanup_cuda()
