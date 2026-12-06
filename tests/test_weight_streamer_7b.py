"""Milestone 6 tests: StrataWeightStreamer + Qwen2.5-7B-Instruct 4-bit tiered streaming + 100k KV."""

from __future__ import annotations

import gc
from pathlib import Path

import bitsandbytes as bnb
import psutil
import pytest
import torch
import torch.nn as nn
from transformers import Qwen2Config, Qwen2ForCausalLM

from stratakv.cache import (
    StrataKVCache,
    StrataWeightStreamer,
    load_qwen_tiered_4bit,
    patch_qwen2_tiled_sdpa,
)
from stratakv.eval.niah import generate_niah_prompt, score_niah

LIVE_7B_PATH = Path("/home/cedricjoel2/strata-kv/models/Qwen2.5-7B-Instruct")


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _quantize_tiny_model_4bit(model: Qwen2ForCausalLM, device: torch.device) -> Qwen2ForCausalLM:
    model = model.to(dtype=torch.float16)
    for layer in model.model.layers:
        for parent_name, proj_name in [
            ("self_attn", "q_proj"),
            ("self_attn", "k_proj"),
            ("self_attn", "v_proj"),
            ("self_attn", "o_proj"),
            ("mlp", "gate_proj"),
            ("mlp", "up_proj"),
            ("mlp", "down_proj"),
        ]:
            parent = getattr(layer, parent_name)
            orig: nn.Linear = getattr(parent, proj_name)
            lin4 = bnb.nn.Linear4bit(
                orig.in_features,
                orig.out_features,
                bias=orig.bias is not None,
                compute_dtype=torch.float16,
                quant_type="nf4",
                compress_statistics=True,
            )
            lin4.weight = bnb.nn.Params4bit(
                orig.weight.detach().clone().contiguous(),
                requires_grad=False,
                quant_type="nf4",
                compress_statistics=True,
            )
            if orig.bias is not None:
                lin4.bias = nn.Parameter(orig.bias.detach().clone().contiguous(), requires_grad=False)
            setattr(parent, proj_name, lin4)
    return model.to(device).eval()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU.")
def test_weight_streamer_bit_exact_cuda() -> None:
    _cleanup_cuda()
    torch.manual_seed(7)
    device = torch.device("cuda:0")
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1024,
    )
    model = _quantize_tiny_model_4bit(Qwen2ForCausalLM(cfg), device)
    input_ids = torch.randint(0, cfg.vocab_size, (1, 16), device=device, dtype=torch.long)

    with torch.inference_mode():
        y_ref = model(input_ids=input_ids, use_cache=False).logits.clone()

    model.model.embed_tokens = model.model.embed_tokens.cpu()
    streamer = StrataWeightStreamer(model, num_resident_layers=1, device=device).attach()
    assert streamer.resident_layers == 1
    assert streamer.offloaded_layers == 3
    assert streamer.pinned_weight_mib > 0.0
    assert streamer.staging_vram_mib > 0.0

    try:
        with torch.inference_mode():
            for _ in range(3):
                streamer.reset_telemetry()
                y_stream = model(input_ids=input_ids, use_cache=False).logits
                max_diff = (y_ref - y_stream).abs().max().item()
                assert max_diff == 0.0, f"Expected bit-exact Linear4bit streaming (0.0), got {max_diff}"
                assert streamer.weight_pcie_h2d_bytes > 0
    finally:
        streamer.detach()
        del model, streamer, input_ids, y_ref
        _cleanup_cuda()


@pytest.mark.skipif(
    not (torch.cuda.is_available() and LIVE_7B_PATH.exists()),
    reason="Requires live Qwen2.5-7B-Instruct weights and CUDA GPU on dell.",
)
def test_live_qwen25_7b_tiered_8k_niah_and_100k_vram_cuda() -> None:
    _cleanup_cuda()
    device = torch.device("cuda:0")
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats(device)

    model, tokenizer, streamer = load_qwen_tiered_4bit(
        LIVE_7B_PATH,
        num_resident_layers="auto",
        use_yarn=False,
        device=device,
    )
    load_vram_gib = torch.cuda.memory_allocated(device) / (1024.0**3)
    peak_load_vram_gib = torch.cuda.max_memory_allocated(device) / (1024.0**3)
    host_rss_gib = psutil.Process().memory_info().rss / (1024.0**3)

    assert load_vram_gib < 3.2, f"7B tiered load VRAM {load_vram_gib:.3f} GiB >= 3.2 GiB"
    assert peak_load_vram_gib < 3.2, f"7B tiered peak load VRAM {peak_load_vram_gib:.3f} GiB >= 3.2 GiB"
    assert host_rss_gib < 7.0, f"7B Host RSS {host_rss_gib:.3f} GiB >= 7.0 GiB"
    assert streamer.resident_layers >= 14 and streamer.offloaded_layers >= 6

    try:
        sample = generate_niah_prompt(target_tokens=8192, needle_depth=0.5, seed=42, tokenizer=tokenizer)
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": sample.prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        input_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)

        cache = StrataKVCache(
            mode="kivi_4bit",
            page_size=32,
            sink_tokens=16,
            residual_tokens=128,
            local_window_tokens=512,
            group_size=32,
            pin_memory=True,
            enable_async_prefetch=True,
            config=model.config,
            decode_policy="quest_lru",
            top_k_pages=64,
            dense_layers=0,
            early_layer_count=2,
            early_layer_top_k=64,
        )
        assert cache.lru_max_bytes == 128 * 1024 * 1024

        streamer.reset_telemetry()
        with patch_qwen2_tiled_sdpa(model, tile_size=8192), torch.inference_mode():
            for s in range(0, input_ids.shape[1], 512):
                out = model.model(input_ids=input_ids[:, s : s + 512], past_key_values=cache, use_cache=True)
            tok = model.lm_head(out.last_hidden_state[:, -1:, :]).squeeze(1).argmax(dim=-1, keepdim=True)
            del out
            ans_ids = [int(tok.item())]
            for _ in range(16):
                st = model(input_ids=tok, past_key_values=cache, use_cache=True)
                tok = st.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                ans_ids.append(int(tok.item()))
            del st

        pred = tokenizer.decode(ans_ids, skip_special_tokens=True)
        assert score_niah(pred, sample.passkey).contains_match, f"7B NIAH mismatch: expected {sample.passkey}, got {pred!r}"
        assert streamer.weight_pcie_h2d_bytes > 0

        cache.reset()
        del cache, input_ids
        _cleanup_cuda()

        torch.cuda.reset_peak_memory_stats(device)
        cache_100k = StrataKVCache(
            mode="kivi_4bit",
            page_size=32,
            sink_tokens=16,
            residual_tokens=128,
            local_window_tokens=512,
            group_size=32,
            pin_memory=True,
            enable_async_prefetch=True,
            config=model.config,
            decode_policy="quest_lru",
            top_k_pages=64,
            dense_layers=0,
            early_layer_count=2,
            early_layer_top_k=64,
        )
        k_blk = torch.randn(1, 4, 10000, 128, device=device, dtype=torch.float16)
        v_blk = torch.randn(1, 4, 10000, 128, device=device, dtype=torch.float16)
        for l_idx in range(model.config.num_hidden_layers):
            layer = cache_100k.allocator.ensure_layer(l_idx)
            for _ in range(10):
                layer.append(k_blk, v_blk)
        del k_blk, v_blk
        _cleanup_cuda()

        with patch_qwen2_tiled_sdpa(model, tile_size=8192), torch.inference_mode():
            step_tok = torch.tensor([[100]], device=device)
            for _ in range(3):
                st = model(input_ids=step_tok, past_key_values=cache_100k, use_cache=True)
                assert torch.isfinite(st.logits).all()
            del st

        peak_100k_gib = torch.cuda.max_memory_allocated(device) / (1024.0**3)
        assert peak_100k_gib <= 3.65, f"7B 100k peak VRAM {peak_100k_gib:.3f} GiB > 3.65 GiB!"
        cache_100k.reset()
        del cache_100k
    finally:
        streamer.detach()
        del model, streamer
        _cleanup_cuda()
