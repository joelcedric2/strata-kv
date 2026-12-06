"""Milestone 5 scaling tests: 4-bit NF4 Qwen2.5-3B-Instruct (36 layers, G=8) + StrataKVCache."""

from __future__ import annotations

import gc
from pathlib import Path

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from stratakv.cache import (
    StrataKVCache,
    load_qwen_4bit,
    patch_qwen2_tiled_sdpa,
    self_speculative_generate,
)
from stratakv.eval.niah import generate_niah_prompt, score_niah

LIVE_3B_PATH = Path("/home/cedricjoel2/strata-kv/models/Qwen2.5-3B-Instruct")


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _has_bnb() -> bool:
    try:
        import bitsandbytes  # noqa: F401
        return True
    except ImportError:
        return False


def test_36layer_gqa8_cpu_scaling_and_lru_budget() -> None:
    torch.manual_seed(17)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=36,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=2048,
    )
    cache = StrataKVCache(
        mode="kivi_4bit",
        page_size=32,
        sink_tokens=16,
        residual_tokens=64,
        local_window_tokens=64,
        group_size=32,
        pin_memory=False,
        config=cfg,
        decode_policy="quest_lru",
        top_k_pages=4,
        dense_layers=0,
        early_layer_count=2,
        early_layer_top_k=8,
    )
    assert cache.lru_max_bytes == (140 * 1024 * 1024 * 36) // 28

    model = Qwen2ForCausalLM(cfg).eval()
    prompt_ids = torch.randint(0, cfg.vocab_size, (1, 320), dtype=torch.long)
    with patch_qwen2_tiled_sdpa(model, tile_size=128), torch.inference_mode():
        out = model.model(input_ids=prompt_ids, past_key_values=cache, use_cache=True)
        tok = model.lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1)
        for _ in range(4):
            st = model(input_ids=tok, past_key_values=cache, use_cache=True)
            tok = st.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            assert torch.isfinite(st.logits).all()

    tel = cache.telemetry()
    assert tel["num_layers"] == 36
    assert len(tel["layer_budgets"]) == 36
    assert all(b > 0 for b in tel["layer_budgets"])


@pytest.mark.skipif(
    not (torch.cuda.is_available() and LIVE_3B_PATH.exists() and _has_bnb()),
    reason="Requires live Qwen2.5-3B-Instruct weights, bitsandbytes, and CUDA GPU on dell.",
)
def test_live_qwen25_3b_nf4_8k_niah_and_triforce_cuda() -> None:
    _cleanup_cuda()
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(device)

    model, tokenizer = load_qwen_4bit(LIVE_3B_PATH, use_yarn=False, device=device)
    load_vram_gib = torch.cuda.memory_allocated(device) / (1024.0**3)
    assert load_vram_gib < 2.6, f"4-bit 3B weight VRAM {load_vram_gib:.3f} GiB >= 2.6 GiB"
    assert model.config.num_hidden_layers == 36
    assert model.config.num_key_value_heads == 2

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
        decode_policy="dense",
        top_k_pages=64,
        dense_layers=0,
        early_layer_count=2,
        early_layer_top_k=64,
    )

    try:
        with patch_qwen2_tiled_sdpa(model, tile_size=8192), torch.inference_mode():
            for s in range(0, input_ids.shape[1], 512):
                out = model.model(input_ids=input_ids[:, s : s + 512], past_key_values=cache, use_cache=True)
            first_tok = model.lm_head(out.last_hidden_state[:, -1:, :]).squeeze(1).argmax(dim=-1, keepdim=True)
            del out
            cache.snapshot_prefill()

            cache.restore_prefill()
            cache.set_decode_policy("quest_lru", dense_layers=0, early_layer_top_k=64)
            tok = first_tok.clone()
            ans_ids = [int(tok.item())]
            for _ in range(16):
                st = model(input_ids=tok, past_key_values=cache, use_cache=True)
                tok = st.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                ans_ids.append(int(tok.item()))
            del st

            pred_sparse = tokenizer.decode(ans_ids, skip_special_tokens=True)
            assert score_niah(pred_sparse, sample.passkey).contains_match, (
                f"3B sparse NIAH mismatch: expected {sample.passkey}, got {pred_sparse!r}"
            )
            tel_sparse = cache.telemetry()
            assert len(tel_sparse["layer_budgets"]) == 36
            assert all(b > 0 for b in tel_sparse["layer_budgets"])

            cache.restore_prefill()
            cache.set_decode_policy("dense", dense_layers=2, early_layer_top_k=None)
            tok = first_tok.clone()
            ref_ids: list[int] = []
            for _ in range(20):
                st = model(input_ids=tok, past_key_values=cache, use_cache=True)
                tok = st.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                ref_ids.append(int(tok.item()))
            del st
            ref_seq_len = cache.get_seq_length(0)
            ref_ram = cache.ram_kv_bytes

            cache.restore_prefill()
            spec = self_speculative_generate(
                model=model,
                cache=cache,
                initial_token=first_tok,
                max_new_tokens=20,
                gamma=4,
                target_policy="dense",
                draft_top_k_pages=32,
                patch_model=False,
                tile_size=8192,
            )
            assert spec.token_ids == ref_ids, (
                f"3B TriForce bit-exact mismatch!\nref={ref_ids}\nspec={spec.token_ids}"
            )
            assert spec.mean_tau >= 1.5, f"Expected 3B mean_tau >= 1.5, got {spec.mean_tau:.2f}"
            assert cache.get_seq_length(0) == ref_seq_len
            assert cache.ram_kv_bytes == ref_ram
            pred_spec = tokenizer.decode([int(first_tok.item())] + spec.token_ids, skip_special_tokens=True)
            assert score_niah(pred_spec, sample.passkey).contains_match
    finally:
        cache.reset()
        del model, cache, input_ids
        _cleanup_cuda()
