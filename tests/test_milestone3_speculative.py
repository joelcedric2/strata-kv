from __future__ import annotations

import gc
from pathlib import Path
import time

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from stratakv.cache import (
    StrataKVCache,
    patch_qwen2_tiled_sdpa,
    self_speculative_generate,
)
from stratakv.eval.niah import generate_niah_prompt, score_niah

LIVE_MODEL_PATH = Path("/home/cedricjoel2/strata-kv/models/Qwen2.5-1.5B-Instruct")


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def test_early_layer_sparse_budget_unit() -> None:
    torch.manual_seed(0)
    num_layers = 6
    cache = StrataKVCache(
        mode="kivi_4bit",
        page_size=32,
        sink_tokens=16,
        residual_tokens=128,
        local_window_tokens=64,
        group_size=32,
        pin_memory=False,
        num_layers=num_layers,
        decode_policy="quest_lru",
        top_k_pages=4,
        dense_layers=0,
        early_layer_count=2,
        early_layer_top_k=12,
        lru_total_slots=120,
    )
    total_prefill = 16 + 24 * 32 + 128
    k_in = torch.randn(1, 2, total_prefill, 64, dtype=torch.float32)
    v_in = torch.randn(1, 2, total_prefill, 64, dtype=torch.float32)
    for l_idx in range(num_layers):
        cache.prepare_layer(l_idx, k_in, v_in)

    q = torch.randn(1, 4, 1, 64, dtype=torch.float32)
    k1 = torch.randn(1, 2, 1, 64, dtype=torch.float32)
    v1 = torch.randn(1, 2, 1, 64, dtype=torch.float32)

    tiles0, _ = cache.prepare_sparse_decode(0, q, k1, v1, num_kv_groups=2, scaling=0.125)
    tiles2, _ = cache.prepare_sparse_decode(2, q, k1, v1, num_kv_groups=2, scaling=0.125)
    assert len(tiles0) == 1 and len(tiles2) == 1
    assert tiles0[0][0].shape[-2] == 16 + 12 * 32 + 64 + 129
    assert tiles2[0][0].shape[-2] == 16 + 4 * 32 + 64 + 129

    tel = cache.telemetry()
    assert tel["lru_misses"] == 16
    assert len(tel["layer_budgets"]) == num_layers
    assert all(b > 0 for b in tel["layer_budgets"])
    assert sum(tel["layer_budgets"]) == 120

    cache.set_decode_policy("quest_lru", dense_layers=1, early_layer_top_k=8)
    tel2 = cache.telemetry()
    assert tel2["dense_layers"] == 1
    assert tel2["early_layer_top_k"] == 8
    assert tel2["layer_budgets"][0] == 0
    assert all(b > 0 for b in tel2["layer_budgets"][1:])
    assert sum(tel2["layer_budgets"]) == 120


def test_speculative_rollback_no_leak_unit() -> None:
    torch.manual_seed(7)
    num_layers = 4
    cache = StrataKVCache(
        mode="kivi_4bit",
        page_size=32,
        sink_tokens=16,
        residual_tokens=128,
        local_window_tokens=64,
        group_size=32,
        pin_memory=False,
        num_layers=num_layers,
        decode_policy="dense",
    )
    ref = StrataKVCache(
        mode="kivi_4bit",
        page_size=32,
        sink_tokens=16,
        residual_tokens=128,
        local_window_tokens=64,
        group_size=32,
        pin_memory=False,
        num_layers=num_layers,
        decode_policy="dense",
    )

    k_pre = torch.randn(1, 2, 320, 64, dtype=torch.float32)
    v_pre = torch.randn(1, 2, 320, 64, dtype=torch.float32)
    for l_idx in range(num_layers):
        cache.prepare_layer(l_idx, k_pre, v_pre)
        ref.prepare_layer(l_idx, k_pre, v_pre)

    cache.prepare_speculative_draft_pool(draft_top_k_pages=8)

    for cycle in range(20):
        seq_before = cache.get_seq_length(0)
        ram_before = cache.ram_kv_bytes
        h2d_before = cache.pcie_h2d_bytes

        cache.begin_speculative_draft(draft_top_k_pages=8)
        for step in range(4):
            q = torch.randn(1, 4, 1, 64, dtype=torch.float32)
            kd = torch.randn(1, 2, 1, 64, dtype=torch.float32)
            vd = torch.randn(1, 2, 1, 64, dtype=torch.float32)
            for l_idx in range(num_layers):
                tiles = cache.prepare_draft_step(l_idx, q, kd, vd, num_kv_groups=2, scaling=0.125)
                assert tiles[-1][0].shape[-2] == step + 1
            assert cache.get_seq_length(0) == seq_before + step + 1
            assert cache.ram_kv_bytes == ram_before
        cache.end_speculative_draft()
        assert cache.get_seq_length(0) == seq_before
        assert cache.pcie_h2d_bytes == h2d_before

        n_keep = (cycle % 4) + 1
        n_reject = 5 - n_keep
        k_ver = torch.randn(1, 2, 5, 64, dtype=torch.float32)
        v_ver = torch.randn(1, 2, 5, 64, dtype=torch.float32)
        cache.begin_speculative_verify(target_policy="dense", populate_draft_lru=False)
        for l_idx in range(num_layers):
            cache.prepare_layer(l_idx, k_ver, v_ver)
            ref.prepare_layer(l_idx, k_ver[:, :, :n_keep, :], v_ver[:, :, :n_keep, :])
        cache.end_speculative_verify(n_reject=n_reject)

        assert cache.get_seq_length(0) == ref.get_seq_length(0)
        assert cache.ram_kv_bytes == ref.ram_kv_bytes
        for l_idx in range(num_layers):
            st_c = cache.allocator.layers[l_idx]
            st_r = ref.allocator.layers[l_idx]
            assert st_c.offloaded_page_count == st_r.offloaded_page_count
            assert st_c.meta.num_pages == st_r.meta.num_pages
            assert st_c.res_k is not None and st_r.res_k is not None
            assert st_c.res_k.shape[-2] == st_r.res_k.shape[-2]
            assert torch.equal(st_c.res_k, st_r.res_k)


def test_speculative_tiny_qwen2_cpu_exact_equivalence() -> None:
    torch.manual_seed(123)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    prompt_ids = torch.randint(0, cfg.vocab_size, (1, 320), dtype=torch.long)

    cache = StrataKVCache(
        mode="kivi_4bit",
        page_size=32,
        sink_tokens=16,
        residual_tokens=64,
        local_window_tokens=64,
        group_size=32,
        pin_memory=False,
        config=cfg,
        decode_policy="dense",
    )

    with patch_qwen2_tiled_sdpa(model, tile_size=256), torch.inference_mode():
        out = model.model(input_ids=prompt_ids, past_key_values=cache, use_cache=True)
        first_tok = model.lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1)
        cache.snapshot_prefill()

        tok = first_tok.clone()
        ref_ids: list[int] = []
        for _ in range(20):
            st = model(input_ids=tok, past_key_values=cache, use_cache=True)
            tok = st.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            ref_ids.append(int(tok.item()))
        ref_len = cache.get_seq_length(0)

        cache.restore_prefill()
        spec = self_speculative_generate(
            model=model,
            cache=cache,
            initial_token=first_tok,
            max_new_tokens=20,
            gamma=4,
            target_policy="dense",
            draft_top_k_pages=8,
            patch_model=False,
            tile_size=256,
        )
        assert spec.token_ids == ref_ids
        assert cache.get_seq_length(0) == ref_len
        assert spec.emitted_tokens == 20
        assert spec.verify_steps <= 20


@pytest.mark.skipif(
    not (torch.cuda.is_available() and LIVE_MODEL_PATH.exists()),
    reason="Requires live Qwen2.5-1.5B-Instruct weights and CUDA GPU on dell.",
)
def test_live_qwen25_early_layer_sparse_8k_niah_cuda() -> None:
    _cleanup_cuda()
    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(LIVE_MODEL_PATH, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        LIVE_MODEL_PATH,
        dtype=torch.float16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device).eval()

    sample = generate_niah_prompt(target_tokens=8192, needle_depth=0.5, seed=77, tokenizer=tokenizer)
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": sample.prompt}], tokenize=False, add_generation_prompt=True)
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
        early_layer_top_k=128,
        lru_total_slots=4480,
    )

    try:
        with patch_qwen2_tiled_sdpa(model, tile_size=8192), torch.inference_mode():
            for s in range(0, input_ids.shape[1], 512):
                out = model.model(input_ids=input_ids[:, s : s + 512], past_key_values=cache, use_cache=True)
            tok = model.lm_head(out.last_hidden_state[:, -1:, :]).squeeze(1).argmax(dim=-1, keepdim=True)
            dequant_before = cache.telemetry()["dequant_pages"]
            ans_ids = [int(tok.item())]
            for _ in range(16):
                st = model(input_ids=tok, past_key_values=cache, use_cache=True)
                tok = st.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                ans_ids.append(int(tok.item()))
            del out, st

        pred = tokenizer.decode(ans_ids, skip_special_tokens=True)
        assert score_niah(pred, sample.passkey).contains_match, f"Expected {sample.passkey}, got {pred!r}"

        tel = cache.telemetry()
        assert len(tel["layer_budgets"]) == model.config.num_hidden_layers
        assert all(b > 0 for b in tel["layer_budgets"])
        decode_dequant_per_step = (tel["dequant_pages"] - dequant_before) / 16.0
        assert decode_dequant_per_step < 350.0, f"Unexpectedly high decode dequant_pages/step: {decode_dequant_per_step}"
    finally:
        cache.reset()
        del model, cache, input_ids
        _cleanup_cuda()


@pytest.mark.skipif(
    not (torch.cuda.is_available() and LIVE_MODEL_PATH.exists()),
    reason="Requires live Qwen2.5-1.5B-Instruct weights and CUDA GPU on dell.",
)
def test_live_qwen25_triforce_bit_exact_and_tau_cuda() -> None:
    _cleanup_cuda()
    device = torch.device("cuda:0")
    tokenizer = AutoTokenizer.from_pretrained(LIVE_MODEL_PATH, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        LIVE_MODEL_PATH,
        dtype=torch.float16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device).eval()

    sample = generate_niah_prompt(target_tokens=8192, needle_depth=0.5, seed=42, tokenizer=tokenizer)
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": sample.prompt}], tokenize=False, add_generation_prompt=True)
    input_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)

    try:
        for cache_mode in ("kivi_4bit", "fp16_offload"):
            cache = StrataKVCache(
                mode=cache_mode,
                page_size=32,
                sink_tokens=16,
                residual_tokens=128,
                local_window_tokens=512,
                group_size=32,
                pin_memory=True,
                enable_async_prefetch=True,
                config=model.config,
                decode_policy="dense",
            )

            with patch_qwen2_tiled_sdpa(model, tile_size=8192), torch.inference_mode():
                for s in range(0, input_ids.shape[1], 512):
                    out = model.model(input_ids=input_ids[:, s : s + 512], past_key_values=cache, use_cache=True)
                first_tok = model.lm_head(out.last_hidden_state[:, -1:, :]).squeeze(1).argmax(dim=-1, keepdim=True)
                del out
                cache.snapshot_prefill()

                tok = first_tok.clone()
                ref_ids: list[int] = []
                for _ in range(24):
                    st = model(input_ids=tok, past_key_values=cache, use_cache=True)
                    tok = st.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    ref_ids.append(int(tok.item()))
                del st
                ref_seq_len = cache.get_seq_length(0)
                ref_ram_bytes = cache.ram_kv_bytes

                cache.restore_prefill()
                spec = self_speculative_generate(
                    model=model,
                    cache=cache,
                    initial_token=first_tok,
                    max_new_tokens=24,
                    gamma=4,
                    target_policy="dense",
                    draft_top_k_pages=32,
                    patch_model=True,
                    tile_size=8192,
                )

                assert spec.token_ids == ref_ids, (
                    f"[{cache_mode}] TriForce output mismatch!\nref={ref_ids}\nspec={spec.token_ids}"
                )
                assert spec.mean_tau >= 1.5, f"[{cache_mode}] Expected mean_tau >= 1.5, got {spec.mean_tau:.2f}"
                assert cache.get_seq_length(0) == ref_seq_len
                assert cache.ram_kv_bytes == ref_ram_bytes

                pred = tokenizer.decode([int(first_tok.item())] + spec.token_ids, skip_special_tokens=True)
                assert score_niah(pred, sample.passkey).contains_match

            cache.reset()
            del cache
            _cleanup_cuda()
    finally:
        del model, input_ids
        _cleanup_cuda()
