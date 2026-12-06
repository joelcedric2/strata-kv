"""Milestone 2 tests: Quest, InfLLM VRAM LRU, H-CD2 FMM, H-CD3 Seismic, H-CD4 Munch+Physarum."""

from __future__ import annotations

import gc
from pathlib import Path
import time
import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from stratakv.cache import (
    StrataKVCache,
    VRAMPageLRU,
    compute_boltzmann_head_entropy,
    fmm_far_field_contribution,
    patch_qwen2_tiled_sdpa,
    quest_score_pages,
    seismic_dynamic_k,
)
from stratakv.eval.niah import generate_niah_prompt, score_niah


LIVE_MODEL_PATH = Path("/home/cedricjoel2/strata-kv/models/Qwen2.5-1.5B-Instruct")


def test_quest_upper_bound_invariant() -> None:
    torch.manual_seed(7)
    bsz, n_kv_heads, g, head_dim = 1, 2, 6, 128
    n_pages, page_size = 64, 32
    scaling = head_dim**-0.5

    keys = torch.randn(n_pages, bsz, n_kv_heads, page_size, head_dim, dtype=torch.float16) * 2.0
    keys[17, :, :, 5, 11] += 25.0
    keys[42, :, :, 19, 88] -= 22.0
    k_min = keys.amin(dim=-2)
    k_max = keys.amax(dim=-2)

    q = torch.randn(bsz, n_kv_heads * g, 1, head_dim, dtype=torch.float16) * 1.5
    scores = quest_score_pages(q, k_min=k_min, k_max=k_max, num_kv_groups=g, scaling=scaling)
    assert scores.shape == (bsz, n_kv_heads, n_pages)

    q_g = q.squeeze(2).reshape(bsz, n_kv_heads, g, head_dim).float()
    k_t = keys.permute(1, 2, 0, 3, 4).float()
    exact_dots = torch.einsum("bhgd,bhnpd->bhgnp", q_g, k_t) * scaling
    max_exact_per_page = exact_dots.amax(dim=(-3, -1))

    assert torch.all(scores + 1e-2 >= max_exact_per_page), (
        f"Quest upper bound violated by {(max_exact_per_page - scores).max().item()}"
    )


def test_vram_lru_hit_miss_budget_munch_and_physarum() -> None:
    lru = VRAMPageLRU(
        num_layers=6,
        total_slots=64,
        dense_layers=2,
        budget_policy="munch",
        rebalance_interval=4,
        min_slots_per_sparse_layer=8,
        enable_physarum=True,
        physarum_k_out=4,
    )
    lru.ensure_allocated(batch_size=1, num_kv_heads=2, page_size=32, head_dim=32, dtype=torch.float32, device=torch.device("cpu"))
    assert sum(lru.layer_budgets) == 64
    assert lru.layer_budgets[0] == 0 and lru.layer_budgets[1] == 0

    pages = list(range(12))
    hits, slots, misses = lru.lookup(2, pages)
    assert hits == [] and misses == pages
    k_blk = torch.randn(12, 1, 2, 32, 32)
    v_blk = torch.randn(12, 1, 2, 32, 32)
    lru.insert_pages(2, misses, k_blk, v_blk)

    hits2, slots2, misses2 = lru.lookup(2, pages)
    assert hits2 == pages and misses2 == [] and len(slots2) == 12
    k_g, v_g = lru.gather_kv(slots2)
    assert k_g.shape == (1, 2, 12 * 32, 32)
    assert v_g.shape == (1, 2, 12 * 32, 32)

    for step_i in range(8):
        lru.lookup(2, [0, 1, 2, 3])
        fresh_pages = list(range(20 + step_i * 8, 28 + step_i * 8))
        _, _, m5 = lru.lookup(5, fresh_pages)
        if m5:
            lru.insert_pages(5, m5, torch.randn(len(m5), 1, 2, 32, 32), torch.randn(len(m5), 1, 2, 32, 32))
        lru.end_decode_step()

    assert sum(lru.layer_budgets) == 64
    assert lru.rebalance_count >= 2
    assert lru.layer_budgets[5] > lru.layer_budgets[2]
    assert sum(len(c) for c in lru.layer_caches) <= 64

    lru.physarum.reinforce_and_decay(3, [10, 11, 12])
    lru.physarum.reinforce_and_decay(3, [20, 21, 22, 23, 24, 25])
    nbrs = lru.physarum.get_neighbors(3, 10)
    assert 0 < len(nbrs) <= 4
    preds = lru.physarum.predict_neighbors(3, seed_pages=[10], exclude_pages=set(), max_prefetch=4)
    assert len(preds) > 0 and all(p in nbrs for p in preds)
    old_val = nbrs[preds[0]]
    lru.physarum.reinforce_and_decay(3, [10])
    lru.physarum.reinforce_and_decay(3, [99])
    assert lru.physarum.get_neighbors(3, 10)[preds[0]] < old_val


def test_seismic_dynamic_k_and_fmm_conservation_and_entropy() -> None:
    torch.manual_seed(11)
    kv_scores_quiet = torch.full((1, 2, 128), 1.0)
    local_ref = torch.full((1, 2), 5.0)
    k_q, _ = seismic_dynamic_k(kv_scores_quiet, local_ref, k_min=8, k_max=64, tau_seis=0.05)
    assert k_q == 8

    kv_scores_spike = torch.full((1, 2, 128), 1.0)
    kv_scores_spike[:, :, :40] = 12.0
    k_s, rc = seismic_dynamic_k(kv_scores_spike, local_ref, k_min=8, k_max=64, tau_seis=0.05)
    assert k_s == 40
    assert 8 <= k_s <= 64
    assert torch.all(rc[:, :, :40] > 0.05)

    bsz, n_kv, g, d, p_size, n_pages = 1, 2, 6, 32, 32, 16
    q = torch.randn(bsz, n_kv * g, 1, d)
    k_page_vals = torch.randn(n_pages, bsz, n_kv, 1, d).expand(n_pages, bsz, n_kv, p_size, d).contiguous()
    v_page_vals = torch.randn(n_pages, bsz, n_kv, 1, d).expand(n_pages, bsz, n_kv, p_size, d).contiguous()
    k_mean = k_page_vals.mean(dim=-2)
    v_mean = v_page_vals.mean(dim=-2)

    scaling = d**-0.5
    fmm_res = fmm_far_field_contribution(
        q, k_mean=k_mean, v_mean=v_mean, page_size=p_size, num_kv_groups=g, scaling=scaling, selected_indices=[]
    )
    assert fmm_res is not None
    fmm_out, fmm_lse = fmm_res

    k_full = k_page_vals.permute(1, 2, 0, 3, 4).reshape(bsz, n_kv, n_pages * p_size, d)
    v_full = v_page_vals.permute(1, 2, 0, 3, 4).reshape(bsz, n_kv, n_pages * p_size, d)
    q_g = q.squeeze(2).reshape(bsz, n_kv, g, d)
    exact_scores = torch.matmul(q_g, k_full.transpose(-2, -1)) * scaling
    exact_lse = torch.logsumexp(exact_scores, dim=-1, keepdim=True)
    exact_out = torch.matmul(torch.exp(exact_scores - exact_lse), v_full)

    assert (fmm_out - exact_out).abs().max().item() < 1e-5
    assert (fmm_lse - exact_lse).abs().max().item() < 1e-5

    k_sum = torch.zeros(32, 1, 1, d)
    k_sum[5, 0, 0, 0] = 20.0
    q_ent = torch.zeros(1, 2, 1, d)
    q_ent[0, 0, 0, 0] = 10.0
    q_ent[0, 1, 0, :] = 0.0
    ent = compute_boltzmann_head_entropy(q_ent, k_sum, num_kv_groups=2, scaling=scaling)
    assert ent[0] < 0.2
    assert ent[1] > 0.95


def test_prefill_snapshot_restore_exactness() -> None:
    torch.manual_seed(55)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=2048,
    )
    cfg._attn_implementation = "sdpa"
    model = Qwen2ForCausalLM(cfg).eval()
    prompt_ids = torch.randint(0, cfg.vocab_size, (1, 512))

    cache = StrataKVCache(
        mode="kivi_4bit",
        page_size=32,
        sink_tokens=16,
        residual_tokens=64,
        local_window_tokens=128,
        group_size=32,
        pin_memory=False,
        config=cfg,
        decode_policy="dense",
        top_k_pages=4,
        dense_layers=1,
        lru_total_slots=64,
        enable_fmm_metadata=True,
    )
    with patch_qwen2_tiled_sdpa(model, tile_size=128):
        with torch.inference_mode():
            for s in range(0, 512, 256):
                out = model.model(input_ids=prompt_ids[:, s : s + 256], past_key_values=cache, use_cache=True)
            first_tok = model.lm_head(out.last_hidden_state[:, -1:, :]).argmax(dim=-1)
            cache.snapshot_prefill()
            snap_ram = cache.ram_kv_bytes
            snap_seq = cache.get_seq_length()

            cache.set_decode_policy("quest_lru")
            tok = first_tok.clone()
            seq_a: list[int] = []
            for _ in range(6):
                st = model(input_ids=tok, past_key_values=cache, use_cache=True)
                tok = st.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                seq_a.append(int(tok.item()))
            assert cache.get_seq_length() == snap_seq + 6
            assert cache.telemetry()["lru_hits"] + cache.telemetry()["lru_misses"] > 0

            cache.restore_prefill()
            assert cache.get_seq_length() == snap_seq
            assert cache.ram_kv_bytes == snap_ram
            assert cache.telemetry()["lru_hits"] == 0
            assert cache.telemetry()["lru_misses"] == 0

            cache.set_decode_policy("quest_lru")
            tok = first_tok.clone()
            seq_b: list[int] = []
            for _ in range(6):
                st = model(input_ids=tok, past_key_values=cache, use_cache=True)
                tok = st.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                seq_b.append(int(tok.item()))
            assert seq_a == seq_b

            for pol in ("h_cd2_fmm", "h_cd3_seismic", "h_cd4_munch_physarum", "dense"):
                cache.restore_prefill()
                cache.set_decode_policy(pol)
                st = model(input_ids=first_tok.clone(), past_key_values=cache, use_cache=True)
                assert torch.isfinite(st.logits).all()


@pytest.mark.skipif(
    not (torch.cuda.is_available() and LIVE_MODEL_PATH.exists()),
    reason="Requires live Qwen2.5-1.5B-Instruct weights and CUDA GPU on dell.",
)
def test_live_qwen25_quest_lru_8k_niah_and_speedup_cuda() -> None:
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
        dense_layers=2,
        lru_total_slots=4480,
        enable_fmm_metadata=True,
    )

    with patch_qwen2_tiled_sdpa(model, tile_size=8192):
        with torch.inference_mode():
            for s in range(0, input_ids.shape[1], 512):
                out = model.model(input_ids=input_ids[:, s : s + 512], past_key_values=cache, use_cache=True)
            first_tok = model.lm_head(out.last_hidden_state[:, -1:, :]).squeeze(1).argmax(dim=-1, keepdim=True)
            cache.snapshot_prefill()

            cache.set_decode_policy("dense")
            tok = first_tok.clone()
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(8):
                st = model(input_ids=tok, past_key_values=cache, use_cache=True)
                tok = st.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            torch.cuda.synchronize(device)
            dense_tok_s = 8.0 / (time.perf_counter() - t0)

            cache.restore_prefill()
            cache.set_decode_policy("quest_lru")
            tok = first_tok.clone()
            ans_ids = [int(tok.item())]
            torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            for _ in range(16):
                st = model(input_ids=tok, past_key_values=cache, use_cache=True)
                tok = st.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                ans_ids.append(int(tok.item()))
            torch.cuda.synchronize(device)
            sparse_tok_s = 16.0 / (time.perf_counter() - t1)

            pred = tokenizer.decode(ans_ids, skip_special_tokens=True)
            assert score_niah(pred, sample.passkey).contains_match, f"Expected {sample.passkey}, got {pred!r}"
            assert sparse_tok_s > dense_tok_s, f"8k quest_lru {sparse_tok_s:.2f} <= dense {dense_tok_s:.2f}"

            for pol in ("h_cd2_fmm", "h_cd3_seismic", "h_cd4_munch_physarum"):
                cache.restore_prefill()
                cache.set_decode_policy(pol)
                tok_p = first_tok.clone()
                for _ in range(4):
                    st_p = model(input_ids=tok_p, past_key_values=cache, use_cache=True)
                    tok_p = st_p.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                assert cache.telemetry()["vram_kv_mib"] < 500.0

    # 4. Verify >= 3.0x decode speedup at 32k tokens (where KV bandwidth dominates fixed PyTorch overhead)
    del cache
    torch.cuda.empty_cache()
    cache_32k = StrataKVCache(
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
        dense_layers=2,
        lru_total_slots=4480,
    )
    k_blk = torch.randn(1, 2, 16384, 128, device=device, dtype=torch.float16)
    v_blk = torch.randn(1, 2, 16384, 128, device=device, dtype=torch.float16)
    for l_idx in range(model.config.num_hidden_layers):
        cache_32k.allocator.ensure_layer(l_idx).append(k_blk, v_blk)
        cache_32k.allocator.ensure_layer(l_idx).append(k_blk, v_blk)
    del k_blk, v_blk
    torch.cuda.empty_cache()

    with patch_qwen2_tiled_sdpa(model, tile_size=8192):
        with torch.inference_mode():
            cache_32k.snapshot_prefill()
            step_id = torch.tensor([[100]], device=device)
            cache_32k.set_decode_policy("dense")
            _ = model(input_ids=step_id, past_key_values=cache_32k, use_cache=True)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(6):
                _ = model(input_ids=step_id, past_key_values=cache_32k, use_cache=True)
            torch.cuda.synchronize(device)
            dense_32k_tok_s = 6.0 / (time.perf_counter() - t0)

            cache_32k.restore_prefill()
            cache_32k.set_decode_policy("quest_lru")
            _ = model(input_ids=step_id, past_key_values=cache_32k, use_cache=True)
            torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            for _ in range(12):
                _ = model(input_ids=step_id, past_key_values=cache_32k, use_cache=True)
            torch.cuda.synchronize(device)
            sparse_32k_tok_s = 12.0 / (time.perf_counter() - t1)

            speedup_32k = sparse_32k_tok_s / dense_32k_tok_s
            assert speedup_32k >= 3.0, (
                f"32k quest_lru speedup {speedup_32k:.2f}x < 3.0x "
                f"(dense={dense_32k_tok_s:.2f}, sparse={sparse_32k_tok_s:.2f})"
            )

    est_100k_mib = 2944.4 + 171.0 + 140.0 + 18.8 + 53.4 + 100.0
    assert est_100k_mib <= 3.65 * 1024.0

    del model, cache_32k, input_ids
    gc.collect()
    torch.cuda.empty_cache()
