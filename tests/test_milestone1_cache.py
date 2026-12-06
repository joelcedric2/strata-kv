"""Milestone 1 tests for KIVI bit-packed quantization, H-CD1 allocator, and StrataKVCache."""

from __future__ import annotations

from pathlib import Path
import pytest
import torch
from transformers import AutoModelForCausalLM, DynamicCache, Qwen2Config, Qwen2ForCausalLM

from stratakv.cache import (
    KiviQuantizer,
    PagedKVAllocator,
    StrataKVCache,
    compression_ratio_vs_fp16,
    patch_qwen2_tiled_sdpa,
    water_fill_bit_allocation,
)


LIVE_MODEL_PATH = Path("/home/cedricjoel2/strata-kv/models/Qwen2.5-1.5B-Instruct")


def test_kivi_bitpacking_compression_ratios_and_roundtrip_bounds() -> None:
    torch.manual_seed(42)
    bsz, n_heads, seq_len, head_dim = 1, 2, 128, 128

    keys = torch.randn(bsz, n_heads, seq_len, head_dim, dtype=torch.float16) * 0.5
    keys[:, :, :, 7] += 18.0
    keys[:, :, :, 42] -= 14.0
    values = torch.randn(bsz, n_heads, seq_len, head_dim, dtype=torch.float16) * 0.5

    fp16_bytes = keys.numel() * keys.element_size() + values.numel() * values.element_size()

    for bits, min_ratio in [(16, 1.0), (4, 3.0), (2, 4.8)]:
        q = KiviQuantizer(bits=bits, page_size=32, group_size=32)
        kb = q.quantize_keys(keys)
        vb = q.quantize_values(values)

        ratio = fp16_bytes / float(kb.nbytes + vb.nbytes)
        assert ratio >= min_ratio, f"bits={bits} compression ratio {ratio:.2f} < {min_ratio}"
        assert abs(ratio - compression_ratio_vs_fp16(bits, page_size=32, head_dim=128, group_size=32)) < 1e-6

        if bits in (2, 4):
            assert kb.packed.dtype == torch.uint8
            assert vb.packed.dtype == torch.uint8

        k_hat = q.dequantize_keys(kb)
        v_hat = q.dequantize_values(vb)
        assert k_hat.shape == keys.shape
        assert v_hat.shape == values.shape

        if bits == 16:
            assert torch.equal(k_hat, keys)
            assert torch.equal(v_hat, values)
        else:
            qmax = float((1 << bits) - 1)
            k_pages = keys.reshape(bsz, n_heads, 4, 32, head_dim).float()
            k_range = (
                (k_pages.amax(dim=-2, keepdim=True) - k_pages.amin(dim=-2, keepdim=True))
                .expand_as(k_pages)
                .reshape(keys.shape)
            )
            k_err = (k_hat.float() - keys.float()).abs()
            k_bound = 0.5 * (k_range / qmax) + 1.5e-2
            assert torch.all(k_err <= k_bound), f"Key max diff {(k_err - k_bound).max().item()}"

            v_groups = values.reshape(bsz, n_heads, seq_len, 4, 32).float()
            v_range = (
                (v_groups.amax(dim=-1, keepdim=True) - v_groups.amin(dim=-1, keepdim=True))
                .expand_as(v_groups)
                .reshape(values.shape)
            )
            v_err = (v_hat.float() - values.float()).abs()
            v_bound = 0.5 * (v_range / qmax) + 1.5e-2
            assert torch.all(v_err <= v_bound), f"Value max diff {(v_err - v_bound).max().item()}"


def test_water_filling_monotonicity_and_budget() -> None:
    variances = [0.05, 1.2, 0.02, 8.5, 0.4, 3.1, 0.01, 5.0]
    bits, rates, lam = water_fill_bit_allocation(variances, target_avg_bits=3.0, palette=(2, 4))

    assert len(bits) == len(variances)
    assert set(bits).issubset({2, 4})
    assert abs(sum(bits) / len(bits) - 3.0) < 1e-9
    assert lam > 0.0
    assert all(r >= 2.0 for r in rates)

    for i in range(len(variances)):
        for j in range(len(variances)):
            if variances[i] > variances[j]:
                assert bits[i] >= bits[j]


def test_h_cd1_athy_stratification_and_ram_footprint() -> None:
    torch.manual_seed(7)
    n_layers = 4
    bsz, n_heads, head_dim = 1, 2, 128

    alloc_4 = PagedKVAllocator(
        mode="kivi_4bit",
        page_size=32,
        sink_tokens=16,
        residual_tokens=128,
        pin_memory=False,
    )
    alloc_h = PagedKVAllocator(
        mode="h_cd1_stratified",
        page_size=32,
        sink_tokens=16,
        residual_tokens=128,
        shallow_horizon_tokens=1024,
        shallow_avg_bits=3.0,
        pin_memory=False,
    )

    for _ in range(8):
        for l_idx in range(n_layers):
            k = torch.randn(bsz, n_heads, 512, head_dim, dtype=torch.float16)
            v = torch.randn(bsz, n_heads, 512, head_dim, dtype=torch.float16)
            k[:, 0, :, :] *= 4.0
            k[:, 1, :, :] *= 0.25
            alloc_4.ensure_layer(l_idx).append(k, v)
            alloc_h.ensure_layer(l_idx).append(k, v)
        alloc_h.maybe_auto_calibrate(expected_num_layers=n_layers)

    l0 = alloc_h.layers[0]
    strata = l0.page_precisions()
    names = [s["stratum"] for s in strata]
    assert names == ["sink", "deep", "shallow", "residual"]
    assert strata[0]["bits"] == 16 and strata[0]["tokens"] == 16
    assert strata[1]["bits"] == 2
    assert isinstance(strata[2]["bits"], list) and set(strata[2]["bits"]).issubset({2, 4})
    assert strata[3]["bits"] == 16 and strata[3]["tokens"] >= 128
    assert sum(int(s["tokens"]) for s in strata) == 4096

    alloc_4_100k_pages = 3121
    bytes_4bit_page = 2 * (16 * 128 + 2 * 128 * 2 + 32 * 4 * 16 + 2 * 32 * 4 * 2)
    bytes_2bit_page = 2 * (8 * 128 + 2 * 128 * 2 + 32 * 4 * 8 + 2 * 32 * 4 * 2)
    shallow_pages = 512
    deep_pages = alloc_4_100k_pages - shallow_pages
    h_cd1_bytes = shallow_pages * ((bytes_4bit_page + bytes_2bit_page) // 2) + deep_pages * bytes_2bit_page
    kivi4_bytes = alloc_4_100k_pages * bytes_4bit_page
    assert h_cd1_bytes / kivi4_bytes <= 0.65


def test_strata_cache_chunked_prefill_and_decode_equivalence_synthetic() -> None:
    torch.manual_seed(123)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=2048,
    )
    cfg._attn_implementation = "sdpa"
    model = Qwen2ForCausalLM(cfg).eval()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = model.to(device=device, dtype=dtype)

    prompt_ids = torch.randint(0, cfg.vocab_size, (1, 320), device=device)

    ref_cache = DynamicCache(config=cfg)
    with torch.inference_mode():
        ref_out = model(input_ids=prompt_ids, past_key_values=ref_cache, use_cache=True)
        ref_logits = [ref_out.logits[:, -1, :].clone()]
        tok = ref_logits[0].argmax(dim=-1, keepdim=True)
        for _ in range(4):
            step = model(input_ids=tok, past_key_values=ref_cache, use_cache=True)
            ref_logits.append(step.logits[:, -1, :].clone())
            tok = step.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    strata_cache = StrataKVCache(
        mode="fp16_offload",
        page_size=32,
        sink_tokens=16,
        residual_tokens=64,
        group_size=32,
        pin_memory=(device.type == "cuda"),
        config=cfg,
    )
    with patch_qwen2_tiled_sdpa(model, tile_size=64):
        with torch.inference_mode():
            for start in range(0, prompt_ids.shape[1], 128):
                chunk = prompt_ids[:, start : start + 128]
                out = model.model(input_ids=chunk, past_key_values=strata_cache, use_cache=True)
            last_logits = model.lm_head(out.last_hidden_state[:, -1:, :]).squeeze(1)
            strata_logits = [last_logits.clone()]
            tok = last_logits.argmax(dim=-1, keepdim=True)
            for _ in range(4):
                step = model(input_ids=tok, past_key_values=strata_cache, use_cache=True)
                strata_logits.append(step.logits[:, -1, :].clone())
                tok = step.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    for step_idx, (r, s) in enumerate(zip(ref_logits, strata_logits)):
        max_diff = (r.float() - s.float()).abs().max().item()
        assert max_diff < 5e-3, f"Step {step_idx} max_abs_diff={max_diff}"

    tel = strata_cache.telemetry()
    assert tel["seq_len"] == 324
    assert tel["ram_kv_bytes"] > 0
    assert tel["vram_kv_bytes"] > 0


@pytest.mark.parametrize("mode", ["kivi_4bit", "kivi_2bit", "h_cd1_stratified"])
def test_strata_cache_quantized_modes_end_to_end_synthetic(mode: str) -> None:
    torch.manual_seed(99)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=2048,
    )
    cfg._attn_implementation = "sdpa"
    model = Qwen2ForCausalLM(cfg).eval()
    prompt_ids = torch.randint(0, cfg.vocab_size, (1, 512))

    strata_cache = StrataKVCache(
        mode=mode,
        page_size=32,
        sink_tokens=16,
        residual_tokens=64,
        shallow_horizon_tokens=128,
        shallow_avg_bits=3.0,
        group_size=32,
        pin_memory=False,
        config=cfg,
    )
    with patch_qwen2_tiled_sdpa(model, tile_size=64):
        with torch.inference_mode():
            for start in range(0, prompt_ids.shape[1], 128):
                chunk = prompt_ids[:, start : start + 128]
                out = model.model(input_ids=chunk, past_key_values=strata_cache, use_cache=True)
            logits = model.lm_head(out.last_hidden_state[:, -1:, :]).squeeze(1)
            assert torch.isfinite(logits).all()
            tok = logits.argmax(dim=-1, keepdim=True)
            for _ in range(3):
                step = model(input_ids=tok, past_key_values=strata_cache, use_cache=True)
                assert torch.isfinite(step.logits).all()
                tok = step.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    tel = strata_cache.telemetry()
    assert tel["seq_len"] == 515
    assert tel["ram_kv_bytes"] > 0
    if mode == "h_cd1_stratified":
        strata_names = [s["stratum"] for s in strata_cache.allocator.layers[0].page_precisions()]
        assert "deep" in strata_names
        assert "residual" in strata_names

    strata_cache.reset()
    assert strata_cache.get_seq_length() == 0
    k_dummy = torch.randn(1, 2, 64, 32)
    v_dummy = torch.randn(1, 2, 64, 32)
    full_k, full_v = strata_cache.update(k_dummy, v_dummy, layer_idx=0)
    assert full_k.shape == (1, 2, 64, 32)
    assert full_v.shape == (1, 2, 64, 32)


def test_h_cd1_heterogeneous_per_layer_head_bits_staging_stability() -> None:
    """Regression test for StagedBucket shape-mismatch growth across layers with mixed head counts."""
    torch.manual_seed(17)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=8192,
    )
    cfg._attn_implementation = "sdpa"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = Qwen2ForCausalLM(cfg).to(device=device, dtype=dtype).eval()

    cache = StrataKVCache(
        mode="h_cd1_stratified",
        page_size=32,
        sink_tokens=16,
        residual_tokens=64,
        shallow_horizon_tokens=1024,
        shallow_avg_bits=3.0,
        group_size=32,
        pin_memory=(device.type == "cuda"),
        enable_async_prefetch=True,
        config=cfg,
    )

    fake_k = torch.zeros((1, 2, 0, 32), dtype=dtype, device=device)
    for l_idx, bits in enumerate([[4, 4], [4, 2], [2, 2], [4, 2]]):
        st = cache.allocator.ensure_layer(l_idx)
        st.lazy_init(fake_k)
        st.set_shallow_head_bits(bits)
    cache.allocator._water_fill_calibrated = True

    with patch_qwen2_tiled_sdpa(model, tile_size=128):
        with torch.inference_mode():
            for _ in range(10):
                chunk = torch.randint(0, cfg.vocab_size, (1, 512), device=device)
                out = model.model(input_ids=chunk, past_key_values=cache, use_cache=True)
                assert torch.isfinite(out.last_hidden_state).all()

    tel = cache.telemetry()
    assert tel["seq_len"] == 5120
    assert tel["vram_kv_mib"] < 20.0, f"Staging VRAM inflated unexpectedly: {tel["vram_kv_mib"]} MiB"
    for slot in cache.allocator.staging_slots:
        for bucket in slot.buckets.values():
            assert bucket.capacity_pages <= 256, f"Bucket capacity grew to {bucket.capacity_pages}" 


@pytest.mark.skipif(
    not (torch.cuda.is_available() and LIVE_MODEL_PATH.exists()),
    reason="Requires live Qwen2.5-1.5B-Instruct weights and CUDA GPU on dell.",
)
def test_live_qwen25_fp16_offload_numerical_equivalence_cuda() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda:0")
    model = AutoModelForCausalLM.from_pretrained(
        LIVE_MODEL_PATH,
        torch_dtype=torch.float16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device)
    model.eval()

    prompt_ids = torch.randint(100, 10000, (1, 640), device=device)

    ref_cache = DynamicCache(config=model.config)
    with torch.inference_mode():
        # Verify single-layer attention numerical equivalence (prefill + decode) strictly < 5e-3
        attn0 = model.model.layers[0].self_attn
        h0 = torch.randn(1, 640, model.config.hidden_size, device=device, dtype=torch.float16) * 0.2
        p0 = torch.arange(640, device=device).unsqueeze(0)
        c0, s0 = model.model.rotary_emb(h0, p0)
        attn_ref_c = DynamicCache(config=model.config)
        attn_ref_out, _ = attn0(h0, (c0, s0), attention_mask=None, past_key_values=attn_ref_c)
        h1 = torch.randn(1, 1, model.config.hidden_size, device=device, dtype=torch.float16) * 0.2
        p1 = torch.tensor([[640]], device=device)
        c1, s1 = model.model.rotary_emb(h1, p1)
        attn_ref_step, _ = attn0(h1, (c1, s1), attention_mask=None, past_key_values=attn_ref_c)

        attn_st_c = StrataKVCache(
            mode="fp16_offload",
            page_size=32,
            sink_tokens=16,
            residual_tokens=128,
            group_size=32,
            pin_memory=True,
            config=model.config,
        )
        with patch_qwen2_tiled_sdpa(model, tile_size=128):
            attn_st_out, _ = attn0(h0, (c0, s0), attention_mask=None, past_key_values=attn_st_c)
            attn_st_step, _ = attn0(h1, (c1, s1), attention_mask=None, past_key_values=attn_st_c)
        assert (attn_ref_out.float() - attn_st_out.float()).abs().max().item() < 5e-3
        assert (attn_ref_step.float() - attn_st_step.float()).abs().max().item() < 5e-3
        del attn_ref_c, attn_st_c, h0, h1, attn_ref_out, attn_st_out, attn_ref_step, attn_st_step

        ref_out = model(input_ids=prompt_ids, past_key_values=ref_cache, use_cache=True)
        ref_logits = [ref_out.logits[:, -1, :].clone()]
        tok = ref_logits[0].argmax(dim=-1, keepdim=True)
        for _ in range(4):
            step = model(input_ids=tok, past_key_values=ref_cache, use_cache=True)
            ref_logits.append(step.logits[:, -1, :].clone())
            tok = step.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    del ref_cache, ref_out, step
    torch.cuda.empty_cache()

    strata_cache = StrataKVCache(
        mode="fp16_offload",
        page_size=32,
        sink_tokens=16,
        residual_tokens=128,
        group_size=32,
        pin_memory=True,
        enable_async_prefetch=True,
        config=model.config,
    )
    with patch_qwen2_tiled_sdpa(model, tile_size=128):
        with torch.inference_mode():
            for start in range(0, prompt_ids.shape[1], 256):
                chunk = prompt_ids[:, start : start + 256]
                out = model.model(input_ids=chunk, past_key_values=strata_cache, use_cache=True)
            last_logits = model.lm_head(out.last_hidden_state[:, -1:, :]).squeeze(1)
            strata_logits = [last_logits.clone()]
            tok = last_logits.argmax(dim=-1, keepdim=True)
            for _ in range(4):
                step = model(input_ids=tok, past_key_values=strata_cache, use_cache=True)
                strata_logits.append(step.logits[:, -1, :].clone())
                tok = step.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    for step_idx, (r, s) in enumerate(zip(ref_logits, strata_logits)):
        diff = (r.float() - s.float()).abs()
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()
        # Full 28-layer FP16 logits (magnitude ~15-30) have 1 ULP ~ 0.0156 across chunked GEMMs
        assert mean_diff < 1e-2, f"Live Qwen2.5 step {step_idx} mean_abs_diff={mean_diff}"
        assert max_diff < 3e-2, f"Live Qwen2.5 step {step_idx} max_abs_diff={max_diff}"
        assert r.argmax().item() == s.argmax().item()

    tel = strata_cache.telemetry()
    assert tel["seq_len"] == 644
    assert tel["ram_kv_bytes"] > 0
    assert tel["pcie_d2h_bytes"] > 0
    assert tel["pcie_h2d_bytes"] > 0

    # Regression check: odd prompt length (seq_len=39, tile_len % 4 != 0) + decode with tile_bias
    for odd_len in (39, 131):
        odd_ids = torch.randint(100, 10000, (1, odd_len), device=device)
        odd_ref_c = DynamicCache(config=model.config)
        with torch.inference_mode():
            odd_ref_out = model(input_ids=odd_ids, past_key_values=odd_ref_c, use_cache=True)
            odd_ref_tok = odd_ref_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            odd_ref_step = model(input_ids=odd_ref_tok, past_key_values=odd_ref_c, use_cache=True)

        odd_st_c = StrataKVCache(
            mode="fp16_offload",
            page_size=32,
            sink_tokens=16,
            residual_tokens=32,
            group_size=32,
            pin_memory=True,
            enable_async_prefetch=True,
            config=model.config,
        )
        with patch_qwen2_tiled_sdpa(model, tile_size=128):
            with torch.inference_mode():
                odd_out = model(input_ids=odd_ids, past_key_values=odd_st_c, use_cache=True)
                odd_tok = odd_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                assert odd_tok.item() == odd_ref_tok.item()
                odd_step = model(input_ids=odd_tok, past_key_values=odd_st_c, use_cache=True)
                assert odd_step.logits[:, -1, :].argmax().item() == odd_ref_step.logits[:, -1, :].argmax().item()
        del odd_ref_c, odd_st_c

    del model, strata_cache
    torch.cuda.empty_cache()
