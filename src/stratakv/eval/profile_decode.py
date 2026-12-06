"""EXP-005: CUDA-Event Decode Phase Profiler at 100k Context."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import stratakv.cache.paged_allocator as paged_mod
import stratakv.cache.quantizer as quant_mod
import stratakv.cache.sparse_selector as selector_mod
import stratakv.cache.strata_cache as sc_mod
from stratakv.cache import StrataKVCache, patch_qwen2_tiled_sdpa
from stratakv.eval.benchmark_baseline import DEFAULT_MODEL_PATH, MIB, _chat_overhead_tokens, _format_prompt, _resolve_dtype
from stratakv.eval.benchmark_chunked import build_rotary_embeddings
from stratakv.eval.niah import generate_niah_prompt

DEFAULT_OUTPUT_PATH = "runs/exp005_profile.json"


def _measure_cuda_fn(fn: Any, buckets: dict[str, float], key: str) -> Any:
    """Wrap a function to accumulate synchronized CUDA-event duration in ms."""
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        if not torch.cuda.is_available():
            return fn(*args, **kwargs)
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        out = fn(*args, **kwargs)
        e_ev.record()
        e_ev.synchronize()
        buckets[key] += float(s_ev.elapsed_time(e_ev))
        return out
    return wrapped


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="StrataKV EXP-005 Decode Phase Profiler")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--context-len", type=int, default=100000)
    parser.add_argument("--dense-layers", type=int, default=0)
    parser.add_argument("--early-layer-top-k", type=int, default=128)
    parser.add_argument("--top-k-pages", type=int, default=64)
    parser.add_argument("--policy", default="quest_lru")
    parser.add_argument("--decode-steps", type=int, default=16)
    parser.add_argument("--warmup-steps", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--tile-size", type=int, default=8192)
    parser.add_argument("--lru-total-slots", type=int, default=4480)
    parser.add_argument("--cooldown-seconds", type=float, default=0.0)
    parser.add_argument("--tag", default="baseline")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for EXP-005 profiler.")

    device = torch.device("cuda:0")
    dtype, _ = _resolve_dtype("float16")
    model_path = Path(args.model)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=dtype,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device).eval()

    native_max_pos = int(getattr(model.config, "max_position_embeddings", 32768))
    native_rotary, yarn_rotary = build_rotary_embeddings(model, device, yarn_factor=4.0, original_max_pos=native_max_pos)

    overhead = _chat_overhead_tokens(tokenizer)
    sample = generate_niah_prompt(
        target_tokens=args.context_len,
        needle_depth=0.5,
        seed=42,
        tokenizer=tokenizer,
        extra_overhead_tokens=overhead,
    )
    prompt = _format_prompt(tokenizer, sample.prompt)
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    actual_ctx = int(encoded["input_ids"].shape[1])
    model.model.rotary_emb = yarn_rotary if actual_ctx > native_max_pos else native_rotary

    pkv = StrataKVCache(
        mode="kivi_4bit",
        decode_policy="dense",
        page_size=32,
        sink_tokens=16,
        residual_tokens=128,
        top_k_pages=args.top_k_pages,
        dense_layers=args.dense_layers,
        early_layer_count=2,
        early_layer_top_k=args.early_layer_top_k,
        pin_memory=True,
        enable_async_prefetch=True,
        enable_quest_metadata=True,
        enable_fmm_metadata=False,
        lru_total_slots=args.lru_total_slots,
        config=model.config,
    )
    input_ids = encoded["input_ids"].to(device)
    del encoded

    with patch_qwen2_tiled_sdpa(model, tile_size=args.tile_size), torch.inference_mode():
        last_h = None
        for s in range(0, actual_ctx, args.chunk_size):
            out = model.model(input_ids=input_ids[:, s : s + args.chunk_size], past_key_values=pkv, use_cache=True)
            last_h = out.last_hidden_state[:, -1:, :]
            del out
        cur_tok = model.lm_head(last_h)[:, -1, :].argmax(dim=-1, keepdim=True)
    del input_ids, last_h
    gc.collect()
    torch.cuda.empty_cache()

    if args.cooldown_seconds > 0:
        time.sleep(args.cooldown_seconds)

    def _read_gpu_telemetry() -> dict[str, int | None]:
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=temperature.gpu,clocks.gr", "--format=csv,noheader,nounits"],
                text=True,
                timeout=3.0,
            ).strip().splitlines()[0]
            t_str, c_str = [x.strip() for x in out.split(",")]
            return {"gpu_temp_c": int(t_str), "gpu_clock_mhz": int(c_str)}
        except Exception:
            return {"gpu_temp_c": None, "gpu_clock_mhz": None}

    gpu_pre = _read_gpu_telemetry()
    pkv.set_decode_policy(args.policy)

    # First measure uninstrumented wall TPOT so profiling events don't bias net tok/s
    with patch_qwen2_tiled_sdpa(model, tile_size=args.tile_size), torch.inference_mode():
        for _ in range(args.warmup_steps):
            st = model(input_ids=cur_tok, past_key_values=pkv, use_cache=True)
            cur_tok = st.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize(device)
        t_wall0 = time.perf_counter()
        for _ in range(args.decode_steps):
            st = model(input_ids=cur_tok, past_key_values=pkv, use_cache=True)
            cur_tok = st.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        torch.cuda.synchronize(device)
        uninstrumented_tpot_ms = (time.perf_counter() - t_wall0) * 1000.0 / args.decode_steps

    # Instrument phases cleanly via runtime hooks for breakdown
    buckets: dict[str, float] = {
        "quest_scoring_ms": 0.0,
        "pcie_h2d_dma_ms": 0.0,
        "kivi_dequant_ms": 0.0,
        "sparse_attention_ms": 0.0,
        "mlp_norm_lmhead_ms": 0.0,
    }

    orig_quest = selector_mod.quest_score_pages
    orig_topk = selector_mod.select_topk_pages_fair
    orig_deq_k = quant_mod.dequantize_keys_pages
    orig_deq_v = quant_mod.dequantize_values_pages
    orig_sdpa = sc_mod._tiled_gqa_sdpa
    orig_sparse_sdpa = sc_mod._sparse_decode_gqa_sdpa
    orig_gather = paged_mod.HostQuantSlab.gather_pages
    orig_stage = paged_mod.PagedKVAllocator.stage_layer
    orig_mlp_list = [(layer.mlp, layer.mlp.forward) for layer in model.model.layers]
    orig_lm_head = model.lm_head.forward

    def wrap_gather(self: Any, page_ids: list[int], device: torch.device, non_blocking: bool = False) -> Any:
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        out = orig_gather(self, page_ids, device, non_blocking=non_blocking)
        e_ev.record()
        e_ev.synchronize()
        buckets["pcie_h2d_dma_ms"] += float(s_ev.elapsed_time(e_ev))
        return out

    def wrap_stage(self: Any, layer_idx: int, slot_idx: int, non_blocking: bool) -> Any:
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        out = orig_stage(self, layer_idx, slot_idx, non_blocking)
        e_ev.record()
        e_ev.synchronize()
        buckets["pcie_h2d_dma_ms"] += float(s_ev.elapsed_time(e_ev))
        return out

    selector_mod.quest_score_pages = _measure_cuda_fn(orig_quest, buckets, "quest_scoring_ms")
    selector_mod.select_topk_pages_fair = _measure_cuda_fn(orig_topk, buckets, "quest_scoring_ms")
    if hasattr(sc_mod, "quest_score_pages"):
        sc_mod.quest_score_pages = selector_mod.quest_score_pages
        sc_mod.select_topk_pages_fair = selector_mod.select_topk_pages_fair
    quant_mod.dequantize_keys_pages = _measure_cuda_fn(orig_deq_k, buckets, "kivi_dequant_ms")
    quant_mod.dequantize_values_pages = _measure_cuda_fn(orig_deq_v, buckets, "kivi_dequant_ms")
    if hasattr(sc_mod, "dequantize_keys_pages"):
        sc_mod.dequantize_keys_pages = quant_mod.dequantize_keys_pages
        sc_mod.dequantize_values_pages = quant_mod.dequantize_values_pages
    sc_mod._tiled_gqa_sdpa = _measure_cuda_fn(orig_sdpa, buckets, "sparse_attention_ms")
    sc_mod._sparse_decode_gqa_sdpa = _measure_cuda_fn(orig_sparse_sdpa, buckets, "sparse_attention_ms")
    paged_mod.HostQuantSlab.gather_pages = wrap_gather  # type: ignore[method-assign]
    paged_mod.PagedKVAllocator.stage_layer = wrap_stage  # type: ignore[method-assign]
    for mlp_mod, orig_fwd in orig_mlp_list:
        mlp_mod.forward = _measure_cuda_fn(orig_fwd, buckets, "mlp_norm_lmhead_ms")  # type: ignore[method-assign]
    model.lm_head.forward = _measure_cuda_fn(orig_lm_head, buckets, "mlp_norm_lmhead_ms")  # type: ignore[method-assign]

    try:
        with patch_qwen2_tiled_sdpa(model, tile_size=args.tile_size), torch.inference_mode():
            torch.cuda.synchronize(device)
            t_p0 = time.perf_counter()
            for _ in range(args.decode_steps):
                st = model(input_ids=cur_tok, past_key_values=pkv, use_cache=True)
                cur_tok = st.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            torch.cuda.synchronize(device)
            instrumented_tpot_ms = (time.perf_counter() - t_p0) * 1000.0 / args.decode_steps
    finally:
        selector_mod.quest_score_pages = orig_quest
        selector_mod.select_topk_pages_fair = orig_topk
        if hasattr(sc_mod, "quest_score_pages"):
            sc_mod.quest_score_pages = orig_quest
            sc_mod.select_topk_pages_fair = orig_topk
        quant_mod.dequantize_keys_pages = orig_deq_k
        quant_mod.dequantize_values_pages = orig_deq_v
        if hasattr(sc_mod, "dequantize_keys_pages"):
            sc_mod.dequantize_keys_pages = orig_deq_k
            sc_mod.dequantize_values_pages = orig_deq_v
        sc_mod._tiled_gqa_sdpa = orig_sdpa
        sc_mod._sparse_decode_gqa_sdpa = orig_sparse_sdpa
        paged_mod.HostQuantSlab.gather_pages = orig_gather  # type: ignore[method-assign]
        paged_mod.PagedKVAllocator.stage_layer = orig_stage  # type: ignore[method-assign]
        for mlp_mod, orig_fwd in orig_mlp_list:
            mlp_mod.forward = orig_fwd  # type: ignore[method-assign]
        model.lm_head.forward = orig_lm_head  # type: ignore[method-assign]

    per_step = {k: round(v / args.decode_steps, 3) for k, v in buckets.items()}
    gpu_post = _read_gpu_telemetry()
    accounted_gpu_ms = sum(per_step.values())
    residual_dispatch_ms = round(max(0.0, uninstrumented_tpot_ms - accounted_gpu_ms), 3)

    report = {
        "experiment": "EXP-005",
        "tag": args.tag,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "actual_context_len": actual_ctx,
        "policy": args.policy,
        "dense_layers": args.dense_layers,
        "early_layer_top_k": args.early_layer_top_k,
        "top_k_pages": args.top_k_pages,
        "cooldown_seconds": args.cooldown_seconds,
        "gpu_pre_decode": gpu_pre,
        "gpu_post_decode": gpu_post,
        "uninstrumented_tpot_ms": round(uninstrumented_tpot_ms, 3),
        "uninstrumented_tok_s": round(1000.0 / uninstrumented_tpot_ms, 3),
        "instrumented_tpot_ms": round(instrumented_tpot_ms, 3),
        "phases_ms_per_tok": {
            "1_weights_mlp_lmhead_ms": per_step["mlp_norm_lmhead_ms"],
            "2_quest_scoring_ms": per_step["quest_scoring_ms"],
            "3_pcie_h2d_dma_ms": per_step["pcie_h2d_dma_ms"],
            "4_kivi_4bit_dequant_ms": per_step["kivi_dequant_ms"],
            "5_sparse_attention_ms": per_step["sparse_attention_ms"],
            "6_python_lru_qkv_dispatch_ms": residual_dispatch_ms,
        },
        "telemetry": pkv.telemetry(),
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
