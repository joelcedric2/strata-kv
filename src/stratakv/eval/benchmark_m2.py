"""EXP-003: Milestone 2 Sparse Paging (Quest + VRAM LRU + H-CD2/H-CD3/H-CD4) Benchmark."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import resource
import sys
import time
from typing import Any

import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from stratakv.cache import StrataKVCache, patch_qwen2_tiled_sdpa
from stratakv.eval.benchmark_baseline import (
    DEFAULT_MODEL_PATH,
    MIB,
    HostMemorySampler,
    _chat_overhead_tokens,
    _format_prompt,
    _get_nvml_used_mib,
    _resolve_dtype,
)
from stratakv.eval.benchmark_chunked import CALIBRATED_VRAM_BW_GBPS, build_rotary_embeddings
from stratakv.eval.benchmark_m1 import CALIBRATED_PCIE_H2D_GBPS
from stratakv.eval.niah import generate_niah_prompt, score_niah
from stratakv.eval.roofline import (
    DELL_GTX_1050_TI,
    ModelKVSpec,
    achieved_bw_utilization,
    decode_roofline,
)

DEFAULT_M2_CONTEXT_LENGTHS = [8192, 32768, 65536, 100000]
DEFAULT_M2_DEPTHS = [0.15, 0.50, 0.85]
DEFAULT_M2_POLICIES = [
    ("EXP-003a", "dense"),
    ("EXP-003b", "quest_lru"),
    ("EXP-003c", "h_cd2_fmm"),
    ("EXP-003d", "h_cd3_seismic"),
    ("EXP-003e", "h_cd4_munch_physarum"),
]
SPARSE_POLICIES = [p for p in DEFAULT_M2_POLICIES if p[1] != "dense"]
DEFAULT_OUTPUT_PATH = "runs/exp003_milestone2.json"


def _warmup_m2(
    model: Any,
    tokenizer: Any,
    device: torch.device,
    tile_size: int,
    lru_total_slots: int,
    enable_fmm_metadata: bool,
) -> None:
    prompt = _format_prompt(tokenizer, "Count to three: 1, 2,")
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    pkv = StrataKVCache(
        mode="kivi_4bit",
        decode_policy="dense",
        lru_total_slots=lru_total_slots,
        enable_fmm_metadata=enable_fmm_metadata,
        config=model.config,
    )
    with patch_qwen2_tiled_sdpa(model, tile_size=tile_size), torch.inference_mode():
        out = model.model(input_ids=inputs["input_ids"], past_key_values=pkv, use_cache=True)
        logits = model.lm_head(out.last_hidden_state[:, -1:, :])
        tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        pkv.snapshot_prefill()
        for _, policy in DEFAULT_M2_POLICIES:
            pkv.restore_prefill()
            pkv.set_decode_policy(policy)
            step_out = model(input_ids=tok, past_key_values=pkv, use_cache=True)
            _ = step_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    pkv.reset()
    del inputs, out, logits, tok, step_out, pkv
    torch.cuda.synchronize(device)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)


def _prefill_once(
    model: Any,
    tokenizer: Any,
    target_ctx: int,
    needle_depth: float,
    seed: int,
    chunk_size: int,
    tile_size: int,
    page_size: int,
    sink_tokens: int,
    residual_tokens: int,
    top_k_pages: int,
    dense_layers: int,
    lru_total_slots: int,
    enable_fmm_metadata: bool,
    device: torch.device,
    native_rotary: Any,
    yarn_rotary: Any,
    native_max_pos: int,
) -> tuple[StrataKVCache, Any, torch.Tensor, float, float, float, int]:
    """Prefill kivi_4bit cache once and snapshot state for multi-policy decode ablations."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    overhead = _chat_overhead_tokens(tokenizer)
    sample = generate_niah_prompt(
        target_tokens=target_ctx,
        needle_depth=needle_depth,
        seed=seed,
        tokenizer=tokenizer,
        extra_overhead_tokens=overhead,
    )
    formatted_prompt = _format_prompt(tokenizer, sample.prompt)
    encoded = tokenizer(formatted_prompt, return_tensors="pt", add_special_tokens=False)
    actual_ctx = int(encoded["input_ids"].shape[1])

    use_yarn = actual_ctx > native_max_pos
    model.model.rotary_emb = yarn_rotary if use_yarn else native_rotary

    pkv = StrataKVCache(
        mode="kivi_4bit",
        decode_policy="dense",
        page_size=page_size,
        sink_tokens=sink_tokens,
        residual_tokens=residual_tokens,
        top_k_pages=top_k_pages,
        dense_layers=dense_layers,
        pin_memory=True,
        enable_async_prefetch=True,
        enable_quest_metadata=True,
        enable_fmm_metadata=enable_fmm_metadata,
        lru_total_slots=lru_total_slots,
        config=model.config,
    )
    input_ids = encoded["input_ids"].to(device, non_blocking=False)
    del encoded

    torch.cuda.synchronize(device)
    t_prefill_start = time.perf_counter()
    with patch_qwen2_tiled_sdpa(model, tile_size=tile_size), torch.inference_mode():
        last_hidden = None
        for start in range(0, actual_ctx, chunk_size):
            chunk = input_ids[:, start : start + chunk_size]
            chunk_out = model.model(
                input_ids=chunk,
                past_key_values=pkv,
                use_cache=True,
            )
            last_hidden = chunk_out.last_hidden_state[:, -1:, :]
            del chunk_out
        logits = model.lm_head(last_hidden)
        first_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        del last_hidden, logits
    torch.cuda.synchronize(device)
    ttft_s = time.perf_counter() - t_prefill_start

    pkv.snapshot_prefill()
    prefill_vram_alloc_mib = torch.cuda.max_memory_allocated(device) / MIB
    prefill_vram_res_mib = torch.cuda.max_memory_reserved(device) / MIB

    del input_ids
    gc.collect()
    torch.cuda.empty_cache()

    return (
        pkv,
        sample,
        first_token,
        ttft_s,
        prefill_vram_alloc_mib,
        prefill_vram_res_mib,
        actual_ctx,
    )


def _eval_decode_policy(
    model: Any,
    tokenizer: Any,
    kv_spec: ModelKVSpec,
    pkv: StrataKVCache,
    sample: Any,
    first_token: torch.Tensor,
    actual_ctx: int,
    ttft_s: float,
    prefill_vram_alloc_mib: float,
    prefill_vram_res_mib: float,
    exp_id: str,
    policy: str,
    tile_size: int,
    decode_steps: int,
    calibrated_bw_bps: float,
    calibrated_pcie_bps: float,
    device: torch.device,
) -> dict[str, Any]:
    """Restore prefill snapshot and benchmark one decode policy."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    pkv.restore_prefill()
    pkv.set_decode_policy(policy)

    telem_before = pkv.telemetry()
    h2d_before = int(telem_before["pcie_h2d_bytes"])
    hits_before = int(telem_before.get("lru_hits", 0))
    misses_before = int(telem_before.get("lru_misses", 0))
    fetched_before = int(telem_before.get("pages_fetched", 0))
    dequant_before = int(telem_before.get("dequant_pages", 0))

    cur_token = first_token.clone()
    first_id = int(cur_token.item())
    eos_id = tokenizer.eos_token_id
    answer_ids: list[int] = []
    hit_eos = eos_id is not None and first_id == eos_id
    if not hit_eos:
        answer_ids.append(first_id)

    step_times_s: list[float] = []
    with HostMemorySampler() as ram_sampler:
        with patch_qwen2_tiled_sdpa(model, tile_size=tile_size), torch.inference_mode():
            for _ in range(decode_steps):
                torch.cuda.synchronize(device)
                t_step_start = time.perf_counter()
                step_out = model(
                    input_ids=cur_token,
                    past_key_values=pkv,
                    use_cache=True,
                )
                cur_token = step_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                torch.cuda.synchronize(device)
                step_times_s.append(time.perf_counter() - t_step_start)

                tok_id = int(cur_token.item())
                if not hit_eos:
                    if eos_id is not None and tok_id == eos_id:
                        hit_eos = True
                    else:
                        answer_ids.append(tok_id)

    telem_after = pkv.telemetry()
    h2d_after = int(telem_after["pcie_h2d_bytes"])
    hits_after = int(telem_after.get("lru_hits", 0))
    misses_after = int(telem_after.get("lru_misses", 0))
    fetched_after = int(telem_after.get("pages_fetched", 0))
    dequant_after = int(telem_after.get("dequant_pages", 0))

    prediction = tokenizer.decode(answer_ids, skip_special_tokens=True)
    niah = score_niah(prediction, sample.passkey)

    mean_tpot_s = sum(step_times_s) / len(step_times_s)
    decode_tok_s = 1.0 / mean_tpot_s

    d_h2d = h2d_after - h2d_before
    d_hits = hits_after - hits_before
    d_misses = misses_after - misses_before
    d_fetched = fetched_after - fetched_before
    d_dequant = dequant_after - dequant_before

    lru_total = d_hits + d_misses
    lru_hit_rate_pct = (d_hits / lru_total * 100.0) if lru_total > 0 else 0.0
    mean_pages_fetched = d_fetched / decode_steps
    mean_dequant_pages = d_dequant / decode_steps
    decode_h2d_bytes_per_tok = d_h2d / decode_steps

    # Estimate active KV bytes read per decode step in VRAM (resident + LRU hits + fetched)
    active_kv_bytes = float(telem_after["vram_kv_bytes"]) + float(decode_h2d_bytes_per_tok)
    pcie_unhidden_s = decode_h2d_bytes_per_tok / calibrated_pcie_bps

    roof_vram = decode_roofline(
        weight_bytes=kv_spec.weight_bytes,
        active_kv_bytes=active_kv_bytes,
        vram_bw_bytes_per_s=calibrated_bw_bps,
        pcie_exposed_s=0.0,
    )
    roof_pcie = decode_roofline(
        weight_bytes=kv_spec.weight_bytes,
        active_kv_bytes=active_kv_bytes,
        vram_bw_bytes_per_s=calibrated_bw_bps,
        pcie_exposed_s=pcie_unhidden_s,
    )
    pct_vram_roof = achieved_bw_utilization(
        achieved_tok_per_s=decode_tok_s,
        weight_bytes=kv_spec.weight_bytes,
        active_kv_bytes=active_kv_bytes,
        vram_bw_bytes_per_s=calibrated_bw_bps,
    )
    pct_eff_roof = (decode_tok_s / roof_pcie.max_tok_per_s) * 100.0

    decode_vram_alloc_mib = torch.cuda.max_memory_allocated(device) / MIB
    decode_vram_res_mib = torch.cuda.max_memory_reserved(device) / MIB
    peak_vram_alloc_mib = max(prefill_vram_alloc_mib, decode_vram_alloc_mib)
    peak_vram_res_mib = max(prefill_vram_res_mib, decode_vram_res_mib)
    nvml_used_mib = _get_nvml_used_mib(device.index or 0)

    ru_maxrss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    gate = "PASS" if niah.exact_match else "FAIL_QUALITY_GATE"

    return {
        "exp_id": exp_id,
        "policy": policy,
        "target_context_len": sample.target_tokens,
        "actual_context_len": actual_ctx,
        "needle_depth": sample.needle_depth,
        "needle_char_ratio": round(sample.needle_char_ratio, 4),
        "rope_mode": "yarn_4x" if actual_ctx > 32768 else "native",
        "status": "OK",
        "gate": gate,
        "peak_vram_allocated_mib": round(peak_vram_alloc_mib, 2),
        "decode_vram_allocated_mib": round(decode_vram_alloc_mib, 2),
        "prefill_vram_allocated_mib": round(prefill_vram_alloc_mib, 2),
        "peak_vram_reserved_mib": round(peak_vram_res_mib, 2),
        "nvml_used_mib": round(nvml_used_mib, 2) if nvml_used_mib is not None else None,
        "vram_kv_mib": telem_after["vram_kv_mib"],
        "lru_vram_mib": telem_after.get("lru_vram_mib", 0.0),
        "metadata_vram_mib": telem_after.get("metadata_vram_mib", 0.0),
        "ram_kv_mib": telem_after["ram_kv_mib"],
        "mean_pages_fetched_per_step": round(mean_pages_fetched, 2),
        "mean_dequant_pages_per_step": round(mean_dequant_pages, 2),
        "mean_k_budget": telem_after.get("mean_k_budget"),
        "rebalance_count": telem_after.get("rebalance_count", 0),
        "physarum_prefetches": telem_after.get("physarum_prefetches", 0),
        "lru_hits": d_hits,
        "lru_misses": d_misses,
        "lru_hit_rate_pct": round(lru_hit_rate_pct, 2),
        "decode_pcie_h2d_mb_per_tok": round(decode_h2d_bytes_per_tok / 1e6, 3),
        "ttft_s": round(ttft_s, 4),
        "tpot_ms": round(mean_tpot_s * 1000.0, 3),
        "decode_tok_s": round(decode_tok_s, 3),
        "roofline_vram_only_tok_s": round(roof_vram.max_tok_per_s, 3),
        "roofline_with_pcie_tok_s": round(roof_pcie.max_tok_per_s, 3),
        "roofline_bottleneck": roof_pcie.bottleneck,
        "pct_roofline_bw_calibrated": round(pct_vram_roof, 2),
        "pct_effective_roofline": round(pct_eff_roof, 2),
        "niah_expected": niah.expected,
        "niah_prediction": niah.raw_prediction,
        "niah_normalized": niah.normalized_prediction,
        "niah_exact_match": niah.exact_match,
        "niah_contains_match": niah.contains_match,
        "decode_steps": decode_steps,
        "peak_host_rss_mib": round(ram_sampler.peak_rss_bytes / MIB, 2),
        "process_ru_maxrss_mib": round(ru_maxrss_mib, 2),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="StrataKV EXP-003 Milestone 2 Sparse Benchmark")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Local HF model directory")
    parser.add_argument(
        "--context-lengths",
        type=int,
        nargs="+",
        default=DEFAULT_M2_CONTEXT_LENGTHS,
        help="Primary sweep context lengths",
    )
    parser.add_argument(
        "--depth-ctx",
        type=int,
        default=32768,
        help="Context length for 3-depth NIAH verification",
    )
    parser.add_argument(
        "--depths",
        type=float,
        nargs="+",
        default=DEFAULT_M2_DEPTHS,
        help="Needle depths for 3-depth verification",
    )
    parser.add_argument("--skip-depth-sweep", action="store_true", help="Skip extra depth sweep")
    parser.add_argument("--chunk-size", type=int, default=512, help="Prefill chunk size")
    parser.add_argument("--tile-size", type=int, default=8192, help="Tiled SDPA KV tile size")
    parser.add_argument("--page-size", type=int, default=32, help="KV allocator page size")
    parser.add_argument("--sink-tokens", type=int, default=16, help="Pinned sink tokens")
    parser.add_argument("--residual-tokens", type=int, default=128, help="FP16 residual tokens")
    parser.add_argument("--top-k-pages", type=int, default=64, help="Quest top-k pages per layer")
    parser.add_argument("--dense-layers", type=int, default=2, help="Number of early dense layers")
    parser.add_argument("--lru-total-slots", type=int, default=4480, help="Global VRAM LRU page slots")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic NIAH seed")
    parser.add_argument("--decode-steps", type=int, default=32, help="Decode steps per policy")
    parser.add_argument("--dtype", default="float16", help="Model dtype (default: float16)")
    parser.add_argument("--vram-bw-gbps", type=float, default=CALIBRATED_VRAM_BW_GBPS)
    parser.add_argument("--pcie-h2d-gbps", type=float, default=CALIBRATED_PCIE_H2D_GBPS)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH, help="JSON output path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is required for EXP-003 benchmark.")

    device = torch.device("cuda:0")
    dtype, _ = _resolve_dtype(args.dtype)
    calibrated_bw_bps = args.vram_bw_gbps * 1e9
    calibrated_pcie_bps = args.pcie_h2d_gbps * 1e9

    model_path = Path(args.model)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)

    t_load_start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=dtype,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device)
    model.eval()
    torch.cuda.synchronize(device)
    load_time_s = time.perf_counter() - t_load_start

    weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    kv_spec = ModelKVSpec.from_hf_config(
        model.config,
        name=model_path.name,
        weight_bytes=weight_bytes,
    )
    native_max_pos = int(getattr(model.config, "max_position_embeddings", 32768))
    native_rotary, yarn_rotary = build_rotary_embeddings(
        model=model,
        device=device,
        yarn_factor=4.0,
        original_max_pos=native_max_pos,
    )

    _warmup_m2(
        model,
        tokenizer,
        device,
        tile_size=args.tile_size,
        lru_total_slots=args.lru_total_slots,
        enable_fmm_metadata=True,
    )

    props = torch.cuda.get_device_properties(device)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "experiment": "EXP-003",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "environment": {
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_name": props.name,
            "gpu_total_vram_mib": round(props.total_memory / MIB, 2),
            "gpu_sm": f"sm_{props.major}{props.minor}",
            "cpu_count": psutil.cpu_count(logical=True),
            "host_total_ram_mib": round(psutil.virtual_memory().total / MIB, 2),
        },
        "config": {
            "model_path": str(model_path),
            "dtype": args.dtype,
            "base_mode": "kivi_4bit",
            "chunk_size": args.chunk_size,
            "tile_size": args.tile_size,
            "page_size": args.page_size,
            "sink_tokens": args.sink_tokens,
            "residual_tokens": args.residual_tokens,
            "top_k_pages": args.top_k_pages,
            "dense_layers": args.dense_layers,
            "lru_total_slots": args.lru_total_slots,
            "model_load_time_s": round(load_time_s, 3),
            "model_weight_bytes": weight_bytes,
            "model_weight_mib": round(weight_bytes / MIB, 2),
            "kv_spec": asdict(kv_spec),
            "vram_bw_gbps_calibrated": args.vram_bw_gbps,
            "pcie_h2d_gbps_calibrated": args.pcie_h2d_gbps,
            "vram_bw_gbps_theoretical": DELL_GTX_1050_TI.vram_bw_bytes_per_s / 1e9,
            "seed": args.seed,
            "decode_steps": args.decode_steps,
            "context_lengths": args.context_lengths,
            "depth_ctx": args.depth_ctx,
            "depths": args.depths,
        },
        "primary_sweep": [],
        "depth_verification": [],
    }

    print(
        f"EXP-003 loaded {kv_spec.name} ({round(weight_bytes / MIB, 2)} MiB) on "
        f"{props.name} ({round(props.total_memory / MIB, 2)} MiB VRAM)"
    )

    for ctx_len in args.context_lengths:
        pkv, sample, first_tok, ttft_s, pre_alloc, pre_res, actual_ctx = _prefill_once(
            model=model,
            tokenizer=tokenizer,
            target_ctx=ctx_len,
            needle_depth=0.5,
            seed=args.seed,
            chunk_size=args.chunk_size,
            tile_size=args.tile_size,
            page_size=args.page_size,
            sink_tokens=args.sink_tokens,
            residual_tokens=args.residual_tokens,
            top_k_pages=args.top_k_pages,
            dense_layers=args.dense_layers,
            lru_total_slots=args.lru_total_slots,
            enable_fmm_metadata=True,
            device=device,
            native_rotary=native_rotary,
            yarn_rotary=yarn_rotary,
            native_max_pos=native_max_pos,
        )
        print(
            f"=== Prefilled ctx={actual_ctx} (depth=0.5) in {ttft_s:.2f}s | "
            f"prefill_vram={pre_alloc:.1f} MiB ==="
        )

        dense_tok_s: float | None = None
        for exp_id, policy in DEFAULT_M2_POLICIES:
            row = _eval_decode_policy(
                model=model,
                tokenizer=tokenizer,
                kv_spec=kv_spec,
                pkv=pkv,
                sample=sample,
                first_token=first_tok,
                actual_ctx=actual_ctx,
                ttft_s=ttft_s,
                prefill_vram_alloc_mib=pre_alloc,
                prefill_vram_res_mib=pre_res,
                exp_id=exp_id,
                policy=policy,
                tile_size=args.tile_size,
                decode_steps=args.decode_steps,
                calibrated_bw_bps=calibrated_bw_bps,
                calibrated_pcie_bps=calibrated_pcie_bps,
                device=device,
            )
            if policy == "dense":
                dense_tok_s = float(row["decode_tok_s"])
                row["speedup_vs_dense"] = 1.0
            elif dense_tok_s is not None and dense_tok_s > 0:
                row["speedup_vs_dense"] = round(float(row["decode_tok_s"]) / dense_tok_s, 2)
            else:
                row["speedup_vs_dense"] = None

            payload["primary_sweep"].append(row)
            output_path.write_text(json.dumps(payload, indent=2))
            print(
                f"[{exp_id} {policy:<20} ctx={actual_ctx:>6}] "
                f"vram={row['peak_vram_allocated_mib']:>7.1f} MiB "
                f"pages={row['mean_pages_fetched_per_step']:>6.1f} "
                f"lru%={row['lru_hit_rate_pct']:>5.1f} "
                f"h2d={row['decode_pcie_h2d_mb_per_tok']:>6.2f} MB/t "
                f"tok/s={row['decode_tok_s']:>6.2f} ({row['speedup_vs_dense']}x) "
                f"gate={row['gate']}"
            )

        pkv.reset()
        del pkv, first_tok, sample
        gc.collect()
        torch.cuda.empty_cache()

    if not args.skip_depth_sweep:
        for depth in args.depths:
            existing = [
                r for r in payload["primary_sweep"]
                if r["target_context_len"] == args.depth_ctx
                and abs(r["needle_depth"] - depth) < 1e-6
                and r["policy"] != "dense"
            ]
            if existing:
                payload["depth_verification"].extend(existing)
                output_path.write_text(json.dumps(payload, indent=2))
                continue

            pkv, sample, first_tok, ttft_s, pre_alloc, pre_res, actual_ctx = _prefill_once(
                model=model,
                tokenizer=tokenizer,
                target_ctx=args.depth_ctx,
                needle_depth=depth,
                seed=args.seed,
                chunk_size=args.chunk_size,
                tile_size=args.tile_size,
                page_size=args.page_size,
                sink_tokens=args.sink_tokens,
                residual_tokens=args.residual_tokens,
                top_k_pages=args.top_k_pages,
                dense_layers=args.dense_layers,
                lru_total_slots=args.lru_total_slots,
                enable_fmm_metadata=True,
                device=device,
                native_rotary=native_rotary,
                yarn_rotary=yarn_rotary,
                native_max_pos=native_max_pos,
            )
            print(f"=== Depth Verification prefilled ctx={actual_ctx} depth={depth:.2f} in {ttft_s:.2f}s ===")
            for exp_id, policy in SPARSE_POLICIES:
                row = _eval_decode_policy(
                    model=model,
                    tokenizer=tokenizer,
                    kv_spec=kv_spec,
                    pkv=pkv,
                    sample=sample,
                    first_token=first_tok,
                    actual_ctx=actual_ctx,
                    ttft_s=ttft_s,
                    prefill_vram_alloc_mib=pre_alloc,
                    prefill_vram_res_mib=pre_res,
                    exp_id=exp_id,
                    policy=policy,
                    tile_size=args.tile_size,
                    decode_steps=args.decode_steps,
                    calibrated_bw_bps=calibrated_bw_bps,
                    calibrated_pcie_bps=calibrated_pcie_bps,
                    device=device,
                )
                payload["depth_verification"].append(row)
                output_path.write_text(json.dumps(payload, indent=2))
                print(
                    f"[{exp_id} {policy:<20} depth={depth:.2f}] "
                    f"tok/s={row['decode_tok_s']:>6.2f} "
                    f"expected={row['niah_expected']} pred={row['niah_prediction']!r} "
                    f"gate={row['gate']}"
                )
            pkv.reset()
            del pkv, first_tok, sample
            gc.collect()
            torch.cuda.empty_cache()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
