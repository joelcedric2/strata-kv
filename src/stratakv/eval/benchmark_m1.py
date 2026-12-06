"""EXP-002: Tiered Pinned-RAM KV + KIVI Quantization + H-CD1 Ablation Benchmark."""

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
    _is_oom_error,
    _resolve_dtype,
)
from stratakv.eval.benchmark_chunked import CALIBRATED_VRAM_BW_GBPS, build_rotary_embeddings
from stratakv.eval.niah import generate_niah_prompt, score_niah
from stratakv.eval.roofline import (
    DELL_GTX_1050_TI,
    ModelKVSpec,
    achieved_bw_utilization,
    decode_roofline,
)

CALIBRATED_PCIE_H2D_GBPS = 12.593
DEFAULT_OUTPUT_DIR = "runs"

EXP002_MATRIX: dict[str, dict[str, Any]] = {
    "fp16_offload": {
        "exp_id": "EXP-002a",
        "context_lengths": [2048, 8192, 32768, 65536, 100000],
        "output": "runs/exp002a_fp16_offload.json",
    },
    "kivi_4bit": {
        "exp_id": "EXP-002b",
        "context_lengths": [2048, 8192, 32768, 65536, 100000],
        "output": "runs/exp002b_kivi_4bit.json",
    },
    "kivi_2bit": {
        "exp_id": "EXP-002c",
        "context_lengths": [2048, 8192, 32768, 65536, 100000],
        "output": "runs/exp002c_kivi_2bit.json",
    },
    "h_cd1_stratified": {
        "exp_id": "EXP-002d",
        "context_lengths": [32768, 65536, 100000],
        "output": "runs/exp002d_h_cd1_stratified.json",
    },
}


def _warmup_strata(
    model: Any,
    tokenizer: Any,
    device: torch.device,
    mode: str,
    page_size: int,
    sink_tokens: int,
    residual_tokens: int,
    shallow_horizon_tokens: int,
    shallow_avg_bits: float,
    tile_size: int,
) -> None:
    prompt = _format_prompt(tokenizer, "Count to three: 1, 2,")
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    pkv = StrataKVCache(
        mode=mode,
        page_size=page_size,
        sink_tokens=sink_tokens,
        residual_tokens=residual_tokens,
        shallow_horizon_tokens=shallow_horizon_tokens,
        shallow_avg_bits=shallow_avg_bits,
        config=model.config,
    )
    with patch_qwen2_tiled_sdpa(model, tile_size=tile_size), torch.inference_mode():
        out = model.model(input_ids=inputs["input_ids"], past_key_values=pkv, use_cache=True)
        logits = model.lm_head(out.last_hidden_state[:, -1:, :])
        tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        for _ in range(3):
            step_out = model(input_ids=tok, past_key_values=pkv, use_cache=True)
            tok = step_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    pkv.reset()
    del inputs, out, logits, tok, step_out, pkv
    torch.cuda.synchronize(device)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)


def run_single_context_m1(
    model: Any,
    tokenizer: Any,
    kv_spec: ModelKVSpec,
    mode: str,
    target_ctx: int,
    chunk_size: int,
    tile_size: int,
    page_size: int,
    sink_tokens: int,
    residual_tokens: int,
    shallow_horizon_tokens: int,
    shallow_avg_bits: float,
    needle_depth: float,
    seed: int,
    decode_steps: int,
    calibrated_bw_bps: float,
    calibrated_pcie_bps: float,
    device: torch.device,
    native_rotary: Any,
    yarn_rotary: Any,
    native_max_pos: int,
) -> dict[str, Any]:
    """Run one NIAH + chunked prefill + decode benchmark point with StrataKVCache."""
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

    input_ids = None
    pkv: StrataKVCache | None = None
    last_hidden = None
    logits = None
    cur_token = None
    step_out = None

    with HostMemorySampler() as ram_sampler:
        try:
            pkv = StrataKVCache(
                mode=mode,
                page_size=page_size,
                sink_tokens=sink_tokens,
                residual_tokens=residual_tokens,
                shallow_horizon_tokens=shallow_horizon_tokens,
                shallow_avg_bits=shallow_avg_bits,
                pin_memory=True,
                enable_async_prefetch=True,
                config=model.config,
            )
            input_ids = encoded["input_ids"].to(device, non_blocking=False)
            del encoded

            torch.cuda.synchronize(device)
            t_prefill_start = time.perf_counter()
            with patch_qwen2_tiled_sdpa(model, tile_size=tile_size), torch.inference_mode():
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
                cur_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                del last_hidden, logits
                last_hidden = None
                logits = None
            torch.cuda.synchronize(device)
            ttft_s = time.perf_counter() - t_prefill_start

            h2d_before_decode = pkv.pcie_h2d_bytes
            d2h_before_decode = pkv.pcie_d2h_bytes

            first_id = int(cur_token.item())
            eos_id = tokenizer.eos_token_id
            answer_ids: list[int] = []
            hit_eos = eos_id is not None and first_id == eos_id
            if not hit_eos:
                answer_ids.append(first_id)

            step_times_s: list[float] = []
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

            h2d_after_decode = pkv.pcie_h2d_bytes
            d2h_after_decode = pkv.pcie_d2h_bytes
            telem = pkv.telemetry()

            prediction = tokenizer.decode(answer_ids, skip_special_tokens=True)
            niah = score_niah(prediction, sample.passkey)

            mean_tpot_s = sum(step_times_s) / len(step_times_s)
            decode_tok_s = 1.0 / mean_tpot_s

            decode_h2d_bytes_per_tok = (h2d_after_decode - h2d_before_decode) / decode_steps
            decode_d2h_bytes_per_tok = (d2h_after_decode - d2h_before_decode) / decode_steps
            active_kv_bytes = float(telem["vram_kv_bytes"]) + float(decode_h2d_bytes_per_tok)
            pcie_unhidden_s = decode_h2d_bytes_per_tok / calibrated_pcie_bps

            roof_vram_only = decode_roofline(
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
            pct_vram_roofline = achieved_bw_utilization(
                achieved_tok_per_s=decode_tok_s,
                weight_bytes=kv_spec.weight_bytes,
                active_kv_bytes=active_kv_bytes,
                vram_bw_bytes_per_s=calibrated_bw_bps,
            )
            pct_effective_roofline = (decode_tok_s / roof_pcie.max_tok_per_s) * 100.0

            peak_vram_alloc_mib = torch.cuda.max_memory_allocated(device) / MIB
            peak_vram_res_mib = torch.cuda.max_memory_reserved(device) / MIB
            nvml_used_mib = _get_nvml_used_mib(device.index or 0)
            gate = "PASS" if niah.exact_match else "FAIL_QUALITY_GATE"

            result: dict[str, Any] = {
                "mode": mode,
                "target_context_len": target_ctx,
                "actual_context_len": actual_ctx,
                "rope_mode": "yarn_4x" if use_yarn else "native",
                "status": "OK",
                "gate": gate,
                "peak_vram_allocated_mib": round(peak_vram_alloc_mib, 2),
                "peak_vram_reserved_mib": round(peak_vram_res_mib, 2),
                "nvml_used_mib": round(nvml_used_mib, 2) if nvml_used_mib is not None else None,
                "vram_kv_mib": telem["vram_kv_mib"],
                "ram_kv_mib": telem["ram_kv_mib"],
                "pcie_h2d_total_mib": telem["pcie_h2d_mib"],
                "pcie_d2h_total_mib": telem["pcie_d2h_mib"],
                "decode_pcie_h2d_mb_per_tok": round(decode_h2d_bytes_per_tok / 1e6, 3),
                "decode_pcie_d2h_mb_per_tok": round(decode_d2h_bytes_per_tok / 1e6, 4),
                "ttft_s": round(ttft_s, 4),
                "tpot_ms": round(mean_tpot_s * 1000.0, 3),
                "decode_tok_s": round(decode_tok_s, 3),
                "roofline_vram_only_tok_s": round(roof_vram_only.max_tok_per_s, 3),
                "roofline_with_pcie_tok_s": round(roof_pcie.max_tok_per_s, 3),
                "roofline_bottleneck": roof_pcie.bottleneck,
                "pct_roofline_bw_calibrated": round(pct_vram_roofline, 2),
                "pct_effective_roofline": round(pct_effective_roofline, 2),
                "niah_expected": niah.expected,
                "niah_prediction": niah.raw_prediction,
                "niah_normalized": niah.normalized_prediction,
                "niah_exact_match": niah.exact_match,
                "niah_contains_match": niah.contains_match,
                "needle_depth": needle_depth,
                "needle_char_ratio": round(sample.needle_char_ratio, 4),
                "decode_steps": decode_steps,
                "chunk_size": chunk_size,
                "tile_size": tile_size,
            }
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not _is_oom_error(exc):
                raise
            peak_vram_alloc_mib = torch.cuda.max_memory_allocated(device) / MIB
            peak_vram_res_mib = torch.cuda.max_memory_reserved(device) / MIB
            result = {
                "mode": mode,
                "target_context_len": target_ctx,
                "actual_context_len": actual_ctx,
                "rope_mode": "yarn_4x" if use_yarn else "native",
                "status": "OOM",
                "gate": "FAIL_OOM",
                "peak_vram_allocated_mib": round(peak_vram_alloc_mib, 2),
                "peak_vram_reserved_mib": round(peak_vram_res_mib, 2),
                "nvml_used_mib": _get_nvml_used_mib(device.index or 0),
                "vram_kv_mib": round(pkv.vram_kv_bytes / MIB, 3) if pkv is not None else None,
                "ram_kv_mib": round(pkv.ram_kv_bytes / MIB, 3) if pkv is not None else None,
                "decode_pcie_h2d_mb_per_tok": None,
                "ttft_s": None,
                "tpot_ms": None,
                "decode_tok_s": None,
                "pct_roofline_bw_calibrated": None,
                "niah_expected": sample.passkey,
                "niah_prediction": None,
                "niah_normalized": None,
                "niah_exact_match": False,
                "niah_contains_match": False,
                "needle_depth": needle_depth,
                "needle_char_ratio": round(sample.needle_char_ratio, 4),
                "error": str(exc).splitlines()[0][:300],
            }
        finally:
            if pkv is not None:
                pkv.reset()
            del input_ids, pkv, last_hidden, logits, cur_token, step_out
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    ru_maxrss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    vm = psutil.virtual_memory()
    result["baseline_host_rss_mib"] = round(ram_sampler.baseline_rss_bytes / MIB, 2)
    result["peak_host_rss_mib"] = round(ram_sampler.peak_rss_bytes / MIB, 2)
    result["process_ru_maxrss_mib"] = round(ru_maxrss_mib, 2)
    result["system_ram_used_mib"] = round(vm.used / MIB, 2)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="StrataKV EXP-002 Milestone 1 Benchmark")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Local HF model directory")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=list(EXP002_MATRIX.keys()),
        choices=list(EXP002_MATRIX.keys()),
        help="Modes to run from EXP-002 ablation matrix",
    )
    parser.add_argument(
        "--context-lengths",
        type=int,
        nargs="+",
        default=None,
        help="Optional override context lengths for all selected modes",
    )
    parser.add_argument("--chunk-size", type=int, default=512, help="Prefill chunk size")
    parser.add_argument("--tile-size", type=int, default=8192, help="Tiled SDPA KV tile size")
    parser.add_argument("--page-size", type=int, default=32, help="KV allocator page size")
    parser.add_argument("--sink-tokens", type=int, default=16, help="Pinned sink tokens")
    parser.add_argument("--residual-tokens", type=int, default=128, help="FP16 residual tokens")
    parser.add_argument("--shallow-horizon-tokens", type=int, default=16384, help="H-CD1 shallow horizon")
    parser.add_argument("--shallow-avg-bits", type=float, default=3.0, help="H-CD1 water-filling avg bits")
    parser.add_argument("--needle-depth", type=float, default=0.5, help="NIAH needle depth [0..1]")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic NIAH seed")
    parser.add_argument("--decode-steps", type=int, default=32, help="Decode steps timed per point")
    parser.add_argument("--dtype", default="float16", help="Model dtype (default: float16)")
    parser.add_argument("--vram-bw-gbps", type=float, default=CALIBRATED_VRAM_BW_GBPS)
    parser.add_argument("--pcie-h2d-gbps", type=float, default=CALIBRATED_PCIE_H2D_GBPS)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Output directory for JSON runs")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is required for EXP-002 benchmark.")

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

    _warmup_strata(
        model=model,
        tokenizer=tokenizer,
        device=device,
        mode=args.modes[0],
        page_size=args.page_size,
        sink_tokens=args.sink_tokens,
        residual_tokens=args.residual_tokens,
        shallow_horizon_tokens=args.shallow_horizon_tokens,
        shallow_avg_bits=args.shallow_avg_bits,
        tile_size=args.tile_size,
    )

    props = torch.cuda.get_device_properties(device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"EXP-002 loaded {kv_spec.name} ({round(weight_bytes / MIB, 2)} MiB weights) on "
        f"{props.name} ({round(props.total_memory / MIB, 2)} MiB VRAM)"
    )

    for mode in args.modes:
        spec = EXP002_MATRIX[mode]
        ctx_list = args.context_lengths if args.context_lengths is not None else spec["context_lengths"]
        out_path = output_dir / Path(spec["output"]).name

        payload: dict[str, Any] = {
            "experiment": spec["exp_id"],
            "mode": mode,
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
                "mode": mode,
                "chunk_size": args.chunk_size,
                "tile_size": args.tile_size,
                "page_size": args.page_size,
                "sink_tokens": args.sink_tokens,
                "residual_tokens": args.residual_tokens,
                "shallow_horizon_tokens": args.shallow_horizon_tokens,
                "shallow_avg_bits": args.shallow_avg_bits,
                "max_position_embeddings": native_max_pos,
                "yarn_above_tokens": native_max_pos,
                "model_load_time_s": round(load_time_s, 3),
                "model_weight_bytes": weight_bytes,
                "model_weight_mib": round(weight_bytes / MIB, 2),
                "kv_spec": asdict(kv_spec),
                "vram_bw_gbps_calibrated": args.vram_bw_gbps,
                "pcie_h2d_gbps_calibrated": args.pcie_h2d_gbps,
                "vram_bw_gbps_theoretical": DELL_GTX_1050_TI.vram_bw_bytes_per_s / 1e9,
                "needle_depth": args.needle_depth,
                "seed": args.seed,
                "decode_steps": args.decode_steps,
                "context_lengths": ctx_list,
            },
            "results": [],
        }

        print(f"=== Running {spec['exp_id']} ({mode}) over {ctx_list} ===")
        for ctx_len in ctx_list:
            row = run_single_context_m1(
                model=model,
                tokenizer=tokenizer,
                kv_spec=kv_spec,
                mode=mode,
                target_ctx=ctx_len,
                chunk_size=args.chunk_size,
                tile_size=args.tile_size,
                page_size=args.page_size,
                sink_tokens=args.sink_tokens,
                residual_tokens=args.residual_tokens,
                shallow_horizon_tokens=args.shallow_horizon_tokens,
                shallow_avg_bits=args.shallow_avg_bits,
                needle_depth=args.needle_depth,
                seed=args.seed,
                decode_steps=args.decode_steps,
                calibrated_bw_bps=calibrated_bw_bps,
                calibrated_pcie_bps=calibrated_pcie_bps,
                device=device,
                native_rotary=native_rotary,
                yarn_rotary=yarn_rotary,
                native_max_pos=native_max_pos,
            )
            payload["results"].append(row)
            out_path.write_text(json.dumps(payload, indent=2))
            print(
                f"[{spec['exp_id']} ctx={row['actual_context_len']:>6}] status={row['status']:<3} "
                f"vram={row['peak_vram_allocated_mib']:>7.1f} MiB "
                f"ram_kv={str(row.get('ram_kv_mib')):>7} MiB "
                f"h2d={str(row.get('decode_pcie_h2d_mb_per_tok')):>6} MB/tok "
                f"ttft={str(row['ttft_s']):>7} s "
                f"tok/s={str(row['decode_tok_s']):>6} "
                f"gate={row['gate']}"
            )
            if row["status"] == "OOM":
                break

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
