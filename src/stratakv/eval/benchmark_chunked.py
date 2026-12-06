"""EXP-001: Chunked Prefill + Last-Token Logits (FP16 VRAM KV) baseline."""

from __future__ import annotations

import argparse
import copy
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
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

from stratakv.eval.benchmark_baseline import (
    DEFAULT_CONTEXT_LENGTHS,
    DEFAULT_MODEL_PATH,
    MIB,
    HostMemorySampler,
    _chat_overhead_tokens,
    _format_prompt,
    _get_nvml_used_mib,
    _is_oom_error,
    _resolve_dtype,
)
from stratakv.eval.niah import generate_niah_prompt, score_niah
from stratakv.eval.roofline import (
    DELL_GTX_1050_TI,
    ModelKVSpec,
    achieved_bw_utilization,
    decode_roofline,
    kv_bytes_per_token,
    total_kv_bytes,
)

CALIBRATED_VRAM_BW_GBPS = 99.7
DEFAULT_OUTPUT_PATH = "runs/exp001_chunked.json"


def build_rotary_embeddings(
    model: Any,
    device: torch.device,
    yarn_factor: float = 4.0,
    original_max_pos: int = 32768,
) -> tuple[Any, Any]:
    """Return (native_rotary_emb, yarn_rotary_emb) for <=32k vs >32k contexts."""
    native_rotary = model.model.rotary_emb
    yarn_cfg = copy.deepcopy(model.config)
    yarn_cfg.rope_scaling = {
        "rope_type": "yarn",
        "factor": float(yarn_factor),
        "original_max_position_embeddings": int(original_max_pos),
    }
    yarn_rotary = Qwen2RotaryEmbedding(yarn_cfg, device=device)
    return native_rotary, yarn_rotary


def _warmup_chunked(model: Any, tokenizer: Any, device: torch.device) -> None:
    prompt = _format_prompt(tokenizer, "Count to three: 1, 2,")
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.inference_mode(), sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        pkv = DynamicCache()
        out = model.model(input_ids=inputs["input_ids"], past_key_values=pkv, use_cache=True)
        pkv = out.past_key_values
        logits = model.lm_head(out.last_hidden_state[:, -1:, :])
        tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        for _ in range(3):
            step_out = model(input_ids=tok, past_key_values=pkv, use_cache=True)
            pkv = step_out.past_key_values
            tok = step_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    del inputs, out, pkv, logits, tok, step_out
    torch.cuda.synchronize(device)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)


def run_single_context_chunked(
    model: Any,
    tokenizer: Any,
    kv_spec: ModelKVSpec,
    target_ctx: int,
    chunk_size: int,
    needle_depth: float,
    seed: int,
    decode_steps: int,
    dtype_bytes: int,
    calibrated_bw_bps: float,
    theoretical_bw_bps: float,
    device: torch.device,
    native_rotary: Any,
    yarn_rotary: Any,
    native_max_pos: int,
) -> dict[str, Any]:
    """Run chunked prefill + last-token logits + FP16 VRAM KV decode and catch OOM cleanly."""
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

    kv_bpt = kv_bytes_per_token(
        num_layers=kv_spec.num_layers,
        num_kv_heads=kv_spec.num_kv_heads,
        head_dim=kv_spec.head_dim,
        bytes_per_elem=dtype_bytes,
    )
    active_kv_bytes = total_kv_bytes(
        seq_len=actual_ctx,
        num_layers=kv_spec.num_layers,
        num_kv_heads=kv_spec.num_kv_heads,
        head_dim=kv_spec.head_dim,
        bytes_per_elem=dtype_bytes,
    )
    roof_cal = decode_roofline(
        weight_bytes=kv_spec.weight_bytes,
        active_kv_bytes=active_kv_bytes,
        vram_bw_bytes_per_s=calibrated_bw_bps,
    )
    roof_theo = decode_roofline(
        weight_bytes=kv_spec.weight_bytes,
        active_kv_bytes=active_kv_bytes,
        vram_bw_bytes_per_s=theoretical_bw_bps,
    )

    input_ids = None
    pkv = None
    last_hidden = None
    logits = None
    cur_token = None
    step_out = None

    with HostMemorySampler() as ram_sampler:
        try:
            input_ids = encoded["input_ids"].to(device, non_blocking=False)
            del encoded

            torch.cuda.synchronize(device)
            t_prefill_start = time.perf_counter()
            with torch.inference_mode(), sdpa_kernel(
                [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
            ):
                pkv = DynamicCache()
                for start in range(0, actual_ctx, chunk_size):
                    chunk = input_ids[:, start : start + chunk_size]
                    chunk_out = model.model(
                        input_ids=chunk,
                        past_key_values=pkv,
                        use_cache=True,
                    )
                    pkv = chunk_out.past_key_values
                    last_hidden = chunk_out.last_hidden_state[:, -1:, :]
                    del chunk_out
                logits = model.lm_head(last_hidden)
                cur_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                del last_hidden, logits
                last_hidden = None
                logits = None
            torch.cuda.synchronize(device)
            ttft_s = time.perf_counter() - t_prefill_start

            first_id = int(cur_token.item())
            eos_id = tokenizer.eos_token_id
            answer_ids: list[int] = []
            hit_eos = eos_id is not None and first_id == eos_id
            if not hit_eos:
                answer_ids.append(first_id)

            step_times_s: list[float] = []
            for _ in range(decode_steps):
                torch.cuda.synchronize(device)
                t_step_start = time.perf_counter()
                with torch.inference_mode(), sdpa_kernel(
                    [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
                ):
                    step_out = model(
                        input_ids=cur_token,
                        past_key_values=pkv,
                        use_cache=True,
                    )
                    pkv = step_out.past_key_values
                    cur_token = step_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                torch.cuda.synchronize(device)
                step_times_s.append(time.perf_counter() - t_step_start)

                tok_id = int(cur_token.item())
                if not hit_eos:
                    if eos_id is not None and tok_id == eos_id:
                        hit_eos = True
                    else:
                        answer_ids.append(tok_id)

            prediction = tokenizer.decode(answer_ids, skip_special_tokens=True)
            niah = score_niah(prediction, sample.passkey)

            mean_tpot_s = sum(step_times_s) / len(step_times_s)
            decode_tok_s = 1.0 / mean_tpot_s
            pct_cal = achieved_bw_utilization(
                achieved_tok_per_s=decode_tok_s,
                weight_bytes=kv_spec.weight_bytes,
                active_kv_bytes=active_kv_bytes,
                vram_bw_bytes_per_s=calibrated_bw_bps,
            )
            pct_theo = achieved_bw_utilization(
                achieved_tok_per_s=decode_tok_s,
                weight_bytes=kv_spec.weight_bytes,
                active_kv_bytes=active_kv_bytes,
                vram_bw_bytes_per_s=theoretical_bw_bps,
            )

            peak_vram_alloc_mib = torch.cuda.max_memory_allocated(device) / MIB
            peak_vram_res_mib = torch.cuda.max_memory_reserved(device) / MIB
            nvml_used_mib = _get_nvml_used_mib(device.index or 0)
            gate = "PASS" if niah.exact_match else "FAIL_QUALITY_GATE"

            result: dict[str, Any] = {
                "target_context_len": target_ctx,
                "actual_context_len": actual_ctx,
                "rope_mode": "yarn_4x" if use_yarn else "native",
                "status": "OK",
                "gate": gate,
                "peak_vram_allocated_mib": round(peak_vram_alloc_mib, 2),
                "peak_vram_reserved_mib": round(peak_vram_res_mib, 2),
                "nvml_used_mib": round(nvml_used_mib, 2) if nvml_used_mib is not None else None,
                "kv_theoretical_mib": round(active_kv_bytes / MIB, 2),
                "kv_bytes_per_token": kv_bpt,
                "ttft_s": round(ttft_s, 4),
                "tpot_ms": round(mean_tpot_s * 1000.0, 3),
                "decode_tok_s": round(decode_tok_s, 3),
                "roofline_max_tok_s_calibrated": round(roof_cal.max_tok_per_s, 3),
                "roofline_max_tok_s_theoretical": round(roof_theo.max_tok_per_s, 3),
                "pct_roofline_bw_calibrated": round(pct_cal, 2),
                "pct_roofline_bw_theoretical": round(pct_theo, 2),
                "niah_expected": niah.expected,
                "niah_prediction": niah.raw_prediction,
                "niah_normalized": niah.normalized_prediction,
                "niah_exact_match": niah.exact_match,
                "niah_contains_match": niah.contains_match,
                "needle_depth": needle_depth,
                "needle_char_ratio": round(sample.needle_char_ratio, 4),
                "decode_steps": decode_steps,
                "chunk_size": chunk_size,
            }
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not _is_oom_error(exc):
                raise
            peak_vram_alloc_mib = torch.cuda.max_memory_allocated(device) / MIB
            peak_vram_res_mib = torch.cuda.max_memory_reserved(device) / MIB
            result = {
                "target_context_len": target_ctx,
                "actual_context_len": actual_ctx,
                "rope_mode": "yarn_4x" if use_yarn else "native",
                "status": "OOM",
                "gate": "FAIL_OOM",
                "peak_vram_allocated_mib": round(peak_vram_alloc_mib, 2),
                "peak_vram_reserved_mib": round(peak_vram_res_mib, 2),
                "nvml_used_mib": _get_nvml_used_mib(device.index or 0),
                "kv_theoretical_mib": round(active_kv_bytes / MIB, 2),
                "kv_bytes_per_token": kv_bpt,
                "ttft_s": None,
                "tpot_ms": None,
                "decode_tok_s": None,
                "roofline_max_tok_s_calibrated": round(roof_cal.max_tok_per_s, 3),
                "roofline_max_tok_s_theoretical": round(roof_theo.max_tok_per_s, 3),
                "pct_roofline_bw_calibrated": None,
                "pct_roofline_bw_theoretical": None,
                "niah_expected": sample.passkey,
                "niah_prediction": None,
                "niah_normalized": None,
                "niah_exact_match": False,
                "niah_contains_match": False,
                "needle_depth": needle_depth,
                "needle_char_ratio": round(sample.needle_char_ratio, 4),
                "chunk_size": chunk_size,
                "error": str(exc).splitlines()[0][:300],
            }
        finally:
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
    parser = argparse.ArgumentParser(description="StrataKV EXP-001 Chunked Prefill Baseline")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Local HF model directory")
    parser.add_argument(
        "--context-lengths",
        type=int,
        nargs="+",
        default=DEFAULT_CONTEXT_LENGTHS,
        help="Context lengths to sweep",
    )
    parser.add_argument("--chunk-size", type=int, default=512, help="Prefill chunk size in tokens")
    parser.add_argument("--needle-depth", type=float, default=0.5, help="NIAH needle depth [0..1]")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic NIAH seed")
    parser.add_argument("--decode-steps", type=int, default=32, help="Decode steps timed per point")
    parser.add_argument("--dtype", default="float16", help="Model dtype (default: float16)")
    parser.add_argument(
        "--vram-bw-gbps",
        type=float,
        default=CALIBRATED_VRAM_BW_GBPS,
        help="Calibrated GPU VRAM bandwidth in GB/s",
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH, help="JSON output path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is required for EXP-001 benchmark.")

    device = torch.device("cuda:0")
    dtype, dtype_bytes = _resolve_dtype(args.dtype)
    calibrated_bw_bps = args.vram_bw_gbps * 1e9
    theoretical_bw_bps = DELL_GTX_1050_TI.vram_bw_bytes_per_s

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

    _warmup_chunked(model, tokenizer, device)

    props = torch.cuda.get_device_properties(device)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "experiment": "EXP-001",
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
            "attn_implementation": getattr(model.config, "_attn_implementation", "sdpa"),
            "chunk_size": args.chunk_size,
            "max_position_embeddings": native_max_pos,
            "yarn_above_tokens": native_max_pos,
            "model_load_time_s": round(load_time_s, 3),
            "model_weight_bytes": weight_bytes,
            "model_weight_mib": round(weight_bytes / MIB, 2),
            "kv_spec": asdict(kv_spec),
            "kv_bytes_per_token": kv_bytes_per_token(
                kv_spec.num_layers, kv_spec.num_kv_heads, kv_spec.head_dim, dtype_bytes
            ),
            "vram_bw_gbps_calibrated": args.vram_bw_gbps,
            "vram_bw_gbps_theoretical": theoretical_bw_bps / 1e9,
            "needle_depth": args.needle_depth,
            "seed": args.seed,
            "decode_steps": args.decode_steps,
            "context_lengths": args.context_lengths,
        },
        "results": [],
    }

    print(
        f"EXP-001 loaded {kv_spec.name} ({payload['config']['model_weight_mib']} MiB, "
        f"chunk_size={args.chunk_size}) on {props.name}"
    )

    for ctx_len in args.context_lengths:
        row = run_single_context_chunked(
            model=model,
            tokenizer=tokenizer,
            kv_spec=kv_spec,
            target_ctx=ctx_len,
            chunk_size=args.chunk_size,
            needle_depth=args.needle_depth,
            seed=args.seed,
            decode_steps=args.decode_steps,
            dtype_bytes=dtype_bytes,
            calibrated_bw_bps=calibrated_bw_bps,
            theoretical_bw_bps=theoretical_bw_bps,
            device=device,
            native_rotary=native_rotary,
            yarn_rotary=yarn_rotary,
            native_max_pos=native_max_pos,
        )
        payload["results"].append(row)
        output_path.write_text(json.dumps(payload, indent=2))
        print(
            f"[ctx={row['actual_context_len']:>6}] status={row['status']:<3} "
            f"vram_alloc={row['peak_vram_allocated_mib']:>7.1f} MiB "
            f"kv_theo={row['kv_theoretical_mib']:>6.1f} MiB "
            f"ttft={str(row['ttft_s']):>7} s "
            f"tok/s={str(row['decode_tok_s']):>7} "
            f"roof_cal%={str(row['pct_roofline_bw_calibrated']):>6} "
            f"gate={row['gate']}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
