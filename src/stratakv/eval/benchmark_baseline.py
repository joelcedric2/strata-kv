"""EXP-000: Naive HuggingFace PyTorch baseline benchmark & roofline calibration."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import resource
import sys
import threading
import time
from typing import Any

import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from stratakv.eval.niah import generate_niah_prompt, score_niah
from stratakv.eval.roofline import (
    DELL_GTX_1050_TI,
    ModelKVSpec,
    achieved_bw_utilization,
    decode_roofline,
    kv_bytes_per_token,
    total_kv_bytes,
)

DEFAULT_MODEL_PATH = "/home/cedricjoel2/strata-kv/models/Qwen2.5-1.5B-Instruct"
DEFAULT_CONTEXT_LENGTHS = [2048, 4096, 8192, 16384, 32768, 65536, 100000]
DEFAULT_OUTPUT_PATH = "runs/exp000_baseline.json"
MIB = 1024 * 1024


class HostMemorySampler:
    """Background RSS sampler to capture per-run peak host memory on Linux."""

    def __init__(self, interval_s: float = 0.02) -> None:
        self._proc = psutil.Process()
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.baseline_rss_bytes = 0
        self.peak_rss_bytes = 0

    def __enter__(self) -> "HostMemorySampler":
        self.baseline_rss_bytes = self._proc.memory_info().rss
        self.peak_rss_bytes = self.baseline_rss_bytes
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.is_set():
            rss = self._proc.memory_info().rss
            if rss > self.peak_rss_bytes:
                self.peak_rss_bytes = rss
            self._stop.wait(self._interval_s)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        rss = self._proc.memory_info().rss
        if rss > self.peak_rss_bytes:
            self.peak_rss_bytes = rss


def _get_nvml_used_mib(device_index: int = 0) -> float | None:
    """Query total GPU VRAM used via nvidia-ml-py / pynvml if available."""
    try:
        import pynvml  # type: ignore[import-not-found]

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        used_mib = float(info.used) / MIB
        pynvml.nvmlShutdown()
        return used_mib
    except Exception:
        return None


def _resolve_dtype(name: str) -> tuple[torch.dtype, int]:
    mapping = {
        "float16": (torch.float16, 2),
        "fp16": (torch.float16, 2),
        "bfloat16": (torch.bfloat16, 2),
        "bf16": (torch.bfloat16, 2),
        "float32": (torch.float32, 4),
        "fp32": (torch.float32, 4),
    }
    key = name.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[key]


def _format_prompt(tokenizer: Any, raw_prompt: str) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": raw_prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return raw_prompt


def _chat_overhead_tokens(tokenizer: Any) -> int:
    if not getattr(tokenizer, "chat_template", None):
        return 0
    empty_wrapped = tokenizer.apply_chat_template(
        [{"role": "user", "content": ""}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return len(tokenizer.encode(empty_wrapped, add_special_tokens=False))


def _warmup(model: Any, tokenizer: Any, device: torch.device) -> None:
    prompt = _format_prompt(tokenizer, "Count to three: 1, 2,")
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.inference_mode():
        out = model(input_ids=inputs["input_ids"], use_cache=True)
        pkv = out.past_key_values
        tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        for _ in range(3):
            step_out = model(input_ids=tok, past_key_values=pkv, use_cache=True)
            pkv = step_out.past_key_values
            tok = step_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    del inputs, out, pkv, tok, step_out
    torch.cuda.synchronize(device)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)


def _is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def run_single_context(
    model: Any,
    tokenizer: Any,
    kv_spec: ModelKVSpec,
    target_ctx: int,
    needle_depth: float,
    seed: int,
    decode_steps: int,
    dtype_bytes: int,
    vram_bw_bytes_per_s: float,
    device: torch.device,
) -> dict[str, Any]:
    """Run one NIAH + prefill/decode benchmark point and catch OOM cleanly."""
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
    roof = decode_roofline(
        weight_bytes=kv_spec.weight_bytes,
        active_kv_bytes=active_kv_bytes,
        vram_bw_bytes_per_s=vram_bw_bytes_per_s,
    )

    input_ids = None
    out = None
    past_key_values = None
    cur_token = None
    step_out = None

    with HostMemorySampler() as ram_sampler:
        try:
            input_ids = encoded["input_ids"].to(device, non_blocking=False)
            del encoded

            torch.cuda.synchronize(device)
            t_prefill_start = time.perf_counter()
            with torch.inference_mode():
                out = model(input_ids=input_ids, use_cache=True)
                past_key_values = out.past_key_values
                cur_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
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
                with torch.inference_mode():
                    step_out = model(
                        input_ids=cur_token,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                    past_key_values = step_out.past_key_values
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
            pct_roofline = achieved_bw_utilization(
                achieved_tok_per_s=decode_tok_s,
                weight_bytes=kv_spec.weight_bytes,
                active_kv_bytes=active_kv_bytes,
                vram_bw_bytes_per_s=vram_bw_bytes_per_s,
            )

            peak_vram_alloc_mib = torch.cuda.max_memory_allocated(device) / MIB
            peak_vram_res_mib = torch.cuda.max_memory_reserved(device) / MIB
            nvml_used_mib = _get_nvml_used_mib(device.index or 0)
            gate = "PASS" if niah.exact_match else "FAIL_QUALITY_GATE"

            result: dict[str, Any] = {
                "target_context_len": target_ctx,
                "actual_context_len": actual_ctx,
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
                "roofline_max_tok_s": round(roof.max_tok_per_s, 3),
                "pct_roofline_bw": round(pct_roofline, 2),
                "niah_expected": niah.expected,
                "niah_prediction": niah.raw_prediction,
                "niah_normalized": niah.normalized_prediction,
                "niah_exact_match": niah.exact_match,
                "niah_contains_match": niah.contains_match,
                "needle_depth": needle_depth,
                "needle_char_ratio": round(sample.needle_char_ratio, 4),
                "decode_steps": decode_steps,
            }
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not _is_oom_error(exc):
                raise
            peak_vram_alloc_mib = torch.cuda.max_memory_allocated(device) / MIB
            peak_vram_res_mib = torch.cuda.max_memory_reserved(device) / MIB
            result = {
                "target_context_len": target_ctx,
                "actual_context_len": actual_ctx,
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
                "roofline_max_tok_s": round(roof.max_tok_per_s, 3),
                "pct_roofline_bw": None,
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
            del input_ids, out, past_key_values, cur_token, step_out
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
    parser = argparse.ArgumentParser(description="StrataKV EXP-000 Naive HF Baseline")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Local HF model directory")
    parser.add_argument(
        "--context-lengths",
        type=int,
        nargs="+",
        default=DEFAULT_CONTEXT_LENGTHS,
        help="Context lengths to sweep",
    )
    parser.add_argument("--needle-depth", type=float, default=0.5, help="NIAH needle depth [0..1]")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic NIAH seed")
    parser.add_argument("--decode-steps", type=int, default=32, help="Decode steps timed per point")
    parser.add_argument("--dtype", default="float16", help="Model dtype (default: float16)")
    parser.add_argument(
        "--attn-implementation",
        default=None,
        help="Optional HF attn_implementation override (e.g. sdpa, eager)",
    )
    parser.add_argument(
        "--vram-bw-gbps",
        type=float,
        default=DELL_GTX_1050_TI.vram_bw_bytes_per_s / 1e9,
        help="Peak GPU VRAM bandwidth in GB/s (decimal 1e9 B/s)",
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH, help="JSON output path")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is required for EXP-000 baseline benchmark.")

    device = torch.device("cuda:0")
    dtype, dtype_bytes = _resolve_dtype(args.dtype)
    vram_bw_bytes_per_s = args.vram_bw_gbps * 1e9

    model_path = Path(args.model)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)

    load_kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "low_cpu_mem_usage": True,
        "local_files_only": True,
    }
    if args.attn_implementation is not None:
        load_kwargs["attn_implementation"] = args.attn_implementation

    t_load_start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs).to(device)
    model.eval()
    torch.cuda.synchronize(device)
    load_time_s = time.perf_counter() - t_load_start

    weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    kv_spec = ModelKVSpec.from_hf_config(
        model.config,
        name=model_path.name,
        weight_bytes=weight_bytes,
    )

    _warmup(model, tokenizer, device)

    props = torch.cuda.get_device_properties(device)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "experiment": "EXP-000",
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
            "attn_implementation": getattr(model.config, "_attn_implementation", "default"),
            "max_position_embeddings": getattr(model.config, "max_position_embeddings", None),
            "model_load_time_s": round(load_time_s, 3),
            "model_weight_bytes": weight_bytes,
            "model_weight_mib": round(weight_bytes / MIB, 2),
            "kv_spec": asdict(kv_spec),
            "kv_bytes_per_token": kv_bytes_per_token(
                kv_spec.num_layers, kv_spec.num_kv_heads, kv_spec.head_dim, dtype_bytes
            ),
            "vram_bw_gbps": args.vram_bw_gbps,
            "needle_depth": args.needle_depth,
            "seed": args.seed,
            "decode_steps": args.decode_steps,
            "context_lengths": args.context_lengths,
        },
        "results": [],
    }

    print(
        f"Loaded {kv_spec.name} ({payload['config']['model_weight_mib']} MiB weights, "
        f"attn={payload['config']['attn_implementation']}) on {props.name} "
        f"({payload['environment']['gpu_total_vram_mib']} MiB VRAM)"
    )

    for ctx_len in args.context_lengths:
        row = run_single_context(
            model=model,
            tokenizer=tokenizer,
            kv_spec=kv_spec,
            target_ctx=ctx_len,
            needle_depth=args.needle_depth,
            seed=args.seed,
            decode_steps=args.decode_steps,
            dtype_bytes=dtype_bytes,
            vram_bw_bytes_per_s=vram_bw_bytes_per_s,
            device=device,
        )
        payload["results"].append(row)
        output_path.write_text(json.dumps(payload, indent=2))
        print(
            f"[ctx={row['actual_context_len']:>6}] status={row['status']:<3} "
            f"vram_alloc={row['peak_vram_allocated_mib']:>7.1f} MiB "
            f"ram_rss={row['peak_host_rss_mib']:>7.1f} MiB "
            f"ttft={str(row['ttft_s']):>7} s "
            f"tok/s={str(row['decode_tok_s']):>7} "
            f"roof%={str(row['pct_roofline_bw']):>6} "
            f"gate={row['gate']}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
