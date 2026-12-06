"""EXP-008: Scaling StrataKV to Qwen2.5-14B-Instruct (14.7B Params on 4 GB VRAM + 14.8 GiB RAM)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from stratakv.cache import StrataKVCache, patch_qwen2_tiled_sdpa
from stratakv.eval.benchmark_baseline import (
    MIB,
    HostMemorySampler,
    _chat_overhead_tokens,
    _format_prompt,
    _get_nvml_used_mib,
    _is_oom_error,
    run_single_context,
)
from stratakv.eval.benchmark_chunked import CALIBRATED_VRAM_BW_GBPS, build_rotary_embeddings
from stratakv.eval.benchmark_m1 import CALIBRATED_PCIE_H2D_GBPS
from stratakv.eval.niah import generate_niah_prompt, score_niah
from stratakv.eval.roofline import ModelKVSpec

DEFAULT_14B_MODEL_PATH = "/home/cedricjoel2/strata-kv/models/Qwen2.5-14B-Instruct"
DEFAULT_OUTPUT_PATH = "runs/exp008_qwen14b.json"
DEFAULT_OFFLOAD_CTXS = [2048]
DEFAULT_PRIMARY_CTXS = [8192, 32768, 65536, 100000]
DEFAULT_VERIFY_DEPTHS = [0.15, 0.50, 0.85]

EXP008B_POLICIES: list[dict[str, Any]] = [
    {"exp_id": "EXP-008b-quest-k64", "policy": "quest_lru", "dense_layers": 0, "early_layer_top_k": 64},
    {"exp_id": "EXP-008b-hcd4-k64", "policy": "h_cd4_munch_physarum", "dense_layers": 0, "early_layer_top_k": 64},
    {"exp_id": "EXP-008b-dense", "policy": "dense", "dense_layers": 0, "early_layer_top_k": None},
]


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


def _host_mem_snapshot() -> dict[str, float]:
    vm = psutil.virtual_memory()
    sw = psutil.swap_memory()
    rss = psutil.Process().memory_info().rss
    return {
        "rss_mib": round(rss / MIB, 2),
        "system_ram_used_mib": round(vm.used / MIB, 2),
        "swap_used_mib": round(sw.used / MIB, 2),
    }


def _run_naive_all_gpu_14b(model_path: str, device: torch.device) -> dict[str, Any]:
    """Attempt naive all-GPU 4-bit NF4 load of 14B on 4 GB VRAM and record OOM cleanly."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    quant_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = None
    with HostMemorySampler() as ram_s:
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                quantization_config=quant_cfg,
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True,
                local_files_only=True,
                device_map={"": 0},
            )
            peak_mib = torch.cuda.max_memory_allocated(device) / MIB
            res = {
                "variant": "naive_all_gpu_4bit_nf4",
                "target_context_len": 0,
                "status": "OK",
                "gate": "PASS",
                "peak_vram_allocated_mib": round(peak_mib, 2),
                "nvml_used_mib": _get_nvml_used_mib(device.index or 0),
                "peak_host_rss_mib": round(ram_s.peak_rss_bytes / MIB, 2),
                "swap_used_mib": round(psutil.swap_memory().used / MIB, 2),
            }
        except (torch.cuda.OutOfMemoryError, RuntimeError, ValueError) as exc:
            peak_mib = torch.cuda.max_memory_allocated(device) / MIB
            res = {
                "variant": "naive_all_gpu_4bit_nf4",
                "target_context_len": 0,
                "status": "OOM" if _is_oom_error(exc) else "ERROR",
                "gate": "FAIL_OOM",
                "peak_vram_allocated_mib": round(peak_mib, 2),
                "nvml_used_mib": _get_nvml_used_mib(device.index or 0),
                "peak_host_rss_mib": round(ram_s.peak_rss_bytes / MIB, 2),
                "swap_used_mib": round(psutil.swap_memory().used / MIB, 2),
                "error": str(exc).splitlines()[0][:300],
            }
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()
    return res


def _run_hf_accelerate_offload_14b(
    model_path: str,
    offload_ctxs: list[int],
    seed: int,
    decode_steps: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Benchmark naive HF accelerate CPU-offloaded 4-bit NF4 (device_map='auto') at 2k."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    quant_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        llm_int8_enable_fp32_cpu_offload=True,
    )
    rows: list[dict[str, Any]] = []
    model = None
    tokenizer = None
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=quant_cfg,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            local_files_only=True,
            device_map="auto",
            max_memory={0: "3400MiB", "cpu": "11GiB"},
        ).eval()
        weight_bytes = int(torch.cuda.memory_allocated(device))
        kv_spec = ModelKVSpec.from_hf_config(model.config, name="Qwen2.5-14B-Instruct-hf-auto", weight_bytes=weight_bytes)
        for ctx_len in offload_ctxs:
            row = run_single_context(
                model=model,
                tokenizer=tokenizer,
                kv_spec=kv_spec,
                target_ctx=ctx_len,
                needle_depth=0.50,
                seed=seed,
                decode_steps=decode_steps,
                dtype_bytes=2,
                vram_bw_bytes_per_s=CALIBRATED_VRAM_BW_GBPS * 1e9,
                device=device,
            )
            row["variant"] = "hf_accelerate_auto_offload_4bit"
            row["swap_used_mib"] = round(psutil.swap_memory().used / MIB, 2)
            rows.append(row)
            print(
                f"[EXP-008a hf_auto ctx={row['actual_context_len']}] status={row['status']} "
                f"vram={row['peak_vram_allocated_mib']} tok/s={row.get('decode_tok_s')} gate={row['gate']}",
                flush=True,
            )
            if row["status"] == "OOM":
                break
    except Exception as exc:
        rows.append(
            {
                "variant": "hf_accelerate_auto_offload_4bit",
                "target_context_len": offload_ctxs[0] if offload_ctxs else 0,
                "status": "OOM" if _is_oom_error(exc) else "ERROR",
                "gate": "FAIL_OOM" if _is_oom_error(exc) else "FAIL_ERROR",
                "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated(device) / MIB, 2),
                "swap_used_mib": round(psutil.swap_memory().used / MIB, 2),
                "error": str(exc).splitlines()[0][:300],
            }
        )
    finally:
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    return rows


def _prefill_14b(
    model: Any,
    tokenizer: Any,
    target_ctx: int,
    needle_depth: float,
    seed: int,
    chunk_size: int,
    tile_size: int,
    page_size: int,
    group_size: int,
    sink_tokens: int,
    residual_tokens: int,
    top_k_pages: int,
    pin_kv_memory: bool,
    lru_total_slots: int | None,
    device: torch.device,
    native_rotary: Any,
    yarn_rotary: Any,
    native_max_pos: int,
) -> tuple[StrataKVCache, Any, torch.Tensor, float, float, float, int]:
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

    model.model.rotary_emb = yarn_rotary if actual_ctx > native_max_pos else native_rotary

    pkv = StrataKVCache(
        mode="kivi_4bit",
        decode_policy="dense",
        page_size=page_size,
        sink_tokens=sink_tokens,
        residual_tokens=residual_tokens,
        local_window_tokens=512,
        group_size=group_size,
        top_k_pages=top_k_pages,
        dense_layers=0,
        early_layer_count=12,
        early_layer_top_k=64,
        pin_memory=pin_kv_memory,
        enable_async_prefetch=True,
        enable_quest_metadata=True,
        enable_fmm_metadata=False,
        lru_total_slots=lru_total_slots,
        config=model.config,
    )
    input_ids = encoded["input_ids"].to(device, non_blocking=False)
    del encoded

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    next_report = 8192
    with patch_qwen2_tiled_sdpa(model, tile_size=tile_size), torch.inference_mode():
        last_hidden = None
        for start in range(0, actual_ctx, chunk_size):
            end = min(actual_ctx, start + chunk_size)
            chunk = input_ids[:, start:end]
            chunk_out = model.model(input_ids=chunk, past_key_values=pkv, use_cache=True)
            last_hidden = chunk_out.last_hidden_state[:, -1:, :]
            del chunk_out
            if end >= next_report or end == actual_ctx:
                elapsed = time.perf_counter() - t0
                snap = _host_mem_snapshot()
                print(
                    f"  [prefill ctx={actual_ctx} d={needle_depth:.2f}] {end}/{actual_ctx} tok "
                    f"({elapsed:.1f}s, rss={snap['rss_mib']:.0f} MiB, swap={snap['swap_used_mib']:.0f} MiB)",
                    flush=True,
                )
                next_report += 8192
        logits = model.lm_head(last_hidden)
        first_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        del last_hidden, logits
    torch.cuda.synchronize(device)
    ttft_s = time.perf_counter() - t0

    pkv.snapshot_prefill()
    pre_alloc = torch.cuda.max_memory_allocated(device) / MIB
    pre_res = torch.cuda.max_memory_reserved(device) / MIB
    del input_ids
    gc.collect()
    torch.cuda.empty_cache()
    return pkv, sample, first_token, ttft_s, pre_alloc, pre_res, actual_ctx


def _run_autoregressive_decode(
    model: Any,
    tokenizer: Any,
    streamer: Any,
    pkv: StrataKVCache,
    first_token: torch.Tensor,
    policy: str,
    tile_size: int,
    decode_steps: int,
    device: torch.device,
    dense_layers: int = 0,
    early_layer_top_k: int | None = None,
) -> tuple[list[int], str, list[float], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], float, float]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    pkv.restore_prefill()
    policy_kwargs: dict[str, Any] = {"dense_layers": dense_layers}
    if early_layer_top_k is not None:
        policy_kwargs["early_layer_top_k"] = early_layer_top_k
    pkv.set_decode_policy(policy, **policy_kwargs)

    kv_before = pkv.telemetry()
    w_before = streamer.telemetry() if streamer is not None else {}
    cur_token = first_token.clone()
    first_id = int(cur_token.item())
    eos_id = tokenizer.eos_token_id
    all_ids = [first_id]
    answer_ids: list[int] = []
    hit_eos = eos_id is not None and first_id == eos_id
    if not hit_eos:
        answer_ids.append(first_id)

    step_times: list[float] = []
    with patch_qwen2_tiled_sdpa(model, tile_size=tile_size), torch.inference_mode():
        for _ in range(decode_steps):
            torch.cuda.synchronize(device)
            t_s = time.perf_counter()
            out = model(input_ids=cur_token, past_key_values=pkv, use_cache=True, logits_to_keep=1)
            cur_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            torch.cuda.synchronize(device)
            step_times.append(time.perf_counter() - t_s)

            tid = int(cur_token.item())
            all_ids.append(tid)
            if not hit_eos:
                if eos_id is not None and tid == eos_id:
                    hit_eos = True
                else:
                    answer_ids.append(tid)

    kv_after = pkv.telemetry()
    w_after = streamer.telemetry() if streamer is not None else {}
    pred = tokenizer.decode(answer_ids, skip_special_tokens=True)
    dec_alloc = torch.cuda.max_memory_allocated(device) / MIB
    dec_res = torch.cuda.max_memory_reserved(device) / MIB
    return all_ids, pred, step_times, kv_before, kv_after, w_before, w_after, dec_alloc, dec_res


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="StrataKV EXP-008 Qwen2.5-14B-Instruct 4-bit Unified Streaming")
    parser.add_argument("--model", default=DEFAULT_14B_MODEL_PATH)
    parser.add_argument("--offload-ctxs", type=int, nargs="+", default=DEFAULT_OFFLOAD_CTXS)
    parser.add_argument("--primary-ctxs", type=int, nargs="+", default=DEFAULT_PRIMARY_CTXS)
    parser.add_argument("--verify-depths", type=float, nargs="+", default=DEFAULT_VERIFY_DEPTHS)
    parser.add_argument("--num-resident-layers", default="auto")
    parser.add_argument("--reserve-vram-mib", type=float, default=1550.0)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--tile-size", type=int, default=1024)
    parser.add_argument("--page-size", type=int, default=64)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--sink-tokens", type=int, default=16)
    parser.add_argument("--residual-tokens", type=int, default=128)
    parser.add_argument("--top-k-pages", type=int, default=32)
    parser.add_argument("--pin-kv", action="store_true")
    parser.add_argument("--lru-total-slots", type=int, default=None)
    parser.add_argument("--cooldown-seconds", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--dense-long-steps", type=int, default=16)
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--skip-stratakv", action="store_true")
    parser.add_argument("--resume-stratakv", action="store_true")
    parser.add_argument("--hf-auto-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is required for EXP-008.")

    device = torch.device("cuda:0")
    if args.hf_auto_worker:
        rows = _run_hf_accelerate_offload_14b(
            model_path=args.model,
            offload_ctxs=args.offload_ctxs,
            seed=args.seed,
            decode_steps=args.decode_steps,
            device=device,
        )
        print("HF_AUTO_JSON:" + json.dumps(rows), flush=True)
        return 0

    props = torch.cuda.get_device_properties(device)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing = (
        json.loads(output_path.read_text())
        if output_path.exists() and (args.skip_baseline or args.skip_stratakv or args.resume_stratakv)
        else {}
    )

    payload: dict[str, Any] = {
        "experiment": "EXP-008",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "environment": {
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "gpu_name": props.name,
            "gpu_total_vram_mib": round(props.total_memory / MIB, 2),
        },
        "config": {
            "model_path": args.model,
            "vram_bw_gbps_calibrated": CALIBRATED_VRAM_BW_GBPS,
            "pcie_h2d_gbps_calibrated": CALIBRATED_PCIE_H2D_GBPS,
            "num_resident_layers": args.num_resident_layers,
            "reserve_vram_mib": args.reserve_vram_mib,
            "page_size": args.page_size,
            "group_size": args.group_size,
            "pin_kv_memory": bool(args.pin_kv),
            "lru_total_slots": args.lru_total_slots,
            "cooldown_seconds": args.cooldown_seconds,
            "seed": args.seed,
            "decode_steps": args.decode_steps,
            "dense_long_steps": args.dense_long_steps,
        },
        "exp008a_baselines": existing.get("exp008a_baselines", []) if args.skip_baseline else [],
        "exp008b_stratakv_14b": existing.get("exp008b_stratakv_14b", []) if (args.skip_stratakv or args.resume_stratakv) else [],
    }

    if not args.skip_baseline:
        all_gpu_row = _run_naive_all_gpu_14b(args.model, device)
        payload["exp008a_baselines"].append(all_gpu_row)
        output_path.write_text(json.dumps(payload, indent=2))
        print(
            f"[EXP-008a all_gpu] status={all_gpu_row['status']} vram={all_gpu_row['peak_vram_allocated_mib']} MiB "
            f"gate={all_gpu_row['gate']}",
            flush=True,
        )
        # Isolate HF accelerate device_map='auto' in a subprocess so Linux OOM-killer (SIGKILL)
        # during unquantized shard loading is recorded cleanly without killing the parent runner.
        worker_cmd = [
            sys.executable,
            "-m",
            "stratakv.eval.benchmark_14b",
            "--hf-auto-worker",
            "--model",
            args.model,
            "--seed",
            str(args.seed),
            "--decode-steps",
            str(args.decode_steps),
            "--offload-ctxs",
            *[str(c) for c in args.offload_ctxs],
        ]
        proc = subprocess.run(worker_cmd, capture_output=True, text=True, timeout=600)
        hf_rows: list[dict[str, Any]] = []
        for line in proc.stdout.splitlines():
            if line.startswith("HF_AUTO_JSON:"):
                hf_rows = json.loads(line[len("HF_AUTO_JSON:") :])
        if not hf_rows:
            err_tail = (proc.stderr.strip().splitlines() or proc.stdout.strip().splitlines() or [""])[-1][:300]
            hf_rows = [
                {
                    "variant": "hf_accelerate_auto_offload_4bit",
                    "target_context_len": args.offload_ctxs[0] if args.offload_ctxs else 0,
                    "status": "HOST_OOM_SIGKILL" if proc.returncode in (-9, 137) else f"CRASH_RC_{proc.returncode}",
                    "gate": "FAIL_OOM",
                    "returncode": proc.returncode,
                    "swap_used_mib": round(psutil.swap_memory().used / MIB, 2),
                    "error": f"Worker exited rc={proc.returncode} during HF accelerate CPU-offload load: {err_tail}",
                }
            ]
        print(
            f"[EXP-008a hf_auto] status={hf_rows[-1].get('status')} gate={hf_rows[-1].get('gate')} "
            f"rc={proc.returncode}",
            flush=True,
        )
        payload["exp008a_baselines"].extend(hf_rows)
        output_path.write_text(json.dumps(payload, indent=2))

    if not args.skip_stratakv:
        from stratakv.cache import load_qwen_tiered_4bit

        res_arg: int | str = args.num_resident_layers
        if isinstance(res_arg, str) and res_arg.isdigit():
            res_arg = int(res_arg)
        model, tokenizer, streamer = load_qwen_tiered_4bit(
            args.model,
            num_resident_layers=res_arg,
            use_yarn=False,
            device=device,
            reserve_vram_mib=args.reserve_vram_mib,
        )
        try:
            native_max_pos = int(getattr(model.config, "max_position_embeddings", 32768))
            native_rotary, yarn_rotary = build_rotary_embeddings(
                model, device, yarn_factor=4.0, original_max_pos=native_max_pos
            )
            w_init = streamer.telemetry()
            payload["config"]["streamer_init"] = w_init
            payload["config"]["kv_spec"] = asdict(ModelKVSpec.from_hf_config(model.config, name=Path(args.model).name))

            sweep_points: list[tuple[int, float]] = []
            for ctx_len in args.primary_ctxs:
                if ctx_len == 32768:
                    for d in args.verify_depths:
                        sweep_points.append((ctx_len, d))
                else:
                    sweep_points.append((ctx_len, 0.50))

            for ctx_len, depth in sweep_points:
                if args.resume_stratakv:
                    done_rows = [
                        r
                        for r in payload["exp008b_stratakv_14b"]
                        if abs(int(r.get("actual_context_len", 0)) - ctx_len) <= 512
                        and abs(float(r.get("needle_depth", -1.0)) - depth) < 1e-6
                    ]
                    if len(done_rows) >= len(EXP008B_POLICIES):
                        print(f"[EXP-008b resume] skipping completed ctx~{ctx_len} d={depth:.2f}", flush=True)
                        continue

                pkv = None
                try:
                    pkv, sample, first_tok, ttft_s, pre_alloc, pre_res, actual_ctx = _prefill_14b(
                        model=model,
                        tokenizer=tokenizer,
                        target_ctx=ctx_len,
                        needle_depth=depth,
                        seed=args.seed,
                        chunk_size=args.chunk_size,
                        tile_size=args.tile_size,
                        page_size=args.page_size,
                        group_size=args.group_size,
                        sink_tokens=args.sink_tokens,
                        residual_tokens=args.residual_tokens,
                        top_k_pages=args.top_k_pages,
                        pin_kv_memory=bool(args.pin_kv),
                        lru_total_slots=args.lru_total_slots,
                        device=device,
                        native_rotary=native_rotary,
                        yarn_rotary=yarn_rotary,
                        native_max_pos=native_max_pos,
                    )

                    cool_s = args.cooldown_seconds if ctx_len >= 65536 else (min(45.0, args.cooldown_seconds) if ctx_len >= 32768 else 0.0)
                    if cool_s > 0:
                        time.sleep(cool_s)

                    sweep_rows: list[dict[str, Any]] = []
                    dense_tok_s: float | None = None
                    for p_cfg in EXP008B_POLICIES:
                        n_steps = (
                            args.dense_long_steps
                            if (p_cfg["policy"] == "dense" and ctx_len >= 65536)
                            else args.decode_steps
                        )
                        gpu_pre = _read_gpu_telemetry()
                        with HostMemorySampler() as ram_s:
                            _, pred, step_t, kv_b, kv_a, w_b, w_a, dec_alloc, dec_res = _run_autoregressive_decode(
                                model=model,
                                tokenizer=tokenizer,
                                streamer=streamer,
                                pkv=pkv,
                                first_token=first_tok,
                                policy=p_cfg["policy"],
                                tile_size=args.tile_size,
                                decode_steps=n_steps,
                                device=device,
                                dense_layers=p_cfg["dense_layers"],
                                early_layer_top_k=p_cfg["early_layer_top_k"],
                            )
                        gpu_post = _read_gpu_telemetry()
                        mem_snap = _host_mem_snapshot()
                        niah = score_niah(pred, sample.passkey)
                        mean_tpot = sum(step_t) / len(step_t)
                        tok_s = 1.0 / mean_tpot
                        if p_cfg["policy"] == "dense":
                            dense_tok_s = tok_s

                        d_kv_h2d = int(kv_a["pcie_h2d_bytes"]) - int(kv_b["pcie_h2d_bytes"])
                        d_w_h2d = int(w_a.get("weight_pcie_h2d_bytes", 0)) - int(w_b.get("weight_pcie_h2d_bytes", 0))
                        d_hits = int(kv_a.get("lru_hits", 0)) - int(kv_b.get("lru_hits", 0))
                        d_misses = int(kv_a.get("lru_misses", 0)) - int(kv_b.get("lru_misses", 0))
                        d_deq = int(kv_a.get("dequant_pages", 0)) - int(kv_b.get("dequant_pages", 0))
                        d_fetched = int(kv_a.get("pages_fetched", 0)) - int(kv_b.get("pages_fetched", 0))
                        lru_tot = d_hits + d_misses

                        kv_h2d_mb = d_kv_h2d / n_steps / 1e6
                        w_h2d_mb = d_w_h2d / n_steps / 1e6

                        row = {
                            "exp_id": p_cfg["exp_id"],
                            "policy": p_cfg["policy"],
                            "dense_layers": p_cfg["dense_layers"],
                            "early_layer_top_k": p_cfg["early_layer_top_k"],
                            "decode_steps": n_steps,
                            "actual_context_len": actual_ctx,
                            "needle_depth": depth,
                            "cooldown_seconds": cool_s,
                            "gpu_pre_decode": gpu_pre,
                            "gpu_post_decode": gpu_post,
                            "peak_vram_allocated_mib": round(max(pre_alloc, dec_alloc), 2),
                            "decode_vram_allocated_mib": round(dec_alloc, 2),
                            "resident_layers": w_a.get("resident_layers"),
                            "offloaded_layers": w_a.get("offloaded_layers"),
                            "resident_weight_mib": w_a.get("resident_weight_mib"),
                            "pinned_weight_mib": w_a.get("pinned_weight_mib"),
                            "ram_kv_mib": kv_a["ram_kv_mib"],
                            "lru_vram_mib": kv_a.get("lru_vram_mib", 0.0),
                            "mean_pages_fetched_per_step": round(d_fetched / n_steps, 2),
                            "mean_dequant_pages_per_step": round(d_deq / n_steps, 2),
                            "lru_hit_rate_pct": round(d_hits / lru_tot * 100.0, 2) if lru_tot > 0 else 0.0,
                            "weight_pcie_h2d_mb_per_tok": round(w_h2d_mb, 3),
                            "kv_pcie_h2d_mb_per_tok": round(kv_h2d_mb, 3),
                            "total_pcie_h2d_mb_per_tok": round(w_h2d_mb + kv_h2d_mb, 3),
                            "ttft_s": round(ttft_s, 4),
                            "tpot_ms": round(mean_tpot * 1000.0, 3),
                            "decode_tok_s": round(tok_s, 3),
                            "speedup_vs_dense": 1.0,
                            "niah_expected": niah.expected,
                            "niah_prediction": niah.raw_prediction,
                            "niah_exact_match": niah.exact_match,
                            "gate": "PASS" if niah.exact_match else "FAIL_QUALITY_GATE",
                            "peak_host_rss_mib": round(ram_s.peak_rss_bytes / MIB, 2),
                            "system_ram_used_mib": mem_snap["system_ram_used_mib"],
                            "swap_used_mib": mem_snap["swap_used_mib"],
                        }
                        sweep_rows.append(row)

                    for r in sweep_rows:
                        if dense_tok_s and dense_tok_s > 0:
                            r["speedup_vs_dense"] = round(r["decode_tok_s"] / dense_tok_s, 2)
                        payload["exp008b_stratakv_14b"].append(r)
                        print(
                            f"[{r['exp_id']} ctx={actual_ctx} d={depth:.2f}] "
                            f"vram={r['peak_vram_allocated_mib']:.1f} swap={r['swap_used_mib']:.0f} "
                            f"tok/s={r['decode_tok_s']:.2f} ({r['speedup_vs_dense']}x) gate={r['gate']}",
                            flush=True,
                        )
                    output_path.write_text(json.dumps(payload, indent=2))
                except (torch.cuda.OutOfMemoryError, MemoryError, RuntimeError) as exc:
                    mem_snap = _host_mem_snapshot()
                    err_row = {
                        "exp_id": "EXP-008b-oom",
                        "target_context_len": ctx_len,
                        "needle_depth": depth,
                        "status": "OOM",
                        "gate": "FAIL_OOM",
                        "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated(device) / MIB, 2),
                        "peak_host_rss_mib": mem_snap["rss_mib"],
                        "system_ram_used_mib": mem_snap["system_ram_used_mib"],
                        "swap_used_mib": mem_snap["swap_used_mib"],
                        "error": str(exc).splitlines()[0][:300],
                    }
                    payload["exp008b_stratakv_14b"].append(err_row)
                    output_path.write_text(json.dumps(payload, indent=2))
                    print(f"[EXP-008b ctx={ctx_len} d={depth:.2f}] OOM: {err_row['error']}", flush=True)
                    break
                finally:
                    if pkv is not None:
                        pkv.reset()
                        del pkv
                    gc.collect()
                    torch.cuda.empty_cache()
        finally:
            streamer.detach()
            del model, streamer
            gc.collect()
            torch.cuda.empty_cache()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
