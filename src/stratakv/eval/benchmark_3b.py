"""EXP-006: Scaling StrataKV to Qwen2.5-3B-Instruct (4-bit NF4 weights + kivi_4bit KV)."""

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

import torch

from stratakv.cache import StrataKVCache, patch_qwen2_tiled_sdpa, self_speculative_generate
from stratakv.eval.benchmark_baseline import (
    MIB,
    HostMemorySampler,
    _chat_overhead_tokens,
    _format_prompt,
    run_single_context,
)
from stratakv.eval.benchmark_chunked import CALIBRATED_VRAM_BW_GBPS, build_rotary_embeddings
from stratakv.eval.benchmark_m1 import CALIBRATED_PCIE_H2D_GBPS
from stratakv.eval.niah import generate_niah_prompt, score_niah
from stratakv.eval.roofline import (
    ModelKVSpec,
    achieved_bw_utilization,
    decode_roofline,
)

DEFAULT_3B_MODEL_PATH = "/home/cedricjoel2/strata-kv/models/Qwen2.5-3B-Instruct"
DEFAULT_OUTPUT_PATH = "runs/exp006_qwen3b.json"
DEFAULT_BASELINE_CTXS = [2048, 4096, 8192, 16384, 32768]
DEFAULT_PRIMARY_CTXS = [8192, 32768, 65536, 100000]
DEFAULT_VERIFY_DEPTHS = [0.15, 0.50, 0.85]

# Run sparse policies immediately after cooldown, then dense control for clean unthrottled clocks.
EXP006B_POLICIES: list[dict[str, Any]] = [
    {"exp_id": "EXP-006b-quest-k64", "policy": "quest_lru", "dense_layers": 0, "early_layer_top_k": 64},
    {"exp_id": "EXP-006b-quest-k128", "policy": "quest_lru", "dense_layers": 0, "early_layer_top_k": 128},
    {"exp_id": "EXP-006b-hcd4-k64", "policy": "h_cd4_munch_physarum", "dense_layers": 0, "early_layer_top_k": 64},
    {"exp_id": "EXP-006b-dense", "policy": "dense", "dense_layers": 0, "early_layer_top_k": None},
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


def _load_3b_model_and_tokenizer(model_path: str, device: torch.device) -> tuple[Any, Any, int]:
    """Load 4-bit NF4 Qwen2.5-3B-Instruct via stratakv.cache.load_qwen_4bit and measure weight VRAM."""
    from stratakv.cache import load_qwen_4bit

    gc.collect()
    torch.cuda.empty_cache()
    base_alloc = torch.cuda.memory_allocated(device)
    model, tokenizer = load_qwen_4bit(model_path, use_yarn=False, device=device)
    torch.cuda.synchronize(device)
    weight_vram_bytes = max(1, int(torch.cuda.memory_allocated(device) - base_alloc))
    return model, tokenizer, weight_vram_bytes


def _prefill_3b(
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
        group_size=32,
        top_k_pages=top_k_pages,
        dense_layers=0,
        early_layer_count=2,
        early_layer_top_k=64,
        pin_memory=True,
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
    with patch_qwen2_tiled_sdpa(model, tile_size=tile_size), torch.inference_mode():
        last_hidden = None
        for start in range(0, actual_ctx, chunk_size):
            chunk = input_ids[:, start : start + chunk_size]
            chunk_out = model.model(input_ids=chunk, past_key_values=pkv, use_cache=True)
            last_hidden = chunk_out.last_hidden_state[:, -1:, :]
            del chunk_out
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
    pkv: StrataKVCache,
    first_token: torch.Tensor,
    policy: str,
    tile_size: int,
    decode_steps: int,
    device: torch.device,
    dense_layers: int = 0,
    early_layer_top_k: int | None = None,
) -> tuple[list[int], str, list[float], dict[str, Any], dict[str, Any], float, float]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    pkv.restore_prefill()
    policy_kwargs: dict[str, Any] = {"dense_layers": dense_layers}
    if early_layer_top_k is not None:
        policy_kwargs["early_layer_top_k"] = early_layer_top_k
    pkv.set_decode_policy(policy, **policy_kwargs)

    telem_before = pkv.telemetry()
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
            out = model(input_ids=cur_token, past_key_values=pkv, use_cache=True)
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

    telem_after = pkv.telemetry()
    pred = tokenizer.decode(answer_ids, skip_special_tokens=True)
    dec_alloc = torch.cuda.max_memory_allocated(device) / MIB
    dec_res = torch.cuda.max_memory_reserved(device) / MIB
    return all_ids, pred, step_times, telem_before, telem_after, dec_alloc, dec_res


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="StrataKV EXP-006 Qwen2.5-3B-Instruct 4-bit NF4 Benchmark")
    parser.add_argument("--model", default=DEFAULT_3B_MODEL_PATH)
    parser.add_argument("--baseline-ctxs", type=int, nargs="+", default=DEFAULT_BASELINE_CTXS)
    parser.add_argument("--primary-ctxs", type=int, nargs="+", default=DEFAULT_PRIMARY_CTXS)
    parser.add_argument("--verify-depths", type=float, nargs="+", default=DEFAULT_VERIFY_DEPTHS)
    parser.add_argument("--triforce-ctx", type=int, default=32768)
    parser.add_argument("--triforce-gamma", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--tile-size", type=int, default=8192)
    parser.add_argument("--page-size", type=int, default=32)
    parser.add_argument("--sink-tokens", type=int, default=16)
    parser.add_argument("--residual-tokens", type=int, default=128)
    parser.add_argument("--top-k-pages", type=int, default=64)
    parser.add_argument("--lru-total-slots", type=int, default=None)
    parser.add_argument("--cooldown-seconds", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--skip-baseline", action="store_true")
    parser.add_argument("--skip-stratakv", action="store_true")
    parser.add_argument("--skip-triforce", action="store_true")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is required for EXP-006.")

    device = torch.device("cuda:0")
    model, tokenizer, weight_bytes = _load_3b_model_and_tokenizer(args.model, device)
    kv_spec = ModelKVSpec.from_hf_config(model.config, name=Path(args.model).name, weight_bytes=weight_bytes)
    native_max_pos = int(getattr(model.config, "max_position_embeddings", 32768))
    native_rotary, yarn_rotary = build_rotary_embeddings(
        model, device, yarn_factor=4.0, original_max_pos=native_max_pos
    )

    props = torch.cuda.get_device_properties(device)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing = (
        json.loads(output_path.read_text())
        if output_path.exists() and (args.skip_baseline or args.skip_stratakv or args.skip_triforce)
        else {}
    )

    payload: dict[str, Any] = {
        "experiment": "EXP-006",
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
            "model_weight_vram_mib": round(weight_bytes / MIB, 2),
            "kv_spec": asdict(kv_spec),
            "vram_bw_gbps_calibrated": CALIBRATED_VRAM_BW_GBPS,
            "pcie_h2d_gbps_calibrated": CALIBRATED_PCIE_H2D_GBPS,
            "lru_total_slots": args.lru_total_slots,
            "cooldown_seconds": args.cooldown_seconds,
            "seed": args.seed,
            "decode_steps": args.decode_steps,
        },
        "exp006a_naive_nf4_baseline": existing.get("exp006a_naive_nf4_baseline", []) if args.skip_baseline else [],
        "exp006b_stratakv_3b": existing.get("exp006b_stratakv_3b", []) if args.skip_stratakv else [],
        "exp006c_triforce_3b": existing.get("exp006c_triforce_3b", []) if args.skip_triforce else [],
    }

    vram_bw_bytes = CALIBRATED_VRAM_BW_GBPS * 1e9
    pcie_bw_bytes = CALIBRATED_PCIE_H2D_GBPS * 1e9

    # --- EXP-006a: Naive NF4 3B unchunked baseline ---
    if not args.skip_baseline:
        model.model.rotary_emb = native_rotary
        for ctx_len in args.baseline_ctxs:
            row = run_single_context(
                model=model,
                tokenizer=tokenizer,
                kv_spec=kv_spec,
                target_ctx=ctx_len,
                needle_depth=0.50,
                seed=args.seed,
                decode_steps=args.decode_steps,
                dtype_bytes=2,
                vram_bw_bytes_per_s=vram_bw_bytes,
                device=device,
            )
            payload["exp006a_naive_nf4_baseline"].append(row)
            output_path.write_text(json.dumps(payload, indent=2))
            print(
                f"[EXP-006a ctx={row['actual_context_len']}] status={row['status']} "
                f"vram={row['peak_vram_allocated_mib']} MiB tok/s={row.get('decode_tok_s')} gate={row['gate']}",
                flush=True,
            )
            if row["status"] == "OOM":
                break

    # --- EXP-006b: StrataKV kivi_4bit on 4-bit NF4 3B ---
    if not args.skip_stratakv:
        sweep_points: list[tuple[int, float]] = []
        for ctx_len in args.primary_ctxs:
            if ctx_len == 32768:
                for d in args.verify_depths:
                    sweep_points.append((ctx_len, d))
            else:
                sweep_points.append((ctx_len, 0.50))

        for ctx_len, depth in sweep_points:
            pkv, sample, first_tok, ttft_s, pre_alloc, pre_res, actual_ctx = _prefill_3b(
                model=model,
                tokenizer=tokenizer,
                target_ctx=ctx_len,
                needle_depth=depth,
                seed=args.seed,
                chunk_size=args.chunk_size,
                tile_size=args.tile_size,
                page_size=args.page_size,
                sink_tokens=args.sink_tokens,
                residual_tokens=args.residual_tokens,
                top_k_pages=args.top_k_pages,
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
            for p_cfg in EXP006B_POLICIES:
                gpu_pre = _read_gpu_telemetry()
                with HostMemorySampler() as ram_s:
                    _, pred, step_t, tb, ta, dec_alloc, dec_res = _run_autoregressive_decode(
                        model=model,
                        tokenizer=tokenizer,
                        pkv=pkv,
                        first_token=first_tok,
                        policy=p_cfg["policy"],
                        tile_size=args.tile_size,
                        decode_steps=args.decode_steps,
                        device=device,
                        dense_layers=p_cfg["dense_layers"],
                        early_layer_top_k=p_cfg["early_layer_top_k"],
                    )
                gpu_post = _read_gpu_telemetry()
                niah = score_niah(pred, sample.passkey)
                mean_tpot = sum(step_t) / len(step_t)
                tok_s = 1.0 / mean_tpot
                if p_cfg["policy"] == "dense":
                    dense_tok_s = tok_s

                d_h2d = int(ta["pcie_h2d_bytes"]) - int(tb["pcie_h2d_bytes"])
                d_hits = int(ta.get("lru_hits", 0)) - int(tb.get("lru_hits", 0))
                d_misses = int(ta.get("lru_misses", 0)) - int(tb.get("lru_misses", 0))
                d_deq = int(ta.get("dequant_pages", 0)) - int(tb.get("dequant_pages", 0))
                d_fetched = int(ta.get("pages_fetched", 0)) - int(tb.get("pages_fetched", 0))
                lru_tot = d_hits + d_misses

                decode_h2d_bytes_per_tok = d_h2d / args.decode_steps
                active_kv_bytes = float(ta.get("vram_kv_bytes", 0)) + float(decode_h2d_bytes_per_tok)
                pcie_exposed_s = decode_h2d_bytes_per_tok / pcie_bw_bytes
                roof_vram = decode_roofline(
                    weight_bytes=weight_bytes,
                    active_kv_bytes=active_kv_bytes,
                    vram_bw_bytes_per_s=vram_bw_bytes,
                    pcie_exposed_s=0.0,
                )
                roof_eff = decode_roofline(
                    weight_bytes=weight_bytes,
                    active_kv_bytes=active_kv_bytes,
                    vram_bw_bytes_per_s=vram_bw_bytes,
                    pcie_exposed_s=pcie_exposed_s,
                )
                pct_vram_roof = achieved_bw_utilization(
                    achieved_tok_per_s=tok_s,
                    weight_bytes=weight_bytes,
                    active_kv_bytes=active_kv_bytes,
                    vram_bw_bytes_per_s=vram_bw_bytes,
                )
                pct_eff_roof = (tok_s / roof_eff.max_tok_per_s) * 100.0

                row = {
                    "exp_id": p_cfg["exp_id"],
                    "policy": p_cfg["policy"],
                    "dense_layers": p_cfg["dense_layers"],
                    "early_layer_top_k": p_cfg["early_layer_top_k"],
                    "actual_context_len": actual_ctx,
                    "needle_depth": depth,
                    "cooldown_seconds": cool_s,
                    "gpu_pre_decode": gpu_pre,
                    "gpu_post_decode": gpu_post,
                    "peak_vram_allocated_mib": round(max(pre_alloc, dec_alloc), 2),
                    "decode_vram_allocated_mib": round(dec_alloc, 2),
                    "ram_kv_mib": ta["ram_kv_mib"],
                    "lru_vram_mib": ta.get("lru_vram_mib", 0.0),
                    "mean_pages_fetched_per_step": round(d_fetched / args.decode_steps, 2),
                    "mean_dequant_pages_per_step": round(d_deq / args.decode_steps, 2),
                    "lru_hit_rate_pct": round(d_hits / lru_tot * 100.0, 2) if lru_tot > 0 else 0.0,
                    "decode_pcie_h2d_mb_per_tok": round(decode_h2d_bytes_per_tok / 1e6, 3),
                    "ttft_s": round(ttft_s, 4),
                    "tpot_ms": round(mean_tpot * 1000.0, 3),
                    "decode_tok_s": round(tok_s, 3),
                    "roofline_vram_tok_s": round(roof_vram.max_tok_per_s, 3),
                    "roofline_eff_tok_s": round(roof_eff.max_tok_per_s, 3),
                    "pct_vram_roofline_bw": round(pct_vram_roof, 2),
                    "pct_eff_roofline_bw": round(pct_eff_roof, 2),
                    "speedup_vs_dense": 1.0,
                    "niah_expected": niah.expected,
                    "niah_prediction": niah.raw_prediction,
                    "niah_exact_match": niah.exact_match,
                    "gate": "PASS" if niah.exact_match else "FAIL_QUALITY_GATE",
                    "peak_host_rss_mib": round(ram_s.peak_rss_bytes / MIB, 2),
                }
                sweep_rows.append(row)

            for r in sweep_rows:
                if dense_tok_s and dense_tok_s > 0:
                    r["speedup_vs_dense"] = round(r["decode_tok_s"] / dense_tok_s, 2)
                payload["exp006b_stratakv_3b"].append(r)
                print(
                    f"[{r['exp_id']} ctx={actual_ctx} d={depth:.2f}] "
                    f"vram={r['peak_vram_allocated_mib']:.1f} h2d={r['decode_pcie_h2d_mb_per_tok']:.2f} "
                    f"tok/s={r['decode_tok_s']:.2f} ({r['speedup_vs_dense']}x) gate={r['gate']}",
                    flush=True,
                )
            output_path.write_text(json.dumps(payload, indent=2))
            pkv.reset()
            del pkv, first_tok, sample
            gc.collect()
            torch.cuda.empty_cache()

    # --- EXP-006c: TriForce Lossless Self-Speculation on 3B at 32k ---
    if not args.skip_triforce:
        pkv, sample, first_tok, ttft_s, pre_alloc, pre_res, actual_ctx = _prefill_3b(
            model=model,
            tokenizer=tokenizer,
            target_ctx=args.triforce_ctx,
            needle_depth=0.50,
            seed=args.seed,
            chunk_size=args.chunk_size,
            tile_size=args.tile_size,
            page_size=args.page_size,
            sink_tokens=args.sink_tokens,
            residual_tokens=args.residual_tokens,
            top_k_pages=args.top_k_pages,
            lru_total_slots=args.lru_total_slots,
            device=device,
            native_rotary=native_rotary,
            yarn_rotary=yarn_rotary,
            native_max_pos=native_max_pos,
        )
        if args.triforce_ctx >= 32768 and args.cooldown_seconds > 0:
            time.sleep(min(45.0, args.cooldown_seconds))

        gpu_pre_t = _read_gpu_telemetry()
        target_ids, target_pred, target_t, _, _, dec_alloc, _ = _run_autoregressive_decode(
            model=model,
            tokenizer=tokenizer,
            pkv=pkv,
            first_token=first_tok,
            policy="dense",
            tile_size=args.tile_size,
            decode_steps=args.decode_steps,
            device=device,
        )
        gpu_post_t = _read_gpu_telemetry()
        target_tok_s = 1.0 / (sum(target_t) / len(target_t))
        target_niah = score_niah(target_pred, sample.passkey)
        target_gen_only = target_ids[1 : 1 + args.decode_steps]
        payload["exp006c_triforce_3b"].append(
            {
                "exp_id": "EXP-006c-kivi4bit-target",
                "variant": "autoregressive_dense",
                "gamma": None,
                "actual_context_len": actual_ctx,
                "gpu_pre_decode": gpu_pre_t,
                "gpu_post_decode": gpu_post_t,
                "peak_vram_allocated_mib": round(max(pre_alloc, dec_alloc), 2),
                "net_tok_s": round(target_tok_s, 3),
                "speedup_vs_target": 1.0,
                "bit_exact_match": True,
                "niah_exact_match": target_niah.exact_match,
                "gate": "PASS" if target_niah.exact_match else "FAIL_QUALITY_GATE",
            }
        )

        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        pkv.restore_prefill()
        gpu_pre_s = _read_gpu_telemetry()
        spec_res = self_speculative_generate(
            model=model,
            cache=pkv,
            initial_token=first_tok,
            max_new_tokens=args.decode_steps,
            gamma=args.triforce_gamma,
            target_policy="dense",
            draft_top_k_pages=32,
            patch_model=True,
            tile_size=args.tile_size,
        )
        gpu_post_s = _read_gpu_telemetry()
        spec_ids = list(spec_res.token_ids)[: args.decode_steps]
        bit_exact = spec_ids == target_gen_only[: len(spec_ids)]
        eos_id = tokenizer.eos_token_id
        ans = [int(first_tok.item())]
        for tid in spec_ids:
            if eos_id is not None and tid == eos_id:
                break
            ans.append(tid)
        spec_pred = tokenizer.decode(ans, skip_special_tokens=True)
        spec_niah = score_niah(spec_pred, sample.passkey)
        spec_alloc = torch.cuda.max_memory_allocated(device) / MIB
        net_tok_s = float(spec_res.net_tok_s)
        spd = round(net_tok_s / target_tok_s, 2)
        spec_row = {
            "exp_id": f"EXP-006c-kivi4bit-g{args.triforce_gamma}",
            "variant": f"triforce_gamma_{args.triforce_gamma}",
            "gamma": args.triforce_gamma,
            "actual_context_len": actual_ctx,
            "gpu_pre_decode": gpu_pre_s,
            "gpu_post_decode": gpu_post_s,
            "peak_vram_allocated_mib": round(max(pre_alloc, spec_alloc), 2),
            "accepted_tokens": spec_res.accepted_tokens,
            "draft_tokens": spec_res.draft_tokens,
            "verify_steps": spec_res.verify_steps,
            "mean_tau": round(float(spec_res.mean_tau), 3),
            "acceptance_rate": round(float(spec_res.acceptance_rate), 4),
            "draft_time_s": round(float(spec_res.draft_time_s), 4),
            "verify_time_s": round(float(spec_res.verify_time_s), 4),
            "net_tok_s": round(net_tok_s, 3),
            "speedup_vs_target": spd,
            "bit_exact_match": bit_exact,
            "niah_expected": spec_niah.expected,
            "niah_prediction": spec_niah.raw_prediction,
            "niah_exact_match": spec_niah.exact_match,
            "gate": "PASS" if (bit_exact and spec_niah.exact_match) else "FAIL_QUALITY_GATE",
        }
        payload["exp006c_triforce_3b"].append(spec_row)
        output_path.write_text(json.dumps(payload, indent=2))
        print(
            f"[EXP-006c ctx={actual_ctx} g={args.triforce_gamma}] "
            f"tau={spec_row['mean_tau']:.2f} net={spec_row['net_tok_s']:.2f} tok/s ({spd}x) "
            f"exact={bit_exact} gate={spec_row['gate']}",
            flush=True,
        )
        pkv.reset()
        del pkv, first_tok, sample
        gc.collect()
        torch.cuda.empty_cache()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
