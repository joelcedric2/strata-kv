"""EXP-004: Milestone 3 Early-Layer Sparse Ablation & TriForce Lossless Self-Speculation."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from stratakv.cache import StrataKVCache, patch_qwen2_tiled_sdpa, self_speculative_generate
from stratakv.eval.benchmark_baseline import (
    DEFAULT_MODEL_PATH,
    MIB,
    HostMemorySampler,
    _chat_overhead_tokens,
    _format_prompt,
    _resolve_dtype,
)
from stratakv.eval.benchmark_chunked import CALIBRATED_VRAM_BW_GBPS, build_rotary_embeddings
from stratakv.eval.benchmark_m1 import CALIBRATED_PCIE_H2D_GBPS
from stratakv.eval.niah import generate_niah_prompt, score_niah
from stratakv.eval.roofline import ModelKVSpec

DEFAULT_OUTPUT_PATH = "runs/exp004_milestone3.json"

EARLY_LAYER_VARIANTS: list[dict[str, Any]] = [
    {"exp_id": "EXP-004a-ctrl", "label": "dense_layers=2", "dense_layers": 2, "early_layer_count": 2, "early_layer_top_k": None},
    {"exp_id": "EXP-004a-dl1", "label": "dense_layers=1,early_k=128", "dense_layers": 1, "early_layer_count": 2, "early_layer_top_k": 128},
    {"exp_id": "EXP-004a-dl0-k128", "label": "dense_layers=0,early_k=128", "dense_layers": 0, "early_layer_count": 2, "early_layer_top_k": 128},
    {"exp_id": "EXP-004a-dl0-k64", "label": "dense_layers=0,early_k=64", "dense_layers": 0, "early_layer_count": 2, "early_layer_top_k": 64},
]


def _prefill_m3(
    model: Any,
    tokenizer: Any,
    mode: str,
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
    early_layer_count: int,
    early_layer_top_k: int | None,
    lru_total_slots: int,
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
        mode=mode,
        decode_policy="dense",
        page_size=page_size,
        sink_tokens=sink_tokens,
        residual_tokens=residual_tokens,
        top_k_pages=top_k_pages,
        dense_layers=dense_layers,
        early_layer_count=early_layer_count,
        early_layer_top_k=early_layer_top_k,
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
    dense_layers: int | None = None,
    early_layer_top_k: int | None = None,
) -> tuple[list[int], str, list[float], dict[str, Any], dict[str, Any], float, float]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    pkv.restore_prefill()
    policy_kwargs: dict[str, Any] = {"early_layer_top_k": early_layer_top_k}
    if dense_layers is not None:
        policy_kwargs["dense_layers"] = dense_layers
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
    parser = argparse.ArgumentParser(description="StrataKV EXP-004 Milestone 3 Benchmark")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--early-ctxs", type=int, nargs="+", default=[32768, 65536, 100000])
    parser.add_argument("--early-depths", type=float, nargs="+", default=[0.15, 0.50, 0.85])
    parser.add_argument("--spec-ctxs", type=int, nargs="+", default=[32768, 100000])
    parser.add_argument("--gammas", type=int, nargs="+", default=[3, 4])
    parser.add_argument("--skip-early", action="store_true")
    parser.add_argument("--skip-spec", action="store_true")
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--tile-size", type=int, default=8192)
    parser.add_argument("--page-size", type=int, default=32)
    parser.add_argument("--sink-tokens", type=int, default=16)
    parser.add_argument("--residual-tokens", type=int, default=128)
    parser.add_argument("--top-k-pages", type=int, default=64)
    parser.add_argument("--lru-total-slots", type=int, default=4480)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is required for EXP-004.")

    device = torch.device("cuda:0")
    dtype, _ = _resolve_dtype(args.dtype)
    model_path = Path(args.model)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=dtype,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device).eval()
    torch.cuda.synchronize(device)

    weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    kv_spec = ModelKVSpec.from_hf_config(model.config, name=model_path.name, weight_bytes=weight_bytes)
    native_max_pos = int(getattr(model.config, "max_position_embeddings", 32768))
    native_rotary, yarn_rotary = build_rotary_embeddings(model, device, yarn_factor=4.0, original_max_pos=native_max_pos)

    props = torch.cuda.get_device_properties(device)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    existing_payload = (
        json.loads(output_path.read_text())
        if output_path.exists() and (args.skip_early or args.skip_spec)
        else {}
    )

    payload: dict[str, Any] = {
        "experiment": "EXP-004",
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
            "model_path": str(model_path),
            "model_weight_mib": round(weight_bytes / MIB, 2),
            "kv_spec": asdict(kv_spec),
            "vram_bw_gbps_calibrated": CALIBRATED_VRAM_BW_GBPS,
            "pcie_h2d_gbps_calibrated": CALIBRATED_PCIE_H2D_GBPS,
            "seed": args.seed,
            "decode_steps": args.decode_steps,
        },
        "exp004a_early_layer": existing_payload.get("exp004a_early_layer", []) if args.skip_early else [],
        "exp004b_triforce_speculative": existing_payload.get("exp004b_triforce_speculative", []) if args.skip_spec else [],
    }

    if not args.skip_early:
        sweep_points: list[tuple[int, float]] = []
        for ctx_len in args.early_ctxs:
            if ctx_len == 32768:
                for d in args.early_depths:
                    sweep_points.append((ctx_len, d))
            else:
                sweep_points.append((ctx_len, 0.50))

        for ctx_len, depth in sweep_points:
            pkv, sample, first_tok, ttft_s, pre_alloc, pre_res, actual_ctx = _prefill_m3(
                model=model,
                tokenizer=tokenizer,
                mode="kivi_4bit",
                target_ctx=ctx_len,
                needle_depth=depth,
                seed=args.seed,
                chunk_size=args.chunk_size,
                tile_size=args.tile_size,
                page_size=args.page_size,
                sink_tokens=args.sink_tokens,
                residual_tokens=args.residual_tokens,
                top_k_pages=args.top_k_pages,
                dense_layers=0,
                early_layer_count=2,
                early_layer_top_k=128,
                lru_total_slots=args.lru_total_slots,
                device=device,
                native_rotary=native_rotary,
                yarn_rotary=yarn_rotary,
                native_max_pos=native_max_pos,
            )
            ctrl_tok_s: float | None = None
            for var in EARLY_LAYER_VARIANTS:
                with HostMemorySampler() as ram_s:
                    _, pred, step_t, tb, ta, dec_alloc, dec_res = _run_autoregressive_decode(
                        model=model,
                        tokenizer=tokenizer,
                        pkv=pkv,
                        first_token=first_tok,
                        policy="quest_lru",
                        tile_size=args.tile_size,
                        decode_steps=args.decode_steps,
                        device=device,
                        dense_layers=var["dense_layers"],
                        early_layer_top_k=var["early_layer_top_k"],
                    )
                niah = score_niah(pred, sample.passkey)
                mean_tpot = sum(step_t) / len(step_t)
                tok_s = 1.0 / mean_tpot
                if var["dense_layers"] == 2:
                    ctrl_tok_s = tok_s
                spd = round(tok_s / ctrl_tok_s, 2) if ctrl_tok_s else 1.0

                d_h2d = int(ta["pcie_h2d_bytes"]) - int(tb["pcie_h2d_bytes"])
                d_hits = int(ta.get("lru_hits", 0)) - int(tb.get("lru_hits", 0))
                d_misses = int(ta.get("lru_misses", 0)) - int(tb.get("lru_misses", 0))
                d_deq = int(ta.get("dequant_pages", 0)) - int(tb.get("dequant_pages", 0))
                d_fetched = int(ta.get("pages_fetched", 0)) - int(tb.get("pages_fetched", 0))
                lru_tot = d_hits + d_misses

                row = {
                    "exp_id": var["exp_id"],
                    "label": var["label"],
                    "dense_layers": var["dense_layers"],
                    "early_layer_top_k": var["early_layer_top_k"],
                    "actual_context_len": actual_ctx,
                    "needle_depth": depth,
                    "peak_vram_allocated_mib": round(max(pre_alloc, dec_alloc), 2),
                    "decode_vram_allocated_mib": round(dec_alloc, 2),
                    "ram_kv_mib": ta["ram_kv_mib"],
                    "mean_pages_fetched_per_step": round(d_fetched / args.decode_steps, 2),
                    "mean_dequant_pages_per_step": round(d_deq / args.decode_steps, 2),
                    "lru_hit_rate_pct": round(d_hits / lru_tot * 100.0, 2) if lru_tot > 0 else 0.0,
                    "decode_pcie_h2d_mb_per_tok": round(d_h2d / args.decode_steps / 1e6, 3),
                    "ttft_s": round(ttft_s, 4),
                    "tpot_ms": round(mean_tpot * 1000.0, 3),
                    "decode_tok_s": round(tok_s, 3),
                    "speedup_vs_dl2": spd,
                    "niah_expected": niah.expected,
                    "niah_prediction": niah.raw_prediction,
                    "niah_exact_match": niah.exact_match,
                    "gate": "PASS" if niah.exact_match else "FAIL_QUALITY_GATE",
                    "peak_host_rss_mib": round(ram_s.peak_rss_bytes / MIB, 2),
                }
                payload["exp004a_early_layer"].append(row)
                output_path.write_text(json.dumps(payload, indent=2))
                print(
                    f"[{var['exp_id']} ctx={actual_ctx} d={depth:.2f}] "
                    f"deq={row['mean_dequant_pages_per_step']:.1f} h2d={row['decode_pcie_h2d_mb_per_tok']:.2f} "
                    f"tok/s={row['decode_tok_s']:.2f} ({spd}x) gate={row['gate']}"
                )
            pkv.reset()
            del pkv, first_tok, sample
            gc.collect()
            torch.cuda.empty_cache()

    if not args.skip_spec:
        for mode in ("fp16_offload", "kivi_4bit"):
            for ctx_len in args.spec_ctxs:
                pkv, sample, first_tok, ttft_s, pre_alloc, pre_res, actual_ctx = _prefill_m3(
                    model=model,
                    tokenizer=tokenizer,
                    mode=mode,
                    target_ctx=ctx_len,
                    needle_depth=0.50,
                    seed=args.seed,
                    chunk_size=args.chunk_size,
                    tile_size=args.tile_size,
                    page_size=args.page_size,
                    sink_tokens=args.sink_tokens,
                    residual_tokens=args.residual_tokens,
                    top_k_pages=args.top_k_pages,
                    dense_layers=0,
                    early_layer_count=2,
                    early_layer_top_k=128,
                    lru_total_slots=args.lru_total_slots,
                    device=device,
                    native_rotary=native_rotary,
                    yarn_rotary=yarn_rotary,
                    native_max_pos=native_max_pos,
                )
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
                target_tok_s = 1.0 / (sum(target_t) / len(target_t))
                target_niah = score_niah(target_pred, sample.passkey)
                target_gen_only = target_ids[1 : 1 + args.decode_steps]
                payload["exp004b_triforce_speculative"].append(
                    {
                        "exp_id": f"EXP-004b-{mode}-target",
                        "mode": mode,
                        "variant": "autoregressive_dense",
                        "gamma": None,
                        "actual_context_len": actual_ctx,
                        "peak_vram_allocated_mib": round(max(pre_alloc, dec_alloc), 2),
                        "net_tok_s": round(target_tok_s, 3),
                        "speedup_vs_target": 1.0,
                        "bit_exact_match": True,
                        "niah_exact_match": target_niah.exact_match,
                        "gate": "PASS" if target_niah.exact_match else "FAIL_QUALITY_GATE",
                    }
                )
                output_path.write_text(json.dumps(payload, indent=2))

                for gamma in args.gammas:
                    gc.collect()
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                    pkv.restore_prefill()
                    spec_res = self_speculative_generate(
                        model=model,
                        cache=pkv,
                        initial_token=first_tok,
                        max_new_tokens=args.decode_steps,
                        gamma=gamma,
                        target_policy="dense",
                        draft_top_k_pages=32,
                        patch_model=True,
                        tile_size=args.tile_size,
                    )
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

                    row = {
                        "exp_id": f"EXP-004b-{mode}-g{gamma}",
                        "mode": mode,
                        "variant": f"triforce_gamma_{gamma}",
                        "gamma": gamma,
                        "actual_context_len": actual_ctx,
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
                    payload["exp004b_triforce_speculative"].append(row)
                    output_path.write_text(json.dumps(payload, indent=2))
                    print(
                        f"[EXP-004b {mode} ctx={actual_ctx} g={gamma}] "
                        f"tau={row['mean_tau']:.2f} net={row['net_tok_s']:.2f} tok/s ({spd}x) "
                        f"exact={bit_exact} gate={row['gate']}"
                    )

                pkv.reset()
                del pkv, first_tok, sample
                gc.collect()
                torch.cuda.empty_cache()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
