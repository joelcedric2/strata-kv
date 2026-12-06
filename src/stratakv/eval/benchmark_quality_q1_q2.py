"""EXP-009: Non-NIAH Quality Audit (Q1 WikiText-2 Perplexity & Q2 4-Needle Multi-Needle).

Closes Open Questions Q1 and Q2 on Qwen2.5-3B-Instruct (4-bit NF4 weights on GTX 1050 Ti):
- EXP-009a (Q1): 8,192-token context + 256-token teacher-forced WikiText-2 continuation
  comparing `fp16_offload (dense)`, `kivi_4bit (dense)`, `quest_lru`, `h_cd2_fmm`,
  `h_cd4_munch_physarum`, and `kivi_2bit (dense)` negative control on exact Perplexity,
  KL divergence vs FP16 KV, and Top-1 token agreement.
- EXP-009b (Q2): 32,768-token 4-Needle Multi-Needle retrieval comparing `dense`, `quest_lru`,
  `h_cd2_fmm`, and `h_cd4_munch_physarum` on `kivi_4bit`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import time
from typing import Any

from huggingface_hub import hf_hub_download
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from stratakv.cache import StrataKVCache, patch_qwen2_tiled_sdpa
from stratakv.eval.benchmark_3b import (
    DEFAULT_3B_MODEL_PATH,
    _load_3b_model_and_tokenizer,
    _read_gpu_telemetry,
)
from stratakv.eval.benchmark_baseline import MIB, _format_prompt
from stratakv.eval.benchmark_chunked import build_rotary_embeddings

DEFAULT_OUTPUT_PATH = "runs/exp009_quality_q1_q2.json"

EXP009A_VARIANTS: list[dict[str, Any]] = [
    {"id": "fp16_offload_dense", "mode": "fp16_offload", "policy": "dense", "fmm": False},
    {"id": "kivi_4bit_dense", "mode": "kivi_4bit", "policy": "dense", "fmm": True},
    {"id": "kivi_4bit_quest_k64", "mode": "kivi_4bit", "policy": "quest_lru", "fmm": True},
    {"id": "kivi_4bit_hcd2_fmm_k64", "mode": "kivi_4bit", "policy": "h_cd2_fmm", "fmm": True},
    {"id": "kivi_4bit_hcd4_k64", "mode": "kivi_4bit", "policy": "h_cd4_munch_physarum", "fmm": True},
    {"id": "kivi_2bit_dense_neg", "mode": "kivi_2bit", "policy": "dense", "fmm": False},
]

EXP009B_POLICIES: list[dict[str, Any]] = [
    {"id": "mn_kivi4_dense", "policy": "dense"},
    {"id": "mn_kivi4_quest_k64", "policy": "quest_lru"},
    {"id": "mn_kivi4_hcd2_fmm_k64", "policy": "h_cd2_fmm"},
    {"id": "mn_kivi4_hcd4_k64", "policy": "h_cd4_munch_physarum"},
]


def _load_wikitext2_token_ids(tokenizer: Any, needed_tokens: int) -> list[int]:
    parquet_path = hf_hub_download(
        "Salesforce/wikitext",
        filename="wikitext-2-raw-v1/test-00000-of-00001.parquet",
        repo_type="dataset",
    )
    table = pq.read_table(parquet_path)
    lines = [t for t in table["text"].to_pylist() if isinstance(t, str) and t.strip()]
    joined = "\n\n".join(lines)
    ids = tokenizer.encode(joined, add_special_tokens=False)
    if len(ids) < needed_tokens:
        raise RuntimeError(f"WikiText-2 test split only had {len(ids)} tokens < {needed_tokens}")
    return ids[:needed_tokens]


def _prefill_token_ids(
    model: Any,
    token_ids: list[int],
    mode: str,
    enable_fmm: bool,
    chunk_size: int,
    tile_size: int,
    device: torch.device,
) -> tuple[StrataKVCache, torch.Tensor, float]:
    gc.collect()
    torch.cuda.empty_cache()
    pkv = StrataKVCache(
        mode=mode,
        decode_policy="dense",
        page_size=32,
        sink_tokens=16,
        residual_tokens=128,
        local_window_tokens=512,
        group_size=32,
        top_k_pages=64,
        dense_layers=0,
        early_layer_count=2,
        early_layer_top_k=64,
        pin_memory=True,
        enable_async_prefetch=True,
        enable_quest_metadata=True,
        enable_fmm_metadata=enable_fmm,
        config=model.config,
    )
    ids_t = torch.tensor([token_ids], dtype=torch.long, device=device)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with patch_qwen2_tiled_sdpa(model, tile_size=tile_size), torch.inference_mode():
        last_hidden = None
        for start in range(0, len(token_ids), chunk_size):
            chunk = ids_t[:, start : start + chunk_size]
            out = model.model(input_ids=chunk, past_key_values=pkv, use_cache=True)
            last_hidden = out.last_hidden_state[:, -1:, :]
            del out
        last_logits = model.lm_head(last_hidden)[:, -1, :].float().cpu()
    torch.cuda.synchronize(device)
    ttft_s = time.perf_counter() - t0
    pkv.snapshot_prefill()
    del ids_t
    gc.collect()
    torch.cuda.empty_cache()
    return pkv, last_logits, ttft_s


def _eval_wikitext_continuation(
    model: Any,
    pkv: StrataKVCache,
    first_logits_cpu: torch.Tensor,
    eval_ids: list[int],
    policy: str,
    tile_size: int,
    device: torch.device,
    ref_log_probs: list[torch.Tensor] | None,
    ref_top1: list[int] | None,
) -> tuple[dict[str, Any], list[torch.Tensor], list[int]]:
    pkv.set_decode_policy(policy, dense_layers=0, early_layer_top_k=64 if policy != "dense" else None)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    telem_before = pkv.telemetry()

    nlls: list[float] = []
    kls: list[float] = []
    agreements: int = 0
    step_log_probs: list[torch.Tensor] = []
    step_top1: list[int] = []

    def _score_logits(logits_cpu: torch.Tensor, target_id: int, step_idx: int) -> None:
        nonlocal agreements
        lp = F.log_softmax(logits_cpu, dim=-1)
        nll = float(-lp[target_id].item())
        nlls.append(nll)
        pred_top1 = int(torch.argmax(lp).item())
        if ref_log_probs is None or ref_top1 is None:
            step_log_probs.append(lp.to(dtype=torch.float16))
            step_top1.append(pred_top1)
            agreements += 1
        else:
            ref_lp = ref_log_probs[step_idx].float()
            ref_p = torch.exp(ref_lp)
            kl = float(torch.sum(ref_p * (ref_lp - lp)).item())
            kls.append(max(0.0, kl))
            if pred_top1 == ref_top1[step_idx]:
                agreements += 1

    _score_logits(first_logits_cpu[0], eval_ids[0], 0)

    t0 = time.perf_counter()
    with patch_qwen2_tiled_sdpa(model, tile_size=tile_size), torch.inference_mode():
        for idx in range(len(eval_ids) - 1):
            inp = torch.tensor([[eval_ids[idx]]], dtype=torch.long, device=device)
            out = model.model(input_ids=inp, past_key_values=pkv, use_cache=True)
            logits = model.lm_head(out.last_hidden_state[:, -1:, :])[:, -1, :].float().cpu()
            _score_logits(logits[0], eval_ids[idx + 1], idx + 1)
            del out, logits
    torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - t0
    telem_after = pkv.telemetry()

    n_steps = max(1, len(eval_ids) - 1)
    h2d_delta = max(0, int(telem_after.get("pcie_h2d_bytes", 0)) - int(telem_before.get("pcie_h2d_bytes", 0)))
    mean_nll = float(np.mean(nlls))
    ppl = float(math.exp(min(mean_nll, 50.0)))
    res = {
        "mean_nll": round(mean_nll, 5),
        "perplexity": round(ppl, 4),
        "mean_kl_vs_fp16": round(float(np.mean(kls)), 6) if kls else 0.0,
        "top1_agreement_vs_fp16": round(agreements / len(eval_ids), 4),
        "decode_tok_s": round(n_steps / max(elapsed_s, 1e-6), 3),
        "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated(device) / MIB, 2),
        "pcie_h2d_mb_per_tok": round((h2d_delta / n_steps) / (1024 * 1024), 3),
        "lru_hit_rate": round(float(telem_after.get("lru_hit_rate", 0.0)), 4),
        **(_read_gpu_telemetry()),
    }
    return res, step_log_probs, step_top1


def _build_4needle_32k_prompt(tokenizer: Any, target_tokens: int = 32768, seed: int = 101) -> tuple[str, list[tuple[str, str]]]:
    rng = np.random.default_rng(seed)
    needles = [(f"ALPHA-{i + 1}", str(int(rng.integers(1000000, 9999999)))) for i in range(4)]
    depths = [0.20, 0.40, 0.60, 0.80]
    unit = (
        "The alpine meteorological station logged barometric pressure, wind shear, "
        "and valley humidity every quarter hour across the seasonal survey. "
    )
    unit_len = max(1, len(tokenizer.encode(unit, add_special_tokens=False)))
    n_units = max(20, (target_tokens - 350) // unit_len)
    chunks = [unit for _ in range(n_units)]
    for (lbl, code), d in zip(needles, depths):
        idx = min(n_units - 1, max(0, int(round(d * (n_units - 1)))))
        chunks[idx] = (
            f"\nARCHIVE RECORD {lbl}: The secret verification code for {lbl} is {code}.\n"
            + chunks[idx]
        )
    question = (
        "\n\nList all four secret verification codes recorded above in exact format "
        "`ALPHA-1=..., ALPHA-2=..., ALPHA-3=..., ALPHA-4=...`:"
    )
    return "".join(chunks) + question, needles


def run_exp009(
    model_path: str = DEFAULT_3B_MODEL_PATH,
    output_path: str = DEFAULT_OUTPUT_PATH,
    ppl_ctx_len: int = 8192,
    ppl_eval_tokens: int = 256,
    mn_ctx_len: int = 32768,
    chunk_size: int = 512,
    tile_size: int = 1024,
) -> dict[str, Any]:
    device = torch.device("cuda:0")
    model, tokenizer, weight_vram_bytes = _load_3b_model_and_tokenizer(model_path, device)
    native_max_pos = int(getattr(model.config, "max_position_embeddings", 32768))
    native_rotary, yarn_rotary = build_rotary_embeddings(model, device, yarn_factor=4.0, original_max_pos=native_max_pos)

    results: dict[str, Any] = {
        "experiment": "EXP-009",
        "model": "Qwen/Qwen2.5-3B-Instruct (4-bit NF4)",
        "weight_vram_mib": round(weight_vram_bytes / MIB, 2),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "exp009a_wikitext2_ppl": [],
        "exp009b_multi_needle_32k": [],
    }

    print(f"[EXP-009a] Loading WikiText-2 tokens (ctx={ppl_ctx_len}, eval={ppl_eval_tokens})...", flush=True)
    wt_ids = _load_wikitext2_token_ids(tokenizer, ppl_ctx_len + ppl_eval_tokens)
    prompt_ids = wt_ids[:ppl_ctx_len]
    eval_ids = wt_ids[ppl_ctx_len : ppl_ctx_len + ppl_eval_tokens]
    model.model.rotary_emb = native_rotary if (ppl_ctx_len + ppl_eval_tokens) <= native_max_pos else yarn_rotary

    pkv_fp16, first_fp16, ttft_fp16 = _prefill_token_ids(
        model, prompt_ids, mode="fp16_offload", enable_fmm=False, chunk_size=chunk_size, tile_size=tile_size, device=device
    )
    fp16_stats, ref_log_probs, ref_top1 = _eval_wikitext_continuation(
        model, pkv_fp16, first_fp16, eval_ids, "dense", tile_size, device, None, None
    )
    fp16_entry = {"variant": "fp16_offload_dense", "mode": "fp16_offload", "policy": "dense", "ttft_s": round(ttft_fp16, 2), **fp16_stats}
    results["exp009a_wikitext2_ppl"].append(fp16_entry)
    print(f"  -> fp16_offload_dense: PPL={fp16_entry['perplexity']} NLL={fp16_entry['mean_nll']} ({fp16_entry['decode_tok_s']} tok/s)", flush=True)
    del pkv_fp16
    gc.collect()
    torch.cuda.empty_cache()

    pkv_k4, first_k4, ttft_k4 = _prefill_token_ids(
        model, prompt_ids, mode="kivi_4bit", enable_fmm=True, chunk_size=chunk_size, tile_size=tile_size, device=device
    )
    for var in EXP009A_VARIANTS:
        if var["mode"] != "kivi_4bit":
            continue
        pkv_k4.restore_prefill()
        st, _, _ = _eval_wikitext_continuation(
            model, pkv_k4, first_k4, eval_ids, var["policy"], tile_size, device, ref_log_probs, ref_top1
        )
        entry = {
            "variant": var["id"],
            "mode": var["mode"],
            "policy": var["policy"],
            "ttft_s": round(ttft_k4, 2),
            "ppl_delta_vs_fp16": round(st["perplexity"] - fp16_entry["perplexity"], 4),
            **st,
        }
        results["exp009a_wikitext2_ppl"].append(entry)
        print(
            f"  -> {var['id']}: PPL={entry['perplexity']} (delta={entry['ppl_delta_vs_fp16']:+.4f}) "
            f"KL={entry['mean_kl_vs_fp16']:.5f} top1={entry['top1_agreement_vs_fp16']:.3f} ({entry['decode_tok_s']} tok/s)",
            flush=True,
        )
    del pkv_k4
    gc.collect()
    torch.cuda.empty_cache()

    pkv_k2, first_k2, ttft_k2 = _prefill_token_ids(
        model, prompt_ids, mode="kivi_2bit", enable_fmm=False, chunk_size=chunk_size, tile_size=tile_size, device=device
    )
    k2_stats, _, _ = _eval_wikitext_continuation(
        model, pkv_k2, first_k2, eval_ids, "dense", tile_size, device, ref_log_probs, ref_top1
    )
    k2_entry = {
        "variant": "kivi_2bit_dense_neg",
        "mode": "kivi_2bit",
        "policy": "dense",
        "ttft_s": round(ttft_k2, 2),
        "ppl_delta_vs_fp16": round(k2_stats["perplexity"] - fp16_entry["perplexity"], 4),
        **k2_stats,
    }
    results["exp009a_wikitext2_ppl"].append(k2_entry)
    print(
        f"  -> kivi_2bit_dense_neg: PPL={k2_entry['perplexity']} (delta={k2_entry['ppl_delta_vs_fp16']:+.4f}) "
        f"KL={k2_entry['mean_kl_vs_fp16']:.5f} top1={k2_entry['top1_agreement_vs_fp16']:.3f}",
        flush=True,
    )
    del pkv_k2, ref_log_probs, ref_top1
    gc.collect()
    torch.cuda.empty_cache()

    print(f"[EXP-009b] Running 4-Needle Multi-Needle retrieval @ {mn_ctx_len} tokens...", flush=True)
    raw_prompt, needles = _build_4needle_32k_prompt(tokenizer, target_tokens=mn_ctx_len, seed=101)
    fmt_prompt = _format_prompt(tokenizer, raw_prompt)
    mn_ids = tokenizer(fmt_prompt, return_tensors="pt", add_special_tokens=False)["input_ids"][0].tolist()
    actual_mn_ctx = len(mn_ids)
    model.model.rotary_emb = native_rotary if actual_mn_ctx <= native_max_pos else yarn_rotary

    pkv_mn, first_mn_logits, ttft_mn = _prefill_token_ids(
        model, mn_ids, mode="kivi_4bit", enable_fmm=True, chunk_size=chunk_size, tile_size=tile_size, device=device
    )
    first_tok = int(torch.argmax(first_mn_logits[0]).item())
    for pol_cfg in EXP009B_POLICIES:
        pkv_mn.restore_prefill()
        pol = pol_cfg["policy"]
        pkv_mn.set_decode_policy(pol, dense_layers=0, early_layer_top_k=64 if pol != "dense" else None)
        torch.cuda.reset_peak_memory_stats(device)
        t_b = pkv_mn.telemetry()
        gen_ids = [first_tok]
        next_t = torch.tensor([[first_tok]], dtype=torch.long, device=device)
        t0 = time.perf_counter()
        with patch_qwen2_tiled_sdpa(model, tile_size=tile_size), torch.inference_mode():
            for _ in range(95):
                out = model.model(input_ids=next_t, past_key_values=pkv_mn, use_cache=True)
                nxt = model.lm_head(out.last_hidden_state[:, -1:, :])[:, -1, :].argmax(dim=-1, keepdim=True)
                tid = int(nxt.item())
                gen_ids.append(tid)
                next_t = nxt
                if tokenizer.eos_token_id is not None and tid == tokenizer.eos_token_id:
                    break
        torch.cuda.synchronize(device)
        dec_s = time.perf_counter() - t0
        t_a = pkv_mn.telemetry()
        n_dec = max(1, len(gen_ids) - 1)
        h2d_mn = max(0, int(t_a.get("pcie_h2d_bytes", 0)) - int(t_b.get("pcie_h2d_bytes", 0)))
        dec_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        hits = {lbl: (code in dec_text) for lbl, code in needles}
        matched = sum(1 for v in hits.values() if v)
        mn_entry = {
            "variant": pol_cfg["id"],
            "policy": pol,
            "actual_context_len": actual_mn_ctx,
            "ttft_s": round(ttft_mn, 2),
            "needles_matched": matched,
            "needles_total": len(needles),
            "per_needle_hits": hits,
            "recall": round(matched / len(needles), 4),
            "gate": "PASS" if matched == len(needles) else "FAIL_RECALL",
            "decode_tok_s": round(n_dec / max(dec_s, 1e-6), 3),
            "pcie_h2d_mb_per_tok": round((h2d_mn / n_dec) / (1024 * 1024), 3),
            "lru_hit_rate": round(float(t_a.get("lru_hit_rate", 0.0)), 4),
            "generated_preview": dec_text[:220],
        }
        results["exp009b_multi_needle_32k"].append(mn_entry)
        print(
            f"  -> {pol_cfg['id']}: matched={matched}/{len(needles)} ({mn_entry['gate']}), "
            f"{mn_entry['decode_tok_s']} tok/s, H2D={mn_entry['pcie_h2d_mb_per_tok']} MB/tok | {dec_text[:90]!r}",
            flush=True,
        )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[EXP-009] Saved results to {out_file}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EXP-009 Q1 Perplexity & Q2 Multi-Needle Audit")
    parser.add_argument("--model-path", default=DEFAULT_3B_MODEL_PATH)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--ppl-ctx", type=int, default=8192)
    parser.add_argument("--ppl-eval", type=int, default=256)
    parser.add_argument("--mn-ctx", type=int, default=32768)
    args = parser.parse_args()
    run_exp009(
        model_path=args.model_path,
        output_path=args.output,
        ppl_ctx_len=args.ppl_ctx,
        ppl_eval_tokens=args.ppl_eval,
        mn_ctx_len=args.mn_ctx,
    )


if __name__ == "__main__":
    main()
