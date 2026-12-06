"""Generate the 4 publication-quality Part A plots from Dell runs/*.json artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _style_ax(ax: Any, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_01_context_wall_vram(runs_dir: Path, out_dir: Path) -> Path:
    exp0 = _load_json(runs_dir / "exp000_baseline.json")
    exp1 = _load_json(runs_dir / "exp001_chunked.json")
    exp2a = _load_json(runs_dir / "exp002a_fp16_offload.json")
    exp2b = _load_json(runs_dir / "exp002b_kivi_4bit.json")
    exp3 = _load_json(runs_dir / "exp003_milestone2.json")

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=150)

    if exp0:
        pts = [(r["actual_context_len"] / 1000, r["peak_vram_allocated_mib"], r["status"]) for r in exp0["results"]]
        ok = [p for p in pts if p[2] == "OK"]
        oom = [p for p in pts if p[2] == "OOM"]
        if ok:
            ax.plot([p[0] for p in ok], [p[1] for p in ok], "o-", color="#d62728", lw=2, label="EXP-000 Naive HF (OOM @ 4k)")
        if oom:
            ax.scatter([oom[0][0]], [oom[0][1]], marker="X", s=110, color="#d62728", zorder=5)
            ax.annotate("EXP-000 OOM\n(4,041 tok)", (oom[0][0], oom[0][1]), textcoords="offset points", xytext=(8, -14), fontsize=8, color="#d62728")

    if exp1:
        pts = [(r["actual_context_len"] / 1000, r["peak_vram_allocated_mib"], r["status"]) for r in exp1["results"]]
        ok = [p for p in pts if p[2] == "OK"]
        oom = [p for p in pts if p[2] == "OOM"]
        if ok:
            ax.plot([p[0] for p in ok], [p[1] for p in ok], "s-", color="#ff7f0e", lw=2, label="EXP-001 Chunked FP16 VRAM (OOM @ 16k)")
        if oom:
            ax.scatter([oom[0][0]], [oom[0][1]], marker="X", s=110, color="#ff7f0e", zorder=5)
            ax.annotate("EXP-001 OOM\n(16,383 tok)", (oom[0][0], oom[0][1]), textcoords="offset points", xytext=(8, -8), fontsize=8, color="#ff7f0e")

    if exp2a:
        ok = [r for r in exp2a["results"] if r["status"] == "OK"]
        ax.plot([r["actual_context_len"] / 1000 for r in ok], [r["peak_vram_allocated_mib"] for r in ok], "^--", color="#1f77b4", lw=1.8, label="EXP-002a fp16_offload")

    if exp2b:
        ok = [r for r in exp2b["results"] if r["status"] == "OK"]
        ax.plot([r["actual_context_len"] / 1000 for r in ok], [r["peak_vram_allocated_mib"] for r in ok], "D-", color="#2ca02c", lw=2, label="EXP-002b kivi_4bit dense")

    if exp3:
        ok = [r for r in exp3["primary_sweep"] if r["policy"] == "quest_lru"]
        ax.plot([r["actual_context_len"] / 1000 for r in ok], [r["peak_vram_allocated_mib"] for r in ok], "o-", color="#9467bd", lw=2.2, label="EXP-003b quest_lru (+FMM/LRU)")

    ax.axhline(4031.88, color="#333333", linestyle=":", lw=1.4, label="GTX 1050 Ti CUDA VRAM (4,031.9 MiB)")
    ax.axhline(3737.60, color="#666666", linestyle="--", lw=1.1, label="Target Budget (3.65 GiB / 3,737.6 MiB)")
    _style_ax(ax, "StrataKV Breaking the 4 GB VRAM Context Wall (Qwen2.5-1.5B FP16)", "Context Length (k tokens)", "Peak Allocated VRAM (MiB)")
    ax.set_xlim(0, 106)
    ax.set_ylim(2900, 4200)
    ax.legend(fontsize=8, loc="lower right", frameon=True)
    fig.tight_layout()
    out_path = out_dir / "01_context_wall_vram.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_02_decode_speedup_100k(runs_dir: Path, out_dir: Path) -> Path:
    exp2a = _load_json(runs_dir / "exp002a_fp16_offload.json")
    exp3 = _load_json(runs_dir / "exp003_milestone2.json")
    exp4 = _load_json(runs_dir / "exp004_milestone3.json")

    labels: list[str] = []
    values: list[float] = []
    colors: list[str] = []

    if exp2a:
        r100 = [r for r in exp2a["results"] if r["target_context_len"] == 100000]
        if r100:
            labels.append("EXP-002a\nfp16_offload")
            values.append(float(r100[0]["decode_tok_s"]))
            colors.append("#7f7f7f")

    if exp3:
        order = [
            ("dense", "EXP-003a\nkivi_4bit dense", "#8c564b"),
            ("h_cd2_fmm", "EXP-003c\nh_cd2_fmm", "#17becf"),
            ("h_cd3_seismic", "EXP-003d\nh_cd3_seismic", "#bcbd22"),
            ("quest_lru", "EXP-003b\nquest_lru", "#1f77b4"),
            ("h_cd4_munch_physarum", "EXP-003e\nh_cd4_munch", "#2ca02c"),
        ]
        for pol, lbl, col in order:
            rows = [r for r in exp3["primary_sweep"] if r["target_context_len"] == 100000 and r["policy"] == pol]
            if rows:
                labels.append(lbl)
                values.append(float(rows[0]["decode_tok_s"]))
                colors.append(col)

    if exp4:
        early100 = [r for r in exp4.get("exp004a_early_layer", []) if r["actual_context_len"] >= 95000 and r["dense_layers"] == 0]
        for r in early100:
            labels.append(f"EXP-004a\ndl=0,k={r['early_layer_top_k']}")
            values.append(float(r["decode_tok_s"]))
            colors.append("#9467bd")
        spec100 = [r for r in exp4.get("exp004b_triforce_speculative", []) if r["actual_context_len"] >= 95000 and r["gamma"] is not None]
        if spec100:
            best = max(spec100, key=lambda x: x["net_tok_s"])
            labels.append(f"EXP-004b\nTriForce ({best['mode']},g={best['gamma']})")
            values.append(float(best["net_tok_s"]))
            colors.append("#e377c2")

    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=150)
    bars = ax.bar(range(len(labels)), values, color=colors, width=0.62, edgecolor="#222222", linewidth=0.6)
    base_val = next((v for l, v in zip(labels, values) if "dense" in l), values[0] if values else 1.0)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.18, f"{v:.2f} tok/s\n({v/base_val:.1f}x)", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    _style_ax(ax, "100k-Token Decode Throughput Progression on GTX 1050 Ti (4 GB)", "System / Policy Configuration", "Decode Speed (tok/s)")
    ax.set_ylim(0, max(values or [10]) * 1.22)
    fig.tight_layout()
    out_path = out_dir / "02_decode_speedup_100k.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_03_memory_quality_pareto(runs_dir: Path, out_dir: Path) -> Path:
    exp2a = _load_json(runs_dir / "exp002a_fp16_offload.json")
    exp2b = _load_json(runs_dir / "exp002b_kivi_4bit.json")
    exp2c = _load_json(runs_dir / "exp002c_kivi_2bit.json")
    exp2d = _load_json(runs_dir / "exp002d_h_cd1_stratified.json")
    exp3 = _load_json(runs_dir / "exp003_milestone2.json")

    points: list[tuple[str, float, float, str, str]] = []
    if exp2a:
        r100 = [r for r in exp2a["results"] if r["target_context_len"] == 100000]
        ok_pct = sum(1 for r in exp2a["results"] if r["niah_exact_match"]) / len(exp2a["results"]) * 100.0
        if r100:
            points.append(("EXP-002a fp16_offload", float(r100[0]["ram_kv_mib"]), ok_pct, "#7f7f7f", "o"))
    if exp2b:
        r100 = [r for r in exp2b["results"] if r["target_context_len"] == 100000]
        ok_pct = sum(1 for r in exp2b["results"] if r["niah_exact_match"]) / len(exp2b["results"]) * 100.0
        if r100:
            points.append(("EXP-002b kivi_4bit", float(r100[0]["ram_kv_mib"]), ok_pct, "#1f77b4", "s"))
    if exp2c:
        r100 = [r for r in exp2c["results"] if r["target_context_len"] == 100000]
        ok_pct = sum(1 for r in exp2c["results"] if r["niah_exact_match"]) / len(exp2c["results"]) * 100.0
        if r100:
            points.append(("EXP-002c kivi_2bit (FAIL)", float(r100[0]["ram_kv_mib"]), ok_pct, "#d62728", "X"))
    if exp2d:
        r100 = [r for r in exp2d["results"] if r["target_context_len"] == 100000]
        ok_pct = sum(1 for r in exp2d["results"] if r["niah_exact_match"]) / len(exp2d["results"]) * 100.0
        if r100:
            points.append(("EXP-002d h_cd1_stratified", float(r100[0]["ram_kv_mib"]), ok_pct, "#ff7f0e", "^"))
    if exp3:
        r100 = [r for r in exp3["primary_sweep"] if r["target_context_len"] == 100000 and r["policy"] == "h_cd4_munch_physarum"]
        rows = [r for r in exp3["primary_sweep"] if r["policy"] == "h_cd4_munch_physarum"]
        ok_pct = sum(1 for r in rows if r["niah_exact_match"]) / len(rows) * 100.0
        if r100:
            points.append(("EXP-003e kivi_4bit + M2 Sparse", float(r100[0]["ram_kv_mib"]), ok_pct, "#2ca02c", "*"))

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=150)
    for name, ram_mib, acc, col, mk in points:
        ax.scatter([ram_mib], [acc], s=140 if mk == "*" else 100, color=col, marker=mk, zorder=5, label=name)
        dx, dy = (14, -12) if "h_cd4" in name or "EXP-003e" in name else (12, 4)
        if ram_mib > 2000:
            dx, dy = (-125, -14)
        ax.annotate(f"{name}\n({ram_mib:.0f} MiB, {acc:.0f}%)", (ram_mib, acc), textcoords="offset points", xytext=(dx, dy), fontsize=8, color=col)

    ax.axhline(100.0, color="#2ca02c", linestyle=":", lw=1.2, alpha=0.7)
    _style_ax(ax, "100k Host RAM KV Footprint vs. NIAH Exact-Match Pass Rate (>= 4-bit Quality Floor)", "Pinned Host RAM KV at 100k Tokens (MiB)", "Sweep NIAH Exact-Match Pass Rate (%)")
    ax.set_xlim(250, 3000)
    ax.set_ylim(25, 112)
    ax.legend(fontsize=8, loc="lower right", frameon=True)
    fig.tight_layout()
    out_path = out_dir / "03_memory_quality_pareto.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_04_decode_latency_breakdown(runs_dir: Path, out_dir: Path) -> Path:
    preferred = [
        runs_dir / "exp005_profile_before.json",
        runs_dir / "exp005_profile_after.json",
        runs_dir / "exp005_profile_after_cool.json",
    ]
    prof_files = [p for p in preferred if p.exists()]
    for extra in sorted(runs_dir.glob("exp005_profile*.json")):
        if extra not in prof_files:
            prof_files.append(extra)
    profiles = [_load_json(p) for p in prof_files]
    profiles = [p for p in profiles if p is not None]
    if not profiles:
        raise FileNotFoundError(f"No exp005_profile*.json found in {runs_dir}")

    phase_keys = [
        ("1_weights_mlp_lmhead_ms", "Weights / MLP / LM Head", "#1f77b4"),
        ("2_quest_scoring_ms", "Quest Scoring", "#ff7f0e"),
        ("3_pcie_h2d_dma_ms", "PCIe H2D DMA", "#2ca02c"),
        ("4_kivi_4bit_dequant_ms", "KIVI-4bit Dequant", "#d62728"),
        ("5_sparse_attention_ms", "Sparse Attention", "#9467bd"),
        ("6_python_lru_qkv_dispatch_ms", "Python / LRU / QKV Dispatch", "#8c564b"),
    ]

    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=150)
    x = list(range(len(profiles)))
    bottoms = [0.0] * len(profiles)
    for key, label, color in phase_keys:
        vals = [float(p["phases_ms_per_tok"].get(key, 0.0)) for p in profiles]
        ax.bar(x, vals, bottom=bottoms, width=0.48, label=label, color=color, edgecolor="#222222", linewidth=0.5)
        bottoms = [b + v for b, v in zip(bottoms, vals)]

    for idx, p in enumerate(profiles):
        tpot = float(p["uninstrumented_tpot_ms"])
        tok_s = float(p["uninstrumented_tok_s"])
        ax.text(idx, max(bottoms[idx], tpot) + 2.5, f"TPOT: {tpot:.1f} ms\n({tok_s:.2f} tok/s)", ha="center", va="bottom", fontsize=9, fontweight="bold")

    xlabels = []
    for p in profiles:
        tag = str(p.get("tag", "run"))
        post = p.get("gpu_post_decode") or {}
        t_c = post.get("gpu_temp_c")
        clk = post.get("gpu_clock_mhz")
        extra = f"\n({t_c}°C, {clk} MHz)" if t_c is not None and clk is not None else f"\n(dl={p.get('dense_layers')}, hot post-prefill)"
        xlabels.append(f"{tag}{extra}")
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=8.5)
    _style_ax(ax, "100k Decode Latency Phase Breakdown (EXP-005 Before vs. After Hot-Path Opt)", "Profile Run", "Latency (ms / token)")
    ax.set_ylim(0, max(bottoms + [float(p["uninstrumented_tpot_ms"]) for p in profiles]) * 1.25)
    ax.legend(fontsize=8, loc="upper right", frameon=True)
    fig.tight_layout()
    out_path = out_dir / "04_decode_latency_breakdown.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_05_scaling_1_5b_vs_3b(runs_dir: Path, out_dir: Path) -> Path | None:
    exp3 = _load_json(runs_dir / "exp003_milestone2.json")
    exp4 = _load_json(runs_dir / "exp004_milestone3.json")
    exp5_cool = _load_json(runs_dir / "exp005_profile_after_cool.json")
    exp6 = _load_json(runs_dir / "exp006_qwen3b.json")
    if not exp6 or not exp6.get("exp006b_stratakv_3b"):
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.6), dpi=150)

    # Panel 1: 100k Memory Footprint (VRAM + Pinned Host KV)
    mem_labels: list[str] = []
    vram_vals: list[float] = []
    ram_vals: list[float] = []

    if exp4:
        r100 = [r for r in exp4.get("exp004a_early_layer", []) if r["actual_context_len"] >= 95000 and r["early_layer_top_k"] == 64]
        if r100:
            mem_labels.append("1.5B FP16\n(28L, dl=0, k=64)")
            vram_vals.append(float(r100[0]["peak_vram_allocated_mib"]))
            ram_vals.append(float(r100[0]["ram_kv_mib"]))

    rows_3b_100 = [r for r in exp6["exp006b_stratakv_3b"] if r["actual_context_len"] >= 95000]
    for eid, lbl in [("EXP-006b-quest-k64", "3B NF4\n(36L, quest k=64)"), ("EXP-006b-hcd4-k64", "3B NF4\n(36L, hcd4 k=64)")]:
        m = [r for r in rows_3b_100 if r["exp_id"] == eid]
        if m:
            mem_labels.append(lbl)
            vram_vals.append(float(m[0]["peak_vram_allocated_mib"]))
            ram_vals.append(float(m[0]["ram_kv_mib"]))

    x = list(range(len(mem_labels)))
    w = 0.34
    b1 = ax1.bar([i - w / 2 for i in x], vram_vals, width=w, color="#1f77b4", edgecolor="#222222", linewidth=0.5, label="Peak VRAM (MiB)")
    b2 = ax1.bar([i + w / 2 for i in x], ram_vals, width=w, color="#2ca02c", edgecolor="#222222", linewidth=0.5, label="Pinned RAM KV (MiB)")
    for bar, v in list(zip(b1, vram_vals)) + list(zip(b2, ram_vals)):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 45, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax1.axhline(4031.88, color="#d62728", linestyle=":", lw=1.3, label="GTX 1050 Ti VRAM (4,032 MiB)")
    ax1.axhline(3737.60, color="#666666", linestyle="--", lw=1.0, label="3.65 GiB Budget")
    ax1.set_xticks(x)
    ax1.set_xticklabels(mem_labels, fontsize=8)
    _style_ax(ax1, "100k Memory Scaling: 1.5B FP16 vs. 3B 4-bit NF4", "Model & Configuration", "Memory (MiB)")
    ax1.set_ylim(0, 4450)
    ax1.legend(fontsize=7.5, loc="upper right", frameon=True)

    # Panel 2: Decode Speed Scaling across Context Length (8k -> 100k)
    if exp3:
        pts = sorted([(r["actual_context_len"] / 1000, r["decode_tok_s"]) for r in exp3["primary_sweep"] if r["policy"] == "quest_lru"])
        if pts:
            ax2.plot([p[0] for p in pts], [p[1] for p in pts], "o--", color="#7f7f7f", lw=1.5, label="1.5B FP16 quest_lru (dl=2)")
    if exp4:
        pts4 = sorted([(r["actual_context_len"] / 1000, r["decode_tok_s"]) for r in exp4.get("exp004a_early_layer", []) if r["dense_layers"] == 0 and r["early_layer_top_k"] == 64 and r["needle_depth"] == 0.50])
        if pts4:
            ax2.plot([p[0] for p in pts4], [p[1] for p in pts4], "s-", color="#1f77b4", lw=2.0, label="1.5B FP16 quest_lru (dl=0, k=64)")
    if exp5_cool:
        ax2.scatter([exp5_cool["actual_context_len"] / 1000], [exp5_cool["uninstrumented_tok_s"]], marker="*", s=130, color="#1f77b4", zorder=6, label="1.5B EXP-005 cooled (12.40 tok/s)")

    series_3b = [
        ("EXP-006b-dense", "3B NF4 dense kivi_4bit", "x:", "#d62728"),
        ("EXP-006b-quest-k64", "3B NF4 quest_lru (k=64)", "o-", "#2ca02c"),
        ("EXP-006b-hcd4-k64", "3B NF4 h_cd4_munch (k=64)", "^-", "#9467bd"),
    ]
    for eid, lbl, fmt, col in series_3b:
        pts3 = sorted([(r["actual_context_len"] / 1000, r["decode_tok_s"]) for r in exp6["exp006b_stratakv_3b"] if r["exp_id"] == eid and r["needle_depth"] == 0.50])
        if pts3:
            ax2.plot([p[0] for p in pts3], [p[1] for p in pts3], fmt, color=col, lw=2.0, label=lbl)

    _style_ax(ax2, "Decode Throughput Scaling (8k -> 100k, d=0.50)", "Context Length (k tokens)", "Decode Speed (tok/s)")
    ax2.set_xlim(0, 106)
    ax2.set_ylim(0, 15.0)
    ax2.legend(fontsize=7.5, loc="upper right", frameon=True)

    fig.tight_layout()
    out_path = out_dir / "05_scaling_1.5b_vs_3b.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_06_scaling_7b_unified(runs_dir: Path, out_dir: Path) -> Path | None:
    exp4 = _load_json(runs_dir / "exp004_milestone3.json")
    exp5_cool = _load_json(runs_dir / "exp005_profile_after_cool.json")
    exp6 = _load_json(runs_dir / "exp006_qwen3b.json")
    exp7 = _load_json(runs_dir / "exp007_qwen7b.json")
    if not exp7 or not exp7.get("exp007b_stratakv_7b"):
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.7), dpi=150)

    # Panel 1: 100k Memory Scaling across 1.5B -> 3B -> 7B
    labels: list[str] = []
    vram_vals: list[float] = []
    kv_vals: list[float] = []
    wt_vals: list[float] = []

    if exp4:
        r1 = [r for r in exp4.get("exp004a_early_layer", []) if r["actual_context_len"] >= 95000 and r["early_layer_top_k"] == 64]
        if r1:
            labels.append("1.5B FP16\n(28L, 0 offloaded)")
            vram_vals.append(float(r1[0]["peak_vram_allocated_mib"]))
            kv_vals.append(float(r1[0]["ram_kv_mib"]))
            wt_vals.append(0.0)
    if exp6:
        r3 = [r for r in exp6.get("exp006b_stratakv_3b", []) if r["actual_context_len"] >= 95000 and r["exp_id"] == "EXP-006b-quest-k64"]
        if r3:
            labels.append("3B NF4\n(36L, 0 offloaded)")
            vram_vals.append(float(r3[0]["peak_vram_allocated_mib"]))
            kv_vals.append(float(r3[0]["ram_kv_mib"]))
            wt_vals.append(0.0)
    r7 = [r for r in exp7["exp007b_stratakv_7b"] if r["actual_context_len"] >= 95000 and r["exp_id"] == "EXP-007b-quest-k64"]
    if r7:
        off_l = r7[0].get("offloaded_layers", 10)
        labels.append(f"7B NF4 Tiered\n(28L, {off_l} offloaded)")
        vram_vals.append(float(r7[0]["peak_vram_allocated_mib"]))
        kv_vals.append(float(r7[0]["ram_kv_mib"]))
        wt_vals.append(float(r7[0].get("pinned_weight_mib") or 0.0))

    x = list(range(len(labels)))
    w = 0.25
    b1 = ax1.bar([i - w for i in x], vram_vals, width=w, color="#1f77b4", edgecolor="#222222", linewidth=0.5, label="Peak VRAM (MiB)")
    b2 = ax1.bar(x, kv_vals, width=w, color="#2ca02c", edgecolor="#222222", linewidth=0.5, label="Pinned RAM KV (MiB)")
    b3 = ax1.bar([i + w for i in x], wt_vals, width=w, color="#ff7f0e", edgecolor="#222222", linewidth=0.5, label="Pinned RAM Weights (MiB)")
    for bar, v in list(zip(b1, vram_vals)) + list(zip(b2, kv_vals)) + list(zip(b3, wt_vals)):
        if v > 0:
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 45, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax1.axhline(4031.88, color="#d62728", linestyle=":", lw=1.3, label="GTX 1050 Ti VRAM (4,032 MiB)")
    ax1.axhline(3737.60, color="#666666", linestyle="--", lw=1.0, label="3.65 GiB Budget")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    _style_ax(ax1, "100k Memory Scaling: 1.5B -> 3B -> 7B on 4 GB GPU", "Model & Weight/KV Tiering", "Memory (MiB)")
    ax1.set_ylim(0, 4450)
    ax1.legend(fontsize=7.2, loc="upper right", frameon=True)

    # Panel 2: Decode Throughput Scaling (8k -> 100k)
    if exp4:
        pts4 = sorted([(r["actual_context_len"] / 1000, r["decode_tok_s"]) for r in exp4.get("exp004a_early_layer", []) if r["dense_layers"] == 0 and r["early_layer_top_k"] == 64 and r["needle_depth"] == 0.50])
        if pts4:
            ax2.plot([p[0] for p in pts4], [p[1] for p in pts4], "s-", color="#1f77b4", lw=1.9, label="1.5B FP16 quest_lru (k=64)")
    if exp5_cool:
        ax2.scatter([exp5_cool["actual_context_len"] / 1000], [exp5_cool["uninstrumented_tok_s"]], marker="*", s=125, color="#1f77b4", zorder=6, label="1.5B EXP-005 cooled (12.40)")
    if exp6:
        pts6 = sorted([(r["actual_context_len"] / 1000, r["decode_tok_s"]) for r in exp6.get("exp006b_stratakv_3b", []) if r["exp_id"] == "EXP-006b-quest-k64" and r["needle_depth"] == 0.50])
        if pts6:
            ax2.plot([p[0] for p in pts6], [p[1] for p in pts6], "o-", color="#2ca02c", lw=1.9, label="3B NF4 quest_lru (k=64)")

    series_7b = [
        ("EXP-007b-quest-k64", "7B Tiered quest_lru (k=64)", "D-", "#9467bd"),
        ("EXP-007b-hcd4-k64", "7B Tiered h_cd4_munch (k=64)", "^--", "#ff7f0e"),
        ("EXP-007b-dense", "7B Tiered dense kivi_4bit", "x:", "#d62728"),
    ]
    for eid, lbl, fmt, col in series_7b:
        pts7 = sorted([(r["actual_context_len"] / 1000, r["decode_tok_s"]) for r in exp7["exp007b_stratakv_7b"] if r["exp_id"] == eid and r["needle_depth"] == 0.50])
        if pts7:
            ax2.plot([p[0] for p in pts7], [p[1] for p in pts7], fmt, color=col, lw=2.0, label=lbl)

    hf_ok = [r for r in exp7.get("exp007a_baselines", []) if r.get("variant") == "hf_accelerate_auto_offload_4bit" and r.get("status") == "OK" and r.get("decode_tok_s")]
    if hf_ok:
        ax2.scatter([r["actual_context_len"] / 1000 for r in hf_ok], [r["decode_tok_s"] for r in hf_ok], marker="v", s=90, color="#8c564b", zorder=6, label="7B HF accelerate auto (2k/4k)")

    _style_ax(ax2, "1.5B -> 3B -> 7B Decode Throughput (8k -> 100k)", "Context Length (k tokens)", "Decode Speed (tok/s)")
    ax2.set_xlim(0, 106)
    ax2.set_ylim(0, 15.0)
    ax2.legend(fontsize=7.2, loc="upper right", frameon=True)

    fig.tight_layout()
    out_path = out_dir / "06_scaling_7b_unified.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path



def plot_07_scaling_14b_unified(runs_dir: Path, out_dir: Path) -> Path | None:
    exp4 = _load_json(runs_dir / "exp004_milestone3.json")
    exp5_cool = _load_json(runs_dir / "exp005_profile_after_cool.json")
    exp6 = _load_json(runs_dir / "exp006_qwen3b.json")
    exp7 = _load_json(runs_dir / "exp007_qwen7b.json")
    exp8 = _load_json(runs_dir / "exp008_qwen14b.json")
    if not exp8 or not exp8.get("exp008b_stratakv_14b"):
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.8), dpi=150)

    # Panel 1: Max Passing Context Memory Scaling (1.5B -> 3B -> 7B -> 14B)
    labels: list[str] = []
    vram_vals: list[float] = []
    kv_vals: list[float] = []
    wt_vals: list[float] = []

    if exp4:
        r1 = [r for r in exp4.get("exp004a_early_layer", []) if r["actual_context_len"] >= 95000 and r["early_layer_top_k"] == 64]
        if r1:
            labels.append("1.5B FP16\n@ 100k")
            vram_vals.append(float(r1[0]["peak_vram_allocated_mib"]))
            kv_vals.append(float(r1[0]["ram_kv_mib"]))
            wt_vals.append(0.0)
    if exp6:
        r3 = [r for r in exp6.get("exp006b_stratakv_3b", []) if r["actual_context_len"] >= 95000 and r["exp_id"] == "EXP-006b-quest-k64"]
        if r3:
            labels.append("3B NF4\n@ 100k")
            vram_vals.append(float(r3[0]["peak_vram_allocated_mib"]))
            kv_vals.append(float(r3[0]["ram_kv_mib"]))
            wt_vals.append(0.0)
    if exp7:
        r7 = [r for r in exp7.get("exp007b_stratakv_7b", []) if r["actual_context_len"] >= 95000 and r["exp_id"] == "EXP-007b-quest-k64"]
        if r7:
            labels.append("7B NF4\n@ 100k")
            vram_vals.append(float(r7[0]["peak_vram_allocated_mib"]))
            kv_vals.append(float(r7[0]["ram_kv_mib"]))
            wt_vals.append(float(r7[0].get("pinned_weight_mib") or 0.0))

    ok_14b = [r for r in exp8["exp008b_stratakv_14b"] if r.get("exp_id") == "EXP-008b-quest-k64" and r.get("gate") == "PASS"]
    if ok_14b:
        best14 = max(ok_14b, key=lambda r: int(r["actual_context_len"]))
        ctx_k = int(round(int(best14["actual_context_len"]) / 1000.0))
        labels.append(f"14B NF4\n@ {ctx_k}k")
        vram_vals.append(float(best14["peak_vram_allocated_mib"]))
        kv_vals.append(float(best14["ram_kv_mib"]))
        wt_vals.append(float(best14.get("pinned_weight_mib") or 0.0))

    x = list(range(len(labels)))
    w = 0.25
    b1 = ax1.bar([i - w for i in x], vram_vals, width=w, color="#1f77b4", edgecolor="#222222", linewidth=0.5, label="Peak VRAM (MiB)")
    b2 = ax1.bar(x, kv_vals, width=w, color="#2ca02c", edgecolor="#222222", linewidth=0.5, label="Host RAM KV (MiB)")
    b3 = ax1.bar([i + w for i in x], wt_vals, width=w, color="#ff7f0e", edgecolor="#222222", linewidth=0.5, label="Pinned RAM Weights (MiB)")
    for bar, v in list(zip(b1, vram_vals)) + list(zip(b2, kv_vals)) + list(zip(b3, wt_vals)):
        if v > 0:
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 55, f"{v:.0f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax1.axhline(4031.88, color="#d62728", linestyle=":", lw=1.3, label="GTX 1050 Ti VRAM (4,032 MiB)")
    ax1.axhline(3737.60, color="#666666", linestyle="--", lw=1.0, label="3.65 GiB Budget")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    _style_ax(ax1, "Memory Tiering Across 1.5B -> 14B on 4 GB VRAM", "Model Scale & Max Passing Context", "Memory (MiB)")
    ax1.set_ylim(0, max(vram_vals + kv_vals + wt_vals + [4400]) * 1.12)
    ax1.legend(fontsize=7.0, loc="upper left", frameon=True)

    # Panel 2: Decode Speed Scaling across Context Length (8k -> 100k)
    if exp4:
        pts4 = sorted([(r["actual_context_len"] / 1000, r["decode_tok_s"]) for r in exp4.get("exp004a_early_layer", []) if r["dense_layers"] == 0 and r["early_layer_top_k"] == 64 and r["needle_depth"] == 0.50])
        if pts4:
            ax2.plot([p[0] for p in pts4], [p[1] for p in pts4], "s-", color="#1f77b4", lw=1.8, label="1.5B FP16 quest_lru")
    if exp5_cool:
        ax2.scatter([exp5_cool["actual_context_len"] / 1000], [exp5_cool["uninstrumented_tok_s"]], marker="*", s=120, color="#1f77b4", zorder=6, label="1.5B EXP-005 cooled (12.40)")
    if exp6:
        pts6 = sorted([(r["actual_context_len"] / 1000, r["decode_tok_s"]) for r in exp6.get("exp006b_stratakv_3b", []) if r["exp_id"] == "EXP-006b-quest-k64" and r["needle_depth"] == 0.50])
        if pts6:
            ax2.plot([p[0] for p in pts6], [p[1] for p in pts6], "o-", color="#2ca02c", lw=1.8, label="3B NF4 quest_lru")
    if exp7:
        pts7 = sorted([(r["actual_context_len"] / 1000, r["decode_tok_s"]) for r in exp7.get("exp007b_stratakv_7b", []) if r["exp_id"] == "EXP-007b-quest-k64" and r["needle_depth"] == 0.50])
        if pts7:
            ax2.plot([p[0] for p in pts7], [p[1] for p in pts7], "D-", color="#9467bd", lw=1.8, label="7B Tiered quest_lru")

    for eid, lbl, fmt, col in [
        ("EXP-008b-quest-k64", "14B Tiered quest_lru (k=32x64)", "P-", "#d62728"),
        ("EXP-008b-hcd4-k64", "14B Tiered h_cd4_munch", "^--", "#ff7f0e"),
        ("EXP-008b-dense", "14B Tiered dense kivi_4bit", "x:", "#7f7f7f"),
    ]:
        pts8 = sorted([(r["actual_context_len"] / 1000, r["decode_tok_s"]) for r in exp8["exp008b_stratakv_14b"] if r.get("exp_id") == eid and r.get("needle_depth") == 0.50 and r.get("decode_tok_s")])
        if pts8:
            ax2.plot([p[0] for p in pts8], [p[1] for p in pts8], fmt, color=col, lw=2.0, label=lbl)

    _style_ax(ax2, "1.5B -> 3B -> 7B -> 14B Decode Throughput (8k -> 100k)", "Context Length (k tokens)", "Decode Speed (tok/s)")
    ax2.set_xlim(0, 106)
    ax2.set_ylim(0, 15.0)
    ax2.legend(fontsize=7.0, loc="upper right", frameon=True)

    fig.tight_layout()
    out_path = out_dir / "07_scaling_14b_unified.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path




def plot_08_quality_q1_q2_audit(runs_dir: Path, out_dir: Path) -> Path | None:
    exp9 = _load_json(runs_dir / "exp009_quality_q1_q2.json")
    if not exp9 or not exp9.get("exp009a_wikitext2_ppl"):
        return None
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.8), dpi=150)
    ppl_rows = exp9["exp009a_wikitext2_ppl"]
    short_names = {
        "fp16_offload_dense": "FP16\nDense",
        "kivi_4bit_dense": "KIVI-4b\nDense",
        "kivi_4bit_quest_k64": "KIVI-4b\nQuest",
        "kivi_4bit_hcd2_fmm_k64": "KIVI-4b\nH-CD2 FMM",
        "kivi_4bit_hcd4_k64": "KIVI-4b\nH-CD4",
        "kivi_2bit_dense_neg": "KIVI-2b\n(Neg Ctrl)",
    }
    colors = ["#2ca02c", "#1f77b4", "#17becf", "#9467bd", "#ff7f0e", "#d62728"]
    x = list(range(len(ppl_rows)))
    kls = [float(r["mean_kl_vs_fp16"]) for r in ppl_rows]
    ppls = [float(r["perplexity"]) for r in ppl_rows]
    bars = ax1.bar(x, kls, color=colors[: len(x)], edgecolor="#222222", linewidth=0.6)
    for bar, kl, ppl in zip(bars, kls, ppls):
        ax1.text(bar.get_x() + bar.get_width() / 2, kl + 0.002, f"KL={kl:.4f}\nPPL={ppl:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels([short_names.get(r["variant"], r["variant"]) for r in ppl_rows], fontsize=7.5)
    _style_ax(ax1, "EXP-009a (Q1): WikiText-2 KL Divergence & Perplexity vs FP16", "KV Configuration (8,192 ctx + 256 eval)", "Mean KL(FP16 || Variant)")
    ax1.set_ylim(0, max(kls) * 1.24)
    mn_rows = exp9.get("exp009b_multi_needle_32k", [])
    mn_names = {"mn_kivi4_dense": "KIVI-4b Dense\n(4/4 PASS)", "mn_kivi4_quest_k64": "Quest k=64\n(4/4 PASS)", "mn_kivi4_hcd2_fmm_k64": "H-CD2 FMM\n(4/4 PASS)", "mn_kivi4_hcd4_k64": "H-CD4 Munch\n(4/4 PASS)"}
    x2 = list(range(len(mn_rows))); toks = [float(r["decode_tok_s"]) for r in mn_rows]; h2ds = [float(r["pcie_h2d_mb_per_tok"]) for r in mn_rows]
    bars2 = ax2.bar(x2, toks, color=["#7f7f7f", "#17becf", "#9467bd", "#ff7f0e"][: len(x2)], edgecolor="#222222", linewidth=0.6)
    for bar, t, h in zip(bars2, toks, h2ds):
        ax2.text(bar.get_x() + bar.get_width() / 2, t + 0.2, f"{t:.2f} tok/s\n({h:.1f} MB/tok)", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax2.set_xticks(x2); ax2.set_xticklabels([mn_names.get(r["variant"], r["variant"]) for r in mn_rows], fontsize=7.8)
    _style_ax(ax2, "EXP-009b (Q2): 32k 4-Needle Multi-Needle (100% Recall)", "Policy (Qwen2.5-3B NF4, 31,318 tok)", "Decode Throughput (tok/s)")
    ax2.set_ylim(0, max(toks + [10.0]) * 1.22)
    fig.tight_layout()
    out_path = out_dir / "08_quality_q1_q2_audit.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate StrataKV Part A plots")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--out-dir", default="results/plots")
    args = parser.parse_args(argv)

    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for fn in (
        plot_01_context_wall_vram,
        plot_02_decode_speedup_100k,
        plot_03_memory_quality_pareto,
        plot_04_decode_latency_breakdown,
        plot_05_scaling_1_5b_vs_3b,
        plot_06_scaling_7b_unified,
        plot_07_scaling_14b_unified,
        plot_08_quality_q1_q2_audit,
    ):
        p = fn(runs_dir, out_dir)
        if p is not None:
            print(f"Generated {p} ({p.stat().st_size / 1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
