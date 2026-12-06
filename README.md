# StrataKV

**Long-Context (`100k+` Token) LLM Inference on Constrained Hardware via Tiered, Quantized, and Query-Aware KV-Cache Management — plus a Live-Verified JAX/Pallas TPU Kernel.**

StrataKV treats GPU VRAM/HBM, Host RAM, and NVMe SSD as a single, physics-driven memory hierarchy to push `1.5B → 14B` models to `65k–100k+` context lengths inside a strict **`~3.2 GiB` VRAM ceiling**, while pairing every optimization with hardware roofline accounting and live TPU execution on Google Cloud `TPU v5 lite` (`v5e-1`).

---

## Verified Highlights

### Part A — Consumer 4 GB GPU (`GTX 1050 Ti sm_61` + `14.82 GiB` Host RAM)
| Model | Baseline HF/All-GPU | StrataKV Peak Context | Peak VRAM | NIAH Recall | Decode Speedup |
|---|---|---|---:|---:|---:|
| **Qwen2.5-1.5B (FP16)** | Dense OOM / `0.95 tok/s` | **`100,006` tok** | `3.26 GiB` | PASS | **`12.400 tok/s`** (`TriForce` `1.99×`) |
| **Qwen2.5-3B (NF4)** | Dense offload `0.869 tok/s` | **`100,006` tok** | **`2.39 GiB`** | **`24/24` (100%)** | **`8.790 tok/s`** (**`10.12×`**) |
| **Qwen2.5-7B (Tiered 4-bit)** | Naive OOM @ `0` tok; `accelerate` OOM @ `2k` | **`100,006` tok** | **`3.19 GiB`** | **`18/18` (100%)** | **`3.951 tok/s`** (**`7.01×`**) |
| **Qwen2.5-14B (Tiered 4-bit)** | Naive OOM @ `0` tok; `accelerate` SIGKILL | **`65,552` tok** | **`3.14 GiB`** | **`15/15` (100%)** | **`1.279 tok/s`** (**`6.34×`**) |

- **Non-NIAH Quality Audit (`EXP-009`, `Qwen2.5-3B` NF4):**
  - On `WikiText-2` (`8,192` + `256` tokens), `KIVI-4bit` (`dense`) holds **`PPL = 3.7029`**, **`KL = 0.001515`**, and **`97.27%`** top-1 token agreement vs `FP16` (`47.5×` lower KL than `2-bit`).
  - Sparse `H-CD2` (Quest + FMM far-field monopole correction) achieves **`KL = 0.006187`** (**`8.9%` lower KL than Quest**, `ΔPPL = +0.0008`), and all sparse policies pass **`4/4` Multi-Needle** at `31,318` tokens (`9.210 tok/s`, `7.34×`).

![Qwen2.5-7B 100k Unified Streaming](results/plots/06_scaling_7b_unified.png)
![Qwen2.5-14B Tiered Scaling](results/plots/07_scaling_14b_unified.png)
![Non-NIAH Quality Q1/Q2 Audit](results/plots/08_quality_q1_q2_audit.png)

### Part B — Live Google Colab `TPU v5 lite` (`v5e-1`, `JAX 0.11.2`, `H_q=28, H_kv=4, D=128`)
StrataKV's strict **`(8*k, 128)`** Mosaic-aligned `uint32` 8-nibble `KIVI-4bit` Pallas kernel (`part_b_tpu/src/stratakv_tpu/pallas_paged_kivi.py`) compiled on first run and executed live on Google Colab `TPU v5 lite` (`EXP-010`):

| Context (`S`) | BF16 KV | KIVI-4bit | Compression | Dense BF16 (`ms` / `GB/s`) | JAX KIVI-4bit (`ms` / `GB/s`) | **Pallas KIVI TPU (`ms` / `GB/s`)** | Pallas vs JAX Ref | Max Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `8,192` | `16.0 MiB` | `5.5 MiB` | **`2.91×`** | `0.1506` / `111.4` | `0.2450` / `23.5` | **`0.2434` / `23.7`** | `1.01×` | `7.72e-5` |
| `32,768` | `64.0 MiB` | `22.0 MiB` | **`2.91×`** | `0.2621` / `256.1` | `0.6827` / `33.8` | **`0.4041` / `57.1`** | **`1.69×`** | `4.29e-5` |
| `65,536` | `128.0 MiB` | `44.0 MiB` | **`2.91×`** | `0.4234` / `317.0` | `1.9105` / `24.1` | **`0.6438` / `71.7`** | **`2.97×`** | `3.07e-5` |
| `100,000` | `195.3 MiB` | `67.2 MiB` | **`2.91×`** | `0.5269` / `388.7` | `3.3291` / `21.2` | **`0.8575` / `82.2`** | **`3.88×`** | `2.71e-5` |

- **XProf & `NamedSharding`:** XProf trace verified in `/tmp/xprof_stratakv` (`96,955` bytes) and KV-head `NamedSharding` JIT completed cleanly (`0.6408 ms` @ `65k`).
- **TPU `Q2` FMM Scaling:** `H-CD2` far-field monopoles cut sparse `Quest (k=64)` attention output relative L2 error by **`89.5×`** (`32k`), **`130.7×`** (`65k`), and **`142.8×`** (`100k`, `cos = 0.999999`).

---

## Honest Limitations & Engineering Takeaways
- **Part A throughput vs feasibility:** Achieving `100k` up to `7B` (`3.95 tok/s`) and `65.5k` on `14B` (`1.28 tok/s`) on a 2016 `4 GB` PCIe Gen3 laptop GPU proves architectural feasibility under extreme VRAM limits, not datacenter-class decode speed. `14B @ 100k` cleanly hit the physical `14.82 GiB` Host RAM + swap ceiling (`HOST_OOM_SIGKILL`).
- **Part B `batch=1` VPU overhead:** Fusing dequant + online softmax in TPU `VMEM` beats unfused XLA JAX 4-bit unpacking by **`3.88×`** at `100k` while saving **`2.91×` HBM**, though single-batch `uint32 -> float32` VPU unpacking (`0.858 ms`) still trails native MXU `BF16` DMA streaming (`0.527 ms`) at `batch=1`.

---

## Repository Map
- **`src/stratakv/`** — Tiered KV cache (`StrataKVCache`), KIVI-4bit asymmetric quantization, Quest/H-CD2/H-CD4 page policies, double-buffered `StrataWeightStreamer`, CUDA/pinned-host async double-buffering, and evaluation harnesses (`benchmark_3b.py`, `benchmark_7b.py`, `benchmark_14b.py`, `benchmark_quality_q1_q2.py`).
- **`part_b_tpu/`** — Standalone JAX/Pallas Mosaic TPU kernel ([pallas_paged_kivi.py](part_b_tpu/src/stratakv_tpu/pallas_paged_kivi.py)), live benchmark script ([run_colab_tpu_exp010.py](part_b_tpu/scripts/run_colab_tpu_exp010.py)), Colab notebooks (`01_colab_tpu_quality_eval_q1_q2.ipynb`, `02_colab_tpu_pallas_kernel.ipynb`), and unit tests.
- **`results/`** — [Part A Lab Report](results/LAB_REPORT_PART_A.md), [Part B TPU Lab Report](results/LAB_REPORT_PART_B_TPU.md), and 8 generated figures (`results/plots/01..08_*.png`).
- **`experiments/`** — [Methodology Playbook](experiments/METHODOLOGY_2026.md), [Hardware Calibration](experiments/HW_CALIBRATION.md), and [Append-Only Experiment Log (`EXP-000`–`EXP-010`)](experiments/EXPERIMENT_LOG.md).
- **`docs/`, `knowledge/`, `literature/`** — [Plain-English & Novelty Guide](docs/NOVELTY_AND_PLAIN_ENGLISH_GUIDE.md), [Strategy & Roadmap](docs/STRATEGY_AND_ROADMAP.md), [Distilled Principles](knowledge/DISTILLED_PRINCIPLES.md), and `18` distilled paper cards (`literature/`).

---

## Quick Verification (CPU / Non-TPU Unit Tests)
```bash
pip install -e . pytest
pytest -v tests/ part_b_tpu/tests/
```

For live TPU execution on Google Colab, run `part_b_tpu/scripts/run_colab_tpu_exp010.py` or open `part_b_tpu/notebooks/02_colab_tpu_pallas_kernel.ipynb` with a TPU runtime (`v5e-1` / `v6e-1`).
