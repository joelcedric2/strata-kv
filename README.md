# StrataKV

**StrataKV lets everyday laptops—and Google Cloud TPUs—read massive documents (65,000 to 100,000+ words) with large AI models without running out of memory.**

---

## Why This Matters (In Plain English)

### The Problem
When you ask an AI model to read a whole codebase, a 200-page report, or a long legal contract (~100,000 tokens), it builds a giant temporary scratchpad of "notes" (called the **KV cache**) so it remembers everything it read.

Even before the AI writes its first word back to you, that scratchpad explodes past the graphics card's fast memory (**VRAM**). On a typical 4 GB laptop GPU, standard tools (`PyTorch` / `Hugging Face`) either crash immediately (`Out of Memory`) or crawl at less than a word every couple of seconds because they have to haul that entire scratchpad back and forth from system RAM for every single word generated.

### What StrataKV Does
Think of your **GPU as a tiny kitchen counter** (4 GB, ultra-fast), **System RAM as the pantry** (14–16 GB, slower to walk back and forth), and the **NVMe SSD as basement storage**. Standard AI systems try to put the entire buffet on the tiny counter at once—or walk back to the pantry for all 100,000 ingredients to cook a single bite.

StrataKV re-organizes the kitchen into three layers:
1. **Shrink the notes (`4-bit` KV quantization):** Packs the AI's reading notes into ~4× smaller space with virtually zero loss in reading comprehension (`KL = 0.0015` vs uncompressed 16-bit—while also proving empirically why shrinking all the way down to `2-bit` breaks accuracy).
2. **Only fetch the ingredients needed right now (`Query-Aware Sparse Paging + GPU Cache`):** Instead of carrying all 100,000 tokens across the slow cable on every generated word, StrataKV scores which memory pages matter for the current question (`Quest`), keeps a fast cache of hot pages on the GPU, and summarizes far-away pages using fast-multipole centroids (`H-CD2`).
3. **Rotate big recipe books cleanly (`Tiered 4-bit Weight Streaming`):** For `7B` and `14B` models whose model weights themselves exceed 4 GB, StrataKV streams layer weights asynchronously alongside the KV cache so peak VRAM stays around **`3.1–3.2 GiB`**.
4. **Proven on Google Cloud TPUs too (`Part B`):** Ported the compressed memory layout into a custom **JAX + Pallas** TPU kernel verified live on a Google Cloud `TPU v5 lite` (`v5e-1`) chip.

### The Outcome
- **Breaks the crash wall:** Models up to `7B` finish `100,006`-token needle-in-a-haystack tests with **`100%` accuracy** (`3.19 GiB` VRAM), and `14B` reaches **`65,552` tokens** with **`100%` accuracy** (`3.14 GiB` VRAM), where standard Hugging Face execution crashes immediately or at `2k` tokens.
- **Up to `10.12×` faster than standard RAM offloading** on the 4 GB GPU, with `97.27%` top-1 agreement and matching `WikiText-2` perplexity vs `FP16`.
- **`3.88×` faster and `2.91×` smaller on live Cloud TPU:** Our VMEM-fused Pallas kernel compiles cleanly on Google Cloud `TPU v5e` (`JAX 0.11.2`), shrinks HBM memory **`2.91×`**, and outperforms naive XLA `4-bit` unpacking by **`3.88×`** at `100k` tokens.

---

## Research Foundations & Cross-Disciplinary Ideas

StrataKV combines established ML systems literature with techniques adapted from **physics, biology, electrical engineering, and geology**:

### Foundational CS Papers ([`18` distilled Paper Cards](literature/INDEX.md))
- **PagedAttention (`vLLM`):** Breaks the scratchpad into fixed-size pages instead of one giant contiguous block, eliminating memory fragmentation.
- **KIVI:** Asymmetric `4-bit` quantization—compressing Keys per-channel and Values per-token—so "outlier" channels aren't destroyed.
- **Quest:** Tracks per-page min/max bounding boxes to estimate which memory pages matter most for the current query before transferring them over PCIe.
- **TriForce:** Lossless self-speculative decoding that drafts multiple candidate tokens using only the GPU-resident cache (`1.99×` verified speedup on `1.5B`).
- **FlexGen & AirLLM:** Roofline-driven CPU↔GPU offloading schedules and layer-by-layer weight streaming.
- **JAX / Pallas Mosaic:** Custom TPU kernel tiling locked to TPU `VMEM`'s `(8*k, 128)` matrix/vector lane constraints.

### Cross-Disciplinary Techniques Adapted & Tested ([hypothesis log](knowledge/CROSS_DISCIPLINARY_HYPOTHESES.md))
- **Computational Physics (*Fast Multipole Method* → `H-CD2`):** In astrophysics, instead of computing gravitational forces between every distant star individually, you group far-away clusters into a single center-of-mass summary ("monopole"). StrataKV applies this to attention: it fetches exact `4-bit` pages for the top relevant memories and approximates the far-away unselected pages by their page-centroid Key/Value summary.
  - *Outcome:* Cut sparse attention **KL divergence by `8.9%`** vs standard `Quest` on `WikiText-2` (`3B`, `ΔPPL = +0.0008`), and reduced sparse output relative L2 error across `32k–100k` tokens by **`89.5× → 142.8×`** on live TPU (`EXP-010`).
- **Plant Biology (*Physarum* Slime-Mold Co-Access Networks → `H-CD4`):** Slime molds reinforce nutrient tubes between food sources that frequently co-activate. We tested tracking which KV pages tend to be retrieved together and prefetching co-occurring neighbors.
  - *Outcome (honest trade-off):* Reached **`1.279 tok/s` (`6.34×`)** at `65.5k` on `14B`, while on `3B` continuous prose (`EXP-009a`) the extra speculative prefetches raised PCIe traffic (`0.42 → 7.18 MB/tok`) compared to plain Quest.
- **Electrical Engineering (*Rate-Distortion & SNR Floor*):** Quantization noise behaves like channel noise vs signal-to-noise ratio (`~6 dB/bit`), predicting a cliff below `4 bits`.
  - *Outcome:* Validated directly on `WikiText-2` (`EXP-009a`), where `KIVI-4bit` kept `KL = 0.0015` while dropping to **`2-bit` degraded KL `47.5×` worse** (`0.0719`)—locking our strict `>= 4-bit` default.
- **Geology & Neuroscience (*Stratigraphy + Complementary Learning Systems*):** Inspired StrataKV's three-tier memory layout: a fast GPU "working-memory" LRU cache over compacted `4-bit` cold strata in Host RAM and NVMe.

---

## Verified Benchmarks & Figures

### Part A — Consumer 4 GB GPU (`GTX 1050 Ti sm_61` + `14.82 GiB` Host RAM)
| Model | Standard Baseline | StrataKV Peak Context | Peak VRAM | Recall (NIAH) | Decode Speed (vs Dense Offload) |
|---|---|---|---:|---:|---:|
| **Qwen2.5-1.5B (FP16)** | Dense OOM / `0.95 tok/s` | **`100,006` tok** | `3.26 GiB` | PASS | **`12.400 tok/s`** (`TriForce` `1.99×`) |
| **Qwen2.5-3B (NF4)** | Dense offload `0.869 tok/s` | **`100,006` tok** | **`2.39 GiB`** | **`24/24` (100%)** | **`8.790 tok/s`** (**`10.12×`**) |
| **Qwen2.5-7B (Tiered 4-bit)** | Naive OOM @ `0`; `accelerate` OOM @ `2k` | **`100,006` tok** | **`3.19 GiB`** | **`18/18` (100%)** | **`3.951 tok/s`** (**`7.01×`**) |
| **Qwen2.5-14B (Tiered 4-bit)** | Naive OOM @ `0`; `accelerate` SIGKILL | **`65,552` tok** | **`3.14 GiB`** | **`15/15` (100%)** | **`1.279 tok/s`** (**`6.34×`**) |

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

## Honest Limitations & Practical Reality
- **Feasibility vs speed on 2016 hardware:** Running `100k` context at `3.95 tok/s` (`7B`) or `65.5k` at `1.28 tok/s` (`14B`) on a 2016 `4 GB` laptop proves the memory hierarchy works without crashing—it is still slow for interactive daily chat on an old GPU, and `14B @ 100k` hits the physical `14.82 GiB` Host RAM + swap ceiling (`HOST_OOM_SIGKILL`).
- **TPU `batch=1` trade-off:** Fusing dequant + online softmax in TPU `VMEM` beats unfused XLA JAX `4-bit` unpacking by **`3.88×`** at `100k` while saving **`2.91×` HBM**, though single-batch `uint32 -> float32` VPU unpacking (`0.858 ms`) still trails native MXU `BF16` DMA streaming (`0.527 ms`) at `batch=1`.
- For an intuitive visual walkthrough of every experiment and failure mode, see [Plain-English & Novelty Guide](docs/NOVELTY_AND_PLAIN_ENGLISH_GUIDE.md).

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
