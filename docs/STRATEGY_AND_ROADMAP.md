# StrataKV — Strategy, Rationale & Master Roadmap (Part A & Part B)

*Created: December 2026*

---

## 1. Why We Chose This Direction

### The Core Insight
Building yet another plain `mini-vllm` clone is educational, but **no everyday user will ever install it** because production `vLLM` already exists and is faster.

Instead, we anchor this project on a **real, painful consumer problem** that maps directly onto the **#1 unsolved bottleneck in frontier AI infrastructure (2025–2026)**:
- **Average-Joe Pain Point:** On a typical laptop (4 GB VRAM + 14–16 GB RAM), you cannot run a **100,000-token context window** (codebases, books, long conversations, long-horizon agents). Memory crashes around ~20k–30k tokens or degrades to unusable speeds.
- **Frontier Lab / Industry Relevance:** Even if architectures evolve beyond vanilla Transformers (Mamba/SSM hybrids, linear/sparse attention, world models), **the underlying physics never changes**:
  - Managing tiered memory hierarchies (SRAM → VRAM/HBM → Host RAM → NVMe)
  - Hiding communication/PCIe latency behind compute (pipelining, async streams)
  - Compressing & retrieving long-horizon state without destroying quality
  - Distributing compute & state cleanly across hardware

Those are the exact timeless systems skills that ML Systems, Inference Infra, and Applied AI Performance teams at top labs and Big Tech hire for.

### Our Working Method (Physics Lab Methodology)
We treat AI coding tools as force-multipliers for implementation while **owning the architecture, math, experiments, and conclusions**:
1. **Understand the problem & literature** — map what exists, why it works, and where it breaks.
2. **Calculate physical limits first** — bytes/token, memory capacity, HBM/GDDR5 bandwidth, PCIe throughput.
3. **Run controlled experiments** — change one variable at a time, measure throughput, latency, memory footprint, and answer quality (never trust benchmarks blindly).
4. **Publish clean lab reports** — reproducible code on GitHub + visual findings/charts on LinkedIn.

*(Note: This project is intentionally kept completely separate from `Tales`.)*

---

## 2. Verified Hardware Baseline & Constraints

Inspected via SSH on `dell` (`dell-g5-15`, Ubuntu Linux `7.0.0-44-generic`):

| Resource | Verified Spec | Engineering Implication |
|---|---|---|
| **GPU** | **NVIDIA GeForce GTX 1050 Ti** (4,096 MiB VRAM, Pascal, **Compute Cap 6.1**) | **OpenAI Triton does NOT support `sm_61`** (requires ≥ 7.0). No Tensor Cores (~112 GB/s GDDR5). Great for PyTorch CUDA, C++/SIMD host paging, async PCIe streams, and real memory-wall experiments. |
| **PCIe Link** | PCIe Gen 3 ×16 | ~12–15 GB/s real GPU ↔ Host RAM transfer bandwidth. |
| **CPU** | Intel Core i5-8300H (4 cores / 8 threads @ 2.30 GHz) | Handles host-side KV page tables, compression, and sparse retrieval. |
| **System RAM** | **14 GiB usable** (~11 GiB available) + 4 GiB swap | Tight host budget—forces real compression + smart eviction/NVMe tiering for 100k+ contexts. |
| **Storage** | 256 GB Toshiba NVMe SSD (~93 GB free) | ~1.5–2.5 GB/s read bandwidth—viable Tier 3 cold KV storage. |
| **Cloud Compute** | **200 hours of Google Colab TPUs** | **No CUDA/Triton & no custom low-level drivers** (closed Google stack). Runs **JAX / XLA / Pallas**—ideal for heavy quality/accuracy evals in Part A, and the primary engine target for Part B. |

### Back-of-the-Envelope Physics Math (Why 100k Context Breaks Today)
- **Qwen2.5-7B** (28 layers, 4 KV heads, `head_dim=128`, GQA):
  - FP16 KV-Cache = `2 (K,V) × 28 × 4 × 128 × 2 bytes` = **56 KiB / token**.
  - At **100,000 tokens**: **5.73 GB** just for the KV-Cache (excluding weights & activations).
- **Qwen2.5-14B** (48 layers, 8 KV heads, `head_dim=128`):
  - FP16 KV-Cache = **192 KiB / token** → **19.66 GB** at 100,000 tokens!
- **With 2-bit / 4-bit Asymmetric KV Quantization (4×–8× reduction):**
  - Qwen2.5-7B 100k KV-Cache drops from **5.73 GB → ~0.7–1.4 GB**.
- **With Query-Aware Sparse Paging (RAM → VRAM):**
  - Keep only the top ~2k–4k relevant KV pages in fast 4 GB VRAM (~50–200 MB), store the full compressed 100k history in 14 GB RAM (or NVMe), and overlap PCIe page fetches with GPU compute using **double-buffered CUDA Streams** (Compute Engine + DMA Copy Engine running concurrently).

---

## 3. Part A — Consumer Long-Context Engine (Starting Here!)

**Goal:** Run **100,000+ token context** smoothly on a **4 GB NVIDIA GPU + 14 GB RAM laptop** without OOM crashes and without destroying model intelligence.

**Target Hardware:** Dell G5 15 (`GTX 1050 Ti 4 GB` + `14 GiB RAM` + `NVMe`) for the engine; **Colab TPUs** for automated long-context quality/accuracy evaluations (Needle-in-a-Haystack, Perplexity, LongBench).

### Milestones (Experimental Sequence)

#### Phase 0 — Targeted Literature Survey & Problem Spec
- Study the 6–8 foundational papers/systems (see [LITERATURE_SURVEY.md](LITERATURE_SURVEY.md)).
- Identify exact failure modes on 4 GB VRAM + 14 GB RAM (memory explosion, PCIe stalls, accuracy drop under naive eviction).
- Select our primary target model(s) (e.g., `Qwen2.5-3B-Instruct` and `Qwen2.5-7B-Instruct` quantized).

#### Experiment 0 — The Naive Baseline & Roofline Calculator
- Run standard PyTorch / HuggingFace inference on the Dell at `1k, 4k, 8k, 16k, 32k, 64k, 100k` tokens.
- Measure exact OOM point, VRAM usage, RAM usage, TTFT (prefill latency), and TPOT (decode latency).
- Write a Python **Roofline Physics Calculator** computing theoretical max tok/s from GTX 1050 Ti GDDR5 bandwidth (112 GB/s) and PCIe Gen3 bandwidth (~12 GB/s).

#### Milestone 1 — Block-Based Paged KV-Cache + Asymmetric KV Quantization (4-bit / 2-bit)
- Replace contiguous `torch.cat` KV allocation with a fixed-size **Paged KV-Cache Allocator** (logical sequence → physical block table across VRAM & Host RAM).
- Implement **KIVI-style Asymmetric Quantization**:
  - Quantize **Keys per-channel** (preserving outlier channels) and **Values per-token**, keeping a tiny full-precision recent residual buffer.
- **Verify:** Measure memory reduction (target 4×–6×) and test numerical/perplexity impact vs. FP16 baseline (using Colab TPUs for fast multi-benchmark evaluation).

#### Milestone 2 — Query-Aware Sparse Paging + Async Double-Buffered RAM↔VRAM Streaming
- Store lightweight per-page **bounding-box / min-max / centroid Key summaries** in VRAM (inspired by *Quest* / *InfLLM*).
- On each decode step, score pages against the current Query, select the top-`k` relevant pages, and fetch missing pages from pinned Host RAM → VRAM.
- Implement **Double-Buffered Async CUDA Streams**: overlap DMA PCIe transfer of Layer `i+1`'s KV pages with GPU compute on Layer `i`.
- **Verify:** Measure effective PCIe latency hiding, decode speed (tok/s) at 32k / 64k / 100k tokens, and Needle-in-a-Haystack recall accuracy at 100k context!

#### Milestone 3 — Decode Speedup (Making It Feel Snappy: 2×–3× Faster)
- Investigate & benchmark **Sparse-KV Self-Speculative Decoding** (e.g., MagicDec / TriForce-style): use a tiny VRAM-only sparse KV subset to draft `K` tokens rapidly on the GPU, then verify all `K` tokens in one parallel pass against the full/tiered KV-cache.
- **Why this fits magically:** It requires **zero extra draft model weights** in 4 GB VRAM and turns memory-bound decode into parallel verification!

#### Milestone 4 — Profiling, C++ Hot-Path Optimization & Public Release
- Profile end-to-end timelines (PyTorch Profiler / CUDA events / `nsys` where supported) to eliminate Python scheduling overhead; move hot page-table / CPU-side gathering to clean C++ if profiling shows CPU bottlenecks.
- Publish a clear, reproducible **Engineering Lab Report** in the repo README + LinkedIn post:
  - Theoretical roofline vs. achieved bandwidth
  - Context length scaling (`8k → 100k+`) on 4 GB VRAM + 14 GB RAM
  - Quality vs. memory trade-off curves (Needle-in-a-Haystack & Perplexity)
  - Comparison against naive HuggingFace & `llama.cpp` baselines.

---

## 4. Part B — Frontier TPU Long-Context Engine in JAX + Pallas (Saved for Phase 2)

**Why we are keeping Part B on the roadmap:**
- Major frontier labs (**Google DeepMind Zurich, Anthropic, Meta**) run massive workloads on Google TPUs.
- Almost *zero* Master's students have hands-on **JAX + Pallas** systems projects (unlike crowded PyTorch/vLLM repos).
- We already have **200 hours of Google Colab TPUs** sitting ready.
- *Important note:* We do **not** write custom TPU drivers (closed Google stack). We build at the exact layer frontier TPU engineers work on: **JAX + Pallas custom TPU kernels + XLA sharding + XProf profiling**.

### Planned Architecture (Part B)
1. **Baseline on Colab TPU:** Serve a 3B–7B model in pure JAX/Flax, profile with **XProf / TensorBoard**, and calculate TPU HBM bandwidth & MXU (Matrix Multiply Unit) utilization.
2. **Custom Pallas PagedAttention + Quantized KV Kernel:** Write a Python-like **Pallas** kernel for TPU VMEM/HBM tiling supporting paged & quantized KV-caches (bringing the exact algorithmic breakthroughs from Part A onto TPU silicon!).
3. **Multi-Chip Tensor / Context Parallelism (Ring Attention / Megatron-style sharding):** Use `jax.sharding` across multiple TPU cores (e.g., v2-8 / v5e-8 on Colab) to scale long context cleanly across chips and measure communication vs. compute overlap.
4. **Comparative Lab Report (Consumer NVIDIA GPU vs. Cloud TPU):** Compare memory-wall physics across two completely different hardware paradigms (4 GB GDDR5 + PCIe laptop vs. TPU HBM + ICI interconnect)—an extraordinarily rare engineering portfolio piece.

---

## 5. Decision Log
- **Dec 2026:** Decided to separate this project completely from `Tales`.
- **Dec 2026:** Audited `dell-g5-15` hardware via SSH; discovered GTX 1050 Ti is Pascal (`sm_61`, incompatible with OpenAI Triton) with 14 GiB usable RAM. Pivoted from generic `mini-vllm` clone to **StrataKV**—solving real **100k+ context on 4 GB VRAM / 14 GB RAM** first (Part A), while reserving **JAX + Pallas TPU systems** as Part B using the 200h Colab TPU budget.
