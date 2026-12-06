# Paper Card: Quest (`P3-02`)

## 1. Metadata
- **Full Title:** Quest: Query-Aware Sparsity for Efficient Long-Context LLM Inference
- **Authors / Venue / Year:** Jiaming Tang, Yilong Zhao, Kan Zhu, Guangxuan Xiao, Baris Kasikci, Song Han (MIT / UW) — ICML 2024
- **arXiv / Link:** https://arxiv.org/abs/2406.10774
- **Official Code:** https://github.com/mit-han-lab/Quest
- **Pillar:** `03` (Sparse KV & Offloading)

## 2. Problem & Physical Bottleneck
Permanent KV eviction loses context, while loading the full 32k–128k KV-cache on every decode step saturates GPU memory bandwidth. Critically, **which past tokens matter depends dynamically on the current query $q_t$**—a token ignored for the last 500 words may become essential right now.

## 3. Core Mechanism & Exact Equations / Tensor Shapes
**Query-Aware Page Criticality Estimation** at PagedAttention page granularity (e.g., page size $P = 16$ tokens):
- **Metadata Precomputed Once per Page (at prefill / page close):**
  Store channel-wise **minimum** $m^{(p)} \in \mathbb{R}^{H_{kv} \times d}$ and **maximum** $M^{(p)} \in \mathbb{R}^{H_{kv} \times d}$ Key vectors across all tokens in page $p$:
  $$m^{(p)}_i = \min_{t \in p} K_{t,i}, \qquad M^{(p)}_i = \max_{t \in p} K_{t,i}$$
- **Stage 1 — Upper-Bound Page Scoring:** For current query vector $q \in \mathbb{R}^d$, compute an exact upper bound on the highest possible attention dot product inside page $p$:
  $$\text{Score}(p) = \sum_{i=1}^{d} \max\!\left(q_i \cdot m^{(p)}_i,\; q_i \cdot M^{(p)}_i\right)$$
- **Stage 2 — Top-$k$ Sparse Attention:** Select only the **Top-$k$ critical pages** (plus attention sinks & local window) and compute exact attention only over those pages.

## 4. Reported Gains & Hardware Tested On
- **Hardware:** NVIDIA RTX 4090 / A100 (`LongChat-7B-v1.5-32k`, `Yarn-Llama-2-7B-128k`).
- **Headline Numbers:**
  - Up to **`7.03×` self-attention speedup** and **`2.23×` end-to-end decode latency reduction**.
  - Near-lossless perplexity (PG19), LongBench accuracy, and passkey retrieval even while skipping >80%–90% of KV pages per step.

## 5. Failure Modes & Limitations on `dell-g5-15` (4 GB `sm_61` + 14 GiB RAM)
- Original Quest keeps **all KV pages in GPU VRAM** (optimizing bandwidth, not VRAM capacity)—so by itself it still OOMs at ~20k–30k tokens on 4 GB VRAM.
- Original FlashInfer/CUDA sparse kernels target newer GPUs (`sm_75+`).
- Note: Skip Quest on Layer 0–1 (first 2 layers have denser attention; Quest notes keeping early layers dense preserves accuracy best!).

## 6. Actionable Hypotheses for StrataKV
- **Borrow:** **Quest's `(min_K, max_K)` per-page metadata kept in 4 GB VRAM** (`2 / P` of full FP16 Key size — e.g., with $P=32$, metadata for **100k tokens on Qwen-7B is only ~180 MB total!**).
- **Test Hypothesis (Milestone 2):** Keep `(min_K, max_K)` page bounds in 4 GB VRAM, keep full quantized KV pages in 14 GiB Host RAM, score all 100k pages in <0.5 ms on GPU, and transfer **only Top-$k$ pages** over PCIe Gen3! Also test keeping Layers 0–1 dense vs. sparse.
- **Reject / Defer:** Storing full KV pages in VRAM.
