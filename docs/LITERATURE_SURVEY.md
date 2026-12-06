# StrataKV — Literature Survey & SOTA Map

A structured, plain-English map of the key research papers and open-source systems relevant to **Long-Context LLM Inference Under Tight Memory (4 GB VRAM + 14 GB RAM)** and **TPU Serving (Part B)**.

---

## Pillar 1: KV-Cache Paging & Serving Foundations

| Paper / System | Year / Venue | Core Idea (Plain English) | What It Solves | Shortcoming on 4 GB VRAM / 14 GB RAM | What We Borrow / Test |
|---|---|---|---|---|---|
| **vLLM (PagedAttention)** (Kwon et al.) | 2023 (SOSP) | Borrow OS virtual memory paging: split KV-cache into fixed-size blocks mapped by a page table. | Eliminates 60–80% contiguous memory fragmentation; allows dynamic growth & memory sharing. | Built for 40–80 GB server GPUs; expects full KV-cache in VRAM by default; Triton kernels require `sm_70+`. | **Block table & fixed-size KV page allocator** spanning VRAM + Host RAM. |
| **SGLang (RadixAttention)** (Zheng et al.) | 2024 (NeurIPS) | Organize cached KV pages into a radix tree so shared prompt prefixes are automatically reused. | Eliminates redundant prefill compute across multi-turn chats & shared system prompts. | Same server-GPU assumptions. | Prefix/turn reuse across long multi-turn sessions. |
| **LMCache / Mooncake** | 2024–2025 (FAST '25) | Treat KV-cache as a tiered object store across **GPU VRAM → CPU RAM → NVMe SSD**. | Breaks single-GPU KV capacity wall for long contexts & prefix reuse. | Designed for distributed clusters with fast InfiniBand/RDMA networks. | **Multi-tier KV page placement** (VRAM / pinned RAM / NVMe) adapted for a single laptop's PCIe Gen3 bus. |

---

## Pillar 2: KV-Cache Compression & Quantization

| Paper / System | Year / Venue | Core Idea (Plain English) | What It Solves | Shortcoming / Watch-out | What We Borrow / Test |
|---|---|---|---|---|---|
| **KIVI** (Liu et al.) | 2024 (ICML) | **Asymmetric 2-bit KV quantization:** Keys have consistent channel outliers → quantize **per-channel**. Values vary per token → quantize **per-token**. Keep recent `R` tokens in FP16. | Cuts KV-cache memory by **4×–8×** with minimal accuracy drop—turning 5.7 GB (100k Qwen-7B) into ~0.7–1.4 GB! | Dequantization overhead if done naively in Python; 2-bit can hurt needle-in-a-haystack on very hard retrieval unless residual/group size is tuned. | **Core Milestone 1 baseline:** compare FP16 vs. INT4 vs. KIVI-INT2 memory & perplexity/NIAH curves. |
| **KVQuant / QJL / TurboQuant** | 2024–2025 | Non-uniform / pre-RoPE / Johnson-Lindenstrauss projections for ultra-low-bit (2–3 bit) KV quantization with minimal outlier error. | Even better accuracy at 2–3 bits than naive uniform quantization. | Slightly more complex math/projection overhead. | Candidate upgrade if uniform 4-bit/2-bit shows recall drops at 100k. |

---

## Pillar 3: Query-Aware Sparse KV Selection & CPU↔GPU Offloading

| Paper / System | Year / Venue | Core Idea (Plain English) | What It Solves | Shortcoming / Watch-out | What We Borrow / Test |
|---|---|---|---|---|---|
| **H2O / StreamingLLM** | 2023–2024 | Permanently evict "unimportant" tokens from KV-cache, keeping attention sinks + recent window + heavy hitters. | Constant memory footprint. | **Permanent eviction loses information!** If you ask about page 37 of a 100-page PDF later, those tokens were already deleted. | Compare as a *strawman baseline* to show why **offloading + selective retrieval beats permanent eviction**. |
| **Quest** (Tang et al.) | 2024 (ICML) | Keep a tiny **min/max bounding box per KV page** in VRAM. For each new query, upper-bound the max possible attention score of every page, and only compute attention on the top-`k` pages. | Query-aware! Never permanently throws away context; adapts dynamically to *what you're asking right now*. | Standard Quest assumes full KV still sits in VRAM (saves compute/bandwidth, not VRAM capacity unless paired with RAM offloading). | **Combine Quest page metadata in VRAM + full quantized pages in Host RAM!** |
| **InfLLM** (Xiao et al.) | 2024 (NeurIPS) | Store memory blocks of context in **CPU RAM** with representative key tokens; retrieve top-`k` blocks into GPU VRAM on demand. | Enables **100k–1M+ token context** on small VRAM without permanent forgetting. | PCIe transfer latency stalls decode if fetches aren't overlapped asynchronously. | **Async double-buffered CUDA Stream prefetching** (Layer `i+1` fetch overlapped with Layer `i` compute). |
| **ShadowKV** (Sun et al.) | 2025 (ICML) | Keys are low-rank → store compressed low-rank Keys in VRAM, offload Values to CPU RAM, and reconstruct/fetch only sparse top Values needed per query. | Huge long-context batch/speed gains with tiny VRAM footprint. | Requires SVD/low-rank preprocessing per model. | High-value comparison / potential Milestone 2B experiment! |

---

## Pillar 4: Consumer Offloading & Decode Speedup

| Paper / System | Year / Venue | Core Idea (Plain English) | What It Solves | Shortcoming / Watch-out | What We Borrow / Test |
|---|---|---|---|---|---|
| **AirLLM / FlexGen** | 2023–2024 | Stream model *weights* layer-by-layer from Disk/RAM to small GPU VRAM. | Lets 70B models *load* on 4 GB VRAM. | Very slow interactive latency (seconds per token) because of PCIe/SSD stalls per token. | Reference baseline for why **KV-cache + 3B–7B fast local models** beats crawling 70B layer-streaming for daily usability. |
| **PowerInfer / KTransformers** | 2024–2025 (SOSP '24) | Exploit neuron/MoE activation sparsity: keep "hot" weights on GPU, run "cold" weights on CPU. | Massive speedup on consumer GPU + CPU RAM rigs. | Works best on sparse/MoE models (ReLU LLMs, DeepSeek/Mixtral/Qwen-MoE). | Relevant if we test a small MoE model (e.g., Qwen-MoE / OLMoE) on Dell's 4 GB GPU + 14 GB RAM! |
| **TriForce / MagicDec** (Self-Speculative Long-Context Decoding) | 2024–2025 | Use a **tiny sparse subset of the KV-cache in VRAM** as a fast "draft" model to guess `K` tokens ahead, then verify all `K` tokens in **1 parallel pass** against the full RAM-offloaded KV-cache! | **2×–3× faster typing speed** at long contexts with **zero extra draft model weights** and mathematically lossless output! | Verification pass must amortize RAM→VRAM KV streaming cost. | **Core Milestone 3 experiment!** Unifies long-context offloading AND 2–3× faster generation! |

---

## Research Gaps & Our Core Hypothesis (StrataKV)

1. **Gap 1 (Unified Consumer Engine):** Most papers isolate *one* trick (either quantization like KIVI, *or* sparse page selection like Quest, *or* CPU offloading like InfLLM, *or* sparse-KV speculation like TriForce)—and benchmark them on 80 GB A100/H100 GPUs. Very few systems combine **Paged Quantized KV + Query-Aware RAM→VRAM Double-Buffered Offloading + Sparse-KV Self-Speculation** and rigorously benchmark them on a real **4 GB VRAM / 14 GB RAM laptop**.
2. **Gap 2 (Honest Quality vs. Memory Pareto Frontier):** Most consumer tools either crash at 30k context or silently truncate/evict old context. By pairing our Dell engine with **Colab TPU evaluation runs** (Needle-in-a-Haystack + Perplexity across 8k → 100k tokens), we can publish the *exact* memory-speed-accuracy frontier.
3. **Gap 3 (Cross-Silicon Physics — Part B):** Translating the exact same paged/quantized KV abstractions to **JAX + Pallas on Google TPUs** lets us compare memory-hierarchy physics across consumer NVIDIA PCIe hardware and cloud TPU HBM hardware.

---

## Reading Checklist (Timeboxed: 5–7 Days)
- [ ] **KIVI** (arXiv:2402.02750) — Focus on Section 2 & 3 (why K is per-channel and V is per-token).
- [ ] **Quest** (arXiv:2406.10774) — Focus on Section 3 (min/max key page metadata & query-aware criticality estimation).
- [ ] **InfLLM** (arXiv:2402.04617) — Focus on CPU↔GPU memory block lookup & caching.
- [ ] **TriForce** (arXiv:2404.11912) or **MagicDec** (arXiv:2408.11049) — Focus on hierarchical/sparse-KV speculative decoding.
- [ ] **ShadowKV** (arXiv:2410.21465) — Focus on low-rank Keys + sparse Value offloading.
- [ ] *(Later, for Part B)* **JAX Pallas TPU Quickstart & FlashAttention Pallas tutorial**.
