# Paper Card: SGLang / RadixAttention (`P1-02`)

## 1. Metadata
- **Full Title:** SGLang: Efficient Execution of Structured Language Model Programs
- **Authors / Venue / Year:** Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, Ying Sheng — NeurIPS 2024
- **arXiv / Link:** https://arxiv.org/abs/2312.07104
- **Official Code:** https://github.com/sgl-project/sglang
- **Pillar:** `01` (Paging & Serving)

## 2. Problem & Physical Bottleneck
Multi-turn chats, coding agents, RAG pipelines, and few-shot prompting repeatedly send the **same long prompt prefixes** (system instructions, tool schemas, prior conversation turns, repo files). Standard engines discard KV states after each turn and recompute the entire prefill pass repeatedly—wasting compute and inflating **Time-to-First-Token (TTFT)**.

## 3. Core Mechanism & Exact Equations / Tensor Shapes
**RadixAttention** manages cached KV pages as a **Radix Tree** (a compressed prefix trie over token ID sequences):
- **Tree Edges:** Each edge stores a sequence of token IDs mapped to their physical KV block IDs.
- **Prefix Matching:** When a new prompt arrives, walk the radix tree from the root to find the **longest matching token prefix**. Only the uncached suffix runs through prefill.
- **LRU Eviction:** Leaf nodes carry a reference count and last-access timestamp. Under memory pressure, unused leaves (`ref_count == 0`) are evicted **least-recently-used** first, preserving heavily shared root/system prefixes.
- **Cache-Aware Scheduling:** Group requests sharing longer prefixes together to maximize cache hit rates before eviction.

## 4. Reported Gains & Hardware Tested On
- **Hardware:** NVIDIA A10G / A100 GPUs.
- **Headline Numbers:**
  - Up to **$6.4\times$ higher throughput** on agentic, multi-turn chat, reasoning, and structured JSON workloads.
  - Up to **$3.7\times$ TTFT latency reduction** via prefill skipping.
  - Real-world LMSYS Chatbot Arena traces achieved **~52%–74% cache hit rates**.

## 5. Failure Modes & Limitations on `dell-g5-15` (4 GB `sm_61` + 14 GiB RAM)
- Storing a large radix tree in **4 GB VRAM** evicts old turns almost immediately once context hits ~15k–30k tokens.
- Radix tree lookup overhead is tiny, but reloading evicted prefixes from disk/recomputing on a 1050 Ti is slow (~1–3s+ per 10k tokens).

## 6. Actionable Hypotheses for StrataKV
- **Borrow:** Index our **Host RAM (and NVMe)** KV-page pool with a lightweight **prefix-hash / radix index** so multi-turn 100k agent/coding conversations never re-prefill earlier turns.
- **Test Hypothesis:** Keeping the radix index over compressed RAM pages cuts multi-turn TTFT at 50k–100k tokens by $>5\times$ compared to re-prefilling.
- **Reject / Defer:** Complex multi-tenant batch scheduling (not needed for local single-stream usage).
