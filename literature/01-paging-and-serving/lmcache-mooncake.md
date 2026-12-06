# Paper Card: LMCache & Mooncake (`P1-03`)

## 1. Metadata
- **Full Title:** Mooncake: A Kimi's Serving Platform with KV-Cache-Centric Disaggregated Architecture / LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference
- **Authors / Venue / Year:** Ruoyu Qin et al. (Moonshot AI) — USENIX FAST 2025; Junchen Jiang Lab (LMCache) — 2024–2025
- **arXiv / Link:** https://arxiv.org/abs/2407.00079 (Mooncake) / https://arxiv.org/abs/2510.09665 (LMCache)
- **Official Code:** https://github.com/kvcache-ai/Mooncake & https://github.com/LMCache/LMCache
- **Pillar:** `01` (Paging & Serving)

## 2. Problem & Physical Bottleneck
At 100k+ token contexts, KV-caches (tens of GB per session) exceed GPU HBM capacity while host DRAM and local NVMe SSDs sit mostly idle. Naive offloading causes **head-of-line blocking** when slow SSD reads stall fast DRAM/GPU paths.

## 3. Core Mechanism & Exact Equations / Tensor Shapes
Treat the **KV-Cache as a first-class tiered storage object** across a memory hierarchy:
$$\text{Tier 0 (GPU VRAM)} \;\longleftrightarrow\; \text{Tier 1 (Pinned Host DRAM)} \;\longleftrightarrow\; \text{Tier 2 (Local NVMe SSD)}$$
- **Decoupled I/O Queues:** Separate DRAM-transfer queues from SSD-read queues so slow SSD page-ins never block fast RAM→VRAM DMA transfers.
- **Chunked / Windowed Streaming:** Stream KV chunks into **bounded VRAM staging buffers** asynchronously rather than demanding all offloaded KV fit into VRAM at once.
- **Chunk-Level Prefix Reuse:** Hash fixed-size token chunks (e.g., 256 tokens) so long documents and multi-round QA hit Tier 1/Tier 2 storage instantly instead of recomputing prefill.

## 4. Reported Gains & Hardware Tested On
- **Hardware:** Production clusters of NVIDIA A800/H800 GPUs (Mooncake); A100/H100 (LMCache).
- **Headline Numbers:**
  - **Mooncake:** Increased effective long-context request capacity by **59%–525%** under strict TTFT/TPOT SLOs (**107%–115%** more live production requests across thousands of GPUs).
  - **LMCache + vLLM:** Up to **$15\times$ throughput** on multi-round document QA and long-context reuse workloads.

## 5. Failure Modes & Limitations on `dell-g5-15` (4 GB `sm_61` + 14 GiB RAM)
- Mooncake assumes high-speed cluster **RDMA / GPUDirect** networks and disaggregated multi-node prefill/decode pools; on a single laptop we only have **PCIe Gen3 ×16 (~12 GB/s)** and **NVMe (~2 GB/s)**.
- Simply offloading *all* FP16 KV pages to NVMe and streaming every token linearly during decode would crawl (`~2 GB/s` SSD cannot sustain interactive `tok/s` on 5+ GB KV!).

## 6. Actionable Hypotheses for StrataKV
- **Borrow:** The **3-tier storage lifecycle** (`VRAM → Pinned Host RAM → NVMe SSD`), chunk-level hashing for prefix reuse, and **decoupled I/O queues with bounded VRAM staging buffers**.
- **Test Hypothesis:** Combining tiered storage with **KIVI quantization (4×–8× smaller)** + **Quest sparse top-$k$ page selection** keeps active working sets inside Pinned RAM/VRAM and reserves NVMe strictly for cold multi-session persistence.
- **Reject / Defer:** Distributed RDMA / multi-node prefill-decode disaggregation.
