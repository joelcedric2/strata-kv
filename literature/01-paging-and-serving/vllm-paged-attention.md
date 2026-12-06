# Paper Card: vLLM / PagedAttention (`P1-01`)

## 1. Metadata
- **Full Title:** Efficient Memory Management for Large Language Model Serving with PagedAttention
- **Authors / Venue / Year:** Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica — SOSP 2023
- **arXiv / Link:** https://arxiv.org/abs/2309.06180
- **Official Code:** https://github.com/vllm-project/vllm
- **Pillar:** `01` (Paging & Serving)

## 2. Problem & Physical Bottleneck
Traditional LLM serving systems pre-allocate a **contiguous** chunk of GPU VRAM for each sequence up to `max_seq_len` (e.g., 2,048–100k tokens). Because actual response lengths are unpredictable and contiguous slots leave internal/external gaps, **60%–80% of KV-cache VRAM sits unused** (fragmented), throttling concurrency and causing premature Out-of-Memory (OOM) crashes.

## 3. Core Mechanism & Exact Equations / Tensor Shapes
Borrow **virtual memory paging** from operating systems:
- Partition each sequence's logical KV-cache into fixed-size **blocks (pages)** of $B$ tokens (typically $B = 16$ or $32$).
- Physical KV tensors live non-contiguously in a pre-allocated block pool of shape:
  - `K_pool`: `[num_blocks, H_kv, B, d_head]` (or `[num_blocks, H_kv, d_head // x, B, x]` for coalesced reads)
  - `V_pool`: `[num_blocks, H_kv, B, d_head]`
- A lightweight **Block Table** (`logical_block_idx → physical_block_id`) maps each sequence's logical positions to physical slots, growing **one block at a time** only as tokens arrive.
- Multiple sequences sharing a prefix point to the **same physical blocks** with reference counts (Copy-on-Write when a sequence diverges).

## 4. Reported Gains & Hardware Tested On
- **Hardware:** NVIDIA A10G (24 GB), A100 (40/80 GB).
- **Headline Numbers:**
  - Cuts KV-cache memory waste from **60%–80% down to `< 4%`**.
  - Achieves **$2\times$–$4\times$ higher serving throughput** than FasterTransformer and Orca at comparable latency.

## 5. Failure Modes & Limitations on `dell-g5-15` (4 GB `sm_61` + 14 GiB RAM)
- Upstream `vllm` requires **Compute Cap $\ge 7.0$** for Triton/FlashAttention kernels—incompatible with our Pascal GTX 1050 Ti (`sm_61`).
- Standard PagedAttention still assumes the **entire active KV block pool fits in GPU VRAM**, which breaks past ~15k–30k tokens on 4 GB VRAM.

## 6. Actionable Hypotheses for StrataKV
- **Borrow:** Fixed-size **Block Allocator + Block Table** (`B = 16` or `32` tokens/page), extended with a per-block `tier` descriptor (`VRAM` / `PINNED_RAM` / `NVME`) and reference counting.
- **Test Hypothesis:** Non-contiguous block allocation eliminates pre-allocation OOMs and pairs cleanly with per-block Quest metadata (`min_K, max_K`) and async RAM↔VRAM block paging.
- **Reject / Defer:** Upstream vLLM's Triton/CUDA paged kernels (cannot compile/run on `sm_61`) and multi-user server scheduling (Part A focuses on single-user/long-context local inference first).
