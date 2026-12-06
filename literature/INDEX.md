# StrataKV Literature Index

Master catalog of papers & systems across our 5 core research pillars + Pillar 06 (Cross-Disciplinary Foundations).
Each studied paper has a compact 1-page **Paper Card** (`.md`) in its pillar folder built from [PAPER_CARD_TEMPLATE.md](PAPER_CARD_TEMPLATE.md), and its reusable equations & design rules are distilled into [../knowledge/DISTILLED_PRINCIPLES.md](../knowledge/DISTILLED_PRINCIPLES.md).

**Status Legend:** `TODO` → `READING` → `DISTILLED` → `APPLIED_IN_CODE`

| ID | Paper / System | Venue / Year | Paper Card | Status | Core Relevance to StrataKV |
|---|---|---|---|---|---|
| `P1-01` | **vLLM (PagedAttention)** — Kwon et al. | SOSP 2023 | [vllm-paged-attention.md](01-paging-and-serving/vllm-paged-attention.md) | `DISTILLED` | Fixed-size block allocation & page tables extended across VRAM/RAM/NVMe. |
| `P1-02` | **SGLang (RadixAttention)** — Zheng et al. | NeurIPS 2024 | [sglang-radix-attention.md](01-paging-and-serving/sglang-radix-attention.md) | `DISTILLED` | Radix-tree prefix reuse over Host RAM pages for multi-turn chats & agents. |
| `P1-03` | **LMCache / Mooncake** | 2024 / FAST '25 | [lmcache-mooncake.md](01-paging-and-serving/lmcache-mooncake.md) | `DISTILLED` | 3-tier KV lifecycle (VRAM → Pinned RAM → SSD) & decoupled I/O queues. |
| `P2-01` | **KIVI** — Liu et al. | ICML 2024 | [kivi.md](02-kv-quantization-compression/kivi.md) | `DISTILLED` | Asymmetric 2/4-bit KV quant (per-channel Keys, per-token Values + FP16 residual). |
| `P2-02` | **KVQuant / QJL** | NeurIPS '24 / AAAI '25 | [kvquant-qjl.md](02-kv-quantization-compression/kvquant-qjl.md) | `DISTILLED` | Pre-RoPE Keys & zero-metadata 1-bit JL sketches if uniform 2-bit drops NIAH recall. |
| `P3-01` | **H2O / StreamingLLM** | NeurIPS '23 / ICLR '24 | [h2o-streamingllm.md](03-sparse-kv-and-offloading/h2o-streamingllm.md) | `DISTILLED` | Pin first 4–16 attention sinks + local window; use eviction as strawman baseline. |
| `P3-02` | **Quest** — Tang et al. | ICML 2024 | [quest.md](03-sparse-kv-and-offloading/quest.md) | `DISTILLED` | Per-page `(min_K, max_K)` bounds in VRAM for query-aware Top-$k$ page selection. |
| `P3-03` | **InfLLM** — Xiao et al. | NeurIPS 2024 | [infllm.md](03-sparse-kv-and-offloading/infllm.md) | `DISTILLED` | Host RAM memory blocks + VRAM LRU block cache exploiting temporal coherence. |
| `P3-04` | **ShadowKV** — Sun et al. | ICML 2025 | [shadowkv.md](03-sparse-kv-and-offloading/shadowkv.md) | `DISTILLED` | Low-rank Pre-RoPE Keys in VRAM + sparse Value offloading to Host RAM (50% less PCIe). |
| `P4-01` | **AirLLM / FlexGen** | ICML '23 / OSS | [airllm-flexgen.md](04-speculative-and-consumer-systems/airllm-flexgen.md) | `DISTILLED` | Why 70B weight-streaming crawls vs. keeping 3B–7B resident + amortizing I/O. |
| `P4-02` | **PowerInfer / KTransformers** | SOSP '24 / '25 | [powerinfer-ktransformers.md](04-speculative-and-consumer-systems/powerinfer-ktransformers.md) | `DISTILLED` | Async CPU–GPU pipelining & hot/cold hybrid execution (optional MoE extension). |
| `P4-03` | **TriForce / MagicDec** | COLM '24 / ICLR '25 | [triforce-magicdec.md](04-speculative-and-consumer-systems/triforce-magicdec.md) | `DISTILLED` | Sparse-KV self-speculative decoding (2–3× lossless speedup, 0 extra draft weights). |
| `P5-01` | **JAX Pallas & TPU Attention** | Google 2024–2026 | [jax-pallas-tpu.md](05-tpu-jax-pallas/jax-pallas-tpu.md) | `DISTILLED` | Part B foundation: TPU HBM↔VMEM tiling, `MultiPageAsyncCopyDescriptor` & XProf. |
| `P6-01` | **Rate-Distortion, Compressed Sensing & Wavelets** — Shannon / Candès–Romberg–Tao / Donoho / Mallat | IRE '59 / IEEE '89 / '06 | [rate-distortion-compressed-sensing-wavelets.md](06-cross-disciplinary/06a-electrical-engineering/rate-distortion-compressed-sensing-wavelets.md) | `DISTILLED` | Water-filling `{2,4}`-bit head allocation, CS/JL page probing & Haar multi-resolution. |
| `P6-02` | **CLS, Sharp-Wave Ripples & Chunking** — McClelland et al. / Buzsáki / Miller / Baddeley | Psych. Rev. '56,'95 / TiCS '00 / Hippocampus '15 | [hippocampus-cls-replay-chunking.md](06-cross-disciplinary/06b-biology-neuroscience/hippocampus-cls-replay-chunking.md) | `DISTILLED` | Fast VRAM episodic index + inter-turn idle "sleep replay" consolidation & chunking. |
| `P6-03` | **Fast Multipole, RG & Attention Entropy** — Greengard & Rokhlin / Wilson | JCP '87 / Phys. Rev. B '71 | [fast-multipole-rg-boltzmann-entropy.md](06-cross-disciplinary/06c-physics/fast-multipole-rg-boltzmann-entropy.md) | `DISTILLED` | Near-field exact + far-field monopole moments ($O(\log N)$) & entropy-based head routing. |
| `P6-04` | **Stratigraphy, Compaction & Seismic Probing** — Athy / Reflection Seismology | AAPG Bull. 1930 | [stratigraphy-compaction-seismic-probing.md](06-cross-disciplinary/06d-geology/stratigraphy-compaction-seismic-probing.md) | `DISTILLED` | Age-stratified compaction (`FP16→INT4→INT2→NVMe`) & reflection-contrast $RC_p$ PCIe gating. |
| `P6-05` | **Vascular Source-Sink & Physarum** — Münch / Tero et al. | Jena 1930 / Science 2010 | [vascular-source-sink-physarum-networks.md](06-cross-disciplinary/06e-plant-biology/vascular-source-sink-physarum-networks.md) | `DISTILLED` | Dynamic layer VRAM budgeting & sparse co-access prefetch graph for async PCIe overlap. |
