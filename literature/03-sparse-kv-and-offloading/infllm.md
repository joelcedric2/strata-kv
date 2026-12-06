# Paper Card: InfLLM (`P3-03`)

## 1. Metadata
- **Full Title:** InfLLM: Training-Free Long-Context Extrapolation for LLMs with an Efficient Context Memory
- **Authors / Venue / Year:** Chaojun Xiao, Pengle Zhang, Xu Han, Guangxuan Xiao, Yankai Lin, Zhengyan Zhang, Zhiyuan Liu, Maosong Sun (THUNLP / MIT) — NeurIPS 2024
- **arXiv / Link:** https://arxiv.org/abs/2402.04617
- **Official Code:** https://github.com/thunlp/InfLLM
- **Pillar:** `03` (Sparse KV & Offloading)

## 2. Problem & Physical Bottleneck
Models pretrained on 4k–8k windows fail on 100k–1M tokens both due to **VRAM exhaustion** and **attention distraction** across noisy middle tokens. We need a training-free memory system that keeps all context in cheap **CPU RAM** while bringing only relevant blocks to the GPU on demand.

## 3. Core Mechanism & Exact Equations / Tensor Shapes
Divides the KV-cache into three regions per layer:
$$\text{Attention Context} = [\text{Initial Sinks}] \;\cup\; [\text{Top-}k\text{ Retrieved Memory Units}] \;\cup\; [\text{Local Sliding Window}]$$
- **Memory Units & Representative Tokens:**
  - Distant tokens are grouped into fixed-size blocks (memory units, e.g., 128 tokens).
  - Each unit selects $r$ **representative tokens** ranked by local attention affinity inside its own neighborhood:
    $$\text{score}(m) = \sum_{j} q_{m+j} \cdot k_m$$
  - Lookup computes dot products between current query $q_t$ and only the representative keys of each unit, retrieving the Top-$k$ units.
- **Tiered CPU RAM + GPU LRU Cache:**
  - All historical memory units live in **Host CPU RAM**.
  - A bounded **LRU Cache in GPU VRAM** retains recently fetched units. Because consecutive tokens in a sentence exhibit strong **temporal coherence** (attending to the same memory blocks), the VRAM LRU cache achieves high hit rates and avoids repeated PCIe transfers!

## 4. Reported Gains & Hardware Tested On
- **Hardware:** Single GPU (Mistral-7B-Instruct-v0.2, Llama-3-8B-Instruct).
- **Headline Numbers:**
  - Training-free extrapolation from 4k–8k up to **1,024K (1M) tokens**!
  - Matches or outperforms long-context fine-tuned models on **$\infty$-Bench (~145k avg)** and **LongBench** on a single GPU.

## 5. Failure Modes & Limitations on `dell-g5-15` (4 GB `sm_61` + 14 GiB RAM)
- **Synchronous PCIe Stalls:** Standard InfLLM fetches missing CPU blocks synchronously on cache miss, stalling the GPU over PCIe Gen3 (~12 GB/s).
- **Uncompressed Host RAM:** Storing 100k–200k tokens of FP16 blocks in Host RAM consumes 5.7–11.5+ GB on a 7B model—pushing our 14 GiB Dell RAM near swap!

## 6. Actionable Hypotheses for StrataKV
- **Borrow:** The **3-part layout (`Sinks + Retrieved Top-k Blocks + Local Window`)** AND the **VRAM LRU Block Cache** (crucial for cutting PCIe traffic across consecutive decode tokens!).
- **Test Hypothesis (Milestone 2):** Measure the VRAM LRU cache hit rate across consecutive tokens (`hit_rate` vs. `cache_budget`), combine InfLLM's VRAM LRU + Host RAM pool with **KIVI quantization** (to fit 100k+ in 14 GiB RAM) and **async double-buffered CUDA Streams** (to hide cache-miss PCIe latency behind Layer `i` compute).
- **Reject / Defer:** Leaving Host RAM KV blocks in FP16.
