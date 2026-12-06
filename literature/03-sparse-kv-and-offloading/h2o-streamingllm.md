# Paper Card: H2O & StreamingLLM (`P3-01`)

## 1. Metadata
- **Full Title:** H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models / Efficient Streaming Language Models with Attention Sinks
- **Authors / Venue / Year:** Zhenyu Zhang et al. — NeurIPS 2023 (H2O); Guangxuan Xiao et al. (MIT HAN Lab) — ICLR 2024 (StreamingLLM)
- **arXiv / Link:** https://arxiv.org/abs/2306.14048 (H2O) / https://arxiv.org/abs/2309.17453 (StreamingLLM)
- **Official Code:** https://github.com/FMInference/H2O & https://github.com/mit-han-lab/streaming-llm
- **Pillar:** `03` (Sparse KV & Offloading)

## 2. Problem & Physical Bottleneck
Unbounded KV-cache growth crashes VRAM on long sequences, while naive sliding-window attention (dropping old tokens past window size $W$) causes perplexity to explode catastrophically.

## 3. Core Mechanism & Exact Equations / Tensor Shapes
- **StreamingLLM (Attention Sinks):**
  - Discovered that Transformer Softmax forces attention scores to sum to 1 even when no token matches strongly, so models learn to dump huge Softmax mass onto the **first few tokens (`0..3`)** regardless of their semantic meaning.
  - Deleting those initial "sink" tokens breaks Softmax normalization.
  - **Policy:** Keep `[First S = 4 Sink Tokens] + [Recent W Local Window Tokens]` permanently (`S + W` fixed VRAM budget, rolling eviction of middle tokens).
- **H2O (Heavy-Hitter Oracle):**
  - Observed attention follows a power-law: a small subset of past tokens ("Heavy Hitters", $H_2$) accumulate most cumulative attention scores.
  - **Policy:** Maintain a fixed budget split between `[Recent Tokens]` and `[Top-k Heavy Hitters]` ranked by cumulative historical attention score, permanently evicting low-score tokens.

## 4. Reported Gains & Hardware Tested On
- **Hardware:** NVIDIA A100 / A6000 / Titan RTX.
- **Headline Numbers:**
  - **StreamingLLM:** Stable perplexity up to **4M+ tokens** in streaming chat; up to **`22.2×` speedup** vs. sliding-window recomputation.
  - **H2O:** Keeping **20% of KV tokens** matches full-cache PPL on OPT/LLaMA; up to **`29×` throughput** vs. DeepSpeed-Zero/FlexGen.

## 5. Failure Modes & Limitations on `dell-g5-15` (4 GB `sm_61` + 14 GiB RAM)
- **Fatal flaw for 100k document/codebase QA:** Both methods **permanently delete** evicted KV tokens! If a user loads a 100k-token repo or PDF and later asks about a specific function or number on page 37 that wasn't a historical heavy hitter, **it is gone forever** (0% NIAH recall on evicted spans).

## 6. Actionable Hypotheses for StrataKV
- **Borrow:** **Always pin the first $S = 4\text{–}16$ Attention Sink tokens + Recent Local Window ($W = 512\text{–}1024$)** permanently in fast 4 GB VRAM (never offload or evict them!).
- **Test Hypothesis:** Use H2O/StreamingLLM as our **strawman eviction baseline** in Milestone 2 to prove quantitatively that StrataKV's *non-destructive RAM offloading + query-aware retrieval* preserves 100k NIAH recall where eviction fails.
- **Reject / Defer:** Permanent token deletion as the primary memory-saving mechanism.
