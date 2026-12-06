# Paper Card: KVQuant & QJL (`P2-02`)

## 1. Metadata
- **Full Title:** KVQuant: Towards 10 Million Context Length LLM Inference / QJL: 1-Bit Quantized JL Transform for KV Cache Quantization with Zero Overhead
- **Authors / Venue / Year:** Coleman Hooper et al. (UC Berkeley) — NeurIPS 2024; Amir Zandieh et al. — AAAI 2025
- **arXiv / Link:** https://arxiv.org/abs/2401.18079 (KVQuant) / https://arxiv.org/abs/2406.03482 (QJL)
- **Official Code:** https://github.com/SqueezeAILab/KVQuant & https://github.com/amirzandieh/QJL
- **Pillar:** `02` (KV Quantization & Compression)

## 2. Problem & Physical Bottleneck
1. **RoPE Outlier Smearing (KVQuant):** Applying Rotary Position Embeddings (RoPE) rotates pairs of Key channels, mixing high-magnitude outlier channels with normal channels and hurting post-RoPE per-channel quantization at $\le 3$ bits.
2. **Metadata Overhead (QJL):** Standard group-wise quantization (`G=32`) stores FP16 `(scale, zero_point)` per group, adding **+1 full bit per element** (a "2-bit" cache is actually ~3 bits with metadata!).

## 3. Core Mechanism & Exact Equations / Tensor Shapes
- **KVQuant:**
  1. **Pre-RoPE Key Quantization:** Quantize Keys *before* applying RoPE, then apply RoPE on-the-fly during dequantization/attention.
  2. **Sensitivity-Weighted Non-Uniform Quantization + Dense-and-Sparse Outliers:** Store the top ~1% extreme outlier elements in a tiny sparse matrix and quantize the remaining 99% densely to 2–3 bits.
- **QJL (1-Bit Johnson-Lindenstrauss Sketch):**
  1. Apply a fixed random Gaussian projection $S \in \mathbb{R}^{d \times d}$ to Keys and keep only the **1-bit sign**: $\text{sign}(S k) \in \{-1, +1\}^d$ (**zero scale/zero-point metadata**!).
  2. Estimate $q^\top k$ unbiasedly during decode using unquantized projected query $S q$ and lightweight 1-bit popcount/dot-product kernels (often ~3 bits total across K+V).

## 4. Reported Gains & Hardware Tested On
- **Hardware:** NVIDIA A100-80GB (Llama / Llama-2 / Llama-3 / Mistral).
- **Headline Numbers:**
  - **KVQuant:** **`< 0.1` perplexity drop at 3-bit** on WikiText-2/C4; fits **1M context on 1× A100-80GB** and delivers `~1.7×` matvec speedup.
  - **QJL:** **~81% (`>5×`) KV memory reduction** at ~3 bits effective with zero metadata overhead, matching LongBench baseline accuracy.

## 5. Failure Modes & Limitations on `dell-g5-15` (4 GB `sm_61` + 14 GiB RAM)
- Pre-RoPE quantization requires inserting RoPE rotation *after* Key dequantization inside the attention loop (slightly more compute on Pascal without Tensor Cores).
- QJL's random projection + custom 1-bit CUDA bitwise kernels add implementation complexity if 4-bit KIVI already fits in 14 GiB RAM.

## 6. Actionable Hypotheses for StrataKV
- **Borrow:** Keep **Pre-RoPE Key quantization** and **QJL 1-bit Key sketches** as our targeted precision upgrade if `KIVI-2bit` loses accuracy on 100k NIAH! Also notice: a 1-bit QJL Key sketch in VRAM (`128 bits = 16 bytes/token`) is tiny and could score page relevance ultra-fast!
- **Test Hypothesis:** Only introduce Pre-RoPE or QJL in Milestone 1B if `KIVI-4bit` is too big for 14 GiB RAM or `KIVI-2bit` fails the NIAH quality gate.
- **Reject / Defer:** Calibration-heavy non-uniform codebooks (prefer tuning-free methods first).
