# Paper Card: KIVI (`P2-01`)

## 1. Metadata
- **Full Title:** KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache
- **Authors / Venue / Year:** Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen Zhong, Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, Xia Hu — ICML 2024
- **arXiv / Link:** https://arxiv.org/abs/2402.02750
- **Official Code:** https://github.com/jy-yuan/KIVI
- **Pillar:** `02` (KV Quantization & Compression)

## 2. Problem & Physical Bottleneck
At long contexts or large batches, the KV-cache dominates memory capacity and HBM/GDDR5 bandwidth during decode. Naive uniform 2-bit quantization across tensors destroys accuracy because Keys and Values have completely different outlier structures.

## 3. Core Mechanism & Exact Equations / Tensor Shapes
**Tuning-free Asymmetric Quantization** using group size $G = 32$ and a full-precision recent **residual buffer** of length $R$ (e.g., $R = 32$ or $128$ tokens):
- **Why Asymmetric:**
  - **Key Cache ($K \in \mathbb{R}^{T \times d}$):** Specific feature channels have persistent large-magnitude outliers across all tokens. Therefore, quantize **per-channel** (along the token axis, in groups of $G=32$ tokens) so outliers stay isolated in their own channel!
  - **Value Cache ($V \in \mathbb{R}^{T \times d}$):** No persistent channel outliers; attention mixes values across tokens. Therefore, quantize **per-token** (along the channel axis, in groups of $G=32$ channels).
- **Uniform Asymmetric Quantizer ($B$-bit, e.g., $B=2$ or $4$):**
  $$z = \min(X), \quad s = \frac{\max(X) - \min(X)}{2^B - 1}, \quad X_q = \text{clamp}\!\left(\text{round}\!\left(\frac{X - z}{s}\right),\, 0,\, 2^B - 1\right)$$
  $$\hat{X} = X_q \cdot s + z$$
- **Residual Safeguard:** Newly generated tokens accumulate in an FP16 buffer of size $R$; every $R$ tokens, the buffer flushes into packed 2-bit/4-bit blocks.

## 4. Reported Gains & Hardware Tested On
- **Hardware:** NVIDIA A100 / RTX 4090 (Llama-2, Mistral, Falcon).
- **Headline Numbers:**
  - Near-lossless quality at **2-bit KV** on generation & GSM8K/LongBench.
  - Up to **$2.6\times$ peak total memory reduction**, **$4\times$ larger batch size**, and **$2.35\times$–$3.47\times$ throughput increase**.

## 5. Failure Modes & Limitations on `dell-g5-15` (4 GB `sm_61` + 14 GiB RAM)
- Official KIVI CUDA/Triton kernels target newer architectures; naive PyTorch unpacking of bit-packed `uint8` tensors on Pascal (`sm_61`) can add dequant overhead unless fused or kept in vectorized PyTorch/C++ ops.
- At **100k Needle-in-a-Haystack (NIAH)**, pure 2-bit uniform quantization can occasionally soften exact needle retrieval compared to 4-bit (needs ablation!).

## 6. Actionable Hypotheses for StrataKV
- **Borrow:** Per-channel **Keys** + per-token **Values** quantization with group size $G=32$ and FP16 residual window $R$ (aligned with our page size $B=32$!).
- **Test Hypothesis (Milestone 1):** Compare `FP16` vs. `KIVI-4bit` vs. `KIVI-2bit` on Qwen2.5-3B/7B: `KIVI-4bit` shrinks 100k Qwen-7B KV from **5.73 GB → ~1.5 GB**, fitting comfortably inside Dell's 14 GiB RAM while preserving NIAH recall; `KIVI-2bit` shrinks it further to **~0.85 GB**.
- **Reject / Defer:** Writing complex hand-tuned PTX bit-packing before verifying accuracy & memory savings in clean PyTorch/C++ first.
