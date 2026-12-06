# Paper Card: ShadowKV (`P3-04`)

## 1. Metadata
- **Full Title:** ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference
- **Authors / Venue / Year:** Hanshi Sun, Li-Wen Chang, Wenlei Bao, Size Zheng, Ningxin Zheng, Xin Liu, Harry Dong, Yuejie Chi, Beidi Chen (CMU / ByteDance Seed) — ICML 2025 Spotlight
- **arXiv / Link:** https://arxiv.org/abs/2410.21465
- **Official Code:** https://github.com/bytedance/ShadowKV
- **Pillar:** `03` (Sparse KV & Offloading)

## 2. Problem & Physical Bottleneck
Offloading *both* Keys and Values (`K + V`) to CPU RAM wastes **2× PCIe bandwidth** during sparse retrieval, while keeping full Keys on GPU eats too much VRAM at 100k–1M context lengths.

## 3. Core Mechanism & Exact Equations / Tensor Shapes
Exploits two structural properties of Transformer attention caches:
1. **Low-Rank Pre-RoPE Keys on GPU:**
   - Pre-RoPE Key matrices across sequence length exhibit a remarkably **low effective rank**.
   - ShadowKV applies SVD to project Pre-RoPE Keys into a compressed low-rank representation stored **in GPU VRAM** (e.g., `~4×–6×` smaller), alongside lightweight chunk **landmarks** and sparse **outlier chunks**.
2. **Full Value Cache Offloaded to CPU RAM:**
   - Because Values are harder to compress via low-rank SVD without losing token detail, the entire **Value cache lives in Host CPU RAM**.
3. **Decode Loop:**
   - Use landmarks in VRAM to pick Top-$k$ sparse chunks → reconstruct only the needed sparse Keys **on-the-fly in VRAM** (applying RoPE) → fetch **only the matching sparse Value chunks** from CPU RAM!

## 4. Reported Gains & Hardware Tested On
- **Hardware:** NVIDIA A100 (Llama-3.1-8B, Llama-3-8B-1M, GLM-4-9B-1M, Qwen2-7B-128K, Yi-9B-200K).
- **Headline Numbers:**
  - Up to **$6\times$ larger batch sizes** and **`3.04×` higher generation throughput** with zero degradation on RULER, LongBench, and Needle-in-a-Haystack.

## 5. Failure Modes & Limitations on `dell-g5-15` (4 GB `sm_61` + 14 GiB RAM)
- Performing per-prefill SVD + on-the-fly low-rank Key reconstruction + RoPE adds GPU FLOPs; on GTX 1050 Ti (no Tensor Cores), we must verify whether reconstruction compute stays cheaper than simply transferring 2-bit/4-bit Keys over PCIe Gen3!
- Values in CPU RAM still benefit from 4-bit quantization on a 14 GiB RAM laptop.

## 6. Actionable Hypotheses for StrataKV
- **Borrow:** The core asymmetry: **never pay PCIe bandwidth for bytes you can keep ultra-compressed in VRAM**—transferring only sparse Value pages cuts PCIe traffic by **50%**!
- **Test Hypothesis (Milestone 2B Ablation):** Directly benchmark **Quest+KIVI (transferring Top-$k$ quantized K+V pages over PCIe)** vs. **ShadowKV-style (low-rank/ultra-compressed K in VRAM + sparse quantized V from RAM)** on `dell-g5-15` to see which wins under GTX 1050 Ti compute vs. PCIe Gen3 bandwidth!
- **Reject / Defer:** Complex custom Triton fused SVD kernels (cannot run on `sm_61`).
