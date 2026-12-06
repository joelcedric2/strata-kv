# Paper Card: PowerInfer & KTransformers (`P4-02`)

## 1. Metadata
- **Full Title:** PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU / KTransformers: Heterogeneous CPU-GPU MoE Inference
- **Authors / Venue / Year:** Yixin Song et al. (Shanghai Jiao Tong IPADS) — SOSP 2024 (PowerInfer); Tsinghua MADSys — SOSP 2025 (KTransformers)
- **arXiv / Link:** https://arxiv.org/abs/2312.12456 (PowerInfer) / https://arxiv.org/abs/2406.06282 (PowerInfer-2)
- **Official Code:** https://github.com/SJTU-IPADS/PowerInfer & https://github.com/kvcache-ai/ktransformers
- **Pillar:** `04` (Speculative & Consumer Systems)

## 2. Problem & Physical Bottleneck
Many consumer PCs have a small GPU + decent CPU/RAM, yet naive hybrid splitting splits layers uniformly (e.g., first 20 layers on GPU, rest on CPU), forcing slow CPU math on every layer and wasting GPU capacity.

## 3. Core Mechanism & Exact Equations / Tensor Shapes
Exploit **power-law sparsity** in LLM computation—only a tiny fraction of weights are needed per token:
- **PowerInfer (Neuron Sparsity):**
  - Offline profiling identifies **"Hot Neurons"** (frequently activated across inputs) vs. **"Cold Neurons"**.
  - Pins Hot Neurons permanently in **GPU VRAM**; keeps Cold Neurons in **CPU RAM** and computes only active cold neurons on CPU, merging results back to GPU.
- **KTransformers (MoE Expert Sparsity):**
  - For Mixture-of-Experts models (e.g., DeepSeek-V3/R1), keeps **shared dense layers, attention, and KV-cache on GPU**, while offloading massive routed **Experts to CPU RAM**.
  - Uses **async CPU–GPU Expert Deferral** and SIMD/AMX CPU micro-kernels so CPU expert computation overlaps with GPU work.

## 4. Reported Gains & Hardware Tested On
- **Hardware:** RTX 4090 + x86 CPU/RAM (PowerInfer); single GPU + AMX server CPU (KTransformers).
- **Headline Numbers:**
  - **PowerInfer:** Up to **`11.69×` faster than `llama.cpp`** on sparse ReLU models; OPT-30B on RTX 4090 hits ~82% of A100 speed.
  - **KTransformers:** Runs DeepSeek-R1-671B on a single GPU + large RAM with **`4.62×–19.74×` prefill** and **`1.25×–4.09×` decode** speedups over baseline hybrid engines (`<= 0.5%` accuracy drop).

## 5. Failure Modes & Limitations on `dell-g5-15` (4 GB `sm_61` + 14 GiB RAM)
- Dell's `i5-8300H` has **AVX2 only (no Intel AMX)** and only **14 GiB RAM** (so 671B MoE models cannot fit even in RAM).
- PowerInfer's biggest gains require **ReLU-based FFN sparsity**; modern Qwen2.5/Llama-3 models use **SwiGLU**, which is much denser (~50%+ neurons active).

## 6. Actionable Hypotheses for StrataKV
- **Borrow:** **Asynchronous CPU–GPU scheduling** (never let the GPU block synchronously waiting on CPU work if independent work can overlap).
- **Test Hypothesis:** Keep PowerInfer/KTransformers' CPU+GPU weight-splitting pattern as an optional future extension if we test a small consumer MoE (e.g., `OLMoE-1B-7B` or `Qwen1.5-MoE-A2.7B`) alongside 100k StrataKV offloading.
- **Reject / Defer:** Depending on ReLU neuron sparsity for Qwen2.5-3B/7B.
