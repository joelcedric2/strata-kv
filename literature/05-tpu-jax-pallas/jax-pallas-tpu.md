# Paper Card: JAX Pallas & TPU Attention Kernels (`P5-01`)

## 1. Metadata
- **Full Title:** JAX Pallas TPU Programming Model, Pipelining, & Ragged/Splash/Paged Attention on TPUs
- **Authors / Venue / Year:** Google JAX / DeepMind / SGLang-JAX Teams — 2024–2026
- **Docs / Links:** https://jax.readthedocs.io/latest/pallas/tpu.html & https://jax.readthedocs.io/latest/pallas/tpu_pipelining.html
- **Reference Code:** `jax/experimental/pallas/ops/tpu/paged_attention` & `sglang-jax` (`ragged_paged_attention`)
- **Pillar:** `05` (Cloud TPU, JAX & Pallas — Part B)

## 2. Problem & Physical Bottleneck
Standard XLA compilation on Google TPUs materializes intermediate attention matrices in **HBM**, causing $O(N^2)$ memory traffic and leaving the TPU's Matrix Multiply Units (**MXUs**) starved waiting on HBM reads. Unlike NVIDIA GPUs, Google TPUs have a closed low-level driver stack and do not run CUDA/Triton—engineers program on-chip SRAM directly via **Pallas** (lowered through Google's Mosaic compiler).

## 3. Core Mechanism & Exact Equations / Tensor Shapes
Explicit software-managed memory hierarchy inside each TPU TensorCore:
$$\text{HBM (Global, 16–192 GB)} \;\xrightarrow{\text{Async DMA (BlockSpec)}}\; \text{VMEM (On-chip SRAM, ~16–64 MB)} \;\longrightarrow\; \text{MXU / VPU}$$
- **Grid + `BlockSpec` Tiling:** Partition $Q, K, V$ into tiles that fit inside **VMEM** (plus **SMEM** for loop bounds/page indices).
- **Double-Buffered Software Pipelining:** While the MXU computes attention on tile $n$ in VMEM buffer A, the DMA engine asynchronously prefetches tile $n+1$ from HBM into VMEM buffer B (using `MultiPageAsyncCopyDescriptor` for non-contiguous paged KV blocks!).
- **Online Softmax:** Accumulate running `(max_logit, sum_exp, output_acc)` inside VMEM registers across KV page tiles so the $N \times N$ matrix never touches HBM.
- **Hardware Alignment Rule:** TPU VMEM/DMA requires strict vector-lane alignment (typically **128-lane / 512-byte** chunks for 32-bit types) to hit peak DMA throughput.

## 4. Reported Gains & Hardware Tested On
- **Hardware:** Google Cloud TPU v4, v5e, v5p, v6e (Trillium).
- **Headline Numbers:**
  - Eliminates $O(N^2)$ HBM attention spill; sustains high MXU utilization during long-context prefill and high HBM bandwidth utilization during paged decode.

## 5. Failure Modes & Limitations
- **Not applicable to Part A (`dell-g5-15`):** Pallas TPU kernels target Google TPU Mosaic backend only (use PyTorch/C++ on Dell).
- **On Colab TPUs (Part B):** Strict static shapes & 128-lane padding rules mean misaligned page sizes or dynamic Python control flow inside `jax.jit` trigger expensive XLA recompilations if not bucketed cleanly.

## 6. Actionable Hypotheses for StrataKV (Part B)
- **Borrow:** The exact same **tiled online-softmax + double-buffered async DMA prefetch** mental model transfers directly from Part A (`RAM → VRAM`) to Part B (`TPU HBM → TPU VMEM`).
- **Test Hypothesis (Part B):** Implement a Pallas **Paged + KIVI-Quantized KV Attention** kernel on our **200h Colab TPUs**, profile HBM vs. MXU utilization in **XProf**, and compare cross-silicon memory-wall physics against our Dell GTX 1050 Ti engine!
- **Reject / Defer:** Attempting any custom low-level TPU drivers (impossible/unnecessary—Pallas + `jax.sharding` is the real frontier lab stack).
