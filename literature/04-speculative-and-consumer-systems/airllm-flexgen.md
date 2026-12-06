# Paper Card: AirLLM & FlexGen (`P4-01`)

## 1. Metadata
- **Full Title:** FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU / AirLLM (Open-Source Layer-Wise Inference)
- **Authors / Venue / Year:** Ying Sheng et al. — ICML 2023 (FlexGen); Gavin Li — OSS 2023–2024 (AirLLM)
- **arXiv / Link:** https://arxiv.org/abs/2303.06865 (FlexGen)
- **Official Code:** https://github.com/FMInference/FlexGen & https://github.com/lyogavin/airllm
- **Pillar:** `04` (Speculative & Consumer Systems)

## 2. Problem & Physical Bottleneck
Running huge models (e.g., 70B–175B parameters = 140–350 GB FP16 weights) on a single 4 GB–16 GB GPU causes immediate OOM because even the **model weights alone** exceed VRAM and Host RAM.

## 3. Core Mechanism & Exact Equations / Tensor Shapes
- **AirLLM (Single-User Layer Streaming):**
  - Splits model checkpoint layer-by-layer on SSD/RAM.
  - For each forward pass, loads **only 1 Transformer layer** into 4 GB VRAM, computes it, frees VRAM, and loads the next layer.
- **FlexGen (Batched Offline Offloading):**
  - Treats `GPU ↔ CPU RAM ↔ SSD` placement for **weights, activations, and KV-cache** as a Linear Programming (LP) optimization problem.
  - Uses a **zig-zag / diagonal block schedule** over huge batches (e.g., batch size `144`) so each streamed layer weight from Disk/CPU is reused across 144 prompts before being discarded, amortizing I/O bandwidth. Also applies 4-bit weight + KV compression.

## 4. Reported Gains & Hardware Tested On
- **Hardware:** Single 16 GB T4 GPU (FlexGen); 4 GB–8 GB consumer GPUs (AirLLM).
- **Headline Numbers:**
  - **FlexGen:** Ran **OPT-175B on a single 16 GB GPU at `~1 tok/s` aggregate throughput** (at `batch_size = 144`, meaning high per-request latency!).
  - **AirLLM:** Enables **70B–405B models to load without OOM on a 4 GB GPU**, but interactive single-stream latency is typically **several seconds to tens of seconds per token**.

## 5. Failure Modes & Limitations on `dell-g5-15` (4 GB `sm_61` + 14 GiB RAM)
- **Physical Bandwidth Wall for Interactive Chat (`batch_size = 1`):** Even a 4-bit 70B model is **~35 GB** of weights. Streaming 35 GB across PCIe Gen3 (~12 GB/s) or Toshiba NVMe (~2 GB/s) for *every single generated token* imposes a hard physical ceiling of **3–18 seconds per word** (`0.05–0.3 tok/s`)!
- Great for proving "it loaded," terrible for daily consumer usability.

## 6. Actionable Hypotheses for StrataKV
- **Borrow:** FlexGen's **diagonal/zig-zag I/O reuse principle** (amortize slow RAM/Disk fetches across multiple tokens—which directly motivates **Milestone 3 Speculative Verification** where 1 PCIe KV fetch verifies `4–8` tokens at once!).
- **Test Hypothesis:** Keeping a strong **3B–7B quantized model resident** while solving the **100k KV-cache wall** delivers an interactive, genuinely usable consumer AI tool—unlike crawling 70B disk-streaming.
- **Reject / Defer:** Streaming 70B+ dense weights from SSD per token for interactive chat.
