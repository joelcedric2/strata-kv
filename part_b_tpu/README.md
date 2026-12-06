# StrataKV Part B — Google Colab TPU Suite (`JAX + Pallas`)

Turnkey long-context evaluation (`Q1`/`Q2`) and custom **JAX + Pallas TPU Paged/Quantized Attention** package built to run on Google Colab TPUs (`v2-8` / `v5e-8`).

While **Part A** solves the memory-wall + PCIe-wall for dense `1.5B–14B` models on an old **4 GB NVIDIA GTX 1050 Ti (`sm_61`) + 14.8 GiB Host RAM**, **Part B** ports the exact same **tiled online-softmax + KIVI-4bit on-chip dequantization + async DMA pipelining** mental model onto **Google Cloud TPU silicon (HBM ↔ VMEM + MXU/VPU)**.

---

## 1. Cross-Silicon Memory-Wall Comparison

| Dimension | Part A: Consumer GPU (`dell-g5-15`) | Part B: Cloud TPU (`Colab TPU v5e-8`) |
|---|---|---|
| **Compute Chip** | NVIDIA GTX 1050 Ti (Pascal `sm_61`, No Tensor Cores, No Triton) | Google TPU v5e (`MXU` bf16/int8 systolic array + `VPU`, Mosaic/Pallas) |
| **Fast Memory Capacity** | `4.0 GiB` GDDR5 VRAM | `16 GiB` HBM per chip (`128 GiB` total across `v5e-8`) |
| **Fast Memory Bandwidth** | **`99.7 GB/s`** calibrated GDDR5 | **`819 GB/s`** HBM2e (`~8.2×` higher) |
| **Tiered Spill Link** | **`12.593 GB/s`** PCIe Gen3 ×16 (Pinned Host RAM ↔ VRAM) | **`~400 GB/s`** ICI chip-to-chip + HBM ↔ VMEM DMA (`128`-lane aligned) |
| **On-Chip SRAM Pipeline** | PyTorch CUDA Streams (`kv_stream`, `weight_stream`) + Double Buffer | Pallas `pl.BlockSpec` + Double-Buffered HBM ↔ `16–32 MiB` **VMEM** |
| **Primary Bottleneck Solved** | Weight + KV capacity crash & PCIe stall at `4k–100k` | $O(N^2)$ HBM attention spill & HBM KV read bandwidth during decode |

---

## 2. Package Structure

- `part_b_tpu/src/stratakv_tpu/pallas_paged_kivi.py`
  - NumPy/JAX **KIVI asymmetric 4-bit** (`uint8` packed) quantizer/dequantizer (per-channel Keys, per-token Values).
  - Pure-JAX reference GQA paged attention (`paged_kivi_attention_ref`).
  - Custom **JAX Pallas TPU Kernel** (`pallas_paged_kivi_attention`) with `128`-lane / `512B`-aligned `pl.BlockSpec` HBM↔VMEM tiling, online softmax (`m_i, l_i, acc`), and on-chip KIVI-4bit unpacking inside VMEM (~`3.2×` HBM read reduction).
  - Multi-chip `jax.sharding.NamedSharding` wrapper (`sharded_paged_kivi_attention`).
- `part_b_tpu/src/stratakv_tpu/quality_eval.py`
  - **`Q1` Harness:** `FP16` vs `INT8` vs `KIVI-4bit` sliding-window Perplexity (WikiText-2 / PG19) and Multi-Needle NIAH (`32k–100k`).
  - **`Q2` Harness:** `Quest` hard Top-`k` vs `H-CD2` FMM Far-Field Monopole compensation on long-document summarization (ROUGE-L, token F1, cosine similarity).
- `part_b_tpu/notebooks/01_colab_tpu_quality_eval_q1_q2.ipynb`
  - End-to-end notebook to answer Open Questions `Q1` and `Q2` using your Colab TPU hours.
- `part_b_tpu/notebooks/02_colab_tpu_pallas_kernel.ipynb`
  - End-to-end notebook verifying Pallas kernel parity (`max_diff < 1e-2`), profiling HBM bandwidth + **XProf**, and plotting the cross-silicon roofline against Part A (`EXP-000`–`EXP-008`).

---

## 3. Quickstart on Google Colab TPU

1. In Google Colab, select **Runtime → Change runtime type → TPU (`v2-8` or `v5e-8`)**.
2. Upload/open either notebook from `part_b_tpu/notebooks/`:
   - Start with `01_colab_tpu_quality_eval_q1_q2.ipynb` (~1–2 hours of TPU time) to close `Q1` and `Q2`.
   - Follow with `02_colab_tpu_pallas_kernel.ipynb` (~30 minutes) to benchmark the custom Pallas Paged+KIVI kernel and capture XProf traces.
3. Both notebooks install required packages cleanly in Cell 1 (`jax[tpu]`, `transformers`, `datasets`, `accelerate`, `rouge-score`, `matplotlib`) and gracefully verify `jax.devices()`.

---

## 4. Local Unit Verification (Non-TPU Host)

All reference math, quantization parity, `Q1`/`Q2` metrics, AST syntax, and notebook JSON schemas are unit-tested locally via:

```bash
PYTHONPATH=src:part_b_tpu/src pytest -v part_b_tpu/tests/test_tpu_suite.py
```
