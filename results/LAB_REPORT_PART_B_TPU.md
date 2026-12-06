# StrataKV Part B Lab Report: Live JAX + Pallas TPU Verification (`EXP-010`)

**Execution Target:** Google Colab **`TPU v5 lite` (`v5e-1`, `1` chip, `JAX 0.11.2`, `16 GiB` HBM, `819 GB/s` HBM peak)**  
**Execution Date:** `2026-12-06` (`EXP-010`, raw JSON: `dell:~/strata-kv/runs/exp010_colab_tpu.json`)  
**Script:** [`part_b_tpu/scripts/run_colab_tpu_exp010.py`](../part_b_tpu/scripts/run_colab_tpu_exp010.py)  
**Kernel Module:** [`part_b_tpu/src/stratakv_tpu/pallas_paged_kivi.py`](../part_b_tpu/src/stratakv_tpu/pallas_paged_kivi.py)

---

## 1. Objective
Verify StrataKV's custom **JAX/Pallas TPU Mosaic** paged `KIVI-4bit` attention kernel on real Google Cloud TPU silicon (`v5e-1`), measure end-to-end numerical parity, compression ratio, latency, and effective HBM bandwidth from `8,192` to `100,000` tokens (`Qwen2.5-7B` GQA shape: `H_q=28, H_kv=4, D=128`), capture an **XProf** trace, validate `NamedSharding`, and evaluate TPU-scale `Q1` (quantization KL) and `Q2` (`Quest` vs `H-CD2` FMM far-field monopole correction) trade-offs.

---

## 2. Mosaic TPU Kernel Design (`(8*k, 128)` `uint32` Alignment)
Google TPU's Mosaic compiler enforces strict `VMEM` sublane/lane alignment (`(8*k, 128)`) and prefers `32-bit` vector registers without arbitrary sub-128 lane slicing or scalar dynamic indexing:

1. **Block Packing (`256` tokens = `8` pages × `32` tokens):** Eight consecutive `32`-token pages along axis `j in 0..7` pack cleanly into the 8 4-bit nibbles of one `uint32` tile of shape `[H_kv, num_blocks * 32, 128]`.
2. **Asymmetric KIVI Scales in `bfloat16`:**
   - Keys (`per-channel` per `32`-tok page): `k_scale`, `k_zero` stored as `[H_kv, num_blocks * 8, 128]`.
   - Values (`per-token` across `D`): `v_scale`, `v_zero` stored as `[H_kv, num_blocks * 8, 256]`, avoiding V-matrix dequant multiplication via the linear softmax identity:
     `p @ (v_q * s + z) = (p * s) @ v_q + sum_t(p_t * z_t)`.
3. **Full-Tile `(8, 128)` VMEM Online Softmax:** Every `pl.BlockSpec` and `pltpu.VMEM` scratch accumulator (`o_acc`, `m_acc`, `l_acc`) has exact shape `(8, 128)` with zero `[:, :1]` sub-128 slices, fusing bit-unpack + online softmax in VMEM without materializing full dequantized `[S, D]` tensors in HBM.

This kernel compiled cleanly under TPU Mosaic on the first live run (`pallas_compiled = true`, `pallas_error_traceback = null`).

---

## 3. Live `TPU v5 lite` Scaling & Parity Results (`8,192 → 100,000` Tokens)

| Context (`S`) | BF16 KV (MiB) | KIVI-4bit (MiB) | Memory Ratio | Dense BF16 (ms / GB/s) | KIVI-4bit JAX Ref (ms / GB/s) | **Pallas KIVI TPU (ms / GB/s)** | Pallas vs JAX Ref | Max Diff vs JAX | Cosine vs BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `8,192` | `16.00` | `5.50` | **`2.91×`** | `0.1506` / `111.4` | `0.2450` / `23.5` | **`0.2434` / `23.7`** | `1.01×` | `7.72e-5` | `0.9955` |
| `32,768` | `64.00` | `22.00` | **`2.91×`** | `0.2621` / `256.1` | `0.6827` / `33.8` | **`0.4041` / `57.1`** | **`1.69×`** | `4.29e-5` | `0.9948` |
| `65,536` | `128.00` | `44.00` | **`2.91×`** | `0.4234` / `317.0` | `1.9105` / `24.1` | **`0.6438` / `71.7`** | **`2.97×`** | `3.07e-5` | `0.9951` |
| `100,000` | `195.31` | `67.20` | **`2.91×`** | `0.5269` / `388.7` | `3.3291` / `21.2` | **`0.8575` / `82.2`** | **`3.88×`** | `2.71e-5` | `0.9950` |

### Roofline & Bottleneck Interpretation (Honest Engineering Assessment)
1. **Why Pallas beats naive XLA JAX `4-bit` by `3.88×` (`3.329 ms → 0.858 ms` at `100k`):** XLA's unfused JAX `paged_kivi_u32_jax_ref` materializes large dequantized FP32 intermediates in HBM (`21.2 GB/s`), whereas our VMEM-fused Pallas kernel keeps dequantization and online-softmax accumulators on-chip (`82.2 GB/s` compressed KV throughput at `100k`).
2. **Why `Dense BF16` (`0.527 ms` / `388.7 GB/s`) is still `1.63×` faster at `batch=1`:** Unpacking 8 `uint32` nibbles into `float32` via `jnp.concatenate` + `jnp.repeat` inside the single-batch kernel creates Vector Processing Unit (VPU) instruction overhead relative to TPU's native BF16 MXU DMA path (`47.5%` of `819 GB/s` peak at `100k`). KIVI-4bit on `v5e-1` already delivers a verified **`2.91×` HBM capacity win** (`195.3 MiB → 67.2 MiB` per layer at `100k`), enabling nearly `3×` larger context or batch size inside `16 GiB` HBM.

---

## 4. XProf Profiling, `NamedSharding`, and TPU `Q1`/`Q2` Fidelity

- **XProf Trace (`/tmp/xprof_stratakv`, `S=65,536`):** Captured cleanly (`2` files, `96,955` bytes: `trace.json.gz` + `xplane.pb`).
- **`NamedSharding` (`S=65,536`):** Verified `Mesh` + `NamedSharding(..., P("kv_head", ...))` compatibility on `v5e-1` (`0.6408 ms`).
- **`Q1` (`32,768` tokens, RoPE + heavy channel outliers on TPU JAX):**
  - `INT8` symmetric: `KL = 1.24e-5`, `cosine = 0.99996`, `rel_L2 = 0.00862`
  - **`KIVI-4bit` (`(8*k, 128)` per-channel K, per-token V):** `KL = 6.20e-5`, `cosine = 0.99556`, `rel_L2 = 0.09474`
  - `Naive per-token 4-bit K`: `KL = 0.002539` (**`41.0×` worse KL** than `KIVI-4bit`)
- **`Q2` (`Quest` Top-`k=64` vs `H-CD2` FMM Monopoles across `32k → 100k` on TPU JAX):**
  - `S=32,768`: `Quest rel_L2 = 0.6987` → **`H-CD2 rel_L2 = 0.00781`** (**`89.5×` lower error**, `cos = 0.9999994`)
  - `S=65,536`: `Quest rel_L2 = 1.0724` → **`H-CD2 rel_L2 = 0.00820`** (**`130.7×` lower error**, `cos = 0.9999985`)
  - `S=100,000`: `Quest rel_L2 = 1.6000` → **`H-CD2 rel_L2 = 0.01121`** (**`142.8×` lower error**, `cos = 0.9999986`)
