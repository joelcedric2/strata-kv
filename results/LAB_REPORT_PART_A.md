# StrataKV — Engineering Lab Report (Part A): Long-Context Dense LLM Inference (`1.5B → 14B`) on `4 GB` VRAM + `14.8 GiB` RAM

**Hardware (`dell-g5-15`):** NVIDIA GeForce GTX 1050 Ti (`4,031.88 MiB` usable CUDA VRAM, Pascal `sm_61`, `99.7 GB/s` calibrated GDDR5 triad BW, `12.593 GB/s` pinned PCIe Gen3 x16 H2D, `11.638 GB/s` pinned D2H, `1.386 GB/s` NVMe `O_DIRECT`), Intel i5-8300H (`4C/8T`), `15,176 MiB` (`14.82 GiB`) System RAM + `4,095 MiB` swap.  
**Models Evaluated:** `Qwen/Qwen2.5-1.5B-Instruct` (`FP16`), `Qwen/Qwen2.5-3B-Instruct` (`4-bit NF4`), `Qwen/Qwen2.5-7B-Instruct` (`4-bit NF4`), `Qwen/Qwen2.5-14B-Instruct` (`4-bit NF4`). Native RoPE `<=32k`, YaRN `4.0×` `>32k`. Python `3.12.16`, `torch==2.5.1+cu124`, `transformers==4.57.6`, `bitsandbytes==0.45.5`.

---

## 1. Introduction & Problem Statement

Modern long-horizon workflows—repository-wide code analysis, multi-document PDF QA, and persistent agents—increasingly demand **64k–100k+ token context windows** and capable **`7B–14B` models**. Yet on older or entry-level consumer GPUs (`4 GB` VRAM + `14–16 GB` Host RAM), long-context dense LLM serving breaks in three places simultaneously:

1. **Activation & Logits Cliff Before KV Even Grows:** Standard PyTorch/HuggingFace inference crashes at **`4,041` tokens** even on `1.5B FP16` (`EXP-000`) and `3B NF4` (`EXP-006a`) because unchunked attention intermediates and `[1, seq_len, 151936]` `lm_head` logits exhaust `4 GB` VRAM before the KV cache is large (`~110 MiB` at `4k`).
2. **Simultaneous Weight + KV Explosion on `7B–14B`:** A `7B` dense model (`56 KiB/tok` FP16 KV → `5.47 GiB` KV at `100k`) plus `~3.8 GiB` 4-bit weights cannot fit in `4 GB` VRAM at `0` tokens (`EXP-007a`); HuggingFace `accelerate` `device_map="auto"` crashes at `2,046` tokens. A `14B` dense model (`192 KiB/tok` FP16 KV → `18.75 GiB` at `100k`) plus `~7.5 GiB` 4-bit weights gets `SIGKILL`ed during model loading (`EXP-008a`). Unlike **Mixture-of-Experts (MoE)** offloading systems (`Colibrì`, `KTransformers`) that skip `75–90%` of inactive experts per token, **dense models activate 100% of parameters on every generated token**.
3. **PCIe Gen3 Bandwidth Wall:** Pinned PCIe Gen3 x16 transfers at **`12.593 GB/s`** (`8×` slower than `99.7 GB/s` GDDR5 VRAM). Reading compressed `100k` KV pages densely over PCIe every step drags decode down to `0.56 tok/s` (`7B`) and `0.20 tok/s` (`14B @ 64k`).

**Core Objective:** Engineer and empirically calibrate an end-to-end memory hierarchy ("strata") across **GPU VRAM (`4 GB`) ↔ Host RAM (`14.8 GiB`)**—preserving `>= 4-bit` precision—and measure exact quality, memory ceilings, thermal behavior, and hardware-transfer limits from `1.5B` up to `14.7B` parameters.

---

## 2. System Architecture & Solution (`StrataKV`)

StrataKV solves the 4 GB VRAM + 14.8 GiB RAM bottlenecks through five coordinated mechanisms inside `src/stratakv/cache/`:

1. **Chunked Prefill & Last-Token Logits (`benchmark_chunked.py` + `patch_qwen2_tiled_sdpa`):** Feeds prompts in `512`-token chunks, computes tiled GQA attention without `repeat_kv` memory expansion, and evaluates `lm_head` strictly on the final hidden token (`logits_to_keep=1`), eliminating the `4k` activation cliff.
2. **Paged Offloaded KV + Asymmetric `KIVI-4bit` Quantization (`paged_allocator.py`, `quantizer.py`):** Pins `16` attention sinks + a `128`-token FP16 residual / `512`-token recent window in VRAM while paging history into `32`- or `64`-token slabs in Host RAM. Keys are quantized asymmetrically **per-channel** (preserving outlier dimensions) and Values **per-token** (`group_size=32`), compressing Host KV **`3.20×`** with strict `>= 4-bit` quality preservation.
3. **Query-Aware Sparse Paging (`Quest`), Dequantized VRAM LRU (`InfLLM`), & `H-CD2` FMM (`sparse_selector.py`, `vram_lru.py`):** Stores per-page `(min_K, max_K)` bounds in VRAM (`Quest`), scores pages against each decode query `q_t` to fetch only Top-`k` (`k=64`) pages per layer (`dense_layers=0`), and caches recently dequantized FP16 pages in an asynchronous double-buffered **VRAM LRU**. Optional **`H-CD2` Fast Multipole Monopoles** inject coarse `(mean_K, mean_V)` summaries for skipped far-field pages to reduce logit distribution drift.
4. **Lossless Sparse-KV Self-Speculative Decoding (`speculative.py`, `TriForce`):** Drafts `γ=3–4` tokens cheaply from VRAM-resident sparse KV (`0` extra draft weights) and verifies all `γ` tokens in one parallel target pass, amortizing Host-RAM PCIe transfers up to **`1.99×`** with bit-exact greedy equivalence.
5. **Double-Buffered Async 4-Bit Weight Streaming (`weight_streamer.py`, `StrataWeightStreamer`):** Uses a `meta`-device shard-by-shard `safetensors` loader (no RAM spike), keeps `embed_tokens` on CPU (`0 MiB` VRAM), pins as many NF4 layers + `lm_head` in VRAM as fit (`18/28` for `7B`, `12/48` for `14B`), and streams overflow `uint8` weights from pinned RAM through a 2-slot async CUDA double buffer (`weight_stream`) overlapped with compute (**`max_diff = 0.0`**).

---

## 3. Engineering & Hardware Hurdles Faced (and How We Solved Them)

1. **Pascal `sm_61` Kernel Traps (No Triton, No Tensor Cores, `1/64`-Rate FP16 SDPA):**
   - *Hurdle:* OpenAI Triton requires `sm_70+`, `PyTorch cu128+` dropped `sm_61`, `transformers 5.x` rejects `torch < 2.6`, `SDPBackend.FLASH_ATTENTION` fails, `EFFICIENT_ATTENTION` rejects `enable_gqa=True` and executes FP16 at **1/64th rate** on Pascal, and CUTLASS `tile_bias` throws `misaligned address` when `tile_len % 4 != 0`.
   - *Fix:* Pinned `torch==2.5.1+cu124` + `transformers==4.57.6` + `bitsandbytes==0.45.5`; wrote `patch_qwen2_tiled_sdpa` routing prefill through mod-4 padded FP32 `EFFICIENT_ATTENTION` (without HF's `614 MB/layer` `repeat_kv`) and decode through pre-scaled FP16-input GQA GEMV (`5.5×–22.1×` speedup).
2. **Sub-4-Bit Precision Collapse (`EXP-002c/d`, `EXP-009a`):**
   - *Hurdle:* `kivi_2bit` failed `3/5` NIAH checks (`40%`) and degraded WikiText-2 KL divergence **`47.5×`**; `h_cd1_stratified` (`~3-bit`) dropped a digit at `32k` (`2/3`).
   - *Fix:* Locked a hard **`>= 4-bit` quality floor** (`kivi_4bit` minimum) for all production/scaling runs.
3. **`StagedBucket` Shape-Mismatch VRAM Leak (`EXP-002d`):**
   - *Hurdle:* Heterogeneous layer bitwidths inflated PCIe staging buffers `+512` pages per layer switch.
   - *Fix:* Keyed staging buckets by `(name, num_heads)` and reset `base_cap = 0` on shape change.
4. **Laptop Thermal Throttling During `100k` Runs (`EXP-005`):**
   - *Hurdle:* Continuous ~16.5-minute `100k` prefills heated the GPU to `~81°C` (`SW Power Capping`), throttling post-prefill decode **`2.7×`** (`215–235 ms/tok`) and obscuring hot-path speedups.
   - *Fix:* Isolated instrumentation syncs from wall-clock `TPOT` and added a **`120s` thermal cooldown (`51–58°C`, `1721 MHz`)** before timing steady-state decode.
5. **`14B` (`48L × 8 H_kv`) Host RAM `mlock` & Activation Cliff (`EXP-008`):**
   - *Hurdle:* Pinning both `4,725 MiB` overflow weights AND `3,832–5,847 MiB` KV (`mlock`) risked kernel OOM on `14.82 GiB` Host RAM; `page_size=32` Quest metadata took `~586 MiB` VRAM at `100k`; `HostQuantSlab` capacity doubling wasted `1.6+ GiB` RAM; and `bnb` `Linear4bit` on `lm_head` could spike `1.45 GiB` FP16 weight dequantization when `m > 1`.
   - *Fix:* **Pinned weights (`pin_memory=True`), pageable KV (`pin_kv_memory=False`)**, switched `14B` to **`page_size=64`**, capped `HostQuantSlab` growth increments at **`+256` pages**, fixed untruncated LRU miss attendance, and added row-wise `_safe_lm_head_forward` fallback.
6. **Dell Driver/NVML Version Drift (Dec 5):**
   - *Hurdle:* `unattended-upgrades` updated userspace NVML (`580.196`) over loaded kernel `580.178`, returning CUDA Error `804`.
   - *Fix:* Clean zero-reboot `nvidia*` module reload restoring `580.196.07` and CUDA availability.

---

## 4. Calibrated Hardware Ceilings & Summary Progression (`EXP-000` → `EXP-005`, `Qwen2.5-1.5B`)

Calibrated via `scripts/hw_microbench.py` (`runs/hw_calibration.json`): **`99.7 GB/s`** GDDR5 triad (`89.0%` of 112 GB/s spec), **`12.593 GB/s`** pinned PCIe H2D (`+37.3%` vs pageable `9.17 GB/s`), **`11.638 GB/s`** pinned D2H, and **`1.386 GB/s`** NVMe `O_DIRECT` (`9.1×` slower than PCIe H2D).

| Experiment | Configuration (`Qwen2.5-1.5B` FP16) | Max Passing Context | Peak VRAM @ Max (MiB) | Pinned RAM KV @ Max (MiB) | PCIe H2D @ Max (MB/tok) | Decode Speed @ Max (tok/s) | NIAH Gate |
|---|---|---|---|---|---|---|---|
| `EXP-000` | Naive HF `float16` | `2,046` (`OOM @ 4,041`) | `3,726.38` | `0.00` | `0.00` | `12.43` (`80.45 ms`) | `1/1` PASS before OOM |
| `EXP-001` | Chunked prefill + last-token logits | `8,194` (`OOM @ 16,383`) | `3,339.75` | `0.00` | `0.00` | `4.748` (`210.60 ms`) | `3/3` PASS before OOM |
| `EXP-002a` | `fp16_offload` dense | `100,006` | `3,381.19` | `2,730.88` | `2,863.27` | `2.662` (`375.64 ms`) | `5/5` (`100%`) |
| `EXP-002b` | `kivi_4bit` dense | `100,006` | `3,226.19` | `853.40` | `894.77` | `1.074` (`931.10 ms`) | `5/5` (`100%`) |
| `EXP-002c` | `kivi_2bit` dense | `100,006` *(failed quality)* | `3,197.19` | `512.04` | `536.86` | `1.068` (`936.18 ms`) | `2/5` (`FAIL_QUALITY_GATE`) |
| `EXP-002d` | `h_cd1_stratified` (`~3`-bit avg) | `100,006` *(32k failed)* | `3,217.22` | `539.82` | `565.98` | `1.034` (`966.82 ms`) | `2/3` (`FAIL_QUALITY_GATE` @ 32k) |
| `EXP-003b` | `kivi_4bit` + `quest_lru` (`dl=2`) | `100,006` | `3,443.98` | `853.40` | `6.592` | `6.990` (`143.06 ms`) | `100%` (`32/32` M2 sweep) |
| `EXP-003e` | `kivi_4bit` + `h_cd4_munch_physarum` (`dl=2`) | `100,006` | `3,443.98` | `853.40` | `6.762` | `7.027` (`142.31 ms`) | `100%` (`32/32` M2 sweep) |
| `EXP-004a` | `kivi_4bit` + `quest_lru` (`dl=0, early_k=64`) | `100,006` | `3,337.09` | `853.40` | `5.449` | **`12.081`** (`82.77 ms`) | **`20/20`** (`32k` 3-depth, `64k`, `100k`) |
| `EXP-004b` | `TriForce` (`kivi_4bit`, `gamma=3`, `draft_k=32`) | `100,006` | `3,337.09` | `853.40` | `—` | `2.129` (**`1.99×`** dense) | **`12/12`** (`bit_exact_match=True`) |
| `EXP-005` | `quest_lru` (`dl=0, early_k=128`, `120s` cool) | `100,006` | `3,271.05`* | `853.40` | `5.935` | **`12.400`** (`80.64 ms`) | Matches `EXP-004a` (`6926007`) |

*\*Note: `EXP-005` reports `vram_kv_mib=326.648 MiB` (`+2,944.40 MiB` FP16 weights = `3,271.05 MiB` static resident footprint) with `140.0 MiB` LRU + `98.0 MiB` Quest metadata.*

### `EXP-005` Decode Phase Breakdown (`100,006` Tokens, Synchronized CUDA Events)

| Run Tag | Context Len | Thermal / Clock State | Uninstrumented TPOT (ms) | Net Decode (tok/s) | 1. MLP + LM Head (ms) | 2. Quest Scoring (ms) | 3. PCIe H2D Gather (ms) | 4. KIVI-4bit Dequant (ms) | 5. Sparse SDPA (ms) | 6. Python / LRU / QKV (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| `before_opt` | `100,006` | Hot post-prefill (`~16.5m` load) | `215.006` | `4.651` | `36.271` | `32.477` | `28.286` | `38.992` | `0.000`* | `78.980`* |
| `after_opt` | `100,006` | Hot post-prefill (`~16.5m` load) | `234.918` | `4.257` | `36.728` | `36.504` | `31.931` | `39.283` | `34.087` | `56.385` |
| `cool_32k` | `32,766` | `~2.5m` prefill (`71°C, 1683 MHz`) | `87.222` | `11.465` | `32.726` | `9.179` | `8.138` | `10.189` | `8.192` | `18.798` |
| **`after_opt_cool`** | **`100,006`** | **`120s` cooldown (`51→58°C, 1721 MHz`)** | **`80.642`** | **`12.400`** | **`32.522` (`40.3%`)** | **`9.020` (`11.2%`)** | **`7.810` (`9.7%`)** | **`9.811` (`12.2%`)** | **`7.012` (`8.7%`)** | **`14.467` (`17.9%`)** |

*\*Note: `_sparse_decode_gqa_sdpa` was folded into Phase 6 in `before_opt`, then instrumented separately in `after_opt`, `cool_32k`, and `after_opt_cool`. Thermally stabilized `after_opt_cool` shows `40.3%` model weights (`32.5 ms`, near the `29.5 ms` `2.94 GiB / 99.7 GB/s` GDDR5 limit) and only `9.7%` PCIe transfer (`7.8 ms`).*

---

## 5. Model Scaling Validation (`Qwen2.5-3B` → `7B` → `14B`)

### `EXP-006`: `Qwen2.5-3B-Instruct` (`4-bit NF4` All-GPU `1,965.58 MiB` + 36L `kivi_4bit`, `180 MiB` LRU)
| Configuration | Context Len | Peak VRAM (MiB) | Pinned RAM KV (MiB) | PCIe H2D (MB/tok) | Decode Speed (tok/s) | NIAH Gate |
|---|---|---|---|---|---|---|
| `EXP-006a` Naive NF4 `DynamicCache` | `2,046` (`OOM @ 4,041`) | `2,994.97` | `0.00` | `0.00` | `7.903` (`126.53 ms`) | `1/1` PASS before `4k` OOM |
| `EXP-006b` `dense` (`kivi_4bit`) | `100,006` (`d=0.50`) | `2,445.44` (`2.39 GiB`) | `1,097.23` | `1,151.42` | `0.868` (`1,151.65 ms`) | `PASS` (`6/6` across `8k→100k`) |
| **`EXP-006b` `quest_lru` (`dl=0, k=64`)** | **`100,006` (`d=0.50`)** | **`2,445.44` (`2.39 GiB`)** | **`1,097.23`** | **`5.828` (`197.6×` cut)** | **`8.790` (`10.12×`)** | **`PASS` (`24/24` incl. `32k` 3-depth)** |
| `EXP-006b` `h_cd4_munch_physarum` (`k=64`) | `100,006` (`d=0.50`) | `2,445.44` (`2.39 GiB`) | `1,097.23` | `6.234` | `8.442` (`9.72×`) | `PASS` (`6/6`) |
| `EXP-006c` `TriForce` (`gamma=4`, `draft_k=32`) | `32,766` (`d=0.50`) | `2,252.45` (`2.20 GiB`) | `358.59` | `—` | `2.862` (**`1.21×`** vs `2.375`) | **`PASS` (`bit_exact_match=True`)** |

### `EXP-007`: `Qwen2.5-7B-Instruct` (`7.6B` Params, `18` GPU / `10` Pinned RAM Layers + `128 MiB` LRU)
| Configuration | Context Len | Peak VRAM (MiB) | Pinned Weight / KV RAM (MiB) | Weight + KV H2D (MB/tok) | Decode Speed (tok/s) | NIAH Gate |
|---|---|---|---|---|---|---|
| `EXP-007a` Naive all-GPU `4-bit NF4` | `0` (load) | `3,831.56` | `—` | `—` | `—` | `FAIL_OOM` |
| `EXP-007a` HF `accelerate` `auto` (`3400MiB`) | `2,046` | `3,865.08` | `—` | `—` | `—` | `FAIL_OOM` |
| `EXP-007b` `dense` (`kivi_4bit`) | `100,006` (`d=0.50`) | `3,261.85` (`3.19 GiB`) | `1,111.25` / `1,706.80` | `1,165.23` + `1,791.54` | `0.564` (`1,773.6 ms`) | `PASS` (`6/6`) |
| **`EXP-007b` `quest_lru` (`dl=0, k=64`)** | **`100,006` (`d=0.50`)** | **`3,261.85` (`3.19 GiB`)** | **`1,111.25` / `1,706.80`** | **`1,165.23` + `16.83`** | **`3.951` (`7.01×`)** | **`PASS` (`18/18` incl. `32k` 3-depth)** |
| `EXP-007b` `h_cd4_munch_physarum` (`k=64`) | `100,006` (`d=0.50`) | `3,261.85` (`3.19 GiB`) | `1,111.25` / `1,706.80` | `1,165.23` + `17.78` | `3.906` (`6.93×`) | `PASS` (`6/6`) |

### `EXP-008`: `Qwen2.5-14B-Instruct` (`14.7B` Params, `12` GPU / `36` Pinned RAM, `page_size=64`, `pin_kv=False`)
| Configuration | Context Len | Peak VRAM (MiB) | Host KV / Pinned Wt (MiB) | Weight + KV H2D (MB/tok) | Decode Speed (tok/s) | NIAH Gate |
|---|---|---|---|---|---|---|
| `EXP-008a` Naive all-GPU `4-bit NF4` | `0` (load) | `3,772.91` | `—` | `—` | `—` | `FAIL_OOM` |
| `EXP-008a` HF `accelerate` `auto` (`3400MiB` / `11GiB`) | `2,048` (load) | `—` | `—` | `—` | `—` | `FAIL_OOM` (`SIGKILL` @ `6/8` shards) |
| `EXP-008b` `dense` (`kivi_4bit`) | `65,552` (`d=0.50`) | `3,211.29` (`3.14 GiB`) | `3,832.5` / `4,725.0` | `4,954.52` + `4,023.90` | `0.202` (`4,955.8 ms`) | `PASS` (`15/15` through `64k`) |
| `EXP-008b` `quest_lru` (`dl=0, k=32/64`) | `65,552` (`d=0.50`) | `3,211.29` (`3.14 GiB`) | `3,832.5` / `4,725.0` | `4,954.52` + `129.57` | `1.238` (`6.14×`) | `PASS` (`15/15` through `64k`) |
| **`EXP-008b` `h_cd4_munch_physarum` (`k=32/64`)** | **`65,552` (`d=0.50`)** | **`3,213.44` (`3.14 GiB`)** | **`3,832.5` / `4,725.0`** | **`4,954.52` + `143.63`** | **`1.279` (`6.34×`)** | **`PASS` (`15/15` through `64k`)** |
| `EXP-008b` `100k` Sweep (`14.82 GiB` + `4 GiB` swap) | `100,006` (`d=0.50`) | `< 3.2 GiB` | `~5,847` (est) / `4,725.0` | `—` | `—` | `FAIL_HOST_OOM` (`13.7G` RAM + `3.7G` swap) |

*(Note: At `14B @ 100k`, Dell's `14.82 GiB` physical RAM + `4.00 GiB` swap ran out of host memory while GPU VRAM remained under `3.2 GiB` — confirming the physical wall above `64k` at `14B` is Host RAM capacity rather than `4 GB` GPU VRAM.)*

---

## 6. Non-NIAH Quality Validation: Perplexity & 4-Needle Audit (`EXP-009`)

To verify that compression and sparse paging preserve natural language modeling (not only passkey needles), `EXP-009` evaluates `Qwen2.5-3B-Instruct` (`4-bit NF4`) on **`Salesforce/wikitext-2-raw-v1`** (`8,192` prompt + `256` continuation tokens) and a **`31,318`-token 4-Needle Multi-Needle** test:

| Variant | WikiText-2 PPL | Δ PPL vs FP16 | Mean KL vs FP16 | Top-1 Match | 32k 4-Needle Recall | 32k 4-Needle Speed |
|---|---|---|---|---|---|---|
| `fp16_offload_dense` | `3.7219` | `0.0000` | `0.000000` | `100.00%` | `—` | `—` |
| `kivi_4bit_dense` | `3.7029` | `-0.0190` | **`0.001515`** | **`97.27%`** | `4/4` (`100%`) | `1.254 tok/s` |
| `kivi_4bit_quest_k64` | `3.7096` | `-0.0123` | `0.006792` | `96.09%` | **`4/4` (`100%`)** | **`9.210 tok/s` (`7.34×`)** |
| **`kivi_4bit_hcd2_fmm_k64`** | `3.7227` | **`+0.0008`** | **`0.006187`** | `96.09%` | **`4/4` (`100%`)** | `7.853 tok/s` (`6.26×`) |
| `kivi_4bit_hcd4_k64` | `3.7102` | `-0.0117` | `0.006864` | `95.70%` | **`4/4` (`100%`)** | `8.586 tok/s` (`6.85×`) |
| `kivi_2bit_dense` *(neg ctrl)* | `4.1418` | **`+0.4199`** | **`0.071896`** | `87.89%` | `—` | `—` |

1. **`KIVI-4bit` Near-Lossless vs. `KIVI-2bit` Collapse:** `kivi_4bit` adds just `0.001515` KL divergence (`97.27%` top-1 match vs. FP16 KV), whereas `kivi_2bit` degrades KL **`47.5×`** (`0.071896`, `+0.4199` PPL).
2. **`H-CD2` FMM Cuts Sparse KL by `8.9%`:** Retaining coarse far-field monopoles reduces KL divergence vs. hard Quest Top-`k` (`0.006792 → 0.006187`) while passing `4/4` multi-needle retrieval across `31,318` tokens (`9.210 tok/s` on `Quest`).

---

## 7. Visualizations (`results/plots/` on `dell`, All Axes & Units Labeled)

Generated deterministically via `scripts/generate_plots.py` from `runs/exp000..009*.json`:
- `results/plots/01_context_wall_vram.png` (`115.2 KiB`) — *Context Length (k tokens)* vs. *Peak Allocated VRAM (MiB)* (`EXP-000` `4k` OOM & `EXP-001` `16k` OOM vs. StrataKV `<= 3.65 GiB` to `100k`).
- `results/plots/02_decode_speedup_100k.png` (`109.3 KiB`) — *System / Policy Configuration* vs. *Decode Speed (tok/s)* at `100k`.
- `results/plots/03_memory_quality_pareto.png` (`112.2 KiB`) — *Pinned Host RAM KV (MiB)* vs. *Sweep NIAH Exact-Match Pass Rate (%)* (`>= 4-bit` floor).
- `results/plots/04_decode_latency_breakdown.png` (`89.3 KiB`) — *Profile Run* vs. *Latency (ms / token)* across 6 CUDA-event phases (`EXP-005`).
- `results/plots/05_scaling_1.5b_vs_3b.png` (`153.1 KiB`) — *Memory (MiB)* & *Decode Speed (tok/s)* comparing `1.5B FP16` vs. `3B NF4`.
- `results/plots/06_scaling_7b_unified.png` (`153.8 KiB`) — `1.5B → 3B → 7B` *Memory (MiB)* tiers & `8k → 100k` *Decode Speed (tok/s)*.
- `results/plots/07_scaling_14b_unified.png` (`146.0 KiB`) — `1.5B → 3B → 7B → 14B` *Memory (MiB)* tiers & flat *Decode Speed (tok/s)*.
- `results/plots/08_quality_q1_q2_audit.png` (`140.2 KiB`) — *Mean KL(FP16 || Variant)* (`Q1`) & *Decode Throughput (tok/s)* (`Q2` 4-Needle @ `32k`).

---

## 8. Real-World Applications & Physics Projections on Newer Hardware

### Where Tiered Sparse KV + Weight Streaming Applies Practically
- **Private Offline Codebase & Document Analysis:** Scanning `50k–100k` token repositories, legal contracts, or research logs locally where cloud APIs are prohibited (`3B @ 100k` already runs at `8.79 tok/s` and `7B @ 100k` at `3.95 tok/s` on `4 GB` VRAM).
- **Persistent Long-Horizon Agents / Edge Appliances:** Keeping compressed episodic memory in cheap System RAM (`pin_kv=False` or `True`) while paying near-constant `O(k)` PCIe traffic (`~6–17 MB/tok` on `1.5B–7B`) regardless of conversation length.
- **Cross-Silicon Bridge to Cloud TPUs (`part_b_tpu/`):** The exact same double-buffered online-softmax + 4-bit unpacking transfers cleanly onto Google TPU `HBM ↔ VMEM` (`pallas_paged_kivi.py`).

### Physics-Based Expectations on Modern Hardware *(Modeled Roofline Projections, Not Measured on Those GPUs)*
- **Same `4 GB` GTX 1050 Ti + `32 GB` System RAM:** Immediately unlocks **`Qwen2.5-14B @ 100,006` tokens** with zero VRAM changes (removing the `14.82 GiB` Host-RAM OOM cliff measured in `EXP-008b`).
- **`8 GB` Consumer GPU + PCIe Gen4 x16 (`~28 GB/s`) + Tensor Cores (e.g., RTX 4060 Laptop):**
  - `Qwen2.5-7B` (`~3.8 GiB` NF4) fits **100% in VRAM**, eliminating the `1.17 GB/tok` weight PCIe stream completely (`4.0 tok/s → ~15–25+ tok/s` GDDR6-bound, while Tensor Cores slash prefill `TTFT` by roughly `10×–20×`).
  - `Qwen2.5-14B` drops its overflow weight stream from `36` layers to `~20` layers over `~2.2×` faster PCIe Gen4, cutting the weight PCIe floor from `~393 ms/tok` down toward `~100 ms/tok` (`~5–8 tok/s` projected), or `~2×–3×` higher when amortized with speculative drafting.
- **`16–24 GB` Workstation GPU + PCIe Gen5 (`~56 GB/s`, e.g., RTX 4090 / 5090):** `14B` fits completely resident in VRAM (`0` weight streaming); StrataKV's exact same engine shifts up cleanly to **`32B–70B` dense models** or **`500k–1M` token contexts**.
- **Google Cloud TPU (`v5e-8`, `819 GB/s HBM` + `VMEM`, `part_b_tpu/`):** Replaces PCIe bottleneck with HBM read bandwidth; on-chip KIVI-4bit VMEM dequantization reduces HBM KV traffic `~3.2×`.

---

## 9. Limitations & Conclusion

- **Honest Limitations:** (1) Prompt prefill (`TTFT`) remains minutes-long at `32k–100k` on a 2017 `sm_61` laptop without Tensor Cores (`EXP-008b` `64k`: `57 min`); (2) `14B` single-batch decode at `1.28 tok/s` is proof-of-capability rather than snappy interactive chat due to PCIe Gen3 x16 weight physics (`4.95 GB/tok ÷ 12.59 GB/s`); (3) current decode loops execute single-batch (`B=1`) via PyTorch forward hooks rather than fused C++/CUDA kernels (`17.9%` overhead measured in `EXP-005`); and (4) Part B notebooks under `part_b_tpu/` are unit-tested locally (`AST`, `NumPy` parity, JSON) and ready for live execution on your Colab TPU runtime.
- **Conclusion:** StrataKV proves empirically—not just in theory—that first-principles memory hierarchy design (`>= 4-bit` asymmetric KV quantization, query-aware `Quest` + `VRAM LRU` paging, and double-buffered asymmetric weight tiering) overcomes naive `0–4k` OOM walls on legacy `4 GB` GPUs up through **`14.7B` dense parameters** and **`100,006` tokens**, while pinpointing the exact hardware, thermal, kernel, and precision laws governing every stage. See `docs/NOVELTY_AND_PLAIN_ENGLISH_GUIDE.md` for the plain-English overview and detailed novelty breakdown.
