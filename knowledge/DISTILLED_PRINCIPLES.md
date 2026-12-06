# Distilled Principles — StrataKV Working Memory

> **Purpose:** Compact, high-signal persistent knowledge base loaded at the start of every session. Every rule here must come from either verified hardware measurements, distilled Paper Cards in `literature/`, or logged runs in `experiments/EXPERIMENT_LOG.md`.

---

## 1. Verified Hardware Physics Constants

### Primary Engine Target: `dell-g5-15` (Ubuntu Linux)
- **GPU:** NVIDIA GeForce GTX 1050 Ti — `4,096 MiB` GDDR5 VRAM, Pascal architecture (`sm_61`), **no Triton support**, no Tensor Cores.
  - Theoretical peak memory bandwidth: **~112 GB/s** (128-bit GDDR5 @ 7 Gbps).
  - *Implication:* Decode is strictly memory-bandwidth-bound; model weights + active KV bytes read per token determine max `tok/s`.
- **PCIe Interconnect:** PCIe Gen 3 ×16
  - Theoretical peak: ~15.75 GB/s; realistic pinned-memory DMA throughput: **~11–13 GB/s** per direction.
  - *Implication:* Fetching 100 MB of offloaded KV pages over PCIe synchronously costs **~8–9 ms per step**—unless hidden behind GPU compute via async CUDA streams.
- **CPU & Host RAM:** Intel Core i5-8300H (4C/8T @ 2.30 GHz), **14 GiB usable RAM** (~11 GiB available after OS), 4 GiB swap.
- **NVMe SSD (Tier 3):** 256 GB Toshiba NVMe (`nvme0n1`, ~93 GB free), ~1.5–2.5 GB/s sequential read.

### Evaluation & Part B Target: Google Colab TPUs (`200h budget`)
- **Stack:** JAX / XLA / Pallas / XProf (no CUDA, no Triton, no custom TPU drivers).
- **Part A Role:** Heavy long-context quality validation (PPL, Needle-in-a-Haystack, LongBench across compression/sparsity configs).
- **Part B Role:** Native TPU Pallas paged/quantized KV-cache engine + multi-chip sharding.

---

## 2. Core KV-Cache & Roofline Equations

### Exact KV-Cache Memory per Token
$$\text{KV}_{\text{bytes/token}} = 2 \times L \times H_{kv} \times d_{\text{head}} \times b_{\text{elem}}$$
where $L$ = layers, $H_{kv}$ = GQA KV heads, $d_{\text{head}}$ = head dimension, $b_{\text{elem}}$ = bytes per element (2 for FP16, 0.5 for 4-bit, 0.25 for 2-bit + scale/zero overhead).

- **Qwen2.5-7B** ($L=28, H_{kv}=4, d_{\text{head}}=128$):
  - FP16: `56 KiB/token` → **5.73 GB @ 100k tokens** (exceeds 4 GB VRAM alone!).
  - 4-bit (approx): ~`14–16 KiB/token` → **~1.4–1.6 GB @ 100k tokens**.
  - 2-bit (approx): ~`7–9 KiB/token` → **~0.7–0.9 GB @ 100k tokens**.
- **Qwen2.5-3B** ($L=36, H_{kv}=2, d_{\text{head}}=128$):
  - FP16: `36 KiB/token` → **3.69 GB @ 100k tokens** (exceeds usable VRAM once weights are loaded).

### Decode Roofline Ceiling (Single-Batch)
$$\text{TPOT}_{\min} \approx \max\!\left(\frac{\text{Bytes}_{\text{weights}} + \text{Bytes}_{\text{active KV}}}{\text{BW}_{\text{VRAM}}},\; T_{\text{PCIe\_exposed}}\right)$$
$$\text{Max tok/s} = \frac{1}{\text{TPOT}_{\min}}$$

### Async Overlap Condition (Double-Buffering)
To hide PCIe KV-page streaming behind GPU layer compute:
$$T_{\text{PCIe}}(\text{Layer } i+1) \le T_{\text{compute}}(\text{Layer } i)$$
If $T_{\text{PCIe}} > T_{\text{compute}}$, you must either shrink fetched bytes (fewer top-$k$ pages / lower bits) or overlap across multiple layers / speculative verification batches.

---

## 3. Distilled Insights from Literature (The 7 Architectural Laws)

Synthesized from all 13 distilled Paper Cards in [../literature/INDEX.md](../literature/INDEX.md):

1. **Law 1 — Page Everything & Tier Non-Destructively (`P1-01`, `P1-02`, `P1-03`):**
   - Never pre-allocate contiguous KV tensors (`60–80%` waste). Use fixed-size pages (`B = 16` or `32` tokens/page, aligned with quant group size) with a page table tracking `tier ∈ {VRAM, PINNED_RAM, NVME}` and a prefix-hash/radix index in Host RAM so multi-turn 100k chats skip redundant prefill. Separate slow NVMe I/O queues from fast Pinned-RAM DMA queues.
2. **Law 2 — Quantize Keys & Values Asymmetrically (`P2-01`, `P2-02`):**
   - Keys carry persistent **channel outliers** → quantize **per-channel** (along the token axis, group $G=32$). Values lack persistent channel outliers → quantize **per-token** (along the channel axis, group $G=32$). Always keep a small recent **FP16 residual buffer** ($R \approx 32\text{–}128$ tokens).
   - *Precision escape hatch:* If `KIVI-2bit` loses 100k NIAH recall, upgrade to `KIVI-4bit`, **Pre-RoPE Key quantization**, or **QJL 1-bit sketches** (eliminates `scale/zero_point` metadata overhead).
3. **Law 3 — Pin Attention Sinks + Local Window; Never Permanently Evict (`P3-01`):**
   - Models dump large Softmax mass into the first few tokens (`S = 4–16`); deleting them collapses Softmax. Always pin `[S sinks] + [W recent window]` permanently in VRAM. Never permanently delete middle context—offload it to compressed Host RAM instead.
4. **Law 4 — Query-Aware Page Selection Beats Static Eviction (`P3-02`, `P3-03`, `P3-04`):**
   - Store lightweight `(min_K, max_K)` bounds per page in VRAM (`Quest`): $\text{Score}(p) = \sum_i \max(q_i m^{(p)}_i, q_i M^{(p)}_i)$, keeping early layers (`0..1`) dense for accuracy.
   - Maintain a bounded **VRAM LRU page cache** (`InfLLM`) because adjacent decode tokens exhibit strong temporal coherence and repeatedly hit the same pages.
   - *Milestone 2B ablation:* Test `ShadowKV`-style low-rank Keys in VRAM + sparse Values in RAM to cut PCIe traffic by 50% if PCIe remains the bottleneck.
5. **Law 5 — Keep 3B–7B Weights Resident & Hide PCIe Behind Compute (`P1-03`, `P3-03`, `P4-01`, `P4-02`):**
   - Streaming 70B dense weights per token (`AirLLM`) hits a hard PCIe/NVMe wall (`seconds/token`). Keep a fast quantized 3B–7B model resident, allocate KV pages in **pinned host memory**, and overlap Layer `i+1` DMA fetch with Layer `i` compute via double-buffered CUDA Streams.
6. **Law 6 — Amortize PCIe Offload Cost via Sparse-KV Self-Speculation (`P4-03`):**
   - Draft $\gamma \approx 3\text{–}5$ tokens cheaply using **only the VRAM-resident sparse KV** (sinks + window + hot LRU pages—**zero extra draft model weights**), then verify all $\gamma$ tokens in **one parallel pass** against the Quest-selected RAM pages. Acceptance length $\tau$ divides PCIe streaming cost per token by $\tau\times$ with **mathematically lossless output**.
7. **Law 7 — Cross-Silicon Memory Symmetry for Part B TPUs (`P5-01`):**
   - The exact same physics (`tiled online softmax + double-buffered async DMA prefetch`) governs Google TPUs (`HBM ↔ VMEM` via Pallas `BlockSpec` & `MultiPageAsyncCopyDescriptor` with 128-lane/512B alignment)—making Part A → Part B a clean architectural bridge.

---

## 4. Proven Experimental Findings
*(Populated only from verified runs in `experiments/HW_CALIBRATION.md` and `experiments/EXPERIMENT_LOG.md`.)*

- **Calibrated Hardware Ceilings (`dell-g5-15`, `scripts/hw_microbench.py`):**
  - Practical GDDR5 bandwidth (`256 MiB` triad): **`99.7 GB/s`** (`89.0%` of `112 GB/s` datasheet spec) — use `99.7 GB/s` for real roofline calculations.
  - Pinned PCIe Gen 3 ×16 (`256 MiB`): **`12.59 GB/s` H2D** (`+37.3%` over `9.17 GB/s` pageable) and **`11.64 GB/s` D2H** (`+33.1%` over `8.75 GB/s` pageable). **Always allocate Tier-2 Host RAM KV pools with `pin_memory=True`**.
  - Cold NVMe sequential read (`O_DIRECT`, `512 MiB`): **`1.39 GB/s`** (`9.1×` slower than pinned PCIe H2D; `71.9×` slower than GDDR5) — reserve NVMe for out-of-band persistence, never hot per-token decode reads.
  - `bench_mode.sh pause` frees `~2.2 GiB` RAM, leaving **`13.25 GiB` available Host RAM** (`4,031.9 MiB` CUDA VRAM).
- **Critical `sm_61` Software Constraint:** `torch==2.5.1+cu124` natively executes FP16/FP32 on GTX 1050 Ti (`sm_61`), and `transformers` must stay pinned `< 5` (`4.57.6` verified) because `5.x` rejects `torch < 2.6`.
- **`EXP-000` Naive Baseline (`Qwen2.5-1.5B-Instruct`, FP16, unchunked prefill):**
  - Passes NIAH at `2,046` tokens (`Peak VRAM: 3,726.38 MiB alloc / 4,020.31 MiB NVML`, `TTFT: 5.427 s`, `Decode: 12.43 tok/s` = `34.92%` of `35.60 tok/s` theoretical 112 GB/s ceiling).
  - Hits a hard **`FAIL_OOM` at `4,041` tokens** (trying to allocate `748 MiB` with `587.7 MiB` free) **before** the KV cache itself (`110.5 MiB`) is even big—caused by unchunked prefill activations and full-sequence LM-head logits (`[1, seq_len, 151936]`) atop `2,944.40 MiB` resident FP16 weights, while **`~10.7 GiB` Host RAM sits completely idle**.
- **`EXP-001` Chunked Prefill (`chunk_size=512`, last-token logits, FP16 VRAM KV):**
  - Pushes context ceiling 4× from `4k` → `8k` (`2k`: `12.50 tok/s` @ `3,092 MiB`; `4k`: `8.19 tok/s` @ `3,146 MiB`; `8k`: `4.75 tok/s` @ `3,340 MiB`, 100% NIAH pass), then hits the **true FP16 VRAM cliff at `16,383` tokens** (`FAIL_OOM`, `3,625.5 MiB` alloc / `3,952 MiB` res).
- **`sm_61` Attention Physics Catch:** On Pascal (`GTX 1050 Ti`), FP16 `efficient_attention` runs at **1/64th rate**, `enable_gqa=True` is rejected by `EFFICIENT_ATTENTION`, CUTLASS `tile_bias` requires `tile_len % 4 == 0`, and HF's `repeat_kv(k, 6)` explodes 100k VRAM (`614 MB/layer`). Fix: `patch_qwen2_tiled_sdpa` using per-tile FP32 `EFFICIENT_ATTENTION` (no `repeat_kv` blowup) for prefill (`q_len > 1`) + pre-scaled FP16-input GQA GEMV for decode (`q_len == 1`), yielding `5.5×–22.1×` speedup over naive `sm_61` FP16 SDPA.
- **`EXP-002` Paged Pinned-RAM KV + KIVI + `H-CD1` (`2k → 100,006` tokens on 4 GB VRAM!):**
  - **24.7× Context Expansion Under 3.4 GiB VRAM:** `fp16_offload` (`5/5` NIAH pass, `3,381.2 MiB` VRAM, `2,730.9 MiB` RAM KV, `2.662 tok/s` @ `100k`) and `kivi_4bit` (`5/5` NIAH pass, `3,226.2 MiB` VRAM, **`853.4 MiB` RAM KV = `3.20×` smaller**, `1.074 tok/s` @ `100k`) both pass **`100,006` tokens** (`yarn_4x`) cleanly!
  - **Quality Boundary (`>= 4-bit` Policy):** Uniform `kivi_2bit` compresses `5.33×` (`512.0 MiB` RAM KV) but fails the NIAH quality gate (`2/5`). `h_cd1_stratified` (`539.8 MiB` RAM KV, `5.06×` vs FP16 / `-36.7%` vs `kivi_4bit`) passes `64k` & `100k` while dropping 1 digit at `32k` near the `16k` `deep_2` boundary. **Locked policy:** keep default KV quantization `>= 4-bit` (`kivi_4bit`+).
- **`EXP-003` Milestone 2 Sparse Paging (`Quest` + VRAM LRU + `H-CD2/3/4`, `8k → 100,006` tokens, `kivi_4bit`):**
  - **100% NIAH Quality (`32/32 PASS`):** All 5 policies passed `20/20` (`8k, 32k, 64k, 100k` @ depth `0.50`) + all 4 sparse policies passed `12/12` across `32k` depths `[0.15, 0.50, 0.85]`, strictly `<= 3.36 GiB` (`3,443.98 MiB` peak VRAM @ `100k`).
  - **`135.9×` PCIe Reduction & `6.46×` 100k Decode Speedup:** `140 MiB` (`4,480`-slot) dequantized FP16 VRAM LRU hits `72.3%–73.3%` at `100k` (`80%` @ `32k`, `91.8%` @ `8k`), dropping PCIe H2D from `895.77 MB/tok` (`dense`: `1.087 tok/s`) down to **`6.55–6.76 MB/tok` (`~0.52 ms/tok`)** and lifting `100k` decode to **`7.027 tok/s`** (`h_cd4_munch_physarum`, `6.46×`) and **`6.990 tok/s`** (`quest_lru`, `6.43×`).
- **`EXP-004` Milestone 3 Early-Layer Sparse & `TriForce` Self-Speculation (`32k → 100,006` tokens):**
  - **Early-Layer Sparse (`EXP-004a`, `20/20` NIAH PASS):** Dropping `dense_layers=2 → 0` (`early_layer_top_k=64`) cut dequantized pages **`12.6×`** (`6,690.2 → 532.2` pages/step @ `100k`) and boosted `100k` decode to **`12.081 tok/s`** (`10.213 tok/s` @ `early_k=128`) with 100% NIAH across all depths `[0.15, 0.50, 0.85]`.
  - **Lossless `TriForce` (`EXP-004b`, `12/12` bit-exact PASS):** With **0 extra draft weights** (`<= 3.41 GiB` VRAM @ `100k`), `self_speculative_generate(..., draft_top_k_pages=32)` matched dense target greedy IDs **100% token-for-token**, achieving **`1.66×`** (`fp16_offload`: `2.16 → 3.57 tok/s`) and **`1.99×`** (`kivi_4bit` dense: `1.07 → 2.13 tok/s`) at `100k` (`mean_tau=3.20` @ `100k`, `4.00` @ `32k`).
- **`EXP-005` Milestone 4 Profiling & Laptop Thermal-Control Law (`100,006` tokens):**
  - **Thermally Stabilized `100k` Decode (`12.400 tok/s` / `80.642 ms/tok`):** After `120s` cooldown (`51→58°C`, `1721 MHz`), Task 4B hot-path optimizations (`VRAMPageLRU.assemble_sparse_kv`, `_slots_to_tensor`, `_append_residual`, contiguous `quantizer.py`) hit **`12.400 tok/s`** at `100,006` tokens — matching `EXP-000`'s naive `2k` speed (`12.43 tok/s`) at `50×` the context! Phase breakdown: `40.3%` model weights (`32.52 ms`, near the `29.5 ms` `2.94 GiB / 99.7 GB/s` floor), `17.9%` LRU/QKV (`14.47 ms`), `12.2%` 4-bit dequant (`9.81 ms`), `11.2%` Quest (`9.02 ms`), `9.7%` PCIe H2D (`7.81 ms`), `8.7%` sparse SDPA (`7.01 ms`).
  - **Thermal Measurement Rule:** Sustained `100k` prefill (`~16.5 min`) heats `dell-g5-15` to `~81°C` (`SW Power Capping`), throttling decode `~2.7×` (`215–235 ms/tok`). Always apply a `120s` thermal cooldown before timing laptop decode `tok/s`.
- **`EXP-006` Phase 5 Model Scaling (`Qwen/Qwen2.5-3B-Instruct`, 4-bit NF4 weights + 36-layer `kivi_4bit` KV up to `100,006` tokens):**
  - **Pascal `sm_61` NF4 Stack:** `bitsandbytes==0.45.5` (`Linear4bit` NF4, `compute_dtype=float16`) works natively on `sm_61`, loading `3B` at **`1,965.6 MiB` (`1.920 GiB`)** — `979 MiB` smaller than `1.5B` FP16. Auto-scaled `VRAMPageLRU` default to `180 MiB` (`5,760` slots) across `36` layers (`G=8` GQA).
  - **Naive vs. StrataKV (`24/24` NIAH PASS across `8k`, `32k` depths `0.15/0.50/0.85`, `64k`, `100k`):** Naive NF4 `DynamicCache` (`EXP-006a`) passed `2k` (`7.903 tok/s`, `2,995 MiB` alloc) and hit hard OOM at **`4,041` tokens** (`3,255 MiB`, OOM req `998 MiB`). `StrataKV` `quest_lru (dl=0, early_k=64)` (`EXP-006b`) ran **`100,006` tokens** (`yarn_4x`) at **`2,445.44 MiB` (`2.388 GiB`)** peak VRAM (`891.65 MiB` lower than `1.5B FP16`), `1,097.23 MiB` RAM KV, `75.30%` LRU hit rate, **`5.828 MB/tok` PCIe H2D (`197.6×` reduction)**, and **`8.790 tok/s` (`113.77 ms/tok`, cooled `59–68°C @ 1695–1708 MHz`)** — **`10.12×`** faster than dense `0.868 tok/s` and **`1.11×` faster than naive `2k`**.
  - **3B `TriForce` (`EXP-006c`, `gamma=4` @ `32,766` tokens):** `mean_tau=3.556` (`23/36` accepted), **`2.862 tok/s` (`1.21×` vs `2.375 tok/s` dense target)**, **`bit_exact_match=True`**, NIAH `'5075812'` `PASS`. Full suite: **`31/31` tests passing**.

- **`EXP-007` Phase 6 Unified Weight + KV Streaming (`Qwen/Qwen2.5-7B-Instruct`, 7.6B params up to `100,006` tokens on 4 GB VRAM):**
  - **Tiered Weight Streaming (`StrataWeightStreamer`):** Low-RAM shard-by-shard `meta` loader keeps `embed_tokens` on CPU (`1,039.5 MiB`), 4-bit `lm_head` + `18` decoder layers resident (`2,367.78 MiB`), and streams `10` overflow layers (`1,111.25 MiB` pinned RAM) via 2-slot async CUDA buffers (`222.25 MiB`, `max_diff=0.0`).
  - **Naive Baselines Die Early (`EXP-007a`), StrataKV Passes `18/18` NIAH (`EXP-007b`):** All-GPU `4-bit` OOMs at `0` tokens (`3,831.56 MiB`); HF `accelerate` `device_map="auto"` OOMs at `2,046` tokens (`3,865.08 MiB`). `StrataKV` `quest_lru (dl=0, k=64)` passes **`100,006` tokens** at **`3,261.85 MiB` (`3.185 GiB`)** VRAM, `1,706.8 MiB` RAM KV, **`3.951 tok/s`** (**`7.01×`** vs `dense` `0.564 tok/s`), cutting `100k` KV PCIe **`106.4×`** (`1,791.5 → 16.83 MB/tok`).
- **`EXP-008` Phase 7 Extreme Weight Tiering (`Qwen/Qwen2.5-14B-Instruct`, 14.7B params up to `65,552` tokens on 4 GB VRAM + 14.8 GiB RAM):**
  - **`14B` Tiering & `14.8 GiB` Host Physics:** `12` GPU / `36` Pinned RAM layers (`2,159.61 MiB` resident / `4,725.0 MiB` pinned weights, `262.5 MiB` staging, `1,485 MiB` CPU `embed_tokens`). Using **`page_size=64`** halves 48L×8H Quest metadata and **`pin_kv_memory=False`** prevents `mlock` OOM on the `14.82 GiB` host (`3,832.5 MiB` pageable KV @ `64k`).
  - **Results (`15/15` NIAH PASS `8k → 65,552`, `<= 3.14 GiB` VRAM):** Naive `4-bit` OOMs at `0` tokens; HF `accelerate` gets `SIGKILL`ed at `6/8` shards. `h_cd4_munch_physarum` reaches **`1.279 tok/s` (`6.34×` vs dense `0.202 tok/s`)** and `quest_lru` reaches **`1.238 tok/s` (`6.14×`)** at `65,552` tokens (`<= 3,213.44 MiB` VRAM). Pushing to `100,006` tokens (`~5.85 GiB` CPU KV + `4.73 GiB` pinned weights) exceeds `14.82 GiB` host RAM + `4.00 GiB` swap (`SIGKILL` at `13.7G RAM / 3.7G swap`), establishing `14B @ 100k` as purely host-RAM bound (`>= 24-32 GiB` host RAM) while `4 GB` GPU VRAM stays under `3.2 GiB`.
---

## 5. Anti-Patterns & Dead Ends
*(Record things tested or ruled out so future sessions never repeat them.)*

- **Do not use OpenAI Triton on `dell-g5-15`:** GTX 1050 Ti is Pascal (`sm_61`), unsupported by Triton (`sm_70+`).
- **Do not attempt custom TPU drivers on Colab:** Closed stack; use JAX + Pallas.
- **Do not permanently evict old KV tokens (e.g., pure H2O/StreamingLLM) as our main solution:** Breaks exact recall at 100k context; prefer compressed offloading + query-aware retrieval.
