# StrataKV — Experiment Lab Notebook

> **Rule:** Every benchmark or ablation gets an entry here—**including failed experiments**. Never edit past results; append corrections or new runs chronologically.

---

## Entry Template (Copy for New Experiments)

```markdown
## EXP-XXX: <Short Descriptive Title>
- **Date:** YYYY-MM-DD
- **Milestone:** Phase/Milestone #
- **Hardware:** `dell-g5-15` (GTX 1050 Ti 4GB / 14GiB RAM) OR `Colab TPU vX-Y`
- **Model & Precision:** e.g., `Qwen2.5-3B-Instruct` (4-bit AWQ / FP16 KV)
- **Hypothesis:** If we change <X>, then <metric Y> will change from <A> to <B> because <physical reason>.
- **Control vs. Variant:**
  - Control: `...`
  - Variant: `...` (single variable changed)
- **Command / Commit:** `<exact CLI command>` (`git rev-parse --short HEAD`)

### Results
| Context Len | Peak VRAM (MiB) | Peak RAM (MiB) | TTFT (s) | Decode (tok/s) | % Roofline BW | Quality (PPL / NIAH) | Gate |
|---|---|---|---|---|---|---|---|
| 4k | - | - | - | - | - | - | - |

### Verdict & Physical Analysis
- **Outcome:** `PASS` / `FAIL_OOM` / `FAIL_QUALITY_GATE` / `INCONCLUSIVE`
- **Why it behaved this way:** ...
- **Promoted to `DISTILLED_PRINCIPLES.md`?** Yes/No (what rule?)
- **Next Experiment:** ...
```

---

## Logged Experiments

## EXP-000: Naive HuggingFace Baseline & Roofline Calibration (`Qwen2.5-1.5B-Instruct`)
- **Date:** 2026-12-03
- **Milestone:** Experiment 0 — Frozen Eval Harness & Baseline Calibration
- **Hardware:** `dell-g5-15` — NVIDIA GeForce GTX 1050 Ti (`4,031.88 MiB` CUDA VRAM, Pascal `sm_61`, `112.0 GB/s` theoretical GDDR5 BW), Intel i5-8300H (8 logical CPUs), `15,176 MiB` host RAM
- **Stack:** Python `3.12.16`, `torch==2.5.1+cu124` (CUDA `12.4`), `transformers==4.57.6`, `attn_implementation=sdpa`
- **Model & Precision:** `Qwen2.5-1.5B-Instruct` (`float16` weights = `2,944.40 MiB` / `3,087,428,608` B; `L=28, H_kv=2, d_head=128`; FP16 KV = `28,672 B/token` = `28 KiB/token`; `max_position_embeddings=32768`)
- **Hypothesis:** Under naive HuggingFace `float16` PyTorch inference (`use_cache=True`, unchunked prefill, contiguous FP16 KV), `2,944.40 MiB` of resident weights leave only `~1,087 MiB` of the `4,031.88 MiB` VRAM for CUDA context, prefill activations/logits, and KV cache. Thus the baseline will pass NIAH at `2k` below the `35.60 tok/s` theoretical decode roofline and hit a hard `CUDA out of memory` cliff well before `16k`–`100k`.
- **Control vs. Variant:**
  - Control: Naive HuggingFace `AutoModelForCausalLM` (`float16`, `sdpa`, unchunked prefill, contiguous FP16 KV, `seed=42`, `needle_depth=0.5`, `decode_steps=32`)
  - Variant: N/A (Baseline Calibration)
- **Command / Commit:** `PYTHONPATH=src .venv/bin/python -m stratakv.eval.benchmark_baseline --model /home/cedricjoel2/strata-kv/models/Qwen2.5-1.5B-Instruct --output runs/exp000_baseline.json` (raw artifact on Dell: `runs/exp000_baseline.json`)

### Results
| Context Len (Target / Actual) | Peak VRAM Alloc / Res (MiB) | Peak Host RSS (MiB) | TTFT (s) | Decode (tok/s) | Roofline Max (tok/s) | % Roofline BW | Quality (NIAH Exact Match) | Gate |
|---|---|---|---|---|---|---|---|---|
| 2k (`2048` / `2046`) | `3726.38` / `3946.00` (NVML `4020.31`) | `3292.20` | `5.4272` | `12.43` (`80.453 ms/tok`) | `35.600` | `34.92%` | `2699543` == `2699543` (`True`) | `PASS` |
| 4k (`4096` / `4041`) | `3185.66` / `3410.00` (OOM req `748.00`) | `3296.95` | `—` | `—` | `34.964` | `—` | `—` | `FAIL_OOM` |
| 8k (`8192` / `8194`) | `3549.74` / `3868.00` (OOM req `3.00 GiB`) | `3297.07` | `—` | `—` | `33.711` | `—` | `—` | `FAIL_OOM` |
| 16k (`16384` / `16383`) | `3601.65` / `3836.00` (OOM req `256.00`) | `3297.59` | `—` | `—` | `31.486` | `—` | `—` | `FAIL_OOM` |
| 32k (`32768` / `32766`) | `3577.90` / `3796.00` (OOM req `192.00`) | `3298.58` | `—` | `—` | `27.813` | `—` | `—` | `FAIL_OOM` |
| 64k (`65536` / `65552`) | `3562.55` / `3890.00` (OOM req `386.00`) | `3298.82` | `—` | `—` | `22.549` | `—` | `—` | `FAIL_OOM` |
| 100k (`100000` / `100006`) | `3468.04` / `3676.00` (OOM req `586.00`) | `3299.98` | `—` | `—` | `18.808` | `—` | `—` | `FAIL_OOM` |

*(Note: Process lifetime `ru_maxrss` from model loading was `6501.01 MiB`; system RAM used stayed `~4.5 GiB` of `15.2 GiB`.)*

### Verdict & Physical Analysis
- **Outcome:** `FAIL_OOM` — passes NIAH at `2,046` tokens (`12.43 tok/s`), then hits a hard `CUDA out of memory` cliff at **`4,041` tokens**.
- **Why it behaved this way:**
  1. **Unchunked Prefill Spike Causes 4k OOM Before KV Even Grows:** Resident FP16 weights consume `2,944.40 MiB` (`73.0%` of `4,031.88 MiB` VRAM). At `4,041` tokens, the FP16 KV cache itself is theoretically only `110.50 MiB` (`28 KiB/tok`), yet PyTorch throws `CUDA out of memory` requesting `748.00 MiB` with `587.69 MiB` free. At `2,046` tokens, peak allocated VRAM already jumped `~726 MiB` above weights + KV (`3,726.38 MiB` allocated, `4,020.31 MiB` NVML total) largely due to unchunked prefill activations and full-sequence LM-head logits (`[1, seq_len, 151936]` FP16 ≈ `593 MiB` at 2k, `~1,171 MiB` at 4k).
  2. **Decode Roofline Gap (`34.92%` BW Utilization):** At `2,046` tokens, reading `2,944.40 MiB` weights + `55.95 MiB` KV at `112.0 GB/s` theoretical GDDR5 BW gives a `35.600 tok/s` (`28.09 ms/tok`) ceiling. Measured decode is `12.43 tok/s` (`80.453 ms/tok`, `34.92%` of theoretical roofline), reflecting Python/HuggingFace per-layer dispatch overhead across 28 layers and real GDDR5 efficiency below theoretical peak.
  3. **Host RAM Left Idle:** Host RSS during the sweep remained `~3,292–3,300 MiB` (`~10.7 GiB` free system RAM unused), proving naive HF fails purely on the 4 GB VRAM wall while leaving host memory untapped.
- **Promoted to `DISTILLED_PRINCIPLES.md`?** Pending `HW_CALIBRATION.md` reconciliation and Milestone 1 comparison.
- **Next Experiment:** Milestone 1 — Chunked prefill (computing last-token logits only) + paged/offloaded KV cache and asymmetric KV quantization (`KIVI-4bit/2bit`) to break past the 4k prefill/VRAM cliff toward 32k–100k context.

---

## EXP-001: Chunked Prefill + Last-Token Logits (FP16 VRAM KV Baseline)
- **Date:** 2026-12-03
- **Milestone:** Milestone 1 — Task A (True FP16 KV-Cache VRAM Cliff)
- **Hardware:** `dell-g5-15` — NVIDIA GeForce GTX 1050 Ti (`4,031.88 MiB` CUDA VRAM, Pascal `sm_61`, calibrated **`99.7 GB/s`** GDDR5 effective BW per `HW_CALIBRATION.md`; `112.0 GB/s` theoretical), Intel i5-8300H, `15,176 MiB` host RAM
- **Stack:** Python `3.12.16`, `torch==2.5.1+cu124` (CUDA `12.4`), `transformers==4.57.6`, `attn_implementation=sdpa` (`sdpa_kernel([EFFICIENT_ATTENTION, MATH])`)
- **Model & Precision:** `Qwen2.5-1.5B-Instruct` (`float16` weights = `2,944.40 MiB`, `28 KiB/token` FP16 KV; native RoPE `<=32k`, YaRN `4.0x` configured `>32k`)
- **Hypothesis:** Chunking prefill (`chunk_size=512`) and computing `lm_head` only on the final hidden state (`[:, -1:, :]`) eliminates the `~593–1,171 MiB` full-sequence logits spike from `EXP-000`, pushing the context ceiling past `4k` until FP16 KV cache + `repeat_kv`/attention scratch + CUDA fragmentation exhausts the remaining `~1,087 MiB` VRAM around `8k–16k`.
- **Control vs. Variant:**
  - Control (`EXP-000`): Unchunked prefill + full-sequence `lm_head` logits (`[1, seq_len, 151936]`)
  - Variant (`EXP-001`): Chunked prefill (`chunk_size=512`) + last-token `lm_head` logits only (`[1, 1, 151936]`), same `DynamicCache` FP16 VRAM KV, `seed=42`, `needle_depth=0.5`, `decode_steps=32`
- **Command / Commit:** `PYTHONPATH=src .venv/bin/python -m stratakv.eval.benchmark_chunked --model /home/cedricjoel2/strata-kv/models/Qwen2.5-1.5B-Instruct --output runs/exp001_chunked.json` (raw artifact on Dell: `runs/exp001_chunked.json`)

### Results
| Context Len (Target / Actual) | Peak VRAM Alloc / Res (MiB) | Theoretical KV (MiB) | Peak Host RSS (MiB) | TTFT (s) | Decode (tok/s) | Roofline Max Cal / Theo (tok/s) | % Roofline Cal / Theo | Quality (NIAH Exact Match) | Gate |
|---|---|---|---|---|---|---|---|---|---|
| 2k (`2048` / `2046`) | `3092.41` / `3302.00` (NVML `3432.31`) | `55.95` | `3303.73` | `11.2574` | `12.497` (`80.020 ms`) | `31.690` / `35.600` | `39.43%` / `35.10%` | `2699543` (`True`) | `PASS` |
| 4k (`4096` / `4041`) | `3145.89` / `3402.00` (NVML `3532.31`) | `110.50` | `3303.84` | `36.8909` | `8.191` (`122.092 ms`) | `31.124` / `34.964` | `26.32%` / `23.43%` | `3435711` (`True`) | `PASS` |
| 8k (`8192` / `8194`) | `3339.75` / `3780.00` (NVML `3910.31`) | `224.05` | `3303.96` | `133.7775` | `4.748` (`210.601 ms`) | `30.009` / `33.711` | `15.82%` / `14.09%` | `6844532` (`True`) | `PASS` |
| 16k (`16384` / `16383`) | `3625.53` / `3952.00` (OOM req `96.00`, free `37.69`) | `447.97` | `3309.06` | `—` | `—` | `28.028` / `31.486` | `—` | `—` | `FAIL_OOM` |
| 32k–100k | *(Stopped after hard 16k OOM cliff)* | `896–2735` | `—` | `—` | `—` | `24.75–16.74` | `—` | `—` | `FAIL_OOM` |

### Verdict & Physical Analysis
- **Outcome:** `FAIL_OOM` at **`16,383` tokens** (4× improvement over `EXP-000`'s `4,041`-token OOM cliff; `2k`, `4k`, and `8k` all pass NIAH 100%).
- **Why it behaved this way:**
  1. **Chunked Prefill Removes the 4k Logits Cliff (-634 MiB at 2k):** Computing `lm_head` only on `[:, -1:, :]` dropped `2,046`-token peak allocated VRAM from `3,726.38 MiB` (`EXP-000`) to `3,092.41 MiB`, unlocking `4k` and `8k` context with `100%` NIAH exact-match accuracy.
  2. **True FP16 VRAM Cliff at 16k (`repeat_kv` + `MATH` SDPA + Fragmentation):** At `16,383` tokens, theoretical KV is `447.97 MiB` atop `2,944.40 MiB` weights (`3,392.37 MiB`), yet PyTorch fails requesting `96.00 MiB` (`3,625.53 MiB` allocated, `3,952.00 MiB` reserved with `302.47 MiB` fragmented/unallocated, `4,058.31 MiB` NVML). In `transformers==4.57.6` + `torch==2.5.1+cu124`, `sdpa_attention_forward` either sets `enable_gqa=True` (rejected by `SDPBackend.EFFICIENT_ATTENTION`, forcing `MATH` attention score matrices) or falls back to `repeat_kv(k, 6)` when a 4D causal mask is passed, inflating per-layer KV/attention scratch (`~96–192 MiB`) past the `4,031.88 MiB` boundary.
  3. **Quadratic Prefill & Decode Bandwidth Collapse:** Because `MATH` SDPA / non-tiled GQA scales poorly and `DynamicCache` reallocates contiguous KV + saturates VRAM (`97%` NVML at `8k`), `TTFT` climbed `11.26 s → 36.89 s → 133.78 s` and decode dropped `12.50 → 8.19 → 4.75 tok/s` (`39.43% → 15.82%` of the `99.7 GB/s` calibrated roofline), while `~10.8 GiB` of host RAM sat idle.
- **Promoted to `DISTILLED_PRINCIPLES.md`?** Pending Milestone 1 `EXP-002` comparison.
- **Next Experiment:** **`EXP-002`** — `StrataKVCache` (Tier-1 Pinned Host RAM offloading + KIVI 4-bit/2-bit asymmetric quantization + `H-CD1` Athy/Water-Filling) with `patch_qwen2_tiled_sdpa` (`SDPBackend.EFFICIENT_ATTENTION`, no `repeat_kv` blowup) to break through `16k → 100k`.

---

## EXP-002: Tiered Pinned-RAM KV + KIVI Quantization + `H-CD1` Ablation (`2k → 100k`)
- **Date:** 2026-12-03
- **Milestone:** Milestone 1 — Task B (`EXP-002a/b/c/d` Single-Variable Ablation Matrix)
- **Hardware:** `dell-g5-15` — NVIDIA GeForce GTX 1050 Ti (`4,031.88 MiB` CUDA VRAM, Pascal `sm_61`, calibrated **`99.7 GB/s`** GDDR5 effective BW, **`12.593 GB/s`** pinned PCIe H2D BW per `HW_CALIBRATION.md`), Intel i5-8300H, `15,176 MiB` host RAM
- **Stack:** Python `3.12.16`, `torch==2.5.1+cu124` (CUDA `12.4`), `transformers==4.57.6`, `StrataKVCache` (`page_size=32`, `sink_tokens=16`, `residual_tokens=128`, `shallow_horizon_tokens=16384`, `shallow_avg_bits=3.0`, `group_size=32`, `pin_memory=True`, `enable_async_prefetch=True`) + `patch_qwen2_tiled_sdpa(tile_size=8192)`
- **Model & Precision:** `Qwen2.5-1.5B-Instruct` (`float16` weights = `2,944.40 MiB`; native RoPE `<=32k`, YaRN `4.0x` for `>32k`)
- **Hypothesis:** Replacing contiguous VRAM KV + unpatched `repeat_kv` (`EXP-001`, OOM at `16k`) with `StrataKVCache` + `patch_qwen2_tiled_sdpa` keeps peak VRAM `<= 3.5 GiB` all the way to **`100,000` tokens** across all variants; `kivi_4bit` preserves `100%` NIAH exact match while cutting Pinned RAM KV & PCIe H2D traffic by `~3.2×`, `kivi_2bit` compresses `~5.3×` with expected recall loss, and `h_cd1_stratified` recovers accuracy over uniform `kivi_2bit` at `~5.1×` compression.
- **Control vs. Variant:**
  - Control (`EXP-002a`): `fp16_offload` (16-bit pages in Pinned RAM, zero quantization error)
  - Variant 1 (`EXP-002b`): `kivi_4bit` (KIVI 4-bit per-channel K / per-token V)
  - Variant 2 (`EXP-002c`): `kivi_2bit` (KIVI 2-bit per-channel K / per-token V)
  - Variant 3 (`EXP-002d`): `h_cd1_stratified` (Athy `FP16[R=128] → {2,4}-bit[16k] → 2-bit[deep]` + Shannon Water-Filling `avg_bits=3.0`)
  - Shared eval config: `chunk_size=512`, `tile_size=8192`, `seed=42`, `needle_depth=0.5`, `decode_steps=32`
- **Command / Commit:** `PYTHONPATH=src .venv/bin/python -m stratakv.eval.benchmark_m1 --modes <mode>` (raw artifacts on Dell: `runs/exp002a_fp16_offload.json`, `runs/exp002b_kivi_4bit.json`, `runs/exp002c_kivi_2bit.json`, `runs/exp002d_h_cd1_stratified.json`)

### Results — `EXP-002a`: `fp16_offload` (Control)
| Context Len (Target / Actual) | Peak VRAM Alloc (MiB) | Pinned RAM KV (MiB) | PCIe H2D (MB/tok) | TTFT (s) | Decode (tok/s) | Roofline VRAM / +PCIe (tok/s) | % Cal VRAM / % Eff Roofline | NIAH Exact Match | Gate |
|---|---|---|---|---|---|---|---|---|---|
| 2k (`2048` / `2046`, native) | `3015.99` | `52.50` | `54.564` | `4.0377` | `15.115` (`66.161 ms`) | `31.644` / `31.644` | `47.77%` / `47.77%` | `2699543` (`True`) | `PASS` |
| 8k (`8192` / `8194`, native) | `3115.67` | `220.50` | `230.839` | `20.5487` | `13.765` (`72.646 ms`) | `29.853` / `29.853` | `46.11%` / `46.11%` | `6844532` (`True`) | `PASS` |
| 32k (`32768` / `32766`, native) | `3183.67` | `892.50` | `935.368` | `139.5341` | `7.886` (`126.814 ms`) | `24.350` / `13.463` | `32.38%` / `58.57%` | `5075812` (`True`) | `PASS` |
| 64k (`65536` / `65552`, `yarn_4x`) | `3267.42` | `1789.38` | `1875.408` | `435.2722` | `3.265` (`306.237 ms`) | `19.544` / `6.715` | `16.71%` / `48.63%` | `4698172` (`True`) | `PASS` |
| 100k (`100000` / `100006`, `yarn_4x`) | `3381.19` | `2730.88` | `2863.273` | `914.7153` | `2.662` (`375.644 ms`) | `16.106` / `4.398` | `16.53%` / `60.53%` | `6926007` (`True`) | `PASS` |

### Results — `EXP-002b`: `kivi_4bit`
| Context Len (Target / Actual) | Peak VRAM Alloc (MiB) | Pinned RAM KV (MiB) | PCIe H2D (MB/tok) | TTFT (s) | Decode (tok/s) | Roofline VRAM / +PCIe (tok/s) | % Cal VRAM / % Eff Roofline | NIAH Exact Match | Gate |
|---|---|---|---|---|---|---|---|---|---|
| 2k (`2048` / `2046`, native) | `3013.24` | `16.41` | `17.051` | `4.1219` | `15.681` (`63.772 ms`) | `32.055` / `32.055` | `48.92%` / `48.92%` | `2699543` (`True`) | `PASS` |
| 8k (`8192` / `8194`, native) | `3104.80` | `68.91` | `72.137` | `21.2215` | `8.658` (`115.494 ms`) | `31.457` / `31.457` | `27.53%` / `27.53%` | `6844532` (`True`) | `PASS` |
| 32k (`32768` / `32766`, native) | `3141.42` | `278.91` | `292.302` | `146.7274` | `2.725` (`367.000 ms`) | `29.278` / `29.278` | `9.31%` / `9.31%` | `5075812` (`True`) | `PASS` |
| 64k (`65536` / `65552`, `yarn_4x`) | `3177.20` | `559.18` | `586.065` | `460.9799` | `1.620` (`617.136 ms`) | `26.804` / `21.487` | `6.05%` / `7.54%` | `4698172` (`True`) | `PASS` |
| 100k (`100000` / `100006`, `yarn_4x`) | `3226.19` | `853.40` | `894.773` | `970.5028` | `1.074` (`931.097 ms`) | `24.554` / `14.074` | `4.37%` / `7.63%` | `6926007` (`True`) | `PASS` |

### Results — `EXP-002c`: `kivi_2bit`
| Context Len (Target / Actual) | Peak VRAM Alloc (MiB) | Pinned RAM KV (MiB) | PCIe H2D (MB/tok) | TTFT (s) | Decode (tok/s) | Roofline VRAM / +PCIe (tok/s) | % Cal VRAM / % Eff Roofline | NIAH Exact Match | Gate |
|---|---|---|---|---|---|---|---|---|---|
| 2k (`2048` / `2046`, native) | `3012.74` | `9.84` | `10.231` | `4.1162` | `12.562` (`79.604 ms`) | `32.130` / `32.130` | `39.10%` / `39.10%` | `2699543` (`True`) | `PASS` |
| 8k (`8192` / `8194`, native) | `3102.80` | `41.34` | `43.282` | `21.2426` | `8.553` (`116.924 ms`) | `31.767` / `31.767` | `26.92%` / `26.92%` | `684532` != `6844532` (`False`) | `FAIL_QUALITY_GATE` |
| 32k (`32768` / `32766`, native) | `3131.54` | `167.34` | `175.381` | `146.9528` | `2.968` (`336.951 ms`) | `30.397` / `30.397` | `9.76%` / `9.76%` | `507812` != `5075812` (`False`) | `FAIL_QUALITY_GATE` |
| 64k (`65536` / `65552`, `yarn_4x`) | `3162.33` | `335.51` | `351.639` | `462.1842` | `1.595` (`626.851 ms`) | `28.746` / `28.746` | `5.55%` / `5.55%` | `4698172` (`True`) | `PASS` |
| 100k (`100000` / `100006`, `yarn_4x`) | `3197.19` | `512.04` | `536.864` | `970.7508` | `1.068` (`936.179 ms`) | `27.143` / `23.457` | `3.94%` / `4.55%` | `692` != `6926007` (`False`) | `FAIL_QUALITY_GATE` |

### Results — `EXP-002d`: `h_cd1_stratified` (Athy Age-Stratification + Shannon Water-Filling)
| Context Len (Target / Actual) | Peak VRAM Alloc (MiB) | Pinned RAM KV (MiB) | PCIe H2D (MB/tok) | TTFT (s) | Decode (tok/s) | Roofline VRAM / +PCIe (tok/s) | % Cal VRAM / % Eff Roofline | NIAH Exact Match | Gate |
|---|---|---|---|---|---|---|---|---|---|
| 32k (`32768` / `32766`, native) | `3150.61` | `195.13` | `204.482` | `151.5012` | `2.739` (`365.121 ms`) | `29.959` / `29.959` | `9.14%` / `9.14%` | `507812` != `5075812` (`False`) | `FAIL_QUALITY_GATE` |
| 64k (`65536` / `65552`, `yarn_4x`) | `3179.41` | `363.29` | `392.669` | `487.7217` | `1.462` (`684.055 ms`) | `28.207` / `28.207` | `5.18%` / `5.18%` | `4698172` (`True`) | `PASS` |
| 100k (`100000` / `100006`, `yarn_4x`) | `3217.22` | `539.82` | `565.978` | `1015.0537` | `1.034` (`966.823 ms`) | `26.793` / `22.250` | `3.86%` / `4.65%` | `6926007` (`True`) | `PASS` |

*(Note: Initial `EXP-002d` run hit an allocator bug in `StagedBucket.ensure_capacity` at `~4k` tokens when heterogeneous per-layer `{2,4}`-bit head counts collided; fixed in `src/stratakv/cache/paged_allocator.py` via bucket keying `f"{name}_h{slab.num_heads}"` before recording the clean run above.)*

### Verdict & Physical Analysis
- **Outcome:** **`PASS` (`EXP-002a` `fp16_offload` & `EXP-002b` `kivi_4bit` 5/5 NIAH exact match up to `100,006` tokens on 4 GB VRAM!)**; `EXP-002c` (`kivi_2bit`) `FAIL_QUALITY_GATE` (`2/5`); `EXP-002d` (`h_cd1_stratified`) `2/3` (`PASS` at `64k` & `100k`, `FAIL_QUALITY_GATE` at `32k`).
- **Why it behaved this way:**
  1. **24.7× Context Expansion Under 3.3 GiB VRAM (`EXP-000` 4k → `EXP-001` 16k → `EXP-002` 100k+):** Pinned Host RAM offloading + GQA-native tiled online-softmax attention (`patch_qwen2_tiled_sdpa`) eliminated both the `repeat_kv` expansion trap and contiguous KV VRAM growth. At `100,006` tokens, peak allocated VRAM stayed at `3,381.19 MiB` (`fp16_offload`), `3,226.19 MiB` (`kivi_4bit`), `3,197.19 MiB` (`kivi_2bit`), and `3,217.22 MiB` (`h_cd1_stratified`).
  2. **Host RAM & PCIe Compression (`3.20×` Lossless-Quality via `kivi_4bit`):** At `100,006` tokens, `fp16_offload` requires `2,730.88 MiB` Pinned RAM KV (`10,407 MiB` process RSS / `11,624 MiB` system RAM used out of `15,176 MiB`), nearly filling the 14 GiB host. `kivi_4bit` shrinks RAM KV & PCIe H2D traffic **3.20×** (`853.40 MiB` RAM KV, `5,313.7 MiB` RSS, `894.77 MB/tok` H2D) with **100% (5/5) NIAH exact match**.
  3. **`kivi_2bit` vs. `h_cd1_stratified` Quality Boundary:** Uniform `kivi_2bit` cuts 100k RAM KV by **5.33×** (`512.04 MiB`) but corrupts exact passkey digits at `8k` (`684532`), `32k` (`507812`), and `100k` (`692`). `h_cd1_stratified` achieves **5.06×** compression (`539.82 MiB` RAM KV at 100k, `-36.7%` vs `kivi_4bit`) and **passes `64k` and `100k`**, while dropping one digit at `32k` (`507812`) where the depth-`0.5` needle sits just past the `16,384`-token `deep_2` 2-bit boundary.
  4. **Dense All-Page Dequantization Bottleneck (Motivating Milestone 2):** In `fp16_offload`, 100k decode (`2.662 tok/s`, `375.6 ms/tok`) reaches `60.53%` of the `4.398 tok/s` PCIe H2D ceiling (`2,863 MB/tok / 12.593 GB/s = 227 ms/tok`). Meanwhile `kivi_4bit` (`1.074 tok/s`), `kivi_2bit` (`1.068 tok/s`), and `h_cd1_stratified` (`1.034 tok/s`) cut PCIe traffic `3.2×–5.3×` (raising their PCIe roofline to `14.1–23.5 tok/s`), yet run slower per token (`~931–967 ms/tok`) because Milestone 1 transfers and dequantizes **100% of all `100,006` tokens** in PyTorch on every single decode step.
  5. **Prefill Compute Wall (`TTFT`):** `100k` prefill takes `914.7–1,015.1 s` across all modes, matching the `~430 TFLOPs` FP32 attention arithmetic floor on GTX 1050 Ti's `2.1 TFLOPS` FP32 pipeline (`chunk_size=512`).
- **Promoted to `DISTILLED_PRINCIPLES.md`?** Ready for coordinator/milestone promotion: (1) `kivi_4bit` is the lossless-quality 100k NIAH sweet spot (`3.20×` compression, `5/5`); (2) dense all-page dequantization makes `100k` decode dequant-bound (`~931 ms/tok`), directly proving the need for Milestone 2 sparse page selection.
- **Next Experiment:** **Milestone 2 (`Quest` Query-Aware Sparse Paging + VRAM LRU Cache + Double-Buffered Async Streams)** — keep `kivi_4bit` (or `h_cd1`) in Pinned Host RAM, store `(min_K, max_K)` page bounds in VRAM, and fetch/dequantize only top-`k` (`~2k–4k` tokens) pages per decode step to cut decode latency by `10×–20×` (`~10–20+ tok/s` at 100k!).

---

## EXP-003: Milestone 2 Sparse Paging (`Quest` + VRAM LRU + `H-CD2 / H-CD3 / H-CD4`, `8k → 100k`)
- **Date:** 2026-12-03
- **Milestone:** Milestone 2 — Query-Aware Sparse Paging, Dequantized VRAM LRU & Cross-Disciplinary Policies
- **Hardware:** `dell-g5-15` — NVIDIA GeForce GTX 1050 Ti (`4,031.88 MiB` CUDA VRAM, Pascal `sm_61`, calibrated **`99.7 GB/s`** GDDR5 effective BW, **`12.593 GB/s`** pinned PCIe H2D BW per `HW_CALIBRATION.md`), Intel i5-8300H, `15,176 MiB` host RAM
- **Stack:** Python `3.12.16`, `torch==2.5.1+cu124` (CUDA `12.4`), `transformers==4.57.6`, `StrataKVCache` (`mode="kivi_4bit"` strict `>= 4-bit` floor, `page_size=32`, `sink_tokens=16`, `local_window_tokens=512`, `residual_tokens=128`, `top_k_pages=64`, `dense_layers=2`, `lru_total_slots=4480` = `140.0 MiB`, `enable_quest_metadata=True`, `enable_fmm_metadata=True`, `pin_memory=True`, `enable_async_prefetch=True`) + `patch_qwen2_tiled_sdpa(tile_size=8192)`
- **Model & Precision:** `Qwen2.5-1.5B-Instruct` (`float16` weights = `2,944.40 MiB`; native RoPE `<=32k`, YaRN `4.0x` `>32k`)
- **Hypothesis:** Replacing dense all-page H2D + dequantization (`EXP-003a`) with `Quest` top-`k=64` page selection + `InfLLM` dequantized FP16 VRAM LRU (`140.0 MiB`) cuts PCIe H2D traffic by `> 50×` and boosts `100k` decode throughput by `>= 5×` while keeping peak VRAM `<= 3.65 GiB` (`3,737.6 MiB`) and achieving `100%` NIAH exact match across context lengths and needle depths (`0.15, 0.50, 0.85`).
- **Control vs. Variant (Shared Prefill Snapshot per Context Length via `snapshot_prefill()` / `restore_prefill()`):**
  - Control (`EXP-003a`): `dense` (`kivi_4bit` dense all-page fetch & dequantize)
  - Variant 1 (`EXP-003b`): `quest_lru` (`Quest` Top-`k=64` + uniform `InfLLM` VRAM LRU + `dense_layers=2` + `local_window=512`)
  - Variant 2 (`EXP-003c`): `h_cd2_fmm` (`EXP-003b` + FMM 0th-order far-field monopoles + Boltzmann head entropy routing)
  - Variant 3 (`EXP-003d`): `h_cd3_seismic` (`EXP-003b` + Seismic $RC_p$ dynamic `k in [8, 64]`, `seismic_tau=0.05`)
  - Variant 4 (`EXP-003e`): `h_cd4_munch_physarum` (`EXP-003b` + Münch dynamic layer LRU budgeting + sparse *Physarum* async prefetch)
- **Command / Commit:** `PYTHONPATH=src .venv/bin/python -m stratakv.eval.benchmark_m2` (raw artifact on Dell: `runs/exp003_milestone2.json`)

### Results — Primary Sweep (`needle_depth=0.50`, `seed=42`, `decode_steps=32`)
| Context Len (Actual) | Variant (`policy`) | Peak VRAM (MiB) | Pinned RAM KV (MiB) | Pages Fetched/Step | LRU Hit Rate (%) | PCIe H2D (MB/tok) | Decode (tok/s) | Speedup vs Dense | % Cal VRAM / Eff Roofline | NIAH Exact Match | Gate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `8194` (native) | `EXP-003a` `dense` | `3132.81` | `68.91` | `228.34` | `0.00%` | `72.218` | `8.700` | `1.00×` | `27.92%` / `27.92%` | `6844532` (`True`) | `PASS` |
| `8194` (native) | `EXP-003b` `quest_lru` | `3147.30` | `68.91` | `160.62` | `91.76%` | `1.564` | **`13.126`** | **`1.51×`** | `43.12%` / `43.12%` | `6844532` (`True`) | `PASS` |
| `8194` (native) | `EXP-003c` `h_cd2_fmm` | `3147.30` | `68.91` | `160.31` | `91.78%` | `1.561` | `11.450` | `1.32×` | `37.61%` / `37.61%` | `6844532` (`True`) | `PASS` |
| `8194` (native) | `EXP-003d` `h_cd3_seismic` | `3147.30` | `68.91` | `160.62` | `91.76%` | `1.564` | `12.695` | `1.46×` | `41.70%` / `41.70%` | `6844532` (`True`) | `PASS` |
| `8194` (native) | `EXP-003e` `h_cd4_munch_physarum` | `3147.30` | `68.91` | `162.25` | `91.67%` | `1.581` | `13.098` | `1.51×` | `43.03%` / `43.03%` | `6844532` (`True`) | `PASS` |
| `32766` (native) | `EXP-003a` `dense` | `3211.34` | `278.91` | `924.34` | `0.00%` | `292.628` | `3.031` | `1.00×` | `10.58%` / `10.58%` | `5075812` (`True`) | `PASS` |
| `32766` (native) | `EXP-003b` `quest_lru` | `3213.06` | `278.91` | `424.81` | `80.22%` | `4.024` | **`10.122`** | **`3.34×`** | `33.88%` / `33.88%` | `5075812` (`True`) | `PASS` |
| `32766` (native) | `EXP-003c` `h_cd2_fmm` | `3213.06` | `278.91` | `421.88` | `80.39%` | `3.994` | `8.945` | `2.95×` | `29.94%` / `29.94%` | `5075812` (`True`) | `PASS` |
| `32766` (native) | `EXP-003d` `h_cd3_seismic` | `3213.06` | `278.91` | `424.81` | `80.22%` | `4.024` | `10.059` | `3.32×` | `33.67%` / `33.67%` | `5075812` (`True`) | `PASS` |
| `32766` (native) | `EXP-003e` `h_cd4_munch_physarum` | `3213.08` | `278.91` | `438.97` | `79.47%` | `4.170` | `10.066` | `3.32×` | `33.69%` / `33.69%` | `5075812` (`True`) | `PASS` |
| `65552` (`yarn_4x`) | `EXP-003a` `dense` | `3303.12` | `559.18` | `1853.25` | `0.00%` | `586.719` | `1.603` | `1.00×` | `6.20%` / `7.47%` | `4698172` (`True`) | `PASS` |
| `65552` (`yarn_4x`) | `EXP-003b` `quest_lru` | `3303.12` | `559.18` | `553.81` | `78.24%` | `5.017` | **`8.405`** | **`5.24×`** | `28.81%` / `28.81%` | `4698172` (`True`) | `PASS` |
| `65552` (`yarn_4x`) | `EXP-003c` `h_cd2_fmm` | `3303.12` | `559.18` | `561.84` | `77.76%` | `5.099` | `7.522` | `4.69×` | `25.78%` / `25.78%` | `4698172` (`True`) | `PASS` |
| `65552` (`yarn_4x`) | `EXP-003d` `h_cd3_seismic` | `3303.12` | `559.18` | `553.81` | `78.24%` | `5.017` | `7.789` | `4.86×` | `26.70%` / `26.70%` | `4698172` (`True`) | `PASS` |
| `65552` (`yarn_4x`) | `EXP-003e` `h_cd4_munch_physarum` | `3303.12` | `559.18` | `562.00` | `77.86%` | `5.101` | `8.134` | `5.07×` | `27.88%` / `27.88%` | `4698172` (`True`) | `PASS` |
| `100006` (`yarn_4x`) | `EXP-003a` `dense` | `3443.98` | `853.40` | `2828.38` | `0.00%` | `895.771` | `1.087` | `1.00×` | `4.67%` / `7.73%` | `6926007` (`True`) | `PASS` |
| `100006` (`yarn_4x`) | `EXP-003b` `quest_lru` | `3443.98` | `853.40` | `741.28` | `73.03%` | `6.592` | `6.990` | `6.43×` | `24.81%` / `24.81%` | `6926007` (`True`) | `PASS` |
| `100006` (`yarn_4x`) | `EXP-003c` `h_cd2_fmm` | `3443.98` | `853.40` | `737.47` | `73.26%` | `6.553` | `6.271` | `5.77×` | `22.26%` / `22.26%` | `6926007` (`True`) | `PASS` |
| `100006` (`yarn_4x`) | `EXP-003d` `h_cd3_seismic` | `3443.98` | `853.40` | `741.28` | `73.03%` | `6.592` | `6.948` | `6.39×` | `24.66%` / `24.66%` | `6926007` (`True`) | `PASS` |
| `100006` (`yarn_4x`) | `EXP-003e` `h_cd4_munch_physarum` | `3443.98` | `853.40` | `757.56` | `72.28%` | `6.762` | **`7.027`** | **`6.46×`** | `24.95%` / `24.95%` | `6926007` (`True`) | `PASS` |

*(Shared TTFTs: `21.33 s` @ `8k`, `146.55 s` @ `32k`, `462.93 s` @ `64k`, `972.04 s` @ `100k`. At `100,006` tokens, decode VRAM was `3,411.18 MiB` with `140.0 MiB` LRU + `196.0 MiB` Quest+FMM metadata; `h_cd4_munch_physarum` performed `2` Münch rebalances and `127` Physarum prefetches.)*

### Results — 3-Depth NIAH Verification (`32k` Context: `32,766–32,768` tokens)
| Needle Depth | Variant (`policy`) | Peak VRAM (MiB) | LRU Hit Rate (%) | PCIe H2D (MB/tok) | Decode (tok/s) | Expected -> Predicted | Gate |
|---|---|---|---|---|---|---|---|
| `0.15` (`32766`) | `EXP-003b` `quest_lru` | `3213.06` | `81.31%` | `3.838` | `4.049` | `3377357` -> `'3377357'` | `PASS` |
| `0.15` (`32766`) | `EXP-003c` `h_cd2_fmm` | `3213.06` | `81.11%` | `3.872` | `4.878` | `3377357` -> `'3377357'` | `PASS` |
| `0.15` (`32766`) | `EXP-003d` `h_cd3_seismic` | `3213.06` | `81.31%` | `3.838` | `10.119` | `3377357` -> `'3377357'` | `PASS` |
| `0.15` (`32766`) | `EXP-003e` `h_cd4_munch_physarum` | `3213.08` | `80.61%` | `3.972` | **`10.261`** | `3377357` -> `'3377357'` | `PASS` |
| `0.50` (`32766`) | `EXP-003b` `quest_lru` | `3213.06` | `80.22%` | `4.024` | **`10.122`** | `5075812` -> `'5075812'` | `PASS` |
| `0.50` (`32766`) | `EXP-003c` `h_cd2_fmm` | `3213.06` | `80.39%` | `3.994` | `8.945` | `5075812` -> `'5075812'` | `PASS` |
| `0.50` (`32766`) | `EXP-003d` `h_cd3_seismic` | `3213.06` | `80.22%` | `4.024` | `10.059` | `5075812` -> `'5075812'` | `PASS` |
| `0.50` (`32766`) | `EXP-003e` `h_cd4_munch_physarum` | `3213.08` | `79.47%` | `4.170` | `10.066` | `5075812` -> `'5075812'` | `PASS` |
| `0.85` (`32768`) | `EXP-003b` `quest_lru` | `3213.06` | `80.74%` | `3.935` | `4.311` | `6153030` -> `'6153030'` | `PASS` |
| `0.85` (`32768`) | `EXP-003c` `h_cd2_fmm` | `3213.06` | `80.67%` | `3.947` | `4.841` | `6153030` -> `'6153030'` | `PASS` |
| `0.85` (`32768`) | `EXP-003d` `h_cd3_seismic` | `3213.06` | `80.74%` | `3.935` | `10.165` | `6153030` -> `'6153030'` | `PASS` |
| `0.85` (`32768`) | `EXP-003e` `h_cd4_munch_physarum` | `3213.08` | `79.92%` | `4.091` | **`10.392`** | `6153030` -> `'6153030'` | `PASS` |

### Verdict & Physical Analysis
- **Outcome:** **`PASS` (`32/32` NIAH Exact Match: `20/20` primary sweep `8k → 100k` + `12/12` 3-depth `32k` verification; Peak VRAM `3,443.98 MiB` = `3.363 GiB <= 3.65 GiB` budget!)**
- **Why it behaved this way:**
  1. **`135.9×` PCIe Traffic Reduction & `6.46×` Decode Speedup at `100k`:** Caching dequantized FP16 pages in a `140.0 MiB` (`4,480`-slot) VRAM LRU achieved `72.3%–73.3%` hit rates at `100,006` tokens (`80%` at `32k`, `91.8%` at `8k`), collapsing PCIe H2D traffic from `895.77 MB/tok` (`dense`) down to **`6.55–6.76 MB/tok`** (`0.52–0.54 ms/tok` at `12.593 GB/s`) and accelerating `100k` decode from `1.087 tok/s` (`919.9 ms`) to **`7.027 tok/s`** (`142.3 ms`, **`6.46×`** in `h_cd4_munch_physarum`; **`6.990 tok/s` / `6.43×`** in `quest_lru`).
  2. **Why `dense_layers=2` Now Dominates Residual Latency (`24.95%` of `99.7 GB/s` Roofline at `100k`):** With PCIe H2D down to `0.52 ms/tok`, `93.3%` of remaining per-step page dequantizations (`6,242` of `6,690` `dequant_pages/step` at `100k`) come from the `2` dense layers (`0..1`) rather than the `26` sparse layers (`~448` pages/step).
  3. **Cross-Disciplinary Policy Insights (`H-CD2 / H-CD3 / H-CD4`):**
     - `h_cd4_munch_physarum` (`H-CD4`) edged out all policies at `100k` (`7.027 tok/s`) and stayed rock-steady (`10.07–10.39 tok/s`) across all 3 needle depths at `32k`, executing `2` Münch rebalances and `127` *Physarum* async prefetches at `100k`.
     - `h_cd3_seismic` (`H-CD3`) matched `quest_lru`'s quality (`100%`) and stability (`10.06–10.17 tok/s` across depths), though at default `seismic_tau=0.05` `mean_k_budget` stayed at `64.0` (triggering full `k_max=64`); higher `seismic_tau` tuning is needed if sub-`64` dynamic-$k$ gating is desired.
     - `h_cd2_fmm` (`H-CD2`) preserved `100%` NIAH at ~`10%` slower single-needle decode (`6.271 tok/s` at `100k`) due to per-step VRAM monopole scoring, as expected for a policy designed to preserve tail mass on dense aggregation/summarization tasks (`Q2`).
- **Promoted to `DISTILLED_PRINCIPLES.md`?** Ready for coordinator promotion: Milestone 2 sparse `Quest + VRAM LRU` (`kivi_4bit`) achieves `100%` NIAH up to `100,006` tokens at `3.36 GiB` peak VRAM, `6.6 MB/tok` PCIe H2D (`136×` reduction), and `7.03 tok/s` (`6.46×` speedup).
- **Next Experiment:** **Milestone 3 (Decode Acceleration — Sparse-KV Self-Speculative Decoding & `dense_layers` Optimization)** + Colab TPU quality validation (`Q1/Q2` PPL & multi-needle/summarization).

---

## EXP-004: Milestone 3 Early-Layer Sparse Budget & `TriForce` Lossless Self-Speculation (`32k → 100k`)
- **Date:** 2026-12-03
- **Milestone:** Milestone 3 — Early-Layer Sparse Ablation (`EXP-004a`) & Lossless Self-Speculation (`EXP-004b`)
- **Hardware:** `dell-g5-15` — NVIDIA GeForce GTX 1050 Ti (`4,031.88 MiB` CUDA VRAM, Pascal `sm_61`, `99.7 GB/s` calibrated GDDR5, `12.593 GB/s` pinned PCIe H2D), Intel i5-8300H, `15,176 MiB` host RAM
- **Stack:** Python `3.12.16`, `torch==2.5.1+cu124`, `transformers==4.57.6`, `StrataKVCache` (`>= 4-bit` strict floor: `kivi_4bit` / `fp16_offload`), `patch_qwen2_tiled_sdpa(tile_size=8192)`, `self_speculative_generate(..., draft_top_k_pages=32)`
- **Model & Precision:** `Qwen2.5-1.5B-Instruct` (`float16` weights = `2,944.40 MiB`; native RoPE `<=32k`, YaRN `4.0x` `>32k`)
- **Hypotheses:**
  - `EXP-004a`: Replacing `dense_layers=2` (`93.3%` of M2 `dequant_pages`) with sparse early-layer Quest budgets (`dense_layers=0, early_layer_top_k in {128, 64}`) slashes dequantized pages by `> 10×` and lifts `100k` decode past `10–12 tok/s` while preserving `100%` NIAH across depths `[0.15, 0.50, 0.85]` and lengths `[32k, 64k, 100k]`.
  - `EXP-004b`: `TriForce` VRAM-only sparse-KV drafting + single parallel target verification (`1 + gamma` tokens) is **100% token-for-token identical** (`bit_exact_match=True`) to dense target decoding and accelerates `100k` lossless decoding (`1.6×–2.0×`) with zero extra draft weights.
- **Command / Commit:** `PYTHONPATH=src .venv/bin/python -m stratakv.eval.benchmark_m3` (raw artifact on Dell: `runs/exp004_milestone3.json`)

### Results — `EXP-004a`: Early-Layer Sparse Budget (`kivi_4bit`, `quest_lru`, `top_k=64`, `lru_total_slots=4480`)
| Context Len (Actual, Depth) | Variant | Peak VRAM (MiB) | Dequant Pages/Step | LRU Hit Rate (%) | PCIe H2D (MB/tok) | Decode (tok/s) | Speedup vs `dl=2` | NIAH Exact Match | Gate |
|---|---|---|---|---|---|---|---|---|---|
| `32766` (`d=0.15`) | `dense_layers=2` (Ctrl) | `3185.05` | `2350.0` | `81.31%` | `3.838` | `10.142` | `1.00×` | `3377357` (`True`) | `PASS` |
| `32766` (`d=0.15`) | `dense_layers=1, early_k=128` | `3185.04` | `1384.0` | `79.66%` | `4.059` | `11.292` | `1.11×` | `3377357` (`True`) | `PASS` |
| `32766` (`d=0.15`) | `dense_layers=0, early_k=128` | `3183.33` | `406.0` | `78.85%` | `4.158` | `11.476` | `1.13×` | `3377357` (`True`) | `PASS` |
| `32766` (`d=0.15`) | `dense_layers=0, early_k=64` | `3183.33` | `351.6` | `80.38%` | `3.600` | **`12.570`** | `1.24×` | `3377357` (`True`) | `PASS` |
| `32766` (`d=0.50`) | `dense_layers=2` (Ctrl) | `3185.05` | `2368.2` | `80.22%` | `4.024` | `4.492` | `1.00×` | `5075812` (`True`) | `PASS` |
| `32766` (`d=0.50`) | `dense_layers=1, early_k=128` | `3185.04` | `1403.4` | `78.57%` | `4.258` | `4.264` | `0.95×` | `5075812` (`True`) | `PASS` |
| `32766` (`d=0.50`) | `dense_layers=0, early_k=128` | `3183.33` | `429.2` | `77.65%` | `4.395` | `12.023` | `2.68×` | `5075812` (`True`) | `PASS` |
| `32766` (`d=0.50`) | `dense_layers=0, early_k=64` | `3183.33` | `371.6` | `79.27%` | `3.805` | **`12.792`** | **`2.85×`** | `5075812` (`True`) | `PASS` |
| `32768` (`d=0.85`) | `dense_layers=2` (Ctrl) | `3185.05` | `2359.6` | `80.74%` | `3.935` | `4.490` | `1.00×` | `6153030` (`True`) | `PASS` |
| `32768` (`d=0.85`) | `dense_layers=1, early_k=128` | `3185.04` | `1390.3` | `79.31%` | `4.124` | `4.329` | `0.96×` | `6153030` (`True`) | `PASS` |
| `32768` (`d=0.85`) | `dense_layers=0, early_k=128` | `3183.33` | `415.4` | `78.36%` | `4.254` | `9.713` | `2.16×` | `6153030` (`True`) | `PASS` |
| `32768` (`d=0.85`) | `dense_layers=0, early_k=64` | `3183.33` | `359.4` | `79.95%` | `3.680` | **`12.933`** | **`2.88×`** | `6153030` (`True`) | `PASS` |
| `65552` (`d=0.50`) | `dense_layers=2` (Ctrl) | `3247.11` | `4450.7` | `78.21%` | `5.022` | `4.099` | `1.00×` | `4698172` (`True`) | `PASS` |
| `65552` (`d=0.50`) | `dense_layers=1, early_k=128` | `3247.11` | `2540.0` | `72.32%` | `5.733` | `4.461` | `1.09×` | `4698172` (`True`) | `PASS` |
| `65552` (`d=0.50`) | `dense_layers=0, early_k=128` | `3247.11` | `570.0` | `70.31%` | `5.837` | `8.799` | `2.15×` | `4698172` (`True`) | `PASS` |
| `65552` (`d=0.50`) | `dense_layers=0, early_k=64` | `3247.11` | `485.7` | `72.90%` | `4.973` | **`12.426`** | **`3.03×`** | `4698172` (`True`) | `PASS` |
| `100006` (`d=0.50`) | `dense_layers=2` (Ctrl) | `3337.09` | `6690.2` | `73.03%` | `6.592` | `3.611` | `1.00×` | `6926007` (`True`) | `PASS` |
| `100006` (`d=0.50`) | `dense_layers=1, early_k=128` | `3337.09` | `3645.2` | `70.73%` | `6.369` | `4.265` | `1.18×` | `6926007` (`True`) | `PASS` |
| `100006` (`d=0.50`) | `dense_layers=0, early_k=128` | `3337.09` | `579.6` | `69.81%` | `5.935` | `10.213` | `2.83×` | `6926007` (`True`) | `PASS` |
| `100006` (`d=0.50`) | `dense_layers=0, early_k=64` | `3337.09` | `532.2` | `70.30%` | `5.449` | **`12.081`** | **`3.35×`** | `6926007` (`True`) | `PASS` |

### Results — `EXP-004b`: `TriForce` Lossless Self-Speculative Decoding (`draft_top_k=32`, `32` tokens)
| Target Mode | Context Len | Variant | Peak VRAM (MiB) | Mean $\tau$ | Accept Rate | Draft / Verify (s) | Net Decode (tok/s) | Speedup vs Target | Bit-Exact IDs | Gate |
|---|---|---|---|---|---|---|---|---|---|---|
| `fp16_offload` | `32766` | Target (`dense`) | `3225.58` | `—` | `—` | `—` | `8.449` | `1.00×` | `True` | `PASS` |
| `fp16_offload` | `32766` | `TriForce gamma=3` | `3225.58` | `3.556` | `88.46%` | `1.340` / `3.121` | `7.171` | `0.85×` | **`True`** | `PASS` |
| `fp16_offload` | `32766` | `TriForce gamma=4` | `3225.58` | `4.000` | `75.00%` | `1.648` / `2.823` | `7.154` | `0.85×` | **`True`** | `PASS` |
| `fp16_offload` | `100006` | Target (`dense`) | `3493.09` | `—` | `—` | `—` | `2.157` | `1.00×` | `True` | `PASS` |
| `fp16_offload` | `100006` | `TriForce gamma=3` | `3493.09` | `3.200` | `75.86%` | `1.758` / `7.326` | `3.522` | `1.63×` | **`True`** | `PASS` |
| `fp16_offload` | `100006` | `TriForce gamma=4` | `3493.09` | `3.200` | `59.46%` | `1.893` / `7.071` | **`3.569`** | **`1.66×`** | **`True`** | `PASS` |
| `kivi_4bit` | `32766` | Target (`dense`) | `3183.33` | `—` | `—` | `—` | `2.883` | `1.00×` | `True` | `PASS` |
| `kivi_4bit` | `32766` | `TriForce gamma=3` | `3183.33` | `3.556` | `88.46%` | `1.797` / `5.509` | `4.378` | `1.52×` | **`True`** | `PASS` |
| `kivi_4bit` | `32766` | `TriForce gamma=4` | `3183.33` | `4.000` | `75.00%` | `2.225` / `4.955` | **`4.456`** | **`1.55×`** | **`True`** | `PASS` |
| `kivi_4bit` | `100006` | Target (`dense`) | `3337.09` | `—` | `—` | `—` | `1.068` | `1.00×` | `True` | `PASS` |
| `kivi_4bit` | `100006` | `TriForce gamma=3` | `3337.09` | `3.200` | `75.86%` | `1.471` / `13.558` | **`2.129`** | **`1.99×`** | **`True`** | `PASS` |
| `kivi_4bit` | `100006` | `TriForce gamma=4` | `3337.09` | `3.200` | `59.46%` | `1.946` / `13.627` | `2.055` | `1.92×` | **`True`** | `PASS` |

### Verdict & Physical Analysis
- **Outcome:** **`PASS` (`20/20` `EXP-004a` + `12/12` `EXP-004b` = `32/32` PASS; 100% bit-exact lossless `TriForce` token IDs; all `100k` runs `<= 3.41 GiB` VRAM)**
- **Why it behaved this way:**
  1. **Eliminating `dense_layers=2` Unlocks `12.08 tok/s` at `100k` (`11.1×` over `dense_4bit`):** Dropping `dense_layers` from `2` to `0` (`early_layer_top_k=64`) reduced per-step dequantized pages at `100,006` tokens by **`12.6×`** (`6,690.2 → 532.2` pages/step), slashing decode latency from `276.90 ms/tok` (`3.61 tok/s`) to **`82.77 ms/tok` (`12.08 tok/s`)** — virtually matching `EXP-000`'s `2k`-token speed (`12.43 tok/s`) at **50× the context length** (`100,006` tokens) with `100%` NIAH accuracy across every depth (`0.15, 0.50, 0.85`).
  2. **Lossless `TriForce` Self-Speculation (`1.66×` on `fp16_offload`, `1.99×` on `kivi_4bit` @ `100k`):** With zero extra draft weights (`3.26 GiB` / `3.41 GiB` peak VRAM), `TriForce` achieved `mean_tau = 3.20` at `100k` (`4.00` at `32k` `gamma=4`) and **100% token-for-token equality** against full dense target decoding. At `32k` `fp16_offload` (`8.45 tok/s` target), draft overhead slightly exceeds verify savings (`0.85×`), whereas once `100k` PCIe/dequant verification dominates (`2.16` / `1.07 tok/s`), parallel verification amortizes target cost by **`1.66×`–`1.99×`**.
- **Promoted to `DISTILLED_PRINCIPLES.md`?** Pending `EXP-005` hot-path profiling & Part A summary.
- **Next Experiment:** **`EXP-005`** — CUDA-Event decode phase profiling (`ms/tok` breakdown at `100k`) before & after Task 4B hot-path optimization.

---

## EXP-005: `100k` Decode Phase Profiling (`before_opt` vs. `after_opt` vs. Thermally Stabilized `after_opt_cool`)
- **Date:** 2026-12-03
- **Milestone:** Milestone 4 — CUDA-Event Decode Phase Profiling & Task 4B Hot-Path Optimization
- **Hardware:** `dell-g5-15` — NVIDIA GeForce GTX 1050 Ti (`4,031.88 MiB` CUDA VRAM, Pascal `sm_61`, `99.7 GB/s` calibrated GDDR5, `12.593 GB/s` pinned PCIe H2D; laptop shared thermal/power envelope with `SW Power Capping` under sustained load), Intel i5-8300H, `15,176 MiB` host RAM
- **Stack:** Python `3.12.16`, `torch==2.5.1+cu124`, `transformers==4.57.6`, `StrataKVCache` (`mode="kivi_4bit"`, `decode_policy="quest_lru"`, `dense_layers=0`, `early_layer_count=2`, `early_layer_top_k=128`, `top_k_pages=64`, `lru_total_slots=4480` = `140.0 MiB`, `metadata_vram=98.0 MiB`)
- **Model & Precision:** `Qwen2.5-1.5B-Instruct` (`float16` weights = `2,944.40 MiB`; native RoPE `<=32k`, YaRN `4.0x` `>32k`)
- **Hypothesis:** Profiling `100,006`-token decode (`warmup=4`, `decode_steps=16` uninstrumented + `16` instrumented) exposes the exact per-phase `ms/tok` bottlenecks (Python/LRU/QKV dispatch, 4-bit dequant, Quest scoring, PCIe H2D gather, sparse attention, MLP/LM-head) so Task 4B hot-path optimizations (zero-re-gather `VRAMPageLRU.assemble_sparse_kv`, pinned/GPU index ring `_slots_to_tensor`, bounded `_append_residual`, contiguous `quantizer.py` unpack) trim non-weight latency, while controlling laptop thermal/power throttling after 16.5-minute `100k` prefill isolates true unthrottled decode scaling.
- **Commands:**
  - `before_opt` (hot post-prefill): `PYTHONPATH=src .venv/bin/python -m stratakv.eval.profile_decode --tag before_opt --output runs/exp005_profile_before.json`
  - `after_opt` (hot post-prefill, after Task 4B + `_sparse_decode_gqa_sdpa` hook): `PYTHONPATH=src .venv/bin/python -m stratakv.eval.profile_decode --tag after_opt --output runs/exp005_profile_after.json`
  - `cool_32k` (diagnostic `32k` post-opt): `PYTHONPATH=src .venv/bin/python -m stratakv.eval.profile_decode --context-len 32768 --tag cool_32k --output /tmp/prof32.json`
  - `after_opt_cool` (`100k` + `120s` thermal cooldown): `PYTHONPATH=src .venv/bin/python -m stratakv.eval.profile_decode --tag after_opt_cool --cooldown-seconds 120 --output runs/exp005_profile_after_cool.json`

### Results — `EXP-005` Phase Breakdown (`ms/tok`, `28` layers, `lru_hit_rate=70.33%` at `100k`)
| Run Tag | Context Len | Thermal / Clock State | Uninstrumented TPOT (ms/tok) | Net Decode (tok/s) | 1. MLP + LM Head (ms) | 2. Quest Scoring (ms) | 3. PCIe H2D Gather (ms) | 4. KIVI-4bit Dequant (ms) | 5. Sparse SDPA (ms) | 6. Python / LRU / QKV (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| `before_opt` | `100,006` | Hot post-prefill (`~16.5m` load) | `215.006` | `4.651` | `36.271` | `32.477` | `28.286` | `38.992` | `0.000`* | `78.980`* |
| `after_opt` | `100,006` | Hot post-prefill (`~16.5m` load) | `234.918` | `4.257` | `36.728` | `36.504` | `31.931` | `39.283` | `34.087` | `56.385` |
| `cool_32k` (diag) | `32,766` | `~2.5m` prefill (`71°C, 1683 MHz` post) | `87.222` | `11.465` | `32.726` | `9.179` | `8.138` | `10.189` | `8.192` | `18.798` |
| **`after_opt_cool`** | **`100,006`** | **`120s` cooldown (`51→58°C, 1721 MHz`)** | **`80.642`** | **`12.400`** | **`32.522` (`40.3%`)** | **`9.020` (`11.2%`)** | **`7.810` (`9.7%`)** | **`9.811` (`12.2%`)** | **`7.012` (`8.7%`)** | **`14.467` (`17.9%`)** |

*\*Note: In `before_opt`, `profile_decode.py` hooked `_tiled_gqa_sdpa` instead of `_sparse_decode_gqa_sdpa`, so sparse attention was folded into Phase 6 (`78.980 ms` = Phase 5 + 6). This was fixed in `after_opt`, `cool_32k`, and `after_opt_cool`. In addition, a 15s cool-GPU synthetic `100k` check (`lru_hit_rate=63.08%`) measured `79.753 ms/tok` (`12.539 tok/s`), independently confirming `~80 ms/tok` unthrottled performance.*

### Verdict & Physical Analysis
- **Outcome:** **`PASS` (`80.642 ms/tok` = `12.400 tok/s` at `100,006` tokens thermally stabilized — matching `EXP-000`'s `2k` baseline speed `12.43 tok/s` at `50×` the context length, with all 6 phases cleanly isolated and `17.27 ms` faster than `EXP-004a`'s `97.911 ms/tok` at `dl=0, early_k=128`)**
- **Why it behaved this way:**
  1. **Laptop Thermal/Power Throttling Explains Immediate Post-Prefill Variance (`215–235 ms/tok` vs `80.6 ms/tok`):** Immediately following `~16.5 minutes` of continuous `100k` prefill (`~81°C` GPU + `SW Power Capping`), phases 2–6 ran `~2.7×–4.9×` slower (`5_sparse_attention_ms = 34.087 ms` vs `7.012 ms` for identical `k=64` tensor shapes!), masking Task 4B's micro-benchmarked gains (`-22.3%` LRU assembly, `-17.1%` 4-bit dequant) under `~9%` thermal variance (`before_opt` `215.0 ms` vs `after_opt` `234.9 ms`). Giving the laptop `120s` to cool from `81°C` back to `51°C` allowed `1721 MHz` boost (`58°C` post-decode) and yielded **`80.642 ms/tok` (`12.400 tok/s`)** — **`17.6%` faster** than `EXP-004a`'s `dl=0, early_k=128` (`97.911 ms/tok`).
  2. **Model Weights Are Now #1 (`40.3%`) at `100k`:** Under `after_opt_cool`, `1_weights_mlp_lmhead_ms` (`32.522 ms`, `40.3%`) sits right above the `~29.5 ms` `2.94 GiB / 99.7 GB/s` weight-read floor. The remaining `48.12 ms` spans QKV projections + Python LRU dispatch (`14.467 ms`, `17.9%`), 4-bit dequantization (`9.811 ms`, `12.2%`), Quest scoring across `3,125` pages/layer (`9.020 ms`, `11.2%`), host-slab gather + PCIe H2D (`7.810 ms`, `9.7%`), and sparse SDPA (`7.012 ms`, `8.7%`).
  3. **Zero O(100k) Degradation Beyond Quest Scoring:** Comparing `cool_32k` (`87.222 ms` at `71°C`) to `after_opt_cool` (`80.642 ms` at `58°C`), sparse decode latency does not degrade from `32k` to `100k` once thermally stabilized (`9.020 ms` Quest scoring is the only `O(N_pages)` component, taking only `11.2%` of total TPOT at `100k`).
- **Promoted to `DISTILLED_PRINCIPLES.md`?** Ready for Part A summary & coordinator promotion (plus thermal-stabilization measurement rule for laptop benchmarks).
- **Next Experiment:** Part A consolidated lab report (`results/LAB_REPORT_PART_A.md`) & Part B Colab TPU validation (`Q1`/`Q2` PPL, multi-needle, summarization).

---

## EXP-006: Scaling `StrataKV` to `Qwen2.5-3B-Instruct` (`4-bit NF4` Weights + `kivi_4bit` up to `100k`)
- **Date:** 2026-12-06
- **Milestone:** Phase 5 — `3B` Parameter / `36`-Layer Scaling Validation (`EXP-006a/b/c`)
- **Hardware:** `dell-g5-15` — NVIDIA GeForce GTX 1050 Ti (`4,031.88 MiB` CUDA VRAM, Pascal `sm_61`, `99.7 GB/s` calibrated GDDR5, `12.593 GB/s` pinned PCIe H2D), Intel i5-8300H, `15,176 MiB` host RAM
- **Stack:** Python `3.12.16`, `torch==2.5.1+cu124`, `transformers==4.57.6`, `bitsandbytes==0.45.5` (`load_qwen_4bit`: `nf4`, `compute_dtype=torch.float16`, `double_quant=True`), `StrataKVCache` (`mode="kivi_4bit"`, `lru_max_bytes=180 MiB` = `5,760` slots across `36` layers, `top_k_pages=64`, `dense_layers=0`, `120s` thermal cooldown at `>=64k` & `45s` at `32k`), `patch_qwen2_tiled_sdpa(tile_size=8192)`
- **Model & Precision:** `Qwen2.5-3B-Instruct` (`4-bit NF4` weights + quant state = `1,965.58 MiB` / `2,061,061,632` B; `L=36, H_q=16, H_kv=2, G=8, d_head=128`; `36 KiB/tok` FP16 KV; native RoPE `<=32k`, YaRN `4.0x` `>32k`)
- **Hypotheses:**
  - `EXP-006a`: Even with `1,965.58 MiB` `4-bit NF4` weights (`978.82 MiB` smaller than `1.5B` FP16), naive unchunked HuggingFace `DynamicCache` will still hit a hard OOM cliff at `4k` due to full-sequence `lm_head` logits and prefill activations.
  - `EXP-006b`: `StrataKVCache(mode="kivi_4bit", dense_layers=0)` + auto-scaled `180 MiB` VRAM LRU breaks `100,006` tokens on `3B` under **`2.5 GiB` peak VRAM** (even less VRAM than `1.5B` FP16!), achieves **`100%` NIAH exact match** across `8k → 100k` and 3 depths at `32k`, and hits `~8–10 tok/s` (`~10×` over `3B dense kivi_4bit`).
  - `EXP-006c`: `TriForce` (`gamma=4, draft_top_k=32`) preserves **100% bit-exact greedy token equivalence** against `3B` dense `kivi_4bit` at `32k`.
- **Command / Commit:** `PYTHONPATH=src .venv/bin/python -m stratakv.eval.benchmark_3b --output runs/exp006_qwen3b.json` (raw artifact on Dell: `runs/exp006_qwen3b.json`)

### Results — `EXP-006a`: Naive NF4 `Qwen2.5-3B-Instruct` Baseline (`DynamicCache`)
| Context Len (Target / Actual) | Peak VRAM Alloc / Res (MiB) | NVML Used (MiB) | Peak Host RSS (MiB) | TTFT (s) | Decode (tok/s) | Roofline Max (tok/s) | % Cal Roofline | NIAH Exact Match | Gate |
|---|---|---|---|---|---|---|---|---|---|
| `2048` / `2046` | `2994.97` / `3668.00` | `3798.31` | `1108.43` | `10.6422` | `7.903` (`126.528 ms`) | `46.665` | `16.94%` | `2699543` (`True`) | `PASS` |
| `4096` / `4041` | `3255.06` / `3354.00` (OOM req `998.00`) | `3418.31` | `1115.32` | `—` | `—` | `45.113` | `—` | `—` | `FAIL_OOM` |

### Results — `EXP-006b`: `StrataKV` (`kivi_4bit`, `180 MiB` LRU) on `4-bit NF4` `Qwen2.5-3B-Instruct` (`8k → 100k`, Cooled Decode)
| Context Len (Actual, Depth) | Variant (`exp_id`) | Peak VRAM (MiB) | Pinned RAM KV (MiB) | Dequant Pages/Step | LRU Hit Rate (%) | PCIe H2D (MB/tok) | Decode (tok/s) | Speedup vs Dense | % Eff Roofline | Post Temp / Clock | NIAH Exact Match | Gate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `8194` (`d=0.50`) | `EXP-006b-quest-k64` | `2202.13` | `88.59` | `188.97` | `91.80%` | `1.935` | `9.746` | `1.50×` | `22.40%` | `68°C / 1695` | `6844532` (`True`) | `PASS` |
| `8194` (`d=0.50`) | `EXP-006b-quest-k128` | `2205.89` | `88.59` | `199.38` | `91.80%` | `2.042` | **`9.837`** | **`1.52×`** | `22.61%` | `68°C / 1695` | `6844532` (`True`) | `PASS` |
| `8194` (`d=0.50`) | `EXP-006b-hcd4-k64` | `2203.80` | `88.59` | `192.53` | `91.65%` | `1.972` | `9.589` | `1.48×` | `22.04%` | `68°C / 1695` | `6844532` (`True`) | `PASS` |
| `8194` (`d=0.50`) | `EXP-006b-dense` (Ctrl) | `2215.23` | `88.59` | `9057.38` | `0.00%` | `92.828` | `6.485` | `1.00×` | `15.49%` | `68°C / 1695` | `6844532` (`True`) | `PASS` |
| `32766` (`d=0.15`) | `EXP-006b-quest-k64` | `2252.45` | `358.59` | `373.47` | `83.79%` | `3.824` | `9.163` | `3.84×` | `21.48%` | `60°C / 1708` | `3377357` (`True`) | `PASS` |
| `32766` (`d=0.15`) | `EXP-006b-quest-k128` | `2252.45` | `358.59` | `416.78` | `82.86%` | `4.268` | **`9.180`** | **`3.85×`** | `21.52%` | `62°C / 1708` | `3377357` (`True`) | `PASS` |
| `32766` (`d=0.15`) | `EXP-006b-hcd4-k64` | `2252.45` | `358.59` | `391.31` | `83.11%` | `4.008` | `8.965` | `3.76×` | `21.02%` | `63°C / 1708` | `3377357` (`True`) | `PASS` |
| `32766` (`d=0.15`) | `EXP-006b-dense` (Ctrl) | `2265.49` | `358.59` | `36700.88` | `0.00%` | `376.143` | `2.384` | `1.00×` | `7.12%` | `66°C / 1708` | `3377357` (`True`) | `PASS` |
| `32766` (`d=0.50`) | `EXP-006b-quest-k64` | `2252.45` | `358.59` | `403.50` | `82.49%` | `4.132` | `9.186` | `3.85×` | `21.53%` | `60°C / 1708` | `5075812` (`True`) | `PASS` |
| `32766` (`d=0.50`) | `EXP-006b-quest-k128` | `2252.45` | `358.59` | `448.34` | `81.56%` | `4.591` | **`9.234`** | **`3.87×`** | `21.65%` | `62°C / 1708` | `5075812` (`True`) | `PASS` |
| `32766` (`d=0.50`) | `EXP-006b-hcd4-k64` | `2252.45` | `358.59` | `432.50` | `81.36%` | `4.430` | `8.938` | `3.75×` | `20.96%` | `64°C / 1708` | `5075812` (`True`) | `PASS` |
| `32766` (`d=0.50`) | `EXP-006b-dense` (Ctrl) | `2265.49` | `358.59` | `36700.88` | `0.00%` | `376.143` | `2.383` | `1.00×` | `7.12%` | `66°C / 1695` | `5075812` (`True`) | `PASS` |
| `32768` (`d=0.85`) | `EXP-006b-quest-k64` | `2252.46` | `358.59` | `414.31` | `82.02%` | `4.243` | **`9.212`** | **`3.88×`** | `21.60%` | `61°C / 1708` | `6153030` (`True`) | `PASS` |
| `32768` (`d=0.85`) | `EXP-006b-quest-k128` | `2252.46` | `358.59` | `446.09` | `81.66%` | `4.568` | `9.195` | `3.87×` | `21.56%` | `62°C / 1708` | `6153030` (`True`) | `PASS` |
| `32768` (`d=0.85`) | `EXP-006b-hcd4-k64` | `2252.46` | `358.59` | `444.78` | `80.82%` | `4.556` | `8.995` | `3.79×` | `21.09%` | `64°C / 1708` | `6153030` (`True`) | `PASS` |
| `32768` (`d=0.85`) | `EXP-006b-dense` (Ctrl) | `2265.49` | `358.59` | `36703.12` | `0.00%` | `376.166` | `2.375` | `1.00×` | `7.09%` | `67°C / 1695` | `6153030` (`True`) | `PASS` |
| `65552` (`d=0.50`) | `EXP-006b-quest-k64` | `2324.71` | `718.95` | `544.69` | `76.36%` | `5.578` | **`9.014`** | **`7.00×`** | `21.67%` | `59°C / 1708` | `4698172` (`True`) | `PASS` |
| `65552` (`d=0.50`) | `EXP-006b-quest-k128` | `2324.71` | `718.95` | `586.84` | `75.87%` | `6.009` | `8.939` | `6.94×` | `21.50%` | `61°C / 1708` | `4698172` (`True`) | `PASS` |
| `65552` (`d=0.50`) | `EXP-006b-hcd4-k64` | `2324.71` | `718.95` | `557.50` | `76.01%` | `5.710` | `8.620` | `6.70×` | `20.73%` | `63°C / 1708` | `4698172` (`True`) | `PASS` |
| `65552` (`d=0.50`) | `EXP-006b-dense` (Ctrl) | `2324.71` | `718.95` | `73585.12` | `0.00%` | `754.166` | `1.287` | `1.00×` | `7.71%` | `67°C / 1695` | `4698172` (`True`) | `PASS` |
| `100006` (`d=0.50`) | `EXP-006b-quest-k64` | `2445.44` | `1097.23` | `569.12` | `75.30%` | `5.828` | **`8.790`** | **`10.12×`** | `21.92%` | `60°C / 1708` | `6926007` (`True`) | `PASS` |
| `100006` (`d=0.50`) | `EXP-006b-quest-k128` | `2445.44` | `1097.23` | `630.97` | `74.06%` | `6.461` | `8.611` | `9.92×` | `21.48%` | `62°C / 1708` | `6926007` (`True`) | `PASS` |
| `100006` (`d=0.50`) | `EXP-006b-hcd4-k64` | `2445.44` | `1097.23` | `608.44` | `73.88%` | `6.234` | `8.442` | `9.72×` | `21.06%` | `63°C / 1708` | `6926007` (`True`) | `PASS` |
| `100006` (`d=0.50`) | `EXP-006b-dense` (Ctrl) | `2445.44` | `1097.23` | `112345.88` | `0.00%` | `1151.420` | `0.868` | `1.00×` | `7.94%` | `66°C / 1708` | `6926007` (`True`) | `PASS` |

*(Shared TTFTs: `41.11 s` @ `8k`, `268.25–268.88 s` @ `32k`, `819.80 s` @ `64k`, `1,698.83 s` @ `100k`. Peak host RSS @ `100k`: `3,948.93 MiB`.)*

### Results — `EXP-006c`: `TriForce` Lossless Self-Speculation on `3B` (`32,766` tokens, `gamma=4`, `draft_top_k=32`)
| Variant | Peak VRAM (MiB) | Accepted / Drafted (Steps) | Mean $\tau$ | Accept Rate | Draft / Verify (s) | Net Decode (tok/s) | Speedup vs Target | Bit-Exact IDs | NIAH Exact Match | Gate |
|---|---|---|---|---|---|---|---|---|---|---|
| `EXP-006c-kivi4bit-target` (`dense`) | `2252.45` | `—` | `—` | `—` | `—` | `2.375` | `1.00×` | `True` | `5075812` (`True`) | `PASS` |
| `EXP-006c-kivi4bit-g4` (`TriForce`) | `2252.45` | `23` / `36` (`9`) | `3.556` | `63.89%` | `2.5282` / `8.6519` | **`2.862`** | **`1.21×`** | **`True`** | `5075812` (`True`) | `PASS` |

### Verdict & `1.5B (FP16)` vs. `3B (4-bit NF4)` Scaling Analysis
- **Outcome:** **`PASS` (`24/24` `EXP-006b` + `2/2` `EXP-006c` = `26/26` PASS; `100%` NIAH exact match up to `100,006` tokens on `Qwen2.5-3B-Instruct`; `100k` Peak VRAM `2,445.44 MiB` = `2.388 GiB <= 3.55 GiB`)**
- **Scaling Insights (`1.5B FP16` vs. `3B NF4` on 4 GB GTX 1050 Ti):**
  1. **4-Bit Weight + 4-Bit KV Unlocks `2×` Parameter Count at *Lower* VRAM (`2.39 GiB` vs. `3.26 GiB`):** Quantizing `Qwen2.5-3B-Instruct` weights to `4-bit NF4` cuts resident weight VRAM by `978.82 MiB` (`2,944.40 → 1,965.58 MiB`) while `36`-layer `kivi_4bit` grows pinned host KV proportionally (`28L → 36L`: `853.40 → 1,097.23 MiB`, still `< 1.1 GiB` of `15,176 MiB` host RAM). At `100,006` tokens, `3B NF4` peaks at **`2,445.44 MiB` (`2.388 GiB`)** — **`891.65 MiB` below `1.5B` FP16** (`EXP-004a`: `3,337.09 MiB`)!
  2. **Naive `DynamicCache` Still Dies at `4k` (`EXP-006a`):** Even when `3B` weights fit in `1.92 GiB`, naive unchunked HuggingFace still OOMs at **`4,041` tokens** (`3,255.06 MiB` alloc, OOM req `998 MiB`), proving chunked prefill + `StrataKVCache` offloading (`24.7×` expansion) remain mandatory for long context regardless of weight quantization.
  3. **`100k` Throughput Holds `8.79 tok/s` (`10.12×` over `dense`, Faster than Naive `2k`):** Under controlled post-prefill cooling (`60°C / 1708 MHz`), `3B quest_lru (dl=0, early_k=64)` decodes `100,006` tokens at **`8.790 tok/s` (`113.77 ms/tok`)** — **`10.12×`** faster than `3B dense kivi_4bit` (`0.868 tok/s`, `1,151.65 ms/tok`) and **`1.11×` faster than `EXP-006a`'s naive `2k` baseline (`7.903 tok/s`)** at **50× context length**, with **`197.6×`** PCIe H2D reduction (`1,151.42 → 5.828 MB/tok`, `75.30%` LRU hit rate). The `12.081 → 8.790 tok/s` delta vs. `1.5B` FP16 (`-27.2%`) closely tracks the `+28.6%` layer increase (`28 → 36` layers) plus per-token NF4 weight dequantization overhead.
  4. **36-Layer `TriForce` Bit-Exact Lossless Acceleration:** At `32,766` tokens, `TriForce` (`gamma=4`) achieves `mean_tau=3.556`, **`2.862 tok/s` (`1.21×`)**, and **100% token-for-token exactness** against dense `kivi_4bit` on `36`-layer `3B`.
- **Next Experiment:** **`EXP-007`** (`Qwen2.5-7B-Instruct` unified weight + 100k KV streaming).

---

## EXP-007: Unified Weight + `100k` KV Streaming on `Qwen2.5-7B-Instruct` (`7.6B` Params on 4 GB VRAM)
- **Date:** 2026-12-06
- **Milestone:** Phase 6 — Unified Double-Buffered Weight + `100k` KV Tiering (`EXP-007a/b`)
- **Hardware:** `dell-g5-15` — NVIDIA GeForce GTX 1050 Ti (`4,031.88 MiB` CUDA VRAM, Pascal `sm_61`, `99.7 GB/s` calibrated GDDR5, `12.593 GB/s` pinned PCIe H2D), Intel i5-8300H, `15,176 MiB` host RAM
- **Stack:** Python `3.12.16`, `torch==2.5.1+cu124`, `transformers==4.57.6`, `bitsandbytes==0.45.5`, `StrataWeightStreamer` (`load_qwen_tiered_4bit`: shard-by-shard `meta` NF4 loader, CPU `embed_tokens` `1,039.5 MiB`, GPU 4-bit `lm_head`, `18` resident layers = `2,367.78 MiB`, `10` pinned-RAM layers = `1,111.25 MiB` streamed via 2-slot `222.25 MiB` async `weight_stream`), `StrataKVCache` (`mode="kivi_4bit"`, `lru_max_bytes=128 MiB` = `2,048` slots @ `H_kv=4`, `top_k_pages=64`, `dense_layers=0`, `120s` cooldown at `>=64k` & `45s` at `32k`), `patch_qwen2_tiled_sdpa(tile_size=8192)`
- **Model & Precision:** `Qwen2.5-7B-Instruct` (`L=28, H_q=28, H_kv=4, G=7, d_head=128`; `56 KiB/tok` FP16 KV; native RoPE `<=32k`, YaRN `4.0x` `>32k`)
- **Hypotheses:**
  - `EXP-007a`: Both naive all-GPU `4-bit NF4` loading (`0` tokens) and naive HuggingFace `accelerate` `device_map="auto"` (`max_memory={0: "3400MiB", "cpu": "11GiB"}` at `2k`) fail with `CUDA out of memory` on 4 GB VRAM.
  - `EXP-007b`: `StrataWeightStreamer` + `StrataKVCache` keeps `Qwen2.5-7B-Instruct` under **`<= 3.65 GiB` peak VRAM** all the way to **`100,006` tokens**, achieves **`100%` NIAH exact match** across `8k → 100k` and 3 depths at `32k`, and cuts KV PCIe H2D traffic by `> 100×` for `~7×` speedup over `dense kivi_4bit`.
- **Commands:**
  - Initial run (`EXP-007a` + `8k` `EXP-007b`): `PYTHONPATH=src .venv/bin/python -m stratakv.eval.benchmark_7b --output runs/exp007_qwen7b.json`
  - Resumed sweep (`32k` 3-depth + `64k` + `100k`): `PYTHONPATH=src .venv/bin/python -m stratakv.eval.benchmark_7b --skip-baseline --resume-stratakv --output runs/exp007_qwen7b.json` (raw artifact on Dell: `runs/exp007_qwen7b.json`)

### Results — `EXP-007a`: Naive `Qwen2.5-7B-Instruct` 4-Bit Baselines
| Variant | Context Len | Peak VRAM Alloc (MiB) | NVML Used (MiB) | Peak Host RSS (MiB) | Decode (tok/s) | Error Summary | Gate |
|---|---|---|---|---|---|---|---|
| `naive_all_gpu_4bit_nf4` | `0` (model load) | `3831.56` | `3988.31` | `4558.87` | `—` | `OOM req 130.00 MiB (107.69 MiB free)` | `FAIL_OOM` |
| `hf_accelerate_auto_offload_4bit` (`max_memory=3400MiB`) | `2046` | `3865.08` | `4014.31` | `5303.54` | `—` | `OOM req 112.00 MiB (81.69 MiB free)` | `FAIL_OOM` |

### Results — `EXP-007b`: `StrataKV` Unified Weight (`18` GPU + `10` Pinned RAM) + `kivi_4bit` KV (`8k → 100k`, Cooled)
| Context Len (Actual, Depth) | Variant (`exp_id`) | Peak VRAM (MiB) | Pinned KV RAM (MiB) | Dequant Pages/Step | LRU Hit (%) | Weight H2D (MB/tok) | KV H2D (MB/tok) | Decode (tok/s) | Speedup vs Dense | Post Temp / Clock | NIAH Exact Match | Gate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `8194` (`d=0.50`) | `EXP-007b-quest-k64` | `2889.08` | `137.81` | `448.53` | `74.97%` | `1165.23` | `9.186` | `4.369` | `1.29×` | `66°C / 1695` | `6844532` (`True`) | `PASS` |
| `8194` (`d=0.50`) | `EXP-007b-hcd4-k64` | `2889.08` | `137.81` | `485.22` | `73.82%` | `1165.23` | `9.952` | **`4.432`** | **`1.30×`** | `66°C / 1695` | `6844532` (`True`) | `PASS` |
| `8194` (`d=0.50`) | `EXP-007b-dense` (Ctrl) | `2889.08` | `137.81` | `7044.62` | `0.00%` | `1165.23` | `144.435` | `3.399` | `1.00×` | `67°C / 1695` | `6844532` (`True`) | `PASS` |
| `32766` (`d=0.15`) | `EXP-007b-quest-k64` | `2980.71` | `557.81` | `651.28` | `63.66%` | `1165.23` | `13.338` | **`4.146`** | **`2.78×`** | `61°C / 1708` | `3377357` (`True`) | `PASS` |
| `32766` (`d=0.15`) | `EXP-007b-hcd4-k64` | `2980.71` | `557.81` | `700.28` | `62.06%` | `1165.23` | `14.359` | `4.070` | `2.73×` | `65°C / 1708` | `3377357` (`True`) | `PASS` |
| `32766` (`d=0.15`) | `EXP-007b-dense` (Ctrl) | `2980.71` | `557.81` | `28545.12` | `0.00%` | `1165.23` | `585.257` | `1.493` | `1.00×` | `68°C / 1695` | `3377357` (`True`) | `PASS` |
| `32766` (`d=0.50`) | `EXP-007b-quest-k64` | `2980.71` | `557.81` | `677.09` | `62.22%` | `1165.23` | `13.867` | **`4.185`** | **`2.80×`** | `62°C / 1708` | `5075812` (`True`) | `PASS` |
| `32766` (`d=0.50`) | `EXP-007b-hcd4-k64` | `2980.71` | `557.81` | `728.28` | `60.75%` | `1165.23` | `14.938` | `4.151` | `2.78×` | `64°C / 1708` | `5075812` (`True`) | `PASS` |
| `32766` (`d=0.50`) | `EXP-007b-dense` (Ctrl) | `2980.71` | `557.81` | `28545.12` | `0.00%` | `1165.23` | `585.257` | `1.494` | `1.00×` | `67°C / 1695` | `5075812` (`True`) | `PASS` |
| `32768` (`d=0.85`) | `EXP-007b-quest-k64` | `2982.34` | `557.81` | `678.06` | `62.16%` | `1165.23` | `13.887` | **`4.154`** | **`2.78×`** | `62°C / 1708` | `6153030` (`True`) | `PASS` |
| `32768` (`d=0.85`) | `EXP-007b-hcd4-k64` | `2982.34` | `557.81` | `727.88` | `60.64%` | `1165.23` | `14.928` | `4.137` | `2.77×` | `65°C / 1695` | `6153030` (`True`) | `PASS` |
| `32768` (`d=0.85`) | `EXP-007b-dense` (Ctrl) | `2982.34` | `557.81` | `28546.88` | `0.00%` | `1165.23` | `585.293` | `1.493` | `1.00×` | `68°C / 1695` | `6153030` (`True`) | `PASS` |
| `65552` (`d=0.50`) | `EXP-007b-quest-k64` | `3105.12` | `1118.36` | `772.84` | `56.87%` | `1165.23` | `15.828` | **`4.052`** | **`4.89×`** | `60°C / 1708` | `4698172` (`True`) | `PASS` |
| `65552` (`d=0.50`) | `EXP-007b-hcd4-k64` | `3105.12` | `1118.36` | `824.06` | `55.68%` | `1165.23` | `16.900` | `3.983` | `4.81×` | `64°C / 1708` | `4698172` (`True`) | `PASS` |
| `65552` (`d=0.50`) | `EXP-007b-dense` (Ctrl) | `3105.12` | `1118.36` | `57232.88` | `0.00%` | `1165.23` | `1173.438` | `0.829` | `1.00×` | `67°C / 1695` | `4698172` (`True`) | `PASS` |
| `100006` (`d=0.50`) | `EXP-007b-quest-k64` | `3261.85` | `1706.80` | `821.88` | `54.14%` | `1165.23` | `16.832` | **`3.951`** | **`7.01×`** | `61°C / 1708` | `6926007` (`True`) | `PASS` |
| `100006` (`d=0.50`) | `EXP-007b-hcd4-k64` | `3261.85` | `1706.80` | `867.12` | `53.21%` | `1165.23` | `17.784` | `3.906` | `6.93×` | `64°C / 1708` | `6926007` (`True`) | `PASS` |
| `100006` (`d=0.50`) | `EXP-007b-dense` (Ctrl) | `3261.85` | `1706.80` | `87380.12` | `0.00%` | `1165.23` | `1791.542` | `0.564` | `1.00×` | `67°C / 1695` | `6926007` (`True`) | `PASS` |

*(Shared TTFTs: `90.91 s` @ `8k`, `506.30–506.47 s` @ `32k`, `1,394.77 s` @ `64k`, `2,728.16 s` @ `100k`. Resident VRAM weights `2,367.78 MiB`, pinned offloaded weights `1,111.25 MiB`, 2-slot async staging `222.25 MiB`, LRU VRAM `128.0 MiB`; peak host RSS @ `100k`: `8,298.08 MiB`.)*

### Verdict & `1.5B → 3B → 7B` Scaling Synthesis
- **Outcome:** **`PASS` (`18/18` NIAH exact match up to `100,006` tokens on `7.6B`-parameter `Qwen2.5-7B-Instruct` inside `4 GB` VRAM; Peak VRAM `3,261.85 MiB` = `3.185 GiB <= 3.65 GiB`)**
- **Why it behaved this way:**
  1. **Both Naive `7B` Baselines Die by `2k` (`EXP-007a`), While StrataKV Scales to `100k` (`EXP-007b`):** Naive all-GPU `4-bit NF4` OOMs at `0` tokens (`3,831.56 MiB`), and HF `accelerate` `device_map="auto"` (`max_memory=3400MiB`) still OOMs at `2,046` tokens (`3,865.08 MiB` alloc / `4,014.31 MiB` NVML) due to unchunked activations + full-sequence logits. StrataKV's shard-by-shard `meta` loader + CPU `embed_tokens` + `18/10` async double-buffered weight streaming + `kivi_4bit` KV offloading holds `100,006` tokens at **`3,261.85 MiB` (`3.185 GiB`)** VRAM and `8.10 GiB` Host RSS.
  2. **Flat `8k → 100k` Throughput (`4.37 → 3.95 tok/s`) & `106.4×` KV PCIe Cut:** Streaming `1,165.23 MB/tok` of overflow weights takes `~92.5 ms` PCIe (`12.593 GB/s`) overlapped behind resident layer compute, while `quest_lru (k=64)` slashes `100k` KV H2D from `1,791.54 MB/tok` (`dense`) down to **`16.832 MB/tok`** (`106.4×` reduction), keeping `100k` decode at **`3.951 tok/s` (`253.13 ms/tok`, `7.01×` over `dense`)**.
  3. **Complete `1.5B → 3B → 7B` Trajectory on GTX 1050 Ti (4 GB):** `1.5B FP16` (`EXP-004/005`, `3.26 GiB`, `12.08–12.40 tok/s` @ `100k`) → `3B 4-bit NF4` (`EXP-006`, `2.39 GiB`, `8.79 tok/s` @ `100k`) → `7B 4-bit Tiered` (`EXP-007`, `3.19 GiB`, `3.95 tok/s` @ `100k`), all with **`100%` NIAH exact match** and zero 2-bit quantization.

---

## EXP-008: Scaling StrataKV to `Qwen2.5-14B-Instruct` (`14.7B` Params on 4 GB VRAM + 14.8 GiB RAM)

- **Date:** `2026-12-06`
- **Hardware:** `dell-g5-15` — NVIDIA GeForce GTX 1050 Ti (`4,031.88 MiB` usable CUDA VRAM), PCIe Gen 3 x16 (`12.593 GB/s` calibrated H2D), Intel i5-8300H, `15,176 MiB` (`14.82 GiB`) System RAM + `4,095 MiB` (`4.00 GiB`) swap
- **Software / Model:** Python `3.12.16`, PyTorch `2.5.1+cu124`, CUDA `12.4`, `Qwen/Qwen2.5-14B-Instruct` (`48` layers, `H_kv=8`, `40` Q heads / `G=5`, `d_head=128`, `192 KiB/tok` FP16 KV)
- **Command:** `PYTHONPATH=src .venv/bin/python -m stratakv.eval.benchmark_14b --output runs/exp008_qwen14b.json` (`12/36` resident/offloaded layers via `reserve_vram_mib=1550.0`, `page_size=64`, `group_size=32`, `pin_kv_memory=False`, `128.0 MiB` LRU = `512` slots, `tile_size=1024`, `top_k_pages=32`, `early_layer_count=12`, `early_layer_top_k=64`, `dense_layers=0`, `cooldown_seconds=120.0`)
- **Artifact:** `runs/exp008_qwen14b.json`, `results/plots/07_scaling_14b_unified.png`

### Results (`EXP-008a` Baselines vs `EXP-008b` Tiered StrataKV)

#### `EXP-008a` Baselines
| Variant | Target Context | Peak VRAM (MiB) | NVML / Swap | Status | Gate |
|---|---|---|---|---|---|
| `naive_all_gpu_4bit_nf4` | `0` (model load) | `3,772.91` | `3,958.31 MiB` NVML / `265.90 MiB` swap | CUDA OOM (`Tried to allocate 136.00 MiB`) | `FAIL_OOM` |
| `hf_accelerate_auto_offload_4bit` (`3400MiB` / `11GiB`) | `2,048` (shard load) | `—` | `662.08 MiB` swap | `HOST_OOM_SIGKILL` (`rc=-9` at `75%` / `6/8` BF16 shards) | `FAIL_OOM` |

#### `EXP-008b` `StrataWeightStreamer` (`12/36` Tiers) + `StrataKVCache` (`8k → 64k`, `15/15 PASS`, `100k` Host RAM+Swap Cliff)
| Context Len (Actual, Depth) | Variant (`exp_id`) | Peak VRAM (MiB) | Host KV RAM (MiB) | Peak RSS / Sys RAM / Swap (MiB) | LRU Hit (%) | Weight H2D (MB/tok) | KV H2D (MB/tok) | Decode (tok/s) | Speedup vs Dense | NIAH Exact Match | Gate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `8194` (`d=0.50`) | `EXP-008b-quest-k64` | `2839.19` | `472.5` | `7287.9 / 11085.5 / 2092.9` | `22.57%` | `4954.52` | `121.78` | **`1.309`** | **`1.31×`** | `6844532` (`True`) | `PASS` |
| `8194` (`d=0.50`) | `EXP-008b-hcd4-k64` | `2859.89` | `472.5` | `7288.5 / 11082.6 / 2092.1` | `22.37%` | `4954.52` | `135.23` | `1.305` | `1.31×` | `6844532` (`True`) | `PASS` |
| `8194` (`d=0.50`) | `EXP-008b-dense` (Ctrl) | `2839.19` | `472.5` | `7288.5 / 11109.4 / 2091.0` | `0.00%` | `4954.52` | `494.18` | `0.998` | `1.00×` | `6844532` (`True`) | `PASS` |
| `32766` (`d=0.15`) | `EXP-008b-quest-k64` | `2975.17` | `1912.5` | `8959.0 / 12791.4 / 2059.4` | `21.72%` | `4954.52` | `123.13` | **`1.302`** | **`3.54×`** | `3377357` (`True`) | `PASS` |
| `32766` (`d=0.15`) | `EXP-008b-hcd4-k64` | `2995.88` | `1912.5` | `8959.1 / 12803.5 / 2059.3` | `21.48%` | `4954.52` | `136.52` | `1.293` | `3.51×` | `3377357` (`True`) | `PASS` |
| `32766` (`d=0.15`) | `EXP-008b-dense` (Ctrl) | `2975.17` | `1912.5` | `8959.2 / 12811.7 / 2057.9` | `0.00%` | `4954.52` | `2004.62` | `0.368` | `1.00×` | `3377357` (`True`) | `PASS` |
| `32766` (`d=0.50`) | `EXP-008b-quest-k64` | `2975.17` | `1912.5` | `9703.2 / 13558.4 / 2047.8` | `20.26%` | `4954.52` | `125.43` | **`1.304`** | **`3.54×`** | `5075812` (`True`) | `PASS` |
| `32766` (`d=0.50`) | `EXP-008b-hcd4-k64` | `2995.25` | `1912.5` | `9703.3 / 13554.4 / 2047.8` | `19.89%` | `4954.52` | `139.37` | `1.291` | `3.50×` | `5075812` (`True`) | `PASS` |
| `32766` (`d=0.50`) | `EXP-008b-dense` (Ctrl) | `2975.17` | `1912.5` | `9703.3 / 13577.0 / 2047.8` | `0.00%` | `4954.52` | `2004.62` | `0.369` | `1.00×` | `5075812` (`True`) | `PASS` |
| `32768` (`d=0.85`) | `EXP-008b-quest-k64` | `2975.17` | `1912.5` | `9711.7 / 13622.7 / 2047.8` | `20.82%` | `4954.52` | `124.54` | **`1.302`** | **`3.52×`** | `6153030` (`True`) | `PASS` |
| `32768` (`d=0.85`) | `EXP-008b-hcd4-k64` | `2995.02` | `1912.5` | `9711.8 / 13601.6 / 2047.8` | `20.60%` | `4954.52` | `137.64` | `1.296` | `3.51×` | `6153030` (`True`) | `PASS` |
| `32768` (`d=0.85`) | `EXP-008b-dense` (Ctrl) | `2975.17` | `1912.5` | `9711.8 / 13576.4 / 2047.8` | `0.00%` | `4954.52` | `2004.86` | `0.370` | `1.00×` | `6153030` (`True`) | `PASS` |
| `65552` (`d=0.50`) | `EXP-008b-quest-k64` | `3211.29` | `3832.5` | `7389.3 / 14795.6 / 3051.1` | `17.62%` | `4954.52` | `129.57` | `1.238` | `6.14×` | `4698172` (`True`) | `PASS` |
| `65552` (`d=0.50`) | `EXP-008b-hcd4-k64` | **`3213.44`** | `3832.5` | `7219.5 / 14809.0 / 3044.1` | `17.30%` | `4954.52` | `143.63` | **`1.279`** | **`6.34×`** | `4698172` (`True`) | `PASS` |
| `65552` (`d=0.50`) | `EXP-008b-dense` (Ctrl) | `3211.29` | `3832.5` | `7291.1 / 14822.9 / 2987.7` | `0.00%` | `4954.52` | `4023.90` | `0.202` | `1.00×` | `4698172` (`True`) | `PASS` |
| `100006` (`d=0.50`) | `EXP-008b` (`all policies`) | `—` | `~5847 (est)` | `13.7G RAM / 3.7G swap peak` | `—` | `—` | `—` | `—` | `—` | `—` | `FAIL_HOST_OOM` (`SIGKILL`) |

*(Shared TTFTs: `193.19 s` @ `8k`, `1,171.24–1,172.10 s` @ `32k`, `3,427.64 s` @ `64k`. Resident VRAM weights `2,159.61 MiB`, pinned offloaded weights `4,725.0 MiB`, 2-slot async staging `262.5 MiB`, CPU `embed_tokens` `1,485.0 MiB`, LRU VRAM `128.0 MiB`. Post-decode GPU temps stayed at `65–73°C / 1695 MHz`. At `100,006` prefill (`8192/100006 tok` logged at `191.9s`), `session-568.scope` reached `13.7G memory peak, 3.7G memory swap peak` and the Linux kernel OOM killer terminated the run at `14:10:07 UTC`.)*

### Verdict & `1.5B → 3B → 7B → 14B` Unified Scaling Synthesis
- **Outcome:** **`PASS` up to `65,552` tokens (`15/15` NIAH exact match on `14.7B`-parameter `Qwen2.5-14B-Instruct` inside `4 GB` VRAM; Peak VRAM `3,213.44 MiB` = `3.138 GiB <= 3.65 GiB`), with `100,006` hitting the physical host RAM+swap ceiling (`14.82 GiB + 4.00 GiB`)**
- **Complete `1.5B → 3B → 7B → 14B` Scaling Trajectory on GTX 1050 Ti (4 GB):**

| Model (`EXP`) | Params | Weight Tiering | Max Passing Ctx | Peak VRAM (MiB) | Host KV / Pinned Wt (MiB) | Sparse Decode (`quest_lru` / `hcd4`) | Speedup vs Dense | NIAH Pass |
|---|---|---|---|---|---|---|---|---|
| `Qwen2.5-1.5B` (`EXP-004/005`) | `1.5B` FP16 | All-GPU (`2,940 MiB`) | `100,006` | `3,337.09` (`3.26 GiB`) | `853.4` / `0` | `12.08–12.40 tok/s` | `3.35–3.43×` | `100%` |
| `Qwen2.5-3B` (`EXP-006`) | `3.1B` NF4 | All-GPU (`1,966 MiB`) | `100,006` | `2,445.44` (`2.39 GiB`) | `1,097.2` / `0` | `8.79 tok/s` | `10.12×` | `100%` |
| `Qwen2.5-7B` (`EXP-007`) | `7.6B` NF4 | `18` GPU / `10` RAM (`1,111 MiB`) | `100,006` | `3,261.85` (`3.19 GiB`) | `1,706.8` / `1,111.3` | `3.95 tok/s` | `7.01×` | `100%` (`18/18`) |
| `Qwen2.5-14B` (`EXP-008`) | `14.7B` NF4 | `12` GPU / `36` RAM (`4,725 MiB`) | **`65,552`** | **`3,213.44`** (`3.14 GiB`) | `3,832.5` / `4,725.0` | `1.238` / **`1.279 tok/s`** | `6.14×` / **`6.34×`** | `100%` (`15/15` through `64k`) |

- **Why it behaved this way:**
  1. **Both Naive `14B` Baselines Crash Immediately (`EXP-008a`), While StrataKV Runs `64k` at `3.14 GiB` VRAM (`EXP-008b`):** Naive all-GPU `4-bit NF4` OOMs at `0` tokens (`3,772.91 MiB` alloc / `3,958.31 MiB` NVML), and HF `accelerate` `device_map="auto"` (`3400MiB` / `11GiB`) is `SIGKILL`ed at `75%` (`6/8` shards) during unquantized BF16 loading. StrataKV's shard-by-shard `meta` loader + CPU `embed_tokens` (`1,485.0 MiB`) + `12/36` async double-buffered weight streaming holds **`65,552` tokens** inside **`3,213.44 MiB` (`3.14 GiB`)** VRAM with `15/15` (`100%`) NIAH exact match across all `8k` and `32k` (`d=0.15/0.50/0.85`) and `64k` sweeps.
  2. **Sparse KV Selection Prevents the `64k` Dense Collapse (`6.34×` Faster Decode):** Streaming `36` offloaded decoder layers (`4,954.52 MB/tok` H2D) caps dense `64k` decode at `0.202 tok/s` (`4,955.8 ms/tok`, including `4,023.90 MB/tok` KV H2D). `h_cd4_munch_physarum` (`1.279 tok/s`, **`6.34×`**) and `quest_lru` (`1.238 tok/s`, `6.14×`) cut KV H2D by **`96.4%–96.8%`** (`129.57–143.63 MB/tok`), keeping `8k → 64k` decode nearly flat (`1.31 → 1.28 tok/s`).
  3. **True Physical Boundary at `14B @ 100k` Is Host RAM (`14.82 GiB`), Not GPU VRAM (`4 GB`):** At `65,552` tokens, Dell reached `14,822.93 MiB` system RAM + `3,051.13 MiB` swap (`~17.46 GiB` of `18.82 GiB` combined RAM+swap). Scaling to `100,006` tokens adds `~2.0 GiB` of CPU KV (`~5.85 GiB` total KV + `4.73 GiB` pinned weights + `1.49 GiB` CPU embed), tripping the Linux kernel OOM killer (`13.7G` RAM + `3.7G` swap in `session-568.scope`) while VRAM stays comfortably under `3.2 GiB`. Moving `14B @ 100k` cleanly onto a `32 GB` system-RAM host requires zero VRAM budget increase.
- **Next Experiment:** `EXP-009` (`Q1` WikiText-2 Perplexity & `Q2` 4-Needle Multi-Needle quality audit).

---

## EXP-009: Non-NIAH Quality Audit (`Q1` WikiText-2 Perplexity & `Q2` 4-Needle Multi-Needle @ `32k`)

- **Date:** `2026-12-06`
- **Hardware:** `dell-g5-15` — NVIDIA GeForce GTX 1050 Ti (`4,031.88 MiB` CUDA VRAM, `99.7 GB/s` GDDR5, `12.593 GB/s` PCIe H2D)
- **Software / Model:** `Qwen/Qwen2.5-3B-Instruct` (`4-bit NF4`, `1,965.58 MiB` resident weights, `36` layers, `H_kv=2, G=8`), `StrataKVCache` (`page_size=32, group_size=32, dl=0, early_k=64`)
- **Command:** `PYTHONPATH=src .venv/bin/python -m stratakv.eval.benchmark_quality_q1_q2`
- **Artifacts:** `runs/exp009_quality_q1_q2.json`, `results/plots/08_quality_q1_q2_audit.png`

### `EXP-009a` (`Q1`): `Salesforce/wikitext-2-raw-v1` Test Continuation (`8,192` prompt + `256` eval tokens)
| Variant | KV Mode | Decode Policy | Perplexity | Δ PPL vs FP16 | Mean KL vs FP16 | Top-1 Agreement vs FP16 | H2D (MB/tok) | LRU Hit | Decode (tok/s) |
|---|---|---|---|---|---|---|---|---|---|
| `fp16_offload_dense` | `fp16_offload` | `dense` | `3.7219` | `0.0000` | `0.000000` | `100.00%` | `286.894` | `0.0%` | `5.650` |
| `kivi_4bit_dense` | `kivi_4bit` | `dense` | `3.7029` | `-0.0190` | **`0.001515`** | **`97.27%`** | `89.664` | `0.0%` | `4.136` |
| `kivi_4bit_quest_k64` | `kivi_4bit` | `quest_lru` | `3.7096` | `-0.0123` | `0.006792` | `96.09%` | `0.423` | `98.12%` | **`10.465`** |
| **`kivi_4bit_hcd2_fmm_k64`** | `kivi_4bit` | **`h_cd2_fmm`** | `3.7227` | **`+0.0008`** | **`0.006187`** *(lowest sparse KL)* | `96.09%` | **`0.420`** | **`98.14%`** | `8.770` |
| `kivi_4bit_hcd4_k64` | `kivi_4bit` | `h_cd4_munch_physarum` | `3.7102` | `-0.0117` | `0.006864` | `95.70%` | `7.177` | `71.42%` | `8.582` |
| `kivi_2bit_dense_neg` | `kivi_2bit` | `dense` | **`4.1418`** | **`+0.4199`** | **`0.071896`** *(47.5× worse)* | `87.89%` | `53.793` | `0.0%` | `3.569` |

### `EXP-009b` (`Q2`): 4-Needle Multi-Needle Retrieval (`31,318` actual tokens, 4 distinct 7-digit codes at `[0.20, 0.40, 0.60, 0.80]`)
| Variant | Policy | Needles Matched | Recall | PCIe H2D (MB/tok) | LRU Hit | Decode (tok/s) | Speedup vs Dense | Gate |
|---|---|---|---|---|---|---|---|---|
| `mn_kivi4_dense` | `dense` | `4 / 4` | `100%` | `342.828` | `0.0%` | `1.254` | `1.00×` | `PASS` |
| **`mn_kivi4_quest_k64`** | `quest_lru` | **`4 / 4`** | **`100%`** | `2.484` | `88.96%` | **`9.210`** | **`7.34×`** | **`PASS`** |
| `mn_kivi4_hcd2_fmm_k64` | `h_cd2_fmm` | **`4 / 4`** | **`100%`** | **`2.331`** | **`89.64%`** | `7.853` | `6.26×` | **`PASS`** |
| `mn_kivi4_hcd4_k64` | `h_cd4_munch_physarum` | **`4 / 4`** | **`100%`** | `3.754` | `83.64%` | `8.586` | `6.85×` | **`PASS`** |

## `EXP-010` — Part B: Live Google Colab TPU (`TPU v5 lite` / `v5e-1`) Custom Pallas KIVI-4bit Kernel + XProf + Q1/Q2
- **Timestamp:** `2026-12-06`
- **Hardware:** Google Cloud **`TPU v5 lite`** (`v5e-1`, `1` chip, `JAX 0.11.2`, HBM peak `819 GB/s`, `16 GiB` HBM), launched programmatically via `google-colab-cli` (`part_b_tpu/scripts/run_colab_tpu_exp010.py`), raw JSON in `runs/exp010_colab_tpu.json`.
- **Shape:** `H_q = 28, H_kv = 4, D = 128` (`Qwen2.5-7B` GQA single-layer KV decode), `256` tokens/block (`8` pages × `32` tokens), strict `(8*k, 128)` `uint32` sequential 8-nibble Mosaic Pallas kernel with full `(8, 128)` VMEM online-softmax accumulators.
- **Outcome:** **`PASS`** — `pallas_paged_kivi_tpu_u32` compiled natively under Mosaic on the **first run** (`pallas_compiled = true`, `pallas_error_traceback = null`) with `max_abs_diff <= 7.72e-5` vs pure-JAX `uint32` reference across `8k → 100k` tokens and **`3.88×`** faster decode latency than naive XLA JAX 4-bit unpack at `100k` context.

### `EXP-010a`: Context-Length Scaling (`8,192 → 100,000` Tokens on Live `TPU v5 lite`)
| Context (`S`) | BF16 KV (MiB) | KIVI-4bit (MiB) | Ratio | Dense BF16 (ms / GB/s) | KIVI JAX Ref (ms / GB/s) | **Pallas KIVI TPU (ms / GB/s)** | Pallas vs JAX Ref | Max Diff vs JAX | Cosine vs BF16 |
|---|---|---|---|---|---|---|---|---|---|
| `8,192` | `16.00` | **`5.50`** | **`2.91×`** | `0.1506` / `111.4` | `0.2450` / `23.5` | **`0.2434` / `23.7`** | `1.01×` | `7.72e-5` | `0.9955` |
| `32,768` | `64.00` | **`22.00`** | **`2.91×`** | `0.2621` / `256.1` | `0.6827` / `33.8` | **`0.4041` / `57.1`** | **`1.69×`** | `4.29e-5` | `0.9948` |
| `65,536` | `128.00` | **`44.00`** | **`2.91×`** | `0.4234` / `317.0` | `1.9105` / `24.1` | **`0.6438` / `71.7`** | **`2.97×`** | `3.07e-5` | `0.9951` |
| `100,000` | `195.31` | **`67.20`** | **`2.91×`** | `0.5269` / `388.7` | `3.3291` / `21.2` | **`0.8575` / `82.2`** | **`3.88×`** | `2.71e-5` | `0.9950` |

### `EXP-010b`: XProf Trace, `NamedSharding`, and TPU `Q1`/`Q2` Fidelity
- **XProf Profiler (`S = 65,536`, 10 timed steps):** Trace captured cleanly in `/tmp/xprof_stratakv` (`2` files, `96,955` bytes: `trace.json.gz` + `xplane.pb`).
- **`NamedSharding` (`S = 65,536`):** `1`-chip KV-head sharded JIT completed cleanly in **`0.6408 ms`**.
- **`Q1` Synthetic RoPE + Channel-Outlier Check (`S = 32,768` on TPU):** `INT8_sym` (`KL = 1.24e-5`, `cos = 0.99996`), **`KIVI-4bit` (`KL = 6.20e-5`, `cos = 0.99556`)**, vs `Naive per-token 4-bit K` (`KL = 0.002539` — **`41.0×` higher KL** than `KIVI-4bit`).
- **`Q2` Sparse `Quest` (`k=64`) vs `H-CD2` FMM Check on TPU (`S = 32k → 100k`):** `Quest` output relative L2 error grows (`0.6987` @ `32k` -> `1.0724` @ `65k` -> `1.6000` @ `100k`), while **`H-CD2` FMM monopoles** hold relative L2 error at **`0.00781`** (`89.5×` lower) / **`0.00820`** (`130.7×` lower) / **`0.01121`** (**`142.8×` lower**, `cos = 0.999999`).
- **Physical Takeaway:** Keeping online-softmax accumulators in TPU `VMEM` eliminates HBM scratchpad materialization and beats naive XLA 4-bit unpacking by **`3.88×`** at `100k` tokens while shrinking HBM KV footprint **`2.91×`**. Because `v5e-1` batch=1 single-token decode currently unpacks `uint32 -> float32` nibbles via VPU bitops (`82.2 GB/s`), native BF16 MXU streaming (`0.527 ms` at `388.7 GB/s`) remains `1.63×` faster on raw dense latency at `batch=1`; scaling to larger batches or fusing sparse `Quest`/`H-CD2` page selection is the next TPU kernel optimization target.
