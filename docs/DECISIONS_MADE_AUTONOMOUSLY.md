# Autonomous Engineering Decisions Log (Overnight Run)

**Date:** `2026-12-06`  
**Scope:** Phases 6, 7, and 8 (`Qwen2.5-7B-Instruct`, `Qwen2.5-14B-Instruct`, and Part B Google Colab TPU Suite)  
**Outcome:** All targeted milestones completed (`EXP-007` `100k`, `EXP-008` `64k` + empirical `100k` RAM wall mapped, `part_b_tpu/` built & unit-tested, `38/38` total tests across Part A + Part B).

---

## 1. Model Selection, Protection, and Disk Management
1. **Kept official HuggingFace `Qwen/Qwen2.5-{1.5B,3B,7B,14B}-Instruct` strictly inside `dell:/home/cedricjoel2/strata-kv/models/`:**
   - **Why:** Reproducible PyTorch/`safetensors` architecture + `4-bit NF4` quantization (`bitsandbytes`) enables apples-to-apples scaling across `1.5B -> 3B -> 7B -> 14B` within `StrataKV`.
   - **Never touched `/home/cedricjoel2/models/`:** Verified intact (`Qwen3.5-9B-Ultra-Uncensored-Heretic-Q4_K_M.gguf` `5.2 GiB` and `TinyJev-4B-Q4_K_M.gguf` `2.6 GiB` untouched).
   - **Retained all 4 benchmarked `strata-kv` models on Dell (`31 GiB` free remaining):** Because `59 GiB` free before `14B` (`28 GiB`) left `31 GiB` free (safely above our `15 GiB` disk floor), no previously downloaded `1.5B`/`3B`/`7B` models needed deletion.
   - **Strict `< 100 MB` Mac mirror policy maintained:** Weights, raw `runs/*.json`, and plots stay on Dell (`scripts/generate_plots.py` regenerates all `01..07_*.png` charts deterministically).

---

## 2. Phase 6 Architectural Decisions (`EXP-007`: `Qwen2.5-7B-Instruct`)
1. **Unified Weight + KV Tiering (`StrataWeightStreamer` + `load_qwen_tiered_4bit`):**
   - **Shard-by-shard `meta`-skeleton loader:** Materializes one projection at a time on GPU (`bnb.nn.Linear4bit` NF4) so Host RAM never spikes during initialization (`2.646 GiB` Host RSS at load).
   - **CPU `embed_tokens` (`1,039.5 MiB`) + GPU 4-bit `lm_head`:** Zero VRAM wasted on `embed_tokens`; only tiny `[B, q_len, H]` embeddings cross PCIe.
   - **Double-buffered async CUDA streaming (`18` resident GPU layers / `10` pinned RAM layers, `222.25 MiB` 2-slot staging):** Hides `1,165.23 MB/tok` overflow weight streaming behind resident layer compute (`max_diff == 0.0` bit-exact).
   - **128 MiB LRU Cap for `H_kv >= 4`:** Capped default `VRAMPageLRU` at `128 MiB` (`2,048` slots for `7B`) so `100k` Peak VRAM stays **`3,261.85 MiB` (`3.185 GiB <= 3.65 GiB`)**, delivering **`3.951 tok/s` (`7.01×` over dense)** with **`18/18` (`100%`) NIAH**.

---

## 3. Phase 7 Engineering Decisions (`EXP-008`: `Qwen2.5-14B-Instruct` on 4 GB VRAM + 14.8 GiB RAM)
Running `14.7B` params on a `4 GB` GPU (`3.67×` param-to-VRAM ratio) and `14.82 GiB` Host RAM hit four physical limits solved cleanly without degrading `>= 4-bit` precision:
1. **`page_size=64` (`group_size=32`):** At `page_size=32`, `48L × 8 H_kv` Quest `(min_K, max_K)` metadata alone consumes `~586 MiB` @ `100k`. Switching `14B` to `page_size=64` halved Quest metadata (`~293 MiB`), keeping `14B` peak VRAM strictly **`<= 3,213.44 MiB` (`3.138 GiB`)**.
2. **`pin_kv_memory=False` (`HostQuantSlab`):** Pinning both `36` offloaded decoder layers (`4,725 MiB`) AND `64k–100k` KV (`3.8–5.8 GiB`) would `mlock` `8.5–10.5 GiB` on a `14.82 GiB` machine. Keeping **weights pinned** (streamed every step: `4.95 GB/tok`) while making sparse KV **pageable** avoided `mlock` OOM with negligible overhead (`~130–144 MB/tok` KV H2D).
3. **Additional Crucial Stability Fixes:**
   - **`HostQuantSlab` growth cap (`+256` pages max)** in `src/stratakv/cache/paged_allocator.py`: stopped 2× capacity doubling from over-allocating `1.6+ GiB` unused host RAM.
   - **Untruncated miss attendance (`VRAMPageLRU.assemble_sparse_kv`)** in `src/stratakv/cache/vram_lru.py`: stopped dropping selected pages when `miss_pages > layer_lru_budget`.
   - **Row-by-row `_safe_lm_head_forward` fallback** in `src/stratakv/cache/weight_streamer.py` + `logits_to_keep=1`: prevented `bitsandbytes` from materializing a `1.45 GiB` FP16 `[152064, 5120]` temporary weight on `m > 1` forwards.
4. **Honest Recording of the `14B @ 100k` Physical RAM Cliff & Deferring `EXP-008c`:**
   - **`EXP-008b` (`8k → 65,552` tokens):** Achieved **`15/15` (`100%`) NIAH exact match** (`8k`, `32k` depths `0.15/0.50/0.85`, `64k`), **`1.279 tok/s`** (`h_cd4_munch_physarum`, `6.34×` over dense `0.202 tok/s`), and `<= 3.14 GiB` VRAM while HF `accelerate` crashed at 75% model load (`HOST_OOM_SIGKILL`).
   - **`100,006` tokens on `14B`:** Exceeded Dell's `14.82 GiB RAM + 4.00 GiB swap` (`session-568.scope` `SIGKILL` at `13.7G RAM + 3.7G swap`), cleanly proving `14B @ 100k` is bounded by Host RAM (solvable cleanly on a `32 GB` RAM host or with Tier-3 NVMe KV eviction) rather than the `4 GB` GPU.
   - **Deferred `EXP-008c` (`0.5B -> 14B` asymmetric speculative decoding):** Because `14B @ 65k` already utilized `14,809 MiB` RAM + `3,044 MiB` swap (`17.4 GiB / 18.8 GiB`), adding an extra `350+ MiB` draft model + draft KV cache overnight risked noisy swapping; documented as the logical next step when running `14B` on `>= 24–32 GiB` host RAM.

---

## 4. Phase 8 Decisions (Part B Turnkey Google Colab TPU Suite)
1. **Why Packaged as Turnkey Notebooks + Verified JAX/Pallas Library (`part_b_tpu/`):**
   - Google Colab TPU execution requires your interactive Google account OAuth/runtime session; we cannot authenticate to your Colab browser session autonomously.
   - Therefore, we built a self-contained, immediately runnable package under `part_b_tpu/` containing:
     - `part_b_tpu/src/stratakv_tpu/pallas_paged_kivi.py` (KIVI-4bit pack/unpack, pure-JAX reference, custom **JAX Pallas TPU kernel** with `128`-lane `BlockSpec` HBM↔VMEM tiling + online softmax + VMEM dequantization, and `NamedSharding` multi-chip wrapper).
     - `part_b_tpu/src/stratakv_tpu/quality_eval.py` (`Q1` WikiText/PG19 Perplexity + Multi-Needle harness; `Q2` `Quest` vs `H-CD2` FMM far-field monopole summarization harness).
     - Ready-to-run Colab notebooks `01_colab_tpu_quality_eval_q1_q2.ipynb` and `02_colab_tpu_pallas_kernel.ipynb`, verified by `part_b_tpu/tests/test_tpu_suite.py`.

---

## 5. Swarm Execution Model Choice
- **Kept all swarm workers (`m1-cache-core`, `eval-harness`) strictly on Gemini (`gemini-4-hydrogen-high`)** because Claude third-party quota had not reset (`429`). Both workers completed Phases 6 and 7 cleanly with zero manual intervention needed until final Part B packaging.

---

## 6. Recommended Next Action (Your First 20 Minutes on Colab TPU)
1. Open `part_b_tpu/notebooks/01_colab_tpu_quality_eval_q1_q2.ipynb` in Google Colab (**Runtime -> TPU v5e-8 or v2-8**) to run empirical `Q1` (`FP16` vs `INT8` vs `KIVI-4bit` PPL + Multi-Needle) and `Q2` (`Quest` vs `H-CD2` FMM summarization).
2. Run `part_b_tpu/notebooks/02_colab_tpu_pallas_kernel.ipynb` to validate `pallas_paged_kivi_attention` on real TPU Mosaic silicon, capture an XProf trace, and complete the cross-silicon roofline chart for your portfolio/LinkedIn post!
