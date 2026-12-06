# StrataKV — User Policies, Open Questions & Future Validations

> **Purpose:** Tracks user-requested policies, open technical questions to validate rigorously, and upcoming model-scaling follow-ups so nothing gets lost across milestones.

---

## 1. Active Project Policies
- **`>= 4-bit` KV Quantization Quality Floor:** Starting from Milestone 2 onward, default StrataKV configurations must **not** quantize KV caches below **4-bit** (`kivi_4bit`, `int8`, or `fp16`). Both user domain instinct and our empirical `EXP-002c` run (`kivi_2bit` failed NIAH `2/5` at `8k/32k/100k`) confirm that dropping below 4-bit degrades exact retrieval capabilities unacceptably. (`kivi_2bit` remains strictly in the lab archive as a negative baseline.)

---

## 2. Open Questions to Test Later (Quality & Subtle Capability Retention)
1. **`Q1` — Does 4-bit KV (`kivi_4bit`) lose subtle reasoning/perplexity compared to `INT8` and `FP16`?**
   - *Why it matters:* Single-needle NIAH passing 100% proves exact retrieval of a passkey, but doesn't prove zero degradation on subtle multi-hop reasoning, code understanding, or long-document summarization.
   - *Planned Test:* Run **WikiText-2 / PG19 long-context Perplexity**, **multi-needle NIAH**, and **LongBench / RULER** subsets on our **200h Google Colab TPUs** comparing `FP16` vs. `INT8` vs. `KIVI-4bit` (plus sparse `Quest`/`FMM`/`Seismic` configs).
2. **`Q2` — Does Quest/Sparse Top-`k` (`k=64`) preserve quality on dense aggregation tasks (summarization, multi-needle) as well as single-needle QA?**
   - *Planned Test:* Compare hard Top-`k` (`Quest`) vs. FMM far-field monopole compensation (`H-CD2`) on summarization & multi-needle benchmarks, not just single-needle NIAH.

---

## 3. Model Scaling History & Physical Boundaries (`dell-g5-15`)
- **Executed Scaling Progression (`EXP-000` → `EXP-008`, official HF `safetensors` in `dell:~/strata-kv/models/`):**
  - `Qwen2.5-1.5B-Instruct` (`FP16`, `EXP-004`/`EXP-005`): **`100,006` tokens PASS** (`100%` NIAH, `3.26 GiB` VRAM, **`12.400 tok/s`** cooled).
  - `Qwen2.5-3B-Instruct` (`4-bit NF4`, `EXP-006`): **`100,006` tokens PASS** (`24/24` NIAH, **`2.39 GiB` VRAM**, **`8.790 tok/s`** = `10.12×` vs dense).
  - `Qwen2.5-7B-Instruct` (`4-bit NF4` `18/10` tiered, `EXP-007`): **`100,006` tokens PASS** (`18/18` NIAH, **`3.19 GiB` VRAM**, **`3.951 tok/s`** = `7.01×` vs dense, naive baselines OOM @ `0` & `2k`).
  - `Qwen2.5-14B-Instruct` (`4-bit NF4` `12/36` tiered, `EXP-008`): **`65,552` tokens PASS** (`15/15` NIAH, **`3.14 GiB` VRAM**, **`1.279 tok/s`** = `6.34×` vs dense); `100,006` hits Dell's **`14.82 GiB` Host RAM + `4.00 GiB` swap** boundary (`~5.85 GiB` CPU KV + `4.73 GiB` pinned weights + `1.49 GiB` CPU embed), not GPU VRAM.
- **Protected User Models (`/home/cedricjoel2/models/`):** Never touched (`Qwen3.5-9B-Ultra-Uncensored-Heretic-Q4_K_M.gguf` and `TinyJev-4B-Q4_K_M.gguf` preserved intact).
- **Remaining Part B Open Questions (`Q1` & `Q2`):** Turnkey TPU code + Jupyter notebooks are ready under `part_b_tpu/` to execute interactively on the user's 200h Google Colab TPUs.
