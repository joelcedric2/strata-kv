# StrataKV Explained Simply & What Is Genuinely Novel

> **Who this is for:** Anyone brand-new to AI inference systems who wants to understand **what StrataKV actually does** in everyday language — alongside a **strictly honest, zero-hype technical record** of what is adapted from published research versus what is genuinely original engineering.

---

## Part 1 — The Whole Project in Plain English

Imagine you are taking an open-book exam at a tiny school desk:

1. **Your tiny desk = GPU VRAM (`4 GB` on the Dell GTX 1050 Ti)**
   - Whatever is on the desk can be read **super fast** (`~100 GB/s`), so you want everything you are actively using right here.
   - Problem: your desk is tiny (`4 GB`). It cannot hold big textbooks or giant stacks of notes.
2. **The big bookshelf next to your desk = System RAM (`14.8 GB` on your Dell laptop)**
   - Much bigger than the desk, so it can hold lots of textbooks and notes.
   - Problem: reaching over to grab books off the shelf (**the PCIe cable**, `12.6 GB/s`) is **~8× slower** than reading off the desk (`100 GB/s`). If you walk back and forth to the bookshelf for every single word you write, you crawl.
3. **The backpack on the floor = NVMe SSD (`~1.4 GB/s`)**
   - Huge storage, but `~72×` slower than your desk — too slow for reading word-by-word unless you only use a small part of it.
4. **The AI's Brain ("Model Weights") = The Reference Textbooks**
   - A `1.5B` AI is a small pocket handbook (`~2.9 GB`).
   - A `7B` AI is a thick encyclopedia (`~3.8 GB` compressed to 4-bit).
   - A `14B` AI is a two-volume encyclopedia (`~7.5 GB` compressed) — **bigger than the entire `4 GB` desk before you even read a single word!**
5. **The AI's Memory of Your Conversation ("KV Cache") = Your Scratchpad Notes**
   - Every word you paste into the AI (`context length`), the AI writes summary notes so it does not have to re-read the prompt from scratch on every new word it replies with.
   - At **`100,000` tokens** (roughly a whole novel or big codebase), those scratchpad notes alone swell to **~2.7 GB (for `1.5B`)**, **~5.7 GB (for `7B`)**, and **~19.7 GB (for `14B`)**.

### Why Standard AI Software Crashes on Your Laptop (`EXP-000`, `EXP-006a`, `EXP-007a`, `EXP-008a`)
Normally, standard AI frameworks (PyTorch / Hugging Face) try to dump **all the textbooks + all the scratchpad notes + huge temporary scrap paper** onto your tiny `4 GB` desk at once:
- `Qwen2.5-1.5B` crashes at **`4,041` tokens** (not even 10 pages!).
- `Qwen2.5-3B` (4-bit) crashes at **`4,041` tokens**.
- `Qwen2.5-7B` (4-bit) crashes at **`0` tokens** (won't even load), and Hugging Face's built-in CPU offloader crashes at **`2,046` tokens**.
- `Qwen2.5-14B` crashes at **`0` tokens**, and Hugging Face's auto offloader gets killed by Linux at **75% load** before opening!

### What StrataKV Built (Step by Step)
Instead of crashing, StrataKV turns your `4 GB` desk + `14.8 GB` bookshelf into a coordinated **memory hierarchy ("strata")**:

1. **Clean Up the Scrap Paper (`EXP-001` — Chunked Prefill + Last-Token Logits):**
   - Instead of reading a whole book in one giant breath (which blows up temporary scrap paper at `4k`), StrataKV reads **512 words at a time** and throws away intermediate scrap paper after each chunk.
   - Result: Immediately jumped `4k → 8k` (`-634 MiB` VRAM wasted).

2. **Move Old Notes to the Bookshelf + Compress Them (`EXP-002` — Paged Offloading + `KIVI-4bit`):**
   - Keep only the **beginning summary (`16` sink tokens)** + **most recent `128–512` words** on your `4 GB` desk. Put older pages of notes on the **`14.8 GB` bookshelf (System RAM)** in neat **32-token binders ("pages")**.
   - Shrink each binder **`3.2×`** using **4-bit asymmetric quantization (`KIVI-4bit`)** — and verify experimentally that shrinking further to **2-bit** breaks accuracy (`3/5` NIAH failures & **`47.5×` worse KL divergence** on real text in `EXP-009`), locking a strict **`>= 4-bit` quality floor**.
   - Result: **`100,006` tokens works** (`EXP-002`), but reading every single binder from the bookshelf for every generated word is slow (`1.07 tok/s` — `~1 second per word`).

3. **Only Grab the Binders That Matter + Keep Hot Ones on the Desk (`EXP-003` & `EXP-004` — `Quest` + `InfLLM` VRAM LRU):**
   - Put a **1-line index card (`min` and `max` key summary)** for every binder right on the tiny `4 GB` desk.
   - When the AI writes the next word, it checks the index cards first (**`Quest`**) and only reaches to the bookshelf for the **Top-64 most relevant binders** (`2,048` words instead of all `100,000`!), keeping recently grabbed binders cached on the desk (**VRAM LRU**) in case the next word needs the same pages.
   - Result (`EXP-003`–`EXP-005`): Cut bookshelf PCIe trips by **`136×–198×`**. Once thermally cooled (`EXP-005`), `1.5B` generated **`12.40 tok/s` at `100,006` tokens** — **matching standard `2k` speed (`12.43 tok/s`) at `50×` the context length**! And **`TriForce`** self-speculative decoding drafted 3–4 words from desk-only notes and checked them together in 1 bookshelf trip (**`1.99×` lossless speedup**).

4. **Two-Slot Relay for Giant Brains (`EXP-007` & `EXP-008` — `StrataWeightStreamer` for `7B` and `14B`):**
   - When the textbooks themselves (`7B` = `3.5 GB` decoder layers, `14B` = `6.9 GB` decoder layers) won't fit on the `4 GB` desk alongside the notes:
     - Keep as many layers as fit permanently on the desk (`18/28` for `7B`, `12/48` for `14B`), keep the word-lookup dictionary (`embed_tokens`) in Host RAM (`0 MiB` VRAM), and keep two small **staging trays (`Slot A`, `Slot B`)** on the desk.
     - While the GPU calculates Layer `i`, a second background **CUDA copy lane** carries Layer `i+1`'s compressed weights from System RAM into the spare tray (`Slot B`) at `12.6 GB/s` (**bit-exact `max_diff = 0.0`**).
   - Result: **`Qwen2.5-7B` ran `100,006` tokens at `3.19 GiB` VRAM and `3.95 tok/s` (`18/18` NIAH pass)**; **`Qwen2.5-14B` ran `65,552` tokens at `3.14 GiB` VRAM and `1.28 tok/s` (`15/15` NIAH pass)**.

5. **Checked Real Writing Quality, Not Just Passkeys (`EXP-009` — Perplexity & 4-Needle):**
   - On `Qwen2.5-3B`, `KIVI-4bit` kept **`97.3%` exact top-1 word agreement** with uncompressed FP16 notes on `WikiText-2` (`KL = 0.0015`), and all sparse policies found **`4/4` hidden passkeys** across `31,318` tokens (`9.21 tok/s` for `Quest`).

6. **Prepared the Bridge to Cloud TPUs (`part_b_tpu/`):**
   - Built turnkey notebooks + a custom **JAX + Pallas TPU kernel** (`HBM ↔ VMEM` tiling + on-chip 4-bit unpacking) so you can run `7B`/`14B` summarization & XProf benchmarks on your 200h Google Colab TPUs.

---

## Part 2 — Detailed Record: What Is Novel vs. What Is NOT Novel

In ML Systems engineering, credibility comes from knowing **exactly** where you stand on top of existing research and **never claiming someone else's algorithm as your own**.

### Section A — What Is NOT Novel (Existing Building Blocks We Adapted)
| Component | Original Source | What StrataKV Used It For |
|---|---|---|
| Fixed-size KV blocks & page tables | **`vLLM` (Kwon et al., SOSP '23)** | Non-contiguous block allocation across GPU VRAM & Host RAM. |
| Asymmetric per-channel K / per-token V 4-bit quant | **`KIVI` (Liu et al., ICML '24)** | `3.20×` Host-RAM KV compression without losing needle recall or PPL. |
| Per-page `(min_K, max_K)` upper-bound page selection | **`Quest` (Tang et al., ICML '24)** | Selecting Top-64 KV pages in VRAM before fetching across PCIe. |
| VRAM LRU block cache for temporal locality | **`InfLLM` (Xiao et al., NeurIPS '24)** | Eliminating redundant PCIe page transfers across adjacent tokens. |
| Sparse-KV self-speculative decoding | **`TriForce` (Sun et al., COLM '24)** | Drafting `γ=3–4` tokens using VRAM-only KV and verifying losslessly. |
| NF4 weight quantization & double-buffered offload | **`bitsandbytes` / `AirLLM` / `FlexGen`** | 4-bit weight compression & streaming overflow decoder layers. |
| Conceptual framing (`Münch`, `Physarum`, `FMM`, `Seismic`) | **Cross-disciplinary physics/bio inspirations** | Heuristics mapped onto LRU budgets, prefetching, and far-field summaries. |

*(Honest self-critique from our own benchmarks: standard **`Quest` + `VRAM LRU`** (`12.40 tok/s` on `1.5B @ 100k`; `9.21 tok/s` on `3B` 4-Needle) matched or outperformed `H-CD3` Seismic and `H-CD4` Münch+Physarum heuristics in most `1.5B/3B/7B` throughput runs, while `H-CD1` `~3`-bit compression and `kivi_2bit` failed quality gates.)*

---

### Section B — What IS Genuinely Novel / Distinctive Original Systems Engineering

While the building blocks above exist individually in papers (almost always tested on `24–80 GB` A100/H100/RTX 4090 GPUs where weights fit in VRAM and Triton kernels run natively), **StrataKV contributes six distinct, rigorously measured engineering discoveries and integrations**:

#### 1. First-of-Its-Kind Unified Dense Weight + Sparse `100k` KV Streaming Inside `4 GB` Legacy Pascal (`sm_61`) VRAM
- **Why this is hard & distinct:** Unlike **`Colibrì`** or **`KTransformers`** (which offload **MoE models** where only `~10–25%` of weights activate per token) or **`AirLLM`** (which streams weights synchronously at short context), StrataKV handles **100% dense Transformers** (`Qwen2.5-7B` and `14B`) *simultaneously* with `64k–100k` offloaded KV inside `4,031.9 MiB` VRAM **without Triton and without Tensor Cores**.
- **Measured Proof (`EXP-006`–`EXP-008`):** `Qwen2.5-3B @ 100k` (`2.39 GiB` VRAM, `8.79 tok/s`), `Qwen2.5-7B @ 100k` (`3.19 GiB` VRAM, `3.95 tok/s`, `18/18` NIAH — vs HF `accelerate` OOMing at `2k`), and `Qwen2.5-14B @ 65.5k` (`3.14 GiB` VRAM, `1.28 tok/s`, `15/15` NIAH — vs HF `accelerate` killed at 75% load).

#### 2. Asymmetric Pinned-Weight / Pageable-KV Memory Architecture (`14B` Host-RAM Cliff Solution)
- **Discovery (`EXP-008`):** Standard offloading wisdom ("pin everything in Host RAM") **crashes Linux** when scaled to `14B` on a `14.82 GiB` host (`4.73 GiB` offloaded weights + `3.8–5.8 GiB` KV = `8.5–10.5 GiB` non-swappable `mlock`ed RAM).
- **Original System Design:** We decouple weight and KV pinning cleanly: keep **overflow NF4 weights `pin_memory=True`** (transferred every single token: `4,954.5 MB/tok`), set **`pin_kv_memory=False`** on `HostQuantSlab` (sparse Quest+LRU only reads `129.6–143.6 MB/tok` of KV, so pageable KV costs negligible PCIe slowdown while eliminating gigabytes of `mlock` pressure), switch `14B` to **`page_size=64`** (halving 48L×8H Quest VRAM metadata), cap `HostQuantSlab` growth at **`+256` pages** (saving `1.6+ GiB` wasted host RAM), and add row-by-row `_safe_lm_head_forward` fallback (avoiding `1.45 GiB` dequantized `lm_head` spikes).
- **Exact Boundary Mapped:** Proved empirically that `14B @ 100k` is bounded strictly by Host RAM (`13.7 GiB RAM + 3.7 GiB swap` OOM), while `4 GB` GPU VRAM stayed comfortably below `3.2 GiB`.

#### 3. Discovery & Mitigation of Pascal `sm_61` Attention Hardware Traps (`patch_qwen2_tiled_sdpa`)
- **Discovery:** Empirically caught four subtle failure modes on Pascal (`sm_61`): (1) `SDPBackend.FLASH_ATTENTION` unsupported, (2) FP16 `efficient_attention` executing at **1/64th speed** on Pascal CUDA cores, (3) `enable_gqa=True` rejected by `EFFICIENT_ATTENTION` + HF `repeat_kv(k, 6)` blowing up 100k VRAM (`614 MB/layer`), and (4) CUTLASS `tile_bias` segfaulting (`misaligned address`) whenever `tile_len % 4 != 0`.
- **Engineering Fix:** Built `patch_qwen2_tiled_sdpa` (tiled FP32 `EFFICIENT_ATTENTION` with mod-4 padding for prefill + pre-scaled FP16-input GQA GEMV for decode), yielding `5.5×–22.1×` faster attention without expanding KV heads in VRAM.

#### 4. Empirical `H-CD2` Fast Multipole Far-Field Validation on Natural Language Modeling (`EXP-009a`)
- **Finding:** Hard `Quest` Top-`k` (`k=64`) is great at finding sharp passkeys (`4/4` NIAH), but discards `98%` of background tokens. In `EXP-009a` (`WikiText-2`, `Qwen2.5-3B @ 8k`), keeping compressed **far-field page-centroid monopoles (`H-CD2`)** cut KL divergence vs `FP16` by **`8.9%`** (`0.006792 → 0.006187`, `ΔPPL = +0.0008`) relative to hard `Quest` at `0.420 MB/tok` H2D while keeping `4/4` multi-needle recall.

#### 5. Quantifying Laptop Thermal Soak & Establishing Reproducible Cooldown Telemetry (`EXP-005`)
- **Finding:** Continuous 16-minute `100k` prefills soak a laptop GPU to `~81°C` (`SW Power Capping`), throttling post-prefill decode **`2.7×`** (`215–235 ms/tok`) and hiding code optimizations behind thermal noise. Enforcing a `120s` thermal cooldown (`51–58°C`, `1721 MHz`) recovered true unthrottled `100k` decode throughput (**`12.400 tok/s` / `80.642 ms/tok`**) matching `EXP-000` `2k` speed.

#### 6. Honest Boundary Mapping (Negative Results Logged Transparently)
- Logged exact failures alongside wins: `kivi_2bit` (`2/5` NIAH, **`47.5×` worse KL**), `h_cd1_stratified` (`~3-bit` failing `32k` digit recall), `h_cd4` *Physarum* prefetch increasing prose H2D (`0.42 → 7.18 MB/tok`) on `3B`, and the physical `14B @ 100k` Host-RAM OOM cliff (`14.82 GiB + 4 GiB` swap).

---

## Part 3 — Honest Comparison & Known Limitations

- **vs. `vLLM` / `SGLang`:** Datacenter engines win at multi-user batching on modern GPUs (`24–80 GB` A100/H100), but Triton/FlashAttention doesn't even run on `sm_61` and assumes weights + KV fit in GPU memory.
- **vs. `llama.cpp`:** Native C++ CUDA GGUF kernels in `llama.cpp` have much faster prefill (`TTFT`) and lower Python overhead; however, `llama.cpp` scans the full offloaded KV history (`O(N)`) on CPU/GPU at decode, whereas StrataKV brings `Quest + VRAM LRU` sparse `O(k)` paging + `KIVI-4bit` into native PyTorch/HuggingFace.
- **vs. `Colibrì` / `KTransformers`:** Those optimize **MoE** sparsity (`~10–25%` weights active/token); StrataKV optimizes **100% dense** weights (`7B`/`14B`) + `100k` sparse KV simultaneously.
- **Main Limitations:** (1) Prefill (`TTFT`) on a 4 GB `sm_61` laptop without Tensor Cores is still minutes-long for `32k–100k` (StrataKV solves the **memory wall & decode wall**, not prefill FLOPs); (2) single-batch (`B=1`) PyTorch hooks instead of fused C++/CUDA kernels (`17.9%` overhead measured in `EXP-005`); (3) Part B Colab TPU notebooks (`part_b_tpu/`) are unit-tested locally and ready to run on your Google Colab TPU account.
