# Paper Card: TriForce & MagicDec (`P4-03`)

## 1. Metadata
- **Full Title:** TriForce: Lossless Acceleration of Long Sequence Generation with Hierarchical Speculative Decoding / MagicDec: Breaking the Latency-Throughput Tradeoff for Long Context Generation
- **Authors / Venue / Year:** Hanshi Sun, Zhuoming Chen, Xinyu Yang, Yuandong Tian, Beidi Chen (CMU / Meta) — COLM 2024 (TriForce); Ranajoy Sadhukhan et al. — ICLR 2025 (MagicDec)
- **arXiv / Link:** https://arxiv.org/abs/2404.11912 (TriForce) / https://arxiv.org/abs/2408.11049 (MagicDec)
- **Official Code:** https://github.com/Infini-AI-Lab/TriForce & https://github.com/Infini-AI-Lab/MagicDec
- **Pillar:** `04` (Speculative & Consumer Systems)

## 2. Problem & Physical Bottleneck
At 100k context, standard autoregressive decode must fetch KV pages (over GDDR5 or PCIe!) **once for every single generated token**. Traditional speculative decoding needs a separate draft model (wasting precious 4 GB VRAM) *and* the draft model still suffers from a huge 100k KV-cache!

## 3. Core Mechanism & Exact Equations / Tensor Shapes
**Sparse-KV Self-Speculative Decoding (Mathematically Lossless!):**
1. **Ultra-Fast Draft Step (VRAM-Only Sparse KV):**
   - Use the **exact same target model weights** (zero extra draft model weights needed in VRAM!) paired with only a **tiny VRAM-resident sparse KV budget** (e.g., Attention Sinks + Local Window + top ~2%–5% cached pages already hot in VRAM).
   - Draft $\gamma$ candidate tokens ($t+1, \dots, t+\gamma$) rapidly with **zero PCIe traffic**.
2. **Parallel Verification Step (Amortized Tiered KV):**
   - Run **1 parallel forward pass** over all $\gamma$ draft tokens against the full/Quest-selected KV-cache (streaming missing pages from Host RAM once for the whole group of $\gamma$ tokens!).
   - Standard **speculative rejection sampling** accepts all matching tokens (plus 1 bonus token) → **exact same output distribution as full-KV decoding!**
3. **Why PCIe & Bandwidth Cost Drops $\sim\alpha\times$:**
   - If average acceptance length is $\tau \approx 3\text{–}4$ tokens per verification step, the amortized PCIe KV-streaming cost per accepted token drops by **$\tau\times$**!

## 4. Reported Gains & Hardware Tested On
- **Hardware:** A100, dual RTX 4090 offloading setups, 8× A100 (MagicDec).
- **Headline Numbers:**
  - **TriForce:** Up to **`2.31×` speedup** on Llama2-7B-128K (1× A100), and **`4.86×` faster** than DeepSpeed-Zero-Offload on memory-constrained RTX 4090 offloading (`0.108 s/token`).
  - **MagicDec:** Up to **`2.51×` speedup** on Llama-3.1-8B across large batches (32–256), proving sparse-KV drafting breaks even high-throughput bottlenecks.

## 5. Failure Modes & Limitations on `dell-g5-15` (4 GB `sm_61` + 14 GiB RAM)
- Acceptance rate $\tau$ drops if the VRAM-only sparse draft cache misses a critical retrieval token (e.g., during exact copy-pasting from page 40); however, verification immediately catches & fixes it losslessly, only falling back to $\tau \approx 1$.
- On GTX 1050 Ti (no Tensor Cores), verifying $\gamma$ tokens simultaneously takes slightly more compute than $\gamma=1$, so optimal $\gamma$ (likely $\gamma = 3\text{–}5$) must be measured empirically.

## 6. Actionable Hypotheses for StrataKV
- **Borrow:** **Self-Speculative Sparse-KV Drafting + Parallel Verification**—the cleanest possible synergy between Milestone 2 (RAM↔VRAM tiered KV) and Milestone 3 (2–3× typing speedup)!
- **Test Hypothesis (Milestone 3):** At 64k–100k context on `dell-g5-15`, drafting $\gamma=4$ tokens using only our **VRAM-resident LRU + Sinks + Local Window** and verifying against **Quest Top-$k$ quantized pages in Host RAM** increases end-to-end `tok/s` by **$\ge 1.8\times\text{–}2.5\times$** with **0 extra model weights** and **0% quality loss**.
- **Reject / Defer:** Loading a separate second draft LLM into 4 GB VRAM.
