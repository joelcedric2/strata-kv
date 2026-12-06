# Cross-Disciplinary Hypotheses for StrataKV (Milestones 1–3)

> **Purpose:** Ranked, concrete, single-variable experimental hypotheses synthesized from [Pillar 06](../literature/06-cross-disciplinary/README.md) (`P6-01`–`P6-05`) for ablation on **`dell-g5-15`** (`GTX 1050 Ti 4 GB sm_61` without Triton, `PCIe Gen3 x16 ~12 GB/s`, `14 GiB RAM`, `256 GB NVMe`). Follows [METHODOLOGY_2026.md](../experiments/METHODOLOGY_2026.md): every variant changes one mechanism against a frozen control and must pass NIAH/Perplexity quality gates before counting as a speedup.

---

## Summary Ranking Matrix

| Rank | ID | Hypothesis | Source Card | Target Milestone | Primary Bottleneck Attacked |
|---|---|---|---|---|---|
| **1** | `H-CD1` | Water-Filling `{2,4}`-bit Heads + Athy Depth Stratification | `P6-01`, `P6-04` | **Milestone 1** | Host RAM capacity vs. 100k NIAH accuracy |
| **2** | `H-CD2` | FMM Monopole Far-Field + Boltzmann Entropy Head Routing | `P6-03` | **Milestone 2** | PCIe Gen3 bandwidth + Top-$k$ tail-mass loss |
| **3** | `H-CD3` | Seismic Reflection Contrast ($RC_p$) Dynamic-$k$ PCIe Gating | `P6-04` | **Milestone 2** | Wasted fixed-$k$ PCIe transfers on local steps |
| **4** | `H-CD4` | Münch Layer VRAM Budgeting + Sparse *Physarum* Prefetch | `P6-05` | **Milestone 2–3** | VRAM LRU miss rate & async PCIe overlap |
| **5** | `H-CD5` | Buzsáki Sharp-Wave Ripple Inter-Turn Idle Consolidation | `P6-02` | **Milestone 2–3** | Synchronous quantization / NVMe flush tail latency |

---

## Rank 1 (`H-CD1`) — Water-Filling `{2,4}`-Bit Heads + Athy Depth Stratification
- **Grounded In:** [P6-01](../literature/06-cross-disciplinary/06a-electrical-engineering/rate-distortion-compressed-sensing-wavelets.md) (Shannon Water-Filling $R_j = \frac{1}{2}\log_2(\sigma_j^2 / \lambda)$) & [P6-04](../literature/06-cross-disciplinary/06d-geology/stratigraphy-compaction-seismic-probing.md) (Athy Compaction $\phi(z) = \phi_0 e^{-c z}$).
- **Target Milestone:** **Milestone 1** (Paged + Asymmetric Quantized KV-Cache).
- **Hypothesis:** Under a fixed Host RAM budget at 100k context, combining **age-stratified precision** (`FP16[R=128] → INT4[16k shallow] → INT2[84k deep]`) with **per-head `{2,4}`-bit water-filling** (keeping high-variance KV heads at 4-bit and dropping flat heads to 2-bit) achieves `INT4`-grade 100k NIAH recall while cutting Host RAM footprint by `35%–45%`.
- **Single-Variable Ablation:**
  - *Control:* Uniform `KIVI-4bit` and uniform `KIVI-2bit` across all heads and context depths.
  - *Variant A:* Athy age-stratified `FP16 + INT4 + INT2` (uniform across heads).
  - *Variant B:* Water-filling `{2,4}`-bit per head at matched average bits/element (`~2.5–3.0 bits`).
- **Success Gate:** NIAH exact-match recall within `<= 1.5%` of uniform `KIVI-4bit` at `100k` tokens, using `<= 65%` of `KIVI-4bit` Host RAM, with zero `sm_61` custom Triton dependencies (reuses Milestone 1 vectorized PyTorch/CUDA `2-bit`/`4-bit` unpackers).

---

## Rank 2 (`H-CD2`) — FMM Monopole Far-Field + Boltzmann Entropy Head Routing
- **Grounded In:** [P6-03](../literature/06-cross-disciplinary/06c-physics/fast-multipole-rg-boltzmann-entropy.md) (Greengard–Rokhlin FMM & Boltzmann entropy $H_h = -\frac{1}{\ln N}\sum p_{h,i}\ln p_{h,i}$).
- **Target Milestone:** **Milestone 2** (Query-Aware Sparse Paging + Async PCIe Streaming).
- **Hypothesis:** Hard-dropping unselected KV pages hurts diffuse/aggregation heads, while streaming dense heads over PCIe wastes bus bandwidth. Keeping **0th-order FMM monopoles $(\mu_{K,c}, \mu_{V,c})$** permanently in VRAM (`~1.6 MB` at 100k tokens, $P=32$) and routing high-entropy heads ($H_h > \tau$, calibrated during prefill) purely to VRAM monopoles cuts PCIe bytes/step by `30%–50%` without sacrificing NIAH or summarization perplexity.
- **Single-Variable Ablation:**
  - *Control:* Standard `Quest` hard Top-$k$ (`k=64` pages/head/layer) over PCIe.
  - *Variant A:* `Quest` Top-$k$ near-field + VRAM FMM monopole far-field contribution for unselected pages.
  - *Variant B:* Variant A + static/prefill-calibrated entropy gate skipping PCIe fetches on high-$H_h$ heads.
- **Success Gate:** `>= 30%` reduction in PCIe DMA bytes/token and higher `tok/s` at `64k–100k` context on `dell-g5-15`, with Perplexity `<= +0.05` and NIAH recall `>=` Control.

---

## Rank 3 (`H-CD3`) — Seismic Reflection Contrast ($RC_p$) Dynamic-$k$ PCIe Gating
- **Grounded In:** [P6-04](../literature/06-cross-disciplinary/06d-geology/stratigraphy-compaction-seismic-probing.md) (Acoustic Impedance contrast $RC_p(q_t) = \frac{S_{\text{upper}}(q_t, p) - \bar{S}_{\text{local}}}{S_{\text{upper}}(q_t, p) + \bar{S}_{\text{local}}}$).
- **Target Milestone:** **Milestone 2** (Query-Aware Sparse Paging).
- **Hypothesis:** Most decode steps attend predominantly to the local window and sinks, yet fixed-$k$ paging transfers $k$ pages over PCIe every step. Gating PCIe page fetches on normalized reflection anomaly $RC_p(q_t) > \tau_{\text{seis}}$ (clamped to $[k_{\min}, k_{\max}]$) slashes average PCIe traffic by `> 40%` while still fetching up to $k_{\max}$ pages whenever a deep needle triggers high impedance contrast.
- **Single-Variable Ablation:**
  - *Control:* Fixed $k = 64$ pages/layer per decode step.
  - *Variant:* Dynamic $k(q_t) \in [4, 64]$ selected by $RC_p(q_t) > \tau_{\text{seis}}$ using already-resident VRAM `(min_K, max_K)` bounds.
- **Success Gate:** `>= 40%` lower mean PCIe bytes/token across 100k decode runs and `>= 1.25×` decode `tok/s` improvement, with `<= 1%` NIAH recall regression.

---

## Rank 4 (`H-CD4`) — Münch Layer VRAM Budgeting + Sparse *Physarum* Prefetch Graph
- **Grounded In:** [P6-05](../literature/06-cross-disciplinary/06e-plant-biology/vascular-source-sink-physarum-networks.md) (Münch allocation $B_\ell \propto \Psi_\ell^\alpha$ & Tero et al. *Physarum* ODE $\frac{dD_{ij}}{dt} = f(|Q_{ij}|) - \gamma D_{ij}$).
- **Target Milestone:** **Milestone 2 & Milestone 3** (Async Double-Buffered Streaming & Sparse-KV Self-Speculation).
- **Hypothesis:** Uniform per-layer VRAM budgets under-allocate high-miss retrieval layers, and reactive LRU fetches miss co-accessed page chains. Allocating global VRAM page slots proportionally to layer miss pressure $\Psi_\ell$ (updated every 64 tokens) plus a bounded sparse *Physarum* prefetch graph ($k_{\text{out}} \le 4$ edges/page, `< 3 MB` Host RAM) raises VRAM cache hit rate and overlaps Layer `i+1` DMA with Layer `i` compute (`T_PCIe <= T_compute`), including batched speculative verification in Milestone 3.
- **Single-Variable Ablation:**
  - *Control:* Uniform per-layer VRAM LRU cache (`B_VRAM / L` pages/layer).
  - *Variant A:* Münch demand-weighted $B_\ell$ from a unified global page pool.
  - *Variant B:* Münch $B_\ell$ + sparse *Physarum* 1-step neighbor prefetch on CUDA Stream 1.
- **Success Gate:** `>= 15%` reduction in synchronous PCIe cache misses and measurable increase in `% of Roofline GDDR5 BW` at `64k–100k` context.

---

## Rank 5 (`H-CD5`) — Buzsáki Sharp-Wave Ripple Inter-Turn Idle Consolidation
- **Grounded In:** [P6-02](../literature/06-cross-disciplinary/06b-biology-neuroscience/hippocampus-cls-replay-chunking.md) (CLS dual-tier memory + Buzsáki SPW-R offline replay).
- **Target Milestone:** **Milestone 2 & Milestone 3** (Multi-Turn 100k Interactive Serving).
- **Hypothesis:** Quantizing closed pages, recomputing `(min_K, max_K)` / FMM centroids, and spilling deep strata to NVMe (`nvme0n1`) synchronously during token generation causes CPU/PCIe tail-latency spikes on the 4-core i5-8300H. Deferring heavy compaction and NVMe flushing to an **inter-turn idle consolidation thread** (preempted immediately when the next user prompt arrives) eliminates decode TPOT jitter and reduces next-turn TTFT.
- **Single-Variable Ablation:**
  - *Control:* Synchronous inline quantization, centroid update, and NVMe flush whenever a page closes.
  - *Variant:* Append-only FP16 VRAM hippocampal buffer during turn generation + preemptible background SPW-R consolidation during inter-turn idle gaps (`t_idle >= 200 ms`).
- **Success Gate:** `>= 25%` reduction in p99 TPOT tail latency during multi-turn 100k dialogue simulation with zero CPU thread contention once active decode resumes.
