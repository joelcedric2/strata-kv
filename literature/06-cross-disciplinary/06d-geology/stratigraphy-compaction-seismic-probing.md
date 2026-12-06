# Paper Card: Stratigraphy, Compaction & Seismic Probing (`P6-04`)

## 1. Metadata
- **Full Title:** Sedimentary Stratigraphy, Athy Diagenetic Compaction, and Seismic Reflection Probing for Tiered KV Storage
- **Authors / Venue / Year:**
  - L. F. Athy — *AAPG Bulletin* 14(1): 1–24 (1930) (*"Density, Porosity, and Compaction of Sedimentary Rocks"*)
  - Classical Reflection Seismology — Acoustic Impedance & Normal-Incidence Reflection Coefficient ($RC$) Theory
- **arXiv / Link:** AAPG Bulletin (`10.1306/3D93289E-16B1-11D7-8645000102C1865D`)
- **Official Code:** N/A (Petroleum Geology & Exploration Geophysics)
- **Pillar:** `06d` (Cross-Disciplinary — Geology)

## 2. Problem & Physical Bottleneck
Uniformly compressing all 100k KV tokens to 2-bit hurts accuracy on recent/active tokens, while keeping all offloaded pages at 4-bit risks exceeding `11 GiB` usable Host RAM on larger models (e.g., Qwen2.5-7B/14B). Worse, fixed Top-$k$ paging pays full PCIe/NVMe I/O even when a query needs almost no deep history (or under-fetches when a deep needle spikes).

## 3. Core Mechanism & Exact Equations / Tensor Shapes
1. **Athy's Diagenetic Compaction Law (1930):** In sedimentary basins, rock porosity $\phi$ decays exponentially with burial depth $z$ under overburden pressure:
   $$\phi(z) = \phi_0 e^{-c z}$$
   Map burial depth $z = t_{\text{now}} - t_{\text{page}}$ (token age / recency stratum) to progressive KV bit-width compaction across StrataKV's 4 physical strata:
   $$b(z) = \begin{cases} 16\text{ bit (FP16 Surface, VRAM)} & 0 \le z < R \\ 4\text{ bit (INT4 Shallow Horizon, VRAM/Pinned RAM)} & R \le z < Z_1 \\ 2\text{ bit (INT2 Deep Horizon, Host RAM)} & Z_1 \le z < Z_2 \\ \text{Coarse RG / 1-bit + INT2 (NVMe Bedrock)} & z \ge Z_2 \end{cases}$$
2. **Seismic Reflection Metadata Probing:** Before drilling (paying ~8–9 ms PCIe or ~0.5–1.5 ms/MB NVMe read latency), fire a cheap VRAM "seismic wave" ($q_t$) across page descriptors `(min_K, max_K, \mu_K)`. Analogous to acoustic impedance $AI = \rho V_p$ and boundary reflection coefficient:
   $$RC_p(q_t) = \frac{S_{\text{upper}}(q_t, p) - \bar{S}_{\text{local}}(q_t)}{S_{\text{upper}}(q_t, p) + \bar{S}_{\text{local}}(q_t)}$$
   where $S_{\text{upper}}(q_t, p) = \sum_i \max(q_{t,i} m_i^{(p)}, q_{t,i} M_i^{(p)})$ (`Quest` bound) and $\bar{S}_{\text{local}}$ is the baseline local-window score. Only pages generating a strong positive reflection anomaly ($RC_p > \tau_{\text{seis}}$) trigger PCIe/NVMe extraction!

## 4. Reported Gains & Hardware Tested On
- **Hardware:** Subsurface basin core logs (Oklahoma shales, Athy 1930) & seismic reflection profiling (not yet benchmarked on `dell-g5-15` LLM workloads).
- **Headline Numbers:** Athy's exponential law fits hundreds of sedimentary cores across kilometer burial depths; seismic reflection detects localized thin anomalies (analogous to 1-page "needles") without physically drilling the entire basin.

## 5. Failure Modes & Limitations on `dell-g5-15` (4 GB `sm_61` + 14 GiB RAM)
- **Continuous Re-Quantization Thrash:** Re-compressing pages smoothly as $z$ increments by 1 token causes severe CPU write amplification. Compaction must trigger strictly at discrete horizon boundaries ($Z_1, Z_2$) on whole closed pages ($P=32$ or $128$).
- **NVMe Random-Read Penalty:** Toshiba NVMe (`~1.5–2.5 GB/s` sequential) collapses on small 4 KB random reads (`INT2` single page $\approx 1\text{–}4\text{ KB}$). Deep bedrock pages must be grouped into `64–256 KB` contiguous extents when spilled to NVMe.

## 6. Actionable Hypotheses for StrataKV
- **Borrow:** Depth-stratified progressive compaction (`FP16 → INT4 → INT2 → NVMe`) and **reflection-contrast dynamic-$k$ gating** ($RC_p > \tau_{\text{seis}}$) instead of rigid fixed-$k$ PCIe transfers.
- **Test Hypothesis (Milestone 1 & 2):** (a) Stratified `FP16(128) + INT4(16k) + INT2(84k)` matches pure `INT4(100k)` NIAH recall at ~55% of the RAM footprint; (b) adaptive seismic threshold $RC_p > \tau_{\text{seis}}$ cuts average PCIe pages transferred per decode step by >40% vs. fixed Top-$k$ with equal NIAH recall.
- **Reject / Defer:** Smooth per-token continuous re-quantization or sub-64 KB NVMe random reads.
