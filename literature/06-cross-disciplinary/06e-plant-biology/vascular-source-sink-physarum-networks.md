# Paper Card: Vascular Source-Sink & Physarum Networks (`P6-05`)

## 1. Metadata
- **Full Title:** Münch Pressure-Flow Source-Sink Allocation and *Physarum* Adaptive Conductance Graphs for KV Budgeting & Prefetch
- **Authors / Venue / Year:**
  - E. Münch — *Die Stoffbewegungen in der Pflanze*, Gustav Fischer, Jena (1930) (*Pressure-Flow Hypothesis*)
  - A. Tero, S. Takagi, T. Saigusa, K. Ito, D. P. Bebber, M. D. Fricker, K. Yumiki, R. Kobayashi, T. Nakagaki — *Science* 327(5964): 439–442 (2010) (*"Rules for Biologically Inspired Adaptive Network Design"*)
- **arXiv / Link:** DOI `10.1126/science.1177894` (Tero et al., 2010)
- **Official Code:** N/A (Plant Physiology & Biophysical Network Optimization)
- **Pillar:** `06e` (Cross-Disciplinary — Plant Biology)

## 2. Problem & Physical Bottleneck
Uniformly splitting the ~2.0 GB leftover VRAM page pool across all $L$ transformer layers ($M_{\text{VRAM}} / L \approx 70\text{ MB/layer}$) starves middle/deep retrieval layers with high cache-miss rates while leaving early or redundant layers over-provisioned; meanwhile, reactive on-demand PCIe page fetching still stalls if a page isn't prefetched before the layer executes.

## 3. Core Mechanism & Exact Equations / Tensor Shapes
1. **Münch Pressure-Flow Source-Sink VRAM Allocation (1930):** In vascular phloem, osmotic pressure gradients drive bulk sap flow $Q_\ell$ from sugar **sources** to high-demand **sinks** via Hagen-Poiseuille flow $Q_{ij} = \frac{\pi r_{ij}^4}{8\eta L_{ij}}(p_i - p_j)$. Model each transformer layer $\ell \in \{1..L\}$ as a sink with demand pressure $\Psi_\ell$ (EMA of PCIe page-miss rate $\mu_\ell$ and attention entropy drop):
   $$B_\ell(t) = B_{\min} + \left(B_{\text{VRAM}} - L \cdot B_{\min}\right) \frac{\Psi_\ell^\alpha}{\sum_{j=1}^L \Psi_j^\alpha}$$
   Reallocate physical VRAM page slots dynamically from low-demand source layers to high-miss sink layers inside a single unified PagedAttention pool!
2. ***Physarum polycephalum* Adaptive Co-Access Prefetch Graph (Tero et al. 2010):** Maintain directed transition conductance $D_{ij}$ between KV pages $i$ and $j$. When page $j$ is co-accessed or immediately follows page $i$ in attention with flux $Q_{ij}$, reinforce vein conductivity and decay unused paths:
   $$\frac{dD_{ij}}{dt} = f(|Q_{ij}|) - \gamma D_{ij}, \qquad f(q) = \frac{q^\mu}{1 + q^\mu}$$
   At decode step $t$, if page $i$ hits in VRAM, asynchronously prefetch top-$m$ neighbors $j = \arg\max_j D_{ij}$ over CUDA Stream 1 before Layer $\ell$ stalls!

## 4. Reported Gains & Hardware Tested On
- **Hardware:** *Physarum* slime-mold bio-network experiments benchmarked against the Tokyo rail network (Tero et al., 2010) & phloem translocation physics (not yet benchmarked on `dell-g5-15` LLM inference).
- **Headline Numbers:** Decentralized local conductance rules converge to near-optimal transport networks matching Tokyo rail efficiency, total length, and fault tolerance without global coordination.

## 5. Failure Modes & Limitations on `dell-g5-15` (4 GB `sm_61` + 14 GiB RAM)
- **Dense Graph Explosion:** At 100k tokens ($P=32 \implies 3,125$ pages/layer), a dense $3125 \times 3125$ conductance matrix per layer requires ~1.1 GB! Must restrict to a **bounded sparse out-degree** ($k_{\text{out}} \le 4$ neighbors/page in Host RAM → `< 3 MB` total across all layers).
- **Oscillatory Slot Thrashing:** Rapidly shifting $B_\ell$ between layers every token causes VRAM eviction churn; apply EMA smoothing and hysteresis ($\Delta B_\ell$ only adjusts every $32\text{–}64$ tokens).

## 6. Actionable Hypotheses for StrataKV
- **Borrow:** Dynamic cross-layer VRAM page budgeting (Münch source-sink) + bounded sparse *Physarum* page-transition prefetch graph layered onto the VRAM LRU cache.
- **Test Hypothesis (Milestone 2):** (a) Demand-weighted per-layer VRAM budgets $B_\ell$ reduce total PCIe page misses by >15% vs. uniform $B_{\text{VRAM}}/L$ at equal VRAM; (b) adding sparse *Physarum* 1-step neighbor prefetch improves VRAM cache hit rate and overlaps PCIe DMA better than pure temporal LRU.
- **Reject / Defer:** Storing dense $N_{\text{pages}} \times N_{\text{pages}}$ transition matrices.
