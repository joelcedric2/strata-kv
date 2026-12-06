# Paper Card: Fast Multipole, RG & Attention Entropy (`P6-03`)

## 1. Metadata
- **Full Title:** Fast Multipole Expansions, Renormalization Group Coarse-Graining, and Boltzmann Entropy for Sublinear Attention
- **Authors / Venue / Year:**
  - L. Greengard & V. Rokhlin — *Journal of Computational Physics* 73(2): 325–348 (1987) (*"A Fast Algorithm for Particle Simulations"*)
  - K. G. Wilson — *Physical Review B* 4(9): 3174–3183 & 3184–3205 (1971) (*"Renormalization Group and Critical Phenomena"*)
  - J. W. Gibbs (1902) / C. E. Shannon (1948) — Statistical Mechanics & Softmax Information Entropy
- **arXiv / Link:** DOI `10.1016/0021-9991(87)90140-9`; `10.1103/PhysRevB.4.3174`
- **Official Code:** N/A (Computational & Statistical Physics)
- **Pillar:** `06c` (Cross-Disciplinary — Physics)

## 2. Problem & Physical Bottleneck
Pure Top-$k$ sparse paging (`Quest`) drops long-tail mass from unselected pages (hurting aggregation/summarization heads), while dense attention scales as $O(N)$ bytes over PCIe Gen3 (`~12 GB/s`), making 100k-token reads physically impossible per decode step on 4 GB VRAM.

## 3. Core Mechanism & Exact Equations / Tensor Shapes
1. **Fast Multipole Method (FMM, Greengard & Rokhlin 1987):** Partition all $N$ KV tokens into a hierarchical tree of pages at levels $\ell = 0 \dots \log_2(N/P)$. For query $q_t \in \mathbb{R}^d$, evaluate **near-field** pages (local window + high-score pages) at exact token granularity, and approximate all **far-field** clusters $c$ via 0th-order (monopole centroid) + 1st-order (dipole covariance) moments stored permanently in VRAM:
   $$\mu_{K,c} = \frac{1}{|c|}\sum_{j \in c} K_j, \quad \mu_{V,c} = \frac{1}{|c|}\sum_{j \in c} V_j, \quad \Sigma_{KV,c} = \frac{1}{|c|}\sum_{j \in c} (K_j - \mu_{K,c})^\top (V_j - \mu_{V,c})$$
   $$\text{Attn}_{\text{far}}(q_t, c) \approx \tilde{\alpha}_c \left(\mu_{V,c} + \frac{q_t}{\sqrt{d}} \Sigma_{KV,c}\right)$$
   giving $O(\log N)$ VRAM work with zero far-field PCIe traffic!
2. **Wilson Renormalization Group (RG, 1971):** Iteratively coarse-grain $b$ adjacent KV pages via decimation operator $\mathcal{R}_b$: $K^{(\ell+1)} = \mathcal{R}_b(K^{(\ell)})$, preserving long-wavelength semantics while cutting storage $b^\ell\times$ at deeper tree levels.
3. **Boltzmann/Shannon Attention Entropy Routing:** Treating attention weights $p_{h,i} = \text{softmax}(q_h^\top K_i / \sqrt{d})$ as a Boltzmann distribution at $\beta = 1/\sqrt{d}$, measure normalized head entropy:
   $$H_h = -\frac{1}{\ln N}\sum_{i=1}^{N} p_{h,i} \ln p_{h,i} \in [0, 1]$$
   Heads with low $H_h$ (peaked retrieval heads) trigger Top-$k$ PCIe page fetches; heads with high $H_h$ (diffuse/averaging heads) evaluate purely on VRAM FMM monopole/RG summaries!

## 4. Reported Gains & Hardware Tested On
- **Hardware:** Classical $N$-body Coulombic/gravitational solvers & lattice critical-phenomena simulations (not yet benchmarked on `dell-g5-15` LLM inference).
- **Headline Numbers:** FMM reduces exact $O(N^2)$ pairwise field evaluation to $O(N)$ (and $O(\log N)$ per probe point) to arbitrary machine precision $\epsilon$; RG yields scale-invariant macroscopic observables across orders of magnitude.

## 5. Failure Modes & Limitations on `dell-g5-15` (4 GB `sm_61` + 14 GiB RAM)
- **Dipole Matrix Memory Cost:** Storing full $\Sigma_{KV,c} \in \mathbb{R}^{d \times d}$ (`128 × 128 × 2 B = 32 KB`) per page equals the size of a full FP16 page (`P=64`), defeating VRAM savings! On 4 GB VRAM, use **0th-order monopole $(\mu_{K,c}, \mu_{V,c})$ + diagonal variance** (`2 × 128 × 2 B = 512 B/page`, i.e., **1.6 MB total at 100k tokens, $P=32$**).
- **Runtime Entropy Overhead:** Computing exact $H_h$ over 100k tokens requires reading all 100k keys. Instead, profile $H_h$ offline/during prefill to assign static or periodic head classes.

## 6. Actionable Hypotheses for StrataKV
- **Borrow:** Monopole-level FMM far-field attention contribution (instead of hard-zeroing unselected Quest pages) + Boltzmann entropy $H_h$ classification of sparse vs. dense KV heads.
- **Test Hypothesis (Milestone 2):** Replacing hard Top-$k$ truncation with `Near-Field Exact (PCIe Top-k) + Far-Field FMM Monopole (VRAM)` AND skipping PCIe fetches on high-entropy ($H_h > \tau$) heads cuts PCIe bytes by 30%–50% while improving LongBench summarization/NIAH scores.
- **Reject / Defer:** Storing dense $d \times d$ dipole tensors $\Sigma_{KV,c}$ per page in VRAM.
