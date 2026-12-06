# Paper Card: Rate-Distortion, Compressed Sensing & Wavelets (`P6-01`)

## 1. Metadata
- **Full Title:** Rate-Distortion Water-Filling, Compressed Sensing, and Wavelet Multiresolution Analysis for KV Compression
- **Authors / Venue / Year:**
  - C. E. Shannon — *IRE National Convention Record* (1959) (*"Coding Theorems for a Discrete Source with a Fidelity Criterion"*)
  - E. J. Candès, J. Romberg, T. Tao — *IEEE Trans. Info. Theory* 52(2): 489–509 (2006); D. L. Donoho — *IEEE Trans. Info. Theory* 52(4): 1289–1306 (2006)
  - S. G. Mallat — *IEEE TPAMI* 11(7): 674–693 (1989)
- **arXiv / Link:** Shannon (1959); IEEE Xplore (`10.1109/TIT.2005.862083`, `10.1109/TIT.2006.871582`, `10.1109/34.192463`)
- **Official Code:** N/A (Foundational Electrical Engineering & Signal Processing Theory)
- **Pillar:** `06a` (Cross-Disciplinary — Electrical Engineering)

## 2. Problem & Physical Bottleneck
Uniform bit-width KV quantization wastes scarce 4 GB VRAM and 14 GiB RAM by assigning identical precision to low-variance, smooth KV heads and high-variance outlier heads, while transferring full $d_{\text{head}}=128$ vectors over PCIe Gen3 (`~12 GB/s`) saturates the bus at 100k context.

## 3. Core Mechanism & Exact Equations / Tensor Shapes
1. **Shannon Rate-Distortion Water-Filling:** Model each layer/head KV tensor $X_j$ as an independent Gaussian source with variance $\sigma_j^2$ under MSE distortion $D_j$ and total bit budget $B_{\text{tot}}$ across $M = L \cdot H_{kv}$ heads:
   $$R_j(D_j) = \frac{1}{2}\log_2\!\left(\frac{\sigma_j^2}{\min(\lambda, \sigma_j^2)}\right), \qquad D_j = \min(\lambda, \sigma_j^2), \qquad \sum_{j=1}^{M} R_j(D_j) \le B_{\text{tot}}$$
   Solve for water-level $\lambda$ so high-variance heads get 4-bit/FP16 while flat heads drop to 2-bit or coarse summaries.
2. **Compressed Sensing (RIP / Sketching):** Project Keys $K \in \mathbb{R}^{T \times d}$ via an incoherent measurement matrix $\Phi \in \mathbb{R}^{m \times d}$ ($m \ll d$) satisfying the Restricted Isometry Property ($\delta_s < \sqrt{2}-1$). Rather than solving iterative $\ell_1$ minimization at decode time, store compact $m$-dim sketches (or 1-bit $\text{sign}(\Phi K)$) in VRAM to estimate inner products $q^\top K$ before PCIe fetch.
3. **Mallat Wavelet Multiresolution (Haar DWT):** Recursively decompose a page of tokens $X^{(0)} \in \mathbb{R}^{P \times d}$ along the token axis into low-pass approximation $a_{j,k}$ and detail $d_{j,k}$:
   $$a_{j+1,k} = \frac{a_{j,2k} + a_{j,2k+1}}{\sqrt{2}}, \qquad d_{j+1,k} = \frac{a_{j,2k} - a_{j,2k+1}}{\sqrt{2}}$$
   Keep coarse scale $a_J$ in VRAM for fast far-field attention; keep detail coefficients $d_j$ quantized in RAM/NVMe for exact reconstruction only on Top-$k$ pages.

## 4. Reported Gains & Hardware Tested On
- **Hardware:** Foundational analytical proofs & signal-processing benchmarks (classical DSP / imaging; not yet benchmarked on `dell-g5-15` LLM KV caches).
- **Headline Numbers:** Shannon's theorem establishes the strict information-theoretic lower bound $R(D)$; Candès–Romberg–Tao & Donoho prove exact recovery of $s$-sparse signals from $m = O(s \log(d/s))$ measurements; Mallat's pyramid runs in $O(P \cdot d)$ linear time.

## 5. Failure Modes & Limitations on `dell-g5-15` (4 GB `sm_61` + 14 GiB RAM)
- **No Triton (`sm_61`):** Assigning arbitrary per-head bit-widths ($2, 3, 4, 8$) complicates CUDA bit-unpacking; must restrict water-filling to a small discrete palette (`{2, 4, 16}` bits).
- **Iterative $\ell_1$ recovery is too slow:** Convex basis pursuit takes milliseconds–seconds on CPU/Pascal GPU, violating single-digit ms TPOT; use CS strictly for linear/1-bit inner-product probing, not iterative decoding.
- **Wavelet boundary artifacts:** Haar transforms along tokens must align strictly to page size $P=2^J$ (e.g., $P=32$) so pages remain independently evictable.

## 6. Actionable Hypotheses for StrataKV
- **Borrow:** Water-filling heterogeneous bit allocation (`2-bit` vs. `4-bit`) across KV heads based on measured channel variance $\sigma_j^2$, and page-aligned Haar coarse approximations $a_J$ in VRAM.
- **Test Hypothesis (Milestone 1 & 2):** Under a fixed 1.5 GB RAM budget at 100k tokens on Qwen2.5-1.5B/3B, water-filling mixed `{2, 4}`-bit head allocation improves NIAH recall & PPL over uniform `KIVI-3bit` or `KIVI-2bit` at equal total bytes.
- **Reject / Defer:** Iterative $\ell_1$ compressed-sensing reconstruction during decode.
