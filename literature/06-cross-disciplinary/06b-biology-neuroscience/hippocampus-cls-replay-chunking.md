# Paper Card: Hippocampal CLS, Replay & Chunking (`P6-02`)

## 1. Metadata
- **Full Title:** Complementary Learning Systems, Sharp-Wave Ripple Replay, and Working-Memory Chunking for Dual-Tier KV Memory
- **Authors / Venue / Year:**
  - J. L. McClelland, B. L. McNaughton, R. C. O'Reilly — *Psychological Review* 102(3): 419–457 (1995)
  - G. Buzsáki — *Hippocampus* 25(10): 1073–1188 (2015) (*"Hippocampal Sharp Wave-Ripple: A Cognitive Biomarker for Episodic Memory and Planning"*)
  - G. A. Miller — *Psychological Review* 63(2): 81–97 (1956); A. Baddeley — *Trends in Cognitive Sciences* 4(11): 417–423 (2000)
- **arXiv / Link:** DOI `10.1037/0033-295X.102.3.419`; `10.1002/hipo.22488`; `10.1016/S1364-6613(00)01538-2`
- **Official Code:** N/A (Cognitive & Systems Neuroscience)
- **Pillar:** `06b` (Cross-Disciplinary — Biology & Neuroscience)

## 2. Problem & Physical Bottleneck
Interactive long-horizon chat and agent sessions stall when quantization, centroid indexing, or NVMe flushing run synchronously on the critical decode path, or when newly generated tokens overwrite/evict older long-term context ("catastrophic forgetting" in fixed-size KV buffers).

## 3. Core Mechanism & Exact Equations / Tensor Shapes
1. **Complementary Learning Systems (CLS, McClelland et al. 1995):** Split memory into two coupled stores with distinct learning rates $\eta_{\text{fast}} \gg \eta_{\text{slow}}$:
   - **Hippocampus (Fast VRAM Episodic Index, $\le 1.0\text{ GB}$):** Stores high-precision recent residual tokens ($R = 32\text{–}128$, FP16), attention sinks ($S = 4\text{–}16$), and sparse page descriptors $\mathcal{I}_p \in \mathbb{R}^{2 \times H_{kv} \times d}$ for rapid zero-interference capture.
   - **Neocortex (Slow RAM/NVMe Bulk, $10\text{–}14\text{ GB}$):** Stores compressed (`INT4`/`INT2`) structured pages across $100\text{k}$ tokens without overwriting past turns.
2. **Sharp-Wave Ripple Idle Consolidation (Buzsáki 2015):** During quiet immobility / non-REM sleep (mapped to **inter-turn user idle time** $t_{\text{idle}} = t_{\text{next\_prompt}} - t_{\text{eos}}$), CA3–CA1 ripples replay recent episodes at compressed timescales to consolidate them into neocortex:
   $$\text{Work}_{\text{idle}}(t_{\text{idle}}) = \text{Quantize}(R_{\text{FP16}} \to \text{INT4/2}) + \text{UpdateCentroids}(\mathcal{I}_p) + \text{AsyncFlush}(\text{RAM} \to \text{NVMe})$$
   Keeping heavy CPU quantization and NVMe writes off the decode critical path hides latency completely between user messages.
3. **Working-Memory Chunking (Miller 1956; Baddeley 2000):** Active attentional capacity is bounded to $C_{\text{WM}} \approx 7 \pm 2$ integrated **chunks** in Baddeley's **episodic buffer**. Map this to a fixed VRAM slot budget holding $C_{\text{WM}}$ active macro-pages ($P_{\text{chunk}} = 32\text{–}64$ tokens/chunk, total active tokens $C_{\text{WM}} \cdot P_{\text{chunk}} \ll N$) coordinated by a lightweight GPU executive router.

## 4. Reported Gains & Hardware Tested On
- **Hardware:** Mammalian hippocampus–neocortex neurophysiology & human working-memory experiments (not yet benchmarked on `dell-g5-15`).
- **Headline Numbers:** SPW-Rs achieve **10×–20× temporal compression** during offline replay (150–200 Hz bursts); Miller/Baddeley show chunking expands effective working memory from ~7 raw items to $7 \times P_{\text{chunk}}$ tokens without increasing active slot count.

## 5. Failure Modes & Limitations on `dell-g5-15` (4 GB `sm_61` + 14 GiB RAM)
- **CPU Thread Contention:** If background SPW-R consolidation runs on the i5-8300H (4C/8T) concurrently with active decode or prefill, it competes for Host RAM bandwidth (`~20–30 GB/s`) and PCIe DMA. Must pause immediately when a new prompt arrives.
- **Cold Single-Shot Prompts:** In single-turn 100k prefill (no inter-turn idle pause), consolidation cannot wait for user idle time and must fall back to streaming page-close quantization.

## 6. Actionable Hypotheses for StrataKV
- **Borrow:** Explicit **idle-time consolidation daemon** ("sleep replay" between multi-turn prompts) that compacts FP16 residual buffers, refines page cluster summaries, and pre-stages predicted pages into pinned RAM/VRAM.
- **Test Hypothesis (Milestone 2 & 3):** In multi-turn 100k agent/chat benchmarks on Dell, offloading quantization/indexing/NVMe compaction to inter-turn idle windows reduces active decode TPOT jitter and next-turn TTFT vs. synchronous page-close compaction.
- **Reject / Defer:** Modifying model weights online (LoRA/TTT consolidation) during idle time on 4 GB VRAM.
