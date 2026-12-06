# 2026 ML Systems & AI Engineering Methodology

You asked whether physics-style experimentation is the right way to do Computer Science / AI Systems in 2026.

**Short answer:** The *scientific core* from physics (first-principles math, controlled single-variable ablations, strict lab logs) is **100% still the gold standard**—in fact, it's rarer and more valuable now because AI makes generating plausible-looking broken code effortless.

However, top ML Systems teams in 2026 adapt the physics loop in **three crucial ways** tailored to AI + coding agents:

---

## 1. Eval-Driven First (Build the Measuring Instrument Before the Engine)
In physics, you calibrate the spectrometer before running experiments. In 2026 AI engineering, **never let an AI agent optimize code until a frozen, automated evaluation harness exists**:
- **Metrics we lock down in Experiment 0:**
  1. **Peak VRAM & Host RAM (MiB)** across context lengths (`2k → 100k`).
  2. **TTFT (Time-to-First-Token)** and **TPOT (Time-per-Output-Token / tok/s)**, plus **% of Roofline Hardware Bandwidth**.
  3. **Correctness Gate:** Max logit/token diff (for lossless changes) + **Perplexity** + **Needle-in-a-Haystack (NIAH) recall at 100k** (for lossy quantization/sparse paging).
- **Why this matters in 2026:** AI agents can easily make code "faster" by accidentally corrupting attention masks or dropping tokens. A frozen eval harness catches silent accuracy regressions immediately.

## 2. Just-in-Time Literature Distillation (No Reading Paralysis)
In traditional academia, people spend 2 months reading 40 papers before running one script. In 2026 ML Systems:
- Pick **1–3 directly relevant papers** for the *current* bottleneck.
- Distill each into a **1-page Paper Card** (`literature/PAPER_CARD_TEMPLATE.md`) focusing only on: *the physical bottleneck, exact tensor shapes/equations, failure modes on 4 GB `sm_61` + 14 GiB RAM, and testable hypotheses*.
- Promote the sharpest equations/rules into `knowledge/DISTILLED_PRINCIPLES.md`.
- **Immediately implement & test one hypothesis** on real hardware.

## 3. Roofline-Driven Prioritization & Correctness Gates Before Speed
At every step:
1. **Profile first:** Measure *where* time and memory are actually going (`torch.cuda.Event`, memory snapshots, PCIe vs. compute breakdown). Never optimize a bottleneck you haven't measured.
2. **Calculate the theoretical ceiling:** What does physics say is the maximum possible speed or minimum possible memory?
3. **Single-variable ablation:** Change **one** variable per experiment against a recorded Control (`Baseline` vs. `Variant A`). Log both wins and failures in `experiments/EXPERIMENT_LOG.md`.
4. **Correctness Gate Before Speed:** If `Variant A` is 2× faster but fails NIAH recall or blows perplexity past threshold, it is marked `FAILED_QUALITY_GATE`—never shipped as a speedup.

---

## Daily / Session Execution Loop
1. Read `AGENTS.md` → `knowledge/DISTILLED_PRINCIPLES.md` → `experiments/EXPERIMENT_LOG.md`.
2. Identify the #1 current bottleneck (memory wall, PCIe stall, or decode speed).
3. If needed, distill 1–2 papers into `literature/` cards → update `DISTILLED_PRINCIPLES.md`.
4. Write a crisp hypothesis + expected roofline prediction in `EXPERIMENT_LOG.md`.
5. Implement cleanly (using AI for boilerplate/kernels, **you** owning architecture & invariants).
6. Run the frozen eval + benchmark harness on `dell` (and/or Colab TPU for quality).
7. Record exact numbers, commit hash, verdict, and promote verified insights to `DISTILLED_PRINCIPLES.md`.
