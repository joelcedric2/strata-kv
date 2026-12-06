# Paper Card: <Short Title> (`<Paper ID>`)

> **Keep this card compact (~300–500 words).** Raw PDFs (if downloaded) belong in `pdfs/`. Only insights verified against this template get promoted to `knowledge/DISTILLED_PRINCIPLES.md`.

## 1. Metadata
- **Full Title:**
- **Authors / Venue / Year:**
- **arXiv / Link:**
- **Official Code:**
- **Pillar:** `01 / 02 / 03 / 04 / 05`

## 2. Problem & Physical Bottleneck
*What exact memory, bandwidth, latency, or quality bottleneck were they solving?*

## 3. Core Mechanism & Exact Equations / Tensor Shapes
*Explain in plain English + exact tensor shapes / bit-widths / equations so we can implement or test it without re-reading the PDF.*

## 4. Reported Gains & Hardware Tested On
- **Hardware:** (e.g., A100-80GB, RTX 4090, TPU v5e)
- **Headline Numbers:** (memory reduction, tok/s speedup, PPL / NIAH recall)

## 5. Failure Modes & Limitations on `dell-g5-15` (4 GB `sm_61` + 14 GiB RAM)
- Does it rely on Triton / Tensor Cores / FP8 / `sm_70+`?
- Does it assume 80 GB VRAM or NVLink?
- What happens at 100k context on 14 GiB RAM + PCIe Gen3?

## 6. Actionable Hypotheses for StrataKV
- **Borrow:**
- **Test Hypothesis:**
- **Reject / Defer:**
