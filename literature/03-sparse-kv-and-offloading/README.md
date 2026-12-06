# Pillar 03: Query-Aware Sparse KV Selection & CPU↔GPU Offloading

**Scope:** Non-destructive long-context memory retrieval across RAM↔VRAM (Quest page min/max bounds, InfLLM block retrieval, ShadowKV low-rank Keys + sparse Values) contrasted against permanent eviction baselines (H2O, StreamingLLM).

## Convention
- Store concise `.md` Paper Cards directly in this folder (using `../PAPER_CARD_TEMPLATE.md`).
- Store any downloaded raw PDFs inside `pdfs/` (gitignored).
- Update `../INDEX.md` and `../../knowledge/DISTILLED_PRINCIPLES.md` whenever a card is finished.
