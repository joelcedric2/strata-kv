"""StrataKV Part B: JAX + Pallas TPU Paged/KIVI Attention & Q1/Q2 Evaluation Suite."""

from stratakv_tpu.pallas_paged_kivi import (
    KIVIPackedPage,
    TPUSpec,
    kivi4_dequantize_keys_np,
    kivi4_dequantize_values_np,
    kivi4_pack_page_np,
    paged_kivi_attention_np_ref,
    pallas_available,
    pallas_paged_kivi_attention,
    sharded_paged_kivi_attention,
    tpu_roofline_summary,
)
from stratakv_tpu.quality_eval import (
    compute_rouge_l_f1,
    compute_token_f1,
    cosine_similarity_np,
    fmm_far_field_monopole_np,
    quest_select_pages_np,
    score_multi_needle,
    sliding_window_perplexity_from_nll,
)

__all__ = [
    "KIVIPackedPage",
    "TPUSpec",
    "compute_rouge_l_f1",
    "compute_token_f1",
    "cosine_similarity_np",
    "fmm_far_field_monopole_np",
    "kivi4_dequantize_keys_np",
    "kivi4_dequantize_values_np",
    "kivi4_pack_page_np",
    "paged_kivi_attention_np_ref",
    "pallas_available",
    "pallas_paged_kivi_attention",
    "quest_select_pages_np",
    "score_multi_needle",
    "sharded_paged_kivi_attention",
    "sliding_window_perplexity_from_nll",
    "tpu_roofline_summary",
]
