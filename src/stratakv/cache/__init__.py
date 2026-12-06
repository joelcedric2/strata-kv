"""StrataKV cache engine: KIVI quantization, paged tiering, sparse paging, and tiled GQA SDPA."""

from stratakv.cache.model_loader import load_qwen_4bit
from stratakv.cache.paged_allocator import (
    HostQuantSlab,
    LayerPagedState,
    PageMetadataBuffer,
    PagedKVAllocator,
    VALID_MODES,
)
from stratakv.cache.quantizer import (
    KiviQuantizer,
    QuantizedBlock,
    compression_ratio_vs_fp16,
    dequantize_keys_pages,
    dequantize_values_pages,
    quantize_keys_pages,
    quantize_values_pages,
    water_fill_bit_allocation,
)
from stratakv.cache.sparse_selector import (
    SparseSelectionPlan,
    VALID_DECODE_POLICIES,
    compute_boltzmann_head_entropy,
    fmm_far_field_contribution,
    quest_score_pages,
    seismic_dynamic_k,
    select_topk_pages_fair,
)
from stratakv.cache.speculative import (
    SpeculativeResult,
    self_speculative_generate,
)
from stratakv.cache.strata_cache import (
    StrataCacheLayer,
    StrataKVCache,
    patch_qwen2_tiled_sdpa,
)
from stratakv.cache.vram_lru import (
    PhysarumPrefetchGraph,
    VRAMPageLRU,
)
from stratakv.cache.weight_streamer import (
    StrataWeightStreamer,
    load_qwen_tiered_4bit,
)

__all__ = [
    "HostQuantSlab",
    "KiviQuantizer",
    "LayerPagedState",
    "PageMetadataBuffer",
    "PagedKVAllocator",
    "PhysarumPrefetchGraph",
    "QuantizedBlock",
    "SparseSelectionPlan",
    "SpeculativeResult",
    "StrataCacheLayer",
    "StrataKVCache",
    "StrataWeightStreamer",
    "VALID_DECODE_POLICIES",
    "VALID_MODES",
    "VRAMPageLRU",
    "compression_ratio_vs_fp16",
    "compute_boltzmann_head_entropy",
    "dequantize_keys_pages",
    "dequantize_values_pages",
    "fmm_far_field_contribution",
    "load_qwen_4bit",
    "load_qwen_tiered_4bit",
    "patch_qwen2_tiled_sdpa",
    "quantize_keys_pages",
    "quantize_values_pages",
    "quest_score_pages",
    "seismic_dynamic_k",
    "select_topk_pages_fair",
    "self_speculative_generate",
    "water_fill_bit_allocation",
]
