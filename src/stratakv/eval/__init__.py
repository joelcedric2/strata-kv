"""Frozen 2026 evaluation, roofline, and NIAH benchmark harness for StrataKV."""

from stratakv.eval.niah import NIAHResult, NIAHSample, generate_niah_prompt, score_niah
from stratakv.eval.roofline import (
    DELL_GTX_1050_TI,
    DecodeRooflineResult,
    HardwareSpec,
    ModelKVSpec,
    OverlapCheckResult,
    achieved_bw_utilization,
    check_pcie_compute_overlap,
    decode_roofline,
    kv_bytes_per_token,
    total_kv_bytes,
)

__all__ = [
    "DELL_GTX_1050_TI",
    "DecodeRooflineResult",
    "HardwareSpec",
    "ModelKVSpec",
    "NIAHResult",
    "NIAHSample",
    "OverlapCheckResult",
    "achieved_bw_utilization",
    "check_pcie_compute_overlap",
    "decode_roofline",
    "generate_niah_prompt",
    "kv_bytes_per_token",
    "score_niah",
    "total_kv_bytes",
]
