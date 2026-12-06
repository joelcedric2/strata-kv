"""First-principles KV-cache memory, decode roofline, and PCIe overlap calculator."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


@dataclass(frozen=True)
class HardwareSpec:
    """Physical memory and interconnect parameters for a target inference machine."""

    name: str
    vram_capacity_bytes: int
    vram_bw_bytes_per_s: float
    pcie_bw_bytes_per_s: float
    host_ram_bytes: int


DELL_GTX_1050_TI = HardwareSpec(
    name="dell-g5-15 (GTX 1050 Ti 4GB)",
    vram_capacity_bytes=4096 * 1024 * 1024,
    vram_bw_bytes_per_s=112.0e9,  # Theoretical 128-bit GDDR5 @ 7 Gbps
    pcie_bw_bytes_per_s=12.0e9,   # Realistic PCIe Gen 3 x16 pinned DMA
    host_ram_bytes=14 * 1024 * 1024 * 1024,
)


@dataclass(frozen=True)
class ModelKVSpec:
    """Architectural parameters determining per-token KV cache footprint."""

    name: str
    num_layers: int
    num_kv_heads: int
    head_dim: int
    weight_bytes: int

    @classmethod
    def from_hf_config(
        cls,
        config: Any,
        name: str | None = None,
        weight_bytes: int = 0,
    ) -> "ModelKVSpec":
        """Construct a ModelKVSpec from a HuggingFace PretrainedConfig object."""
        num_layers = int(config.num_hidden_layers)
        num_kv_heads = int(getattr(config, "num_key_value_heads", config.num_attention_heads))
        head_dim = int(getattr(config, "head_dim", config.hidden_size // config.num_attention_heads))
        model_name = name or str(getattr(config, "_name_or_path", "unknown"))
        return cls(
            name=model_name,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            weight_bytes=int(weight_bytes),
        )


QWEN25_1_5B_FP16 = ModelKVSpec(
    name="Qwen2.5-1.5B-Instruct (FP16)",
    num_layers=28,
    num_kv_heads=2,
    head_dim=128,
    weight_bytes=3_087_400_000,
)

QWEN25_3B_FP16 = ModelKVSpec(
    name="Qwen2.5-3B-Instruct (FP16)",
    num_layers=36,
    num_kv_heads=2,
    head_dim=128,
    weight_bytes=6_170_000_000,
)

QWEN25_7B_FP16 = ModelKVSpec(
    name="Qwen2.5-7B-Instruct (FP16)",
    num_layers=28,
    num_kv_heads=4,
    head_dim=128,
    weight_bytes=15_230_000_000,
)


@dataclass(frozen=True)
class DecodeRooflineResult:
    """Single-batch decode roofline metrics."""

    bytes_read_per_token: float
    tpot_vram_s: float
    pcie_exposed_s: float
    tpot_min_s: float
    max_tok_per_s: float
    bottleneck: str


@dataclass(frozen=True)
class OverlapCheckResult:
    """Result of checking whether PCIe KV fetch hides behind layer GPU compute."""

    t_pcie_s: float
    layer_compute_s: float
    can_hide: bool
    exposed_stall_s: float
    overlap_ratio: float


def kv_bytes_per_token(
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    bytes_per_elem: float,
    metadata_bytes_per_token: float = 0.0,
) -> float:
    """Compute exact KV-cache bytes per token: 2 * L * H_kv * d_head * b_elem + metadata."""
    if num_layers <= 0 or num_kv_heads <= 0 or head_dim <= 0:
        raise ValueError("num_layers, num_kv_heads, and head_dim must be positive.")
    if bytes_per_elem <= 0:
        raise ValueError("bytes_per_elem must be positive.")
    if metadata_bytes_per_token < 0:
        raise ValueError("metadata_bytes_per_token must be non-negative.")
    return 2.0 * num_layers * num_kv_heads * head_dim * bytes_per_elem + metadata_bytes_per_token


def total_kv_bytes(
    seq_len: int,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    bytes_per_elem: float,
    metadata_bytes_per_token: float = 0.0,
) -> float:
    """Compute total KV-cache bytes for a sequence of length seq_len."""
    if seq_len < 0:
        raise ValueError("seq_len must be non-negative.")
    return seq_len * kv_bytes_per_token(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        bytes_per_elem=bytes_per_elem,
        metadata_bytes_per_token=metadata_bytes_per_token,
    )


def decode_roofline(
    weight_bytes: float,
    active_kv_bytes: float,
    vram_bw_bytes_per_s: float,
    pcie_exposed_s: float = 0.0,
) -> DecodeRooflineResult:
    """Compute theoretical single-batch decode TPOT floor and max tok/s ceiling."""
    if weight_bytes < 0 or active_kv_bytes < 0:
        raise ValueError("weight_bytes and active_kv_bytes must be non-negative.")
    bytes_read = weight_bytes + active_kv_bytes
    if bytes_read <= 0:
        raise ValueError("Total bytes read per token must be positive.")
    if vram_bw_bytes_per_s <= 0:
        raise ValueError("vram_bw_bytes_per_s must be positive.")
    if pcie_exposed_s < 0:
        raise ValueError("pcie_exposed_s must be non-negative.")

    tpot_vram_s = bytes_read / vram_bw_bytes_per_s
    tpot_min_s = max(tpot_vram_s, pcie_exposed_s)
    max_tok_per_s = 1.0 / tpot_min_s
    bottleneck = "vram_bw" if tpot_vram_s >= pcie_exposed_s else "pcie_stall"
    return DecodeRooflineResult(
        bytes_read_per_token=bytes_read,
        tpot_vram_s=tpot_vram_s,
        pcie_exposed_s=pcie_exposed_s,
        tpot_min_s=tpot_min_s,
        max_tok_per_s=max_tok_per_s,
        bottleneck=bottleneck,
    )


def check_pcie_compute_overlap(
    pcie_bytes_next_layer: float,
    pcie_bw_bytes_per_s: float,
    layer_compute_s: float,
) -> OverlapCheckResult:
    """Check whether T_pcie(layer i+1) <= T_compute(layer i) for double-buffering."""
    if pcie_bytes_next_layer < 0:
        raise ValueError("pcie_bytes_next_layer must be non-negative.")
    if pcie_bw_bytes_per_s <= 0:
        raise ValueError("pcie_bw_bytes_per_s must be positive.")
    if layer_compute_s < 0:
        raise ValueError("layer_compute_s must be non-negative.")

    t_pcie_s = pcie_bytes_next_layer / pcie_bw_bytes_per_s
    can_hide = t_pcie_s <= layer_compute_s
    exposed_stall_s = max(0.0, t_pcie_s - layer_compute_s)
    if layer_compute_s > 0:
        overlap_ratio = t_pcie_s / layer_compute_s
    elif t_pcie_s == 0:
        overlap_ratio = 0.0
    else:
        overlap_ratio = math.inf

    return OverlapCheckResult(
        t_pcie_s=t_pcie_s,
        layer_compute_s=layer_compute_s,
        can_hide=can_hide,
        exposed_stall_s=exposed_stall_s,
        overlap_ratio=overlap_ratio,
    )


def achieved_bw_utilization(
    achieved_tok_per_s: float,
    weight_bytes: float,
    active_kv_bytes: float,
    vram_bw_bytes_per_s: float,
) -> float:
    """Return achieved memory bandwidth utilization as a percentage of peak VRAM BW."""
    if achieved_tok_per_s < 0:
        raise ValueError("achieved_tok_per_s must be non-negative.")
    if weight_bytes < 0 or active_kv_bytes < 0:
        raise ValueError("weight_bytes and active_kv_bytes must be non-negative.")
    if vram_bw_bytes_per_s <= 0:
        raise ValueError("vram_bw_bytes_per_s must be positive.")

    achieved_bw = achieved_tok_per_s * (weight_bytes + active_kv_bytes)
    return (achieved_bw / vram_bw_bytes_per_s) * 100.0
