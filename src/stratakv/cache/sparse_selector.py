"""Query-aware sparse page selectors for StrataKV Milestone 2.

Implements:
- Quest channel-wise (min_K, max_K) upper-bound page scoring (P3-02).
- H-CD3 Seismic Reflection Contrast (RC_p) dynamic-k PCIe gating (P6-04).
- H-CD2 Fast Multipole (FMM) 0th-order monopole far-field contribution and
  Boltzmann attention entropy head routing (P6-03).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import torch


VALID_DECODE_POLICIES = (
    "dense",
    "quest_lru",
    "h_cd2_fmm",
    "h_cd3_seismic",
    "h_cd4_munch_physarum",
)


def quest_score_pages(
    query_states: torch.Tensor,
    k_min: torch.Tensor,
    k_max: torch.Tensor,
    num_kv_groups: int,
    scaling: float,
) -> torch.Tensor:
    """Compute exact Quest upper-bound score per page and KV head.

    Uses the algebraic identity for m_i <= M_i:
        sum_i max(q_i * m_i, q_i * M_i) == ReLU(q) @ M + (-ReLU(-q)) @ m
    avoiding any 5D [B, H_kv, G, N_pages, d_head] intermediate allocation.
    """
    if query_states.ndim == 4:
        if query_states.shape[2] != 1:
            raise ValueError(f"Expected q_len == 1 for decode scoring, got {tuple(query_states.shape)}.")
        q = query_states.squeeze(2)
    elif query_states.ndim == 3:
        q = query_states
    else:
        raise ValueError(f"Expected 3D or 4D query_states, got {tuple(query_states.shape)}.")

    n_pages = int(k_min.shape[0])
    bsz, n_q_heads, head_dim = q.shape
    n_kv_heads = n_q_heads // num_kv_groups
    if n_pages == 0:
        return torch.empty((bsz, n_kv_heads, 0), dtype=torch.float32, device=q.device)

    q_grouped = q.reshape(bsz, n_kv_heads, num_kv_groups, head_dim)
    q_pos = torch.clamp(q_grouped, min=0.0)
    q_neg = torch.clamp(q_grouped, max=0.0)

    k_max_t = k_max.permute(1, 2, 3, 0).to(dtype=q.dtype)
    k_min_t = k_min.permute(1, 2, 3, 0).to(dtype=q.dtype)

    upper = (torch.matmul(q_pos, k_max_t).float() + torch.matmul(q_neg, k_min_t).float()) * scaling
    return upper.amax(dim=-2)


def select_topk_pages_fair(
    kv_scores: torch.Tensor,
    k: int,
    head_mask: torch.Tensor | None = None,
) -> list[int]:
    """Select up to ``k`` unique page indices fairly across KV heads by rank interleaving."""
    n_cand = int(kv_scores.shape[-1])
    if n_cand == 0 or k <= 0:
        return []

    if head_mask is not None:
        active_heads = [h for h in range(int(kv_scores.shape[1])) if bool(head_mask[h].item())]
        if not active_heads:
            return []
        scores_active = kv_scores[:, active_heads, :]
    else:
        scores_active = kv_scores

    k_cap = min(k, n_cand)
    per_head_k = min(n_cand, k_cap)
    _, top_idx = torch.topk(scores_active[0], k=per_head_k, dim=-1, largest=True, sorted=True)

    interleaved = top_idx.t().reshape(-1).tolist()
    return list(dict.fromkeys(interleaved))[:k_cap]


def seismic_dynamic_k(
    kv_scores: torch.Tensor,
    local_scores_ref: torch.Tensor,
    k_min: int = 8,
    k_max: int = 64,
    tau_seis: float = 0.05,
    eps: float = 1e-6,
) -> tuple[int, torch.Tensor]:
    """H-CD3 Seismic Reflection Contrast (RC_p) dynamic-k gating."""
    n_cand = int(kv_scores.shape[-1])
    if n_cand == 0:
        return 0, torch.empty((kv_scores.shape[0], kv_scores.shape[1], 0), dtype=kv_scores.dtype, device=kv_scores.device)

    ref = local_scores_ref.unsqueeze(-1).float()
    s_u = kv_scores.float()
    rc = (s_u - ref) / (s_u.abs() + ref.abs() + eps)
    anomalies = int((rc > tau_seis).any(dim=1).sum().item())
    k_eff = min(n_cand, max(k_min, min(k_max, anomalies)))
    return k_eff, rc


def compute_boltzmann_head_entropy(
    query_states: torch.Tensor,
    k_summary: torch.Tensor,
    num_kv_groups: int,
    scaling: float,
) -> torch.Tensor:
    """Compute normalized Boltzmann attention entropy H_h in [0, 1] per query head."""
    if query_states.ndim == 4:
        q = query_states[:, :, -1, :]
    else:
        q = query_states
    n_pages = int(k_summary.shape[0])
    bsz, n_q_heads, head_dim = q.shape
    if n_pages <= 1:
        return torch.zeros((n_q_heads,), dtype=torch.float32, device=q.device)

    n_kv_heads = n_q_heads // num_kv_groups
    q_g = q.reshape(bsz, n_kv_heads, num_kv_groups, head_dim)
    k_t = k_summary.permute(1, 2, 3, 0).to(dtype=q.dtype)
    logits = torch.matmul(q_g, k_t).float() * scaling
    probs = torch.softmax(logits, dim=-1)
    log_p = torch.log(torch.clamp(probs, min=1e-12))
    entropy = -(probs * log_p).sum(dim=-1) / math.log(float(n_pages))
    return entropy.mean(dim=0).reshape(n_q_heads).clamp(0.0, 1.0)


def fmm_far_field_contribution(
    query_states: torch.Tensor,
    k_mean: torch.Tensor,
    v_mean: torch.Tensor,
    unselected_indices: Iterable[int] | torch.Tensor | None = None,
    page_size: int = 32,
    num_kv_groups: int = 6,
    scaling: float = 128.0**-0.5,
    head_mask: torch.Tensor | None = None,
    selected_indices: Iterable[int] | torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Compute 0th-order FMM monopole far-field (output_fp32, logsumexp_fp32)."""
    bsz, n_q_heads, q_len, head_dim = query_states.shape
    if q_len != 1:
        raise ValueError("fmm_far_field_contribution expects decode q_len == 1.")
    n_kv_heads = n_q_heads // num_kv_groups
    n_total = int(k_mean.shape[0])
    if n_total == 0:
        return None

    q_g = query_states.reshape(bsz, n_kv_heads, num_kv_groups, head_dim)
    q_dec = q_g * (scaling * 0.25)

    if selected_indices is not None:
        sel_t = (
            selected_indices.to(device=k_mean.device, dtype=torch.long)
            if isinstance(selected_indices, torch.Tensor)
            else torch.tensor(list(selected_indices), device=k_mean.device, dtype=torch.long)
        )
        if sel_t.numel() >= n_total:
            return None
        km = k_mean.permute(1, 2, 3, 0)
        vm = v_mean.permute(1, 2, 0, 3)
        scores = torch.matmul(q_dec, km).float() * 4.0 + math.log(float(page_size))
        if sel_t.numel() > 0:
            scores.index_fill_(-1, sel_t, -1e9)
    else:
        if unselected_indices is None:
            return None
        if isinstance(unselected_indices, torch.Tensor):
            u_idx = unselected_indices.to(device=k_mean.device, dtype=torch.long)
        else:
            u_list = list(unselected_indices)
            if not u_list:
                return None
            u_idx = torch.tensor(u_list, device=k_mean.device, dtype=torch.long)
        if u_idx.numel() == 0:
            return None
        km = k_mean.index_select(0, u_idx).permute(1, 2, 3, 0)
        vm = v_mean.index_select(0, u_idx).permute(1, 2, 0, 3)
        scores = torch.matmul(q_dec, km).float() * 4.0 + math.log(float(page_size))

    lse = torch.logsumexp(scores, dim=-1, keepdim=True)
    weights = torch.exp(scores - lse).to(query_states.dtype)
    out_f = torch.matmul(weights, vm).float()

    if head_mask is not None:
        mask_f = head_mask.to(device=out_f.device, dtype=torch.bool).view(1, n_kv_heads, 1, 1)
        out_f = torch.where(mask_f, out_f, torch.zeros_like(out_f))
        lse = torch.where(mask_f, lse, torch.full_like(lse, -1e9))

    return out_f, lse


@dataclass
class SparseSelectionPlan:
    """Output of the sparse page selector for one layer during decode."""

    selected_pages: list[int]
    unselected_pages: list[int]
    k_budget: int
    skipped_by_entropy: bool = False
    fmm_far_field: tuple[torch.Tensor, torch.Tensor] | None = None
