"""Part B Long-Context Quality Evaluation Harness (Open Questions Q1 & Q2).

Answers on Google Colab TPUs (`200h` allocation):
- Q1: Does `KIVI-4bit` preserve subtle long-context Perplexity (WikiText-2 / PG19 sliding
  window) and Multi-Needle NIAH (`32k-100k`) compared to `INT8` and `FP16` baselines?
- Q2: Does `Quest` hard Top-`k` (`k=64`) preserve dense-aggregation tasks (long-document
  summarization ROUGE-L, token F1, FMM far-field monopole compensation `H-CD2`) as well
  as single-needle NIAH?
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Iterable, Sequence

import numpy as np


def _normalize_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def compute_token_f1(prediction: str, reference: str) -> float:
    """Compute bag-of-tokens F1 score between predicted and reference strings."""
    pred_toks = _normalize_tokens(prediction)
    ref_toks = _normalize_tokens(reference)
    if not pred_toks and not ref_toks:
        return 1.0
    if not pred_toks or not ref_toks:
        return 0.0
    counts: dict[str, int] = {}
    for t in pred_toks:
        counts[t] = counts.get(t, 0) + 1
    overlap = 0
    for t in ref_toks:
        c = counts.get(t, 0)
        if c > 0:
            overlap += 1
            counts[t] = c - 1
    if overlap == 0:
        return 0.0
    prec = overlap / len(pred_toks)
    rec = overlap / len(ref_toks)
    return 2.0 * prec * rec / (prec + rec)


def compute_rouge_l_f1(prediction: str, reference: str) -> float:
    """Exact Longest Common Subsequence (LCS) ROUGE-L F1 score."""
    pred = _normalize_tokens(prediction)
    ref = _normalize_tokens(reference)
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0
    m, n = len(pred), len(ref)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        pi = pred[i - 1]
        for j in range(1, n + 1):
            cur = dp[j]
            if pi == ref[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = dp[j] if dp[j] >= dp[j - 1] else dp[j - 1]
            prev = cur
    lcs = dp[n]
    if lcs == 0:
        return 0.0
    prec = lcs / m
    rec = lcs / n
    return 2.0 * prec * rec / (prec + rec)


def cosine_similarity_np(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two embedding or logit vectors."""
    a_f = np.asarray(a, dtype=np.float64).ravel()
    b_f = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(a_f) * np.linalg.norm(b_f))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(a_f, b_f) / denom)


def sliding_window_perplexity_from_nll(
    token_nlls: Sequence[float] | np.ndarray,
    token_weights: Sequence[float] | np.ndarray | None = None,
) -> float:
    """Compute exact sliding-window Perplexity = exp(sum(w * nll) / sum(w))."""
    arr = np.asarray(token_nlls, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("token_nlls must be non-empty")
    if token_weights is None:
        mean_nll = float(np.mean(arr))
    else:
        w = np.asarray(token_weights, dtype=np.float64)
        total_w = float(np.sum(w))
        if total_w <= 0.0:
            raise ValueError("Sum of token_weights must be positive")
        mean_nll = float(np.sum(arr * w) / total_w)
    return float(math.exp(min(mean_nll, 50.0)))


@dataclass(frozen=True)
class MultiNeedleSample:
    prompt: str
    needles: tuple[tuple[str, str], ...]  # (key_label, passkey)
    depths: tuple[float, ...]


def build_multi_needle_prompt(
    total_tokens_approx: int,
    num_needles: int = 4,
    seed: int = 42,
) -> MultiNeedleSample:
    """Construct a deterministic Multi-Needle retrieval prompt with evenly spaced depths."""
    rng = np.random.default_rng(seed)
    depths = tuple(round((i + 1) / (num_needles + 1), 3) for i in range(num_needles))
    needles: list[tuple[str, str]] = []
    for idx in range(num_needles):
        code = int(rng.integers(100000, 999999))
        needles.append((f"ALPHA-{idx + 1}", f"{code}"))

    filler_unit = (
        "The regional telemetry archive recorded atmospheric pressure, tide variance, "
        "and solar irradiance across mountain stations for long-horizon logging. "
    )
    unit_words = len(filler_unit.split())
    n_units = max(num_needles + 2, int(total_tokens_approx / (unit_words * 1.35)))
    chunks = [filler_unit for _ in range(n_units)]

    for (label, code), d in zip(needles, depths):
        pos = min(n_units - 1, max(0, int(round(d * (n_units - 1)))))
        chunks[pos] = (
            f"IMPORTANT ARCHIVE RECORD {label}: The verification passkey for {label} "
            f"is {code}. Keep {label}={code} exact. " + chunks[pos]
        )

    question = (
        "\n\nRetrieve ALL verification passkeys recorded above in exact order "
        + ", ".join(lbl for lbl, _ in needles)
        + ":"
    )
    return MultiNeedleSample(
        prompt="".join(chunks) + question,
        needles=tuple(needles),
        depths=depths,
    )


def score_multi_needle(
    prediction: str,
    needles: Iterable[tuple[str, str]],
) -> dict[str, Any]:
    """Score exact per-needle recall and all-needles pass rate."""
    needle_list = list(needles)
    hits: dict[str, bool] = {}
    for label, code in needle_list:
        hits[label] = code in prediction
    matched = sum(1 for v in hits.values() if v)
    total = len(needle_list)
    return {
        "matched": matched,
        "total": total,
        "recall": (matched / total) if total > 0 else 0.0,
        "all_pass": bool(total > 0 and matched == total),
        "per_needle_hit": hits,
    }


def quest_select_pages_np(
    q: np.ndarray,
    k_min: np.ndarray,
    k_max: np.ndarray,
    top_k: int,
) -> np.ndarray:
    """Exact Quest upper-bound page selection over `[num_pages, head_dim]` min/max bounds."""
    q_f = np.asarray(q, dtype=np.float32)
    upper = np.maximum(q_f[None, :] * k_min, q_f[None, :] * k_max)
    scores = np.sum(upper, axis=-1)
    k = min(int(top_k), scores.shape[0])
    if k <= 0:
        return np.empty((0,), dtype=np.int64)
    idx = np.argpartition(scores, -k)[-k:]
    return np.sort(idx.astype(np.int64))


def fmm_far_field_monopole_np(
    q: np.ndarray,
    k_pages: np.ndarray,
    v_pages: np.ndarray,
    top_k: int,
    sm_scale: float | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Simulate H-CD2 Fast Multipole attention: Near-Field Exact Top-k + Far-Field Monopoles."""
    num_pages, page_size, head_dim = k_pages.shape
    scale = sm_scale if sm_scale is not None else (1.0 / math.sqrt(head_dim))

    k_min = np.min(k_pages, axis=1)
    k_max = np.max(k_pages, axis=1)
    k_mean = np.mean(k_pages, axis=1)
    v_mean = np.mean(v_pages, axis=1)

    selected = quest_select_pages_np(q, k_min, k_max, top_k=top_k)
    sel_mask = np.zeros(num_pages, dtype=bool)
    sel_mask[selected] = True
    far_idx = np.flatnonzero(~sel_mask)

    near_k = k_pages[selected].reshape(-1, head_dim) if selected.size > 0 else np.zeros((0, head_dim), dtype=np.float32)
    near_v = v_pages[selected].reshape(-1, head_dim) if selected.size > 0 else np.zeros((0, head_dim), dtype=np.float32)
    near_logits = (near_k @ q.astype(np.float32)) * scale if near_k.shape[0] > 0 else np.zeros((0,), dtype=np.float32)

    if far_idx.size > 0:
        far_logits = (k_mean[far_idx] @ q.astype(np.float32)) * scale + math.log(float(page_size))
        far_v = v_mean[far_idx]
        all_logits = np.concatenate([near_logits, far_logits], axis=0)
        all_v = np.concatenate([near_v, far_v], axis=0)
    else:
        all_logits = near_logits
        all_v = near_v

    all_logits = all_logits - np.max(all_logits)
    probs = np.exp(all_logits)
    probs /= np.sum(probs)
    out = probs @ all_v
    near_mass = float(np.sum(probs[: near_k.shape[0]])) if near_k.shape[0] > 0 else 0.0
    far_mass = 1.0 - near_mass
    return out.astype(np.float32), {"near_mass": near_mass, "far_mass": far_mass, "far_monopoles": float(far_idx.size)}
