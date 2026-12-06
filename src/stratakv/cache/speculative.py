"""TriForce lossless sparse-KV self-speculative decoding for StrataKV.

Implements zero-extra-weight self-speculative decoding (P4-03):
1. Draft phase: ``gamma`` rapid autoregressive steps using the exact same model weights
   paired with a VRAM-only sparse KV view (sinks + hot VRAM LRU + local window + residual
   + temporary draft tokens) causing zero PCIe stalls and zero Host RAM writes.
2. Parallel verify phase: one forward pass over ``1 + gamma`` tokens against the full
   target KV cache (``fp16_offload`` or ``kivi_4bit`` dense) with exact causal masking.
3. Exact greedy prefix matching & O(1) KV rollback: accepts ``0..gamma`` matching draft
   tokens plus 1 verified target token (``1..gamma+1`` per cycle) and rolls back any
   rejected draft tokens cleanly without leaking VRAM or Host RAM pages.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import time
from typing import Any

import torch
import torch.nn as nn

from stratakv.cache.strata_cache import StrataKVCache, patch_qwen2_tiled_sdpa


@dataclass
class SpeculativeResult:
    """Lossless self-speculative decoding outputs and throughput telemetry."""

    token_ids: list[int]
    accepted_tokens: int
    draft_tokens: int
    emitted_tokens: int
    verify_steps: int
    mean_tau: float
    acceptance_rate: float
    draft_time_s: float
    verify_time_s: float
    total_time_s: float
    net_tok_s: float
    target_policy: str
    draft_mode: str
    telemetry: dict[str, Any]


def self_speculative_generate(
    model: nn.Module,
    cache: StrataKVCache,
    initial_token: torch.Tensor,
    max_new_tokens: int = 32,
    gamma: int = 4,
    target_policy: str = "dense",
    draft_top_k_pages: int = 32,
    eos_token_id: int | None = None,
    stop_on_eos: bool = False,
    patch_model: bool = True,
    tile_size: int = 8192,
    include_initial_token: bool = False,
) -> SpeculativeResult:
    """Run lossless greedy TriForce self-speculative generation on a prefilled ``StrataKVCache``.

    Args:
        model: Causal LM (e.g. Qwen2.5-1.5B-Instruct) already carrying target weights.
        cache: Prefilled ``StrataKVCache`` holding ``T`` context tokens.
        initial_token: First predicted token ``[1, 1]`` from prefill's last logit.
        max_new_tokens: Number of new tokens to decode after ``initial_token``.
        gamma: Maximum number of draft tokens proposed per verify cycle.
        target_policy: Verification cache policy (default ``"dense"`` for lossless target KV).
        draft_top_k_pages: Max hot VRAM LRU pages attended per layer during VRAM-only drafting.
        eos_token_id: Optional EOS token ID when ``stop_on_eos=True``.
        stop_on_eos: Stop generation once ``eos_token_id`` is emitted by target verification.
        patch_model: Wrap ``model`` with ``patch_qwen2_tiled_sdpa`` automatically (idempotent).
        tile_size: KV tile size passed to ``patch_qwen2_tiled_sdpa``.
        include_initial_token: Prepend ``initial_token`` to ``result.token_ids``.
    """
    cur_tok = initial_token.reshape(1, 1) if initial_token.ndim == 1 else initial_token
    if cur_tok.shape != (1, 1):
        raise ValueError(f"self_speculative_generate expects batch_size=1 [1, 1], got {tuple(cur_tok.shape)}.")

    init_id = int(cur_tok.item())
    if max_new_tokens <= 0:
        return SpeculativeResult(
            token_ids=[init_id] if include_initial_token else [],
            accepted_tokens=0,
            draft_tokens=0,
            emitted_tokens=0,
            verify_steps=0,
            mean_tau=0.0,
            acceptance_rate=0.0,
            draft_time_s=0.0,
            verify_time_s=0.0,
            total_time_s=0.0,
            net_tok_s=0.0,
            target_policy=target_policy,
            draft_mode="vram_lru" if draft_top_k_pages > 0 else "vram_local_sink",
            telemetry=cache.telemetry(),
        )

    cache.prepare_speculative_draft_pool(draft_top_k_pages=draft_top_k_pages)

    generated: list[int] = []
    accepted_tokens = 0
    draft_tokens = 0
    verify_steps = 0
    draft_time_s = 0.0
    verify_time_s = 0.0

    device = cur_tok.device
    is_cuda = device.type == "cuda"
    ctx = patch_qwen2_tiled_sdpa(model, tile_size=tile_size) if patch_model else nullcontext()

    if is_cuda:
        torch.cuda.synchronize(device)
    t_total_0 = time.perf_counter()

    with ctx, torch.inference_mode():
        while len(generated) < max_new_tokens:
            rem = max_new_tokens - len(generated)
            gamma_cur = min(max(0, int(gamma)), rem - 1)

            # 1. VRAM-only sparse-KV draft steps (zero PCIe traffic, zero Host RAM writes)
            draft_list: list[int] = []
            if gamma_cur > 0:
                cache.begin_speculative_draft(draft_top_k_pages=draft_top_k_pages)
                if is_cuda:
                    torch.cuda.synchronize(device)
                t_d0 = time.perf_counter()
                d_tok = cur_tok
                try:
                    for _ in range(gamma_cur):
                        d_out = model(input_ids=d_tok, past_key_values=cache, use_cache=True)
                        d_next = d_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                        draft_list.append(int(d_next.item()))
                        d_tok = d_next
                finally:
                    if is_cuda:
                        torch.cuda.synchronize(device)
                    draft_time_s += time.perf_counter() - t_d0
                    cache.end_speculative_draft()
                draft_tokens += gamma_cur

            # 2. Parallel verification against full target KV cache (1 + gamma_cur tokens)
            if draft_list:
                d_tensor = torch.tensor([draft_list], dtype=cur_tok.dtype, device=device)
                verify_ids = torch.cat([cur_tok, d_tensor], dim=1)
            else:
                verify_ids = cur_tok

            cache.begin_speculative_verify(
                target_policy=target_policy,
                populate_draft_lru=(draft_top_k_pages > 0 and gamma > 0),
                draft_top_k_pages=draft_top_k_pages,
            )
            if is_cuda:
                torch.cuda.synchronize(device)
            t_v0 = time.perf_counter()
            n_reject = 0
            cycle_emitted: list[int] = []
            try:
                v_out = model(input_ids=verify_ids, past_key_values=cache, use_cache=True)
                target_preds = v_out.logits.argmax(dim=-1).squeeze(0).tolist()

                # 3. Exact greedy prefix acceptance + 1 verified target token
                n_accept = 0
                while n_accept < len(draft_list) and draft_list[n_accept] == int(target_preds[n_accept]):
                    n_accept += 1

                n_reject = len(draft_list) - n_accept
                accepted_tokens += n_accept
                verify_steps += 1

                cycle_emitted = [int(target_preds[i]) for i in range(n_accept + 1)]
                generated.extend(cycle_emitted)
                cur_tok = torch.tensor([[cycle_emitted[-1]]], dtype=cur_tok.dtype, device=device)
            finally:
                cache.end_speculative_verify(n_reject=n_reject)
                if is_cuda:
                    torch.cuda.synchronize(device)
                verify_time_s += time.perf_counter() - t_v0

            if stop_on_eos and eos_token_id is not None and eos_token_id in cycle_emitted:
                eos_pos = cycle_emitted.index(eos_token_id)
                drop = len(cycle_emitted) - (eos_pos + 1)
                if drop > 0:
                    generated = generated[:-drop]
                break

    if is_cuda:
        torch.cuda.synchronize(device)
    total_time_s = time.perf_counter() - t_total_0

    emitted = len(generated)
    mean_tau = float(emitted) / float(verify_steps) if verify_steps > 0 else 0.0
    acc_rate = float(accepted_tokens) / float(draft_tokens) if draft_tokens > 0 else 1.0
    net_tok_s = float(emitted) / total_time_s if total_time_s > 0.0 else 0.0
    out_ids = ([init_id] + generated) if include_initial_token else generated

    return SpeculativeResult(
        token_ids=out_ids,
        accepted_tokens=accepted_tokens,
        draft_tokens=draft_tokens,
        emitted_tokens=emitted,
        verify_steps=verify_steps,
        mean_tau=mean_tau,
        acceptance_rate=acc_rate,
        draft_time_s=draft_time_s,
        verify_time_s=verify_time_s,
        total_time_s=total_time_s,
        net_tok_s=net_tok_s,
        target_policy=target_policy,
        draft_mode="vram_lru" if draft_top_k_pages > 0 else "vram_local_sink",
        telemetry=cache.telemetry(),
    )
