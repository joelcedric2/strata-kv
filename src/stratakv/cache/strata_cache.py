"""StrataKVCache (transformers.Cache subclass) and GQA-native tiled SDPA patch.

Provides:
- ``StrataKVCache``: Subclasses ``transformers.cache_utils.Cache`` with double-buffered
  async CUDA Streams, Quest/FMM per-page VRAM metadata, InfLLM VRAM FP16 page LRU,
  H-CD2/H-CD3/H-CD4 decode policies, prefill snapshot/restore, and exact telemetry.
- ``patch_qwen2_tiled_sdpa``: Context manager / clean patch replacing Qwen2Attention's
  full-sequence ``repeat_kv`` with GQA-native online-softmax tiled attention over
  ``SDPBackend.EFFICIENT_ATTENTION`` (Pascal sm_61 safe, <= 3.65 GiB @ 100k tokens).
"""

from __future__ import annotations

from functools import wraps
from typing import Any, Iterator, Optional

import torch
import torch.nn as nn
from transformers.cache_utils import Cache, CacheLayerMixin
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention, apply_rotary_pos_emb

from stratakv.cache.paged_allocator import LayerPagedState, LayerStagingSlot, PagedKVAllocator
from stratakv.cache.quantizer import dequantize_keys_pages, dequantize_values_pages
from stratakv.cache.sparse_selector import (
    VALID_DECODE_POLICIES,
    compute_boltzmann_head_entropy,
    fmm_far_field_contribution,
    quest_score_pages,
    seismic_dynamic_k,
    select_topk_pages_fair,
)
from stratakv.cache.vram_lru import VRAMPageLRU

_UNSET = object()


class StrataCacheLayer(CacheLayerMixin):
    """HuggingFace ``CacheLayerMixin`` adapter backed by a ``LayerPagedState``."""

    is_sliding = False
    is_compileable = False

    def __init__(self, state: LayerPagedState) -> None:
        super().__init__()
        self.state = state
        self.draft_tokens: int = 0

    @property
    def is_initialized(self) -> bool:
        return self.state.is_initialized

    @is_initialized.setter
    def is_initialized(self, value: bool) -> None:
        pass

    def lazy_initialization(self, key_states: torch.Tensor) -> None:
        if not self.state.is_initialized:
            self.state.lazy_init(key_states)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cache_kwargs: Optional[dict[str, Any]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.state.append(key_states, value_states)
        return key_states, value_states

    def get_mask_sizes(self, cache_position: torch.Tensor) -> tuple[int, int]:
        kv_offset = 0
        query_length = int(cache_position.shape[0])
        kv_length = self.get_seq_length() + query_length
        return kv_length, kv_offset

    def get_seq_length(self) -> int:
        return self.state.total_tokens + self.draft_tokens

    def get_max_cache_shape(self) -> int:
        return -1

    def reset(self) -> None:
        self.state.reset()


class StrataKVCache(Cache):
    """Tiered paged & quantized KV cache with sparse paging, VRAM LRU, and async prefetch."""

    def __init__(
        self,
        mode: str = "h_cd1_stratified",
        page_size: int = 32,
        sink_tokens: int = 16,
        residual_tokens: int = 128,
        local_window_tokens: int = 512,
        shallow_horizon_tokens: int = 16384,
        shallow_avg_bits: float = 3.0,
        group_size: int = 32,
        pin_memory: bool = True,
        enable_async_prefetch: bool = True,
        num_layers: int | None = None,
        config: Any | None = None,
        decode_policy: str = "dense",
        top_k_pages: int = 64,
        dense_layers: int = 2,
        lru_max_bytes: int | None = None,
        lru_total_slots: int | None = None,
        enable_quest_metadata: bool = True,
        enable_fmm_metadata: bool = False,
        fmm_entropy_threshold: float = 0.90,
        seismic_k_min: int = 8,
        seismic_k_max: int = 64,
        seismic_tau: float = 0.05,
        munch_rebalance_interval: int = 16,
        munch_alpha: float = 1.0,
        physarum_max_prefetch: int = 8,
        early_layer_count: int = 2,
        early_layer_top_k: int | None = None,
    ) -> None:
        if decode_policy not in VALID_DECODE_POLICIES:
            raise ValueError(f"Unsupported decode_policy {decode_policy!r}; expected one of {VALID_DECODE_POLICIES}.")
        num_kv_heads_cfg: int | None = None
        if config is not None:
            text_cfg = config.get_text_config(decoder=True) if hasattr(config, "get_text_config") else config
            if num_layers is None:
                num_layers = int(text_cfg.num_hidden_layers)
            num_kv_heads_cfg = int(getattr(text_cfg, "num_key_value_heads", 2))

        self.mode = mode
        self.num_layers = num_layers
        self.enable_async_prefetch = enable_async_prefetch
        self.decode_policy = decode_policy
        self.top_k_pages = top_k_pages
        self.dense_layers = dense_layers
        self.early_layer_count = early_layer_count
        self.early_layer_top_k = early_layer_top_k
        if lru_max_bytes is None:
            if num_kv_heads_cfg is not None and num_kv_heads_cfg >= 4:
                self.lru_max_bytes = 128 * 1024 * 1024
            else:
                eff_layers = num_layers if (num_layers is not None and num_layers > 28) else 28
                self.lru_max_bytes = (140 * 1024 * 1024 * eff_layers) // 28
        else:
            self.lru_max_bytes = lru_max_bytes
        self.lru_total_slots_override = lru_total_slots
        self.fmm_entropy_threshold = fmm_entropy_threshold
        self.seismic_k_min = seismic_k_min
        self.seismic_k_max = seismic_k_max
        self.seismic_tau = seismic_tau
        self.munch_rebalance_interval = munch_rebalance_interval
        self.munch_alpha = munch_alpha
        self.physarum_max_prefetch = physarum_max_prefetch

        use_fmm = bool(enable_fmm_metadata or decode_policy == "h_cd2_fmm")
        self.allocator = PagedKVAllocator(
            mode=mode,
            page_size=page_size,
            sink_tokens=sink_tokens,
            residual_tokens=residual_tokens,
            shallow_horizon_tokens=shallow_horizon_tokens,
            shallow_avg_bits=shallow_avg_bits,
            group_size=group_size,
            pin_memory=pin_memory,
            local_window_tokens=local_window_tokens,
            enable_quest_metadata=enable_quest_metadata,
            enable_fmm_metadata=use_fmm,
        )

        initial_layers: list[CacheLayerMixin] = []
        if num_layers is not None and num_layers > 0:
            for idx in range(num_layers):
                state = self.allocator.ensure_layer(idx)
                initial_layers.append(StrataCacheLayer(state))

        if initial_layers:
            super().__init__(layers=initial_layers, offloading=False)
        else:
            super().__init__(layer_class_to_replicate=self._make_next_layer, offloading=False)

        self.prefetch_stream: torch.cuda.Stream | None = None
        self._h2d_events: list[torch.cuda.Event | None] = [None, None]
        self._active_device: torch.device | None = None

        self.lru: VRAMPageLRU | None = None
        self._physarum_pending: dict[int, tuple[list[int], Any, Any, torch.cuda.Event | None]] = {}

        self._step_pages_fetched: int = 0
        self._step_dequant_pages: int = 0
        self._last_k_budgets: list[int] = []
        self._prefill_snapshot: dict[str, Any] | None = None
        self._spec_draft_active: bool = False
        self._spec_draft_top_k: int = 32
        self._spec_draft_k: dict[int, torch.Tensor] = {}
        self._spec_draft_v: dict[int, torch.Tensor] = {}
        self._spec_verify_active: bool = False
        self._spec_populate_draft_lru: bool = False
        self._spec_verify_top_k: int = 32
        self._spec_saved_policy: str | None = None

    def _make_next_layer(self) -> StrataCacheLayer:
        idx = len(self.allocator.layers)
        return StrataCacheLayer(self.allocator.ensure_layer(idx))

    def _ensure_layer_wrapper(self, layer_idx: int) -> StrataCacheLayer:
        while len(self.layers) <= layer_idx:
            idx = len(self.layers)
            state = self.allocator.ensure_layer(idx)
            self.layers.append(StrataCacheLayer(state))
        layer = self.layers[layer_idx]
        assert isinstance(layer, StrataCacheLayer)
        return layer

    def _ensure_cuda_stream(self, device: torch.device) -> None:
        if device.type != "cuda":
            return
        if self.prefetch_stream is None or self._active_device != device:
            self.prefetch_stream = torch.cuda.Stream(device=device)
            self._h2d_events = [None, None]
            self._active_device = device

    def _ensure_lru(self, state: LayerPagedState) -> VRAMPageLRU:
        n_layers = max(self.num_layers or 0, len(self.allocator.layers), 1)
        if self.lru is None:
            if self.lru_total_slots_override is not None:
                total_slots = self.lru_total_slots_override
            else:
                elem_size = torch.empty((), dtype=state.dtype).element_size()
                per_page_fp16 = 2 * state.batch_size * state.num_kv_heads * state.page_size * state.head_dim * elem_size
                total_slots = max(n_layers * 8, self.lru_max_bytes // max(1, per_page_fp16))
            budget_pol = "munch" if self.decode_policy == "h_cd4_munch_physarum" else "uniform"
            self.lru = VRAMPageLRU(
                num_layers=n_layers,
                total_slots=total_slots,
                dense_layers=self.dense_layers,
                budget_policy=budget_pol,
                rebalance_interval=self.munch_rebalance_interval,
                munch_alpha=self.munch_alpha,
                enable_physarum=(self.decode_policy == "h_cd4_munch_physarum"),
            )
        else:
            self.lru.ensure_num_layers(n_layers)

        self.lru.ensure_allocated(
            batch_size=state.batch_size,
            num_kv_heads=state.num_kv_heads,
            page_size=state.page_size,
            head_dim=state.head_dim,
            dtype=state.dtype,
            device=state.device,
        )
        return self.lru

    def set_decode_policy(
        self,
        decode_policy: str,
        dense_layers: int | None = None,
        early_layer_top_k: int | None | object = _UNSET,
    ) -> None:
        """Switch decode policy (and optional early-layer sparse overrides) on a prefilled cache."""
        if decode_policy not in VALID_DECODE_POLICIES:
            raise ValueError(f"Unsupported decode_policy {decode_policy!r}; expected one of {VALID_DECODE_POLICIES}.")
        self.decode_policy = decode_policy
        if dense_layers is not None:
            self.dense_layers = int(dense_layers)
        if early_layer_top_k is not _UNSET:
            self.early_layer_top_k = early_layer_top_k  # type: ignore[assignment]
        if decode_policy == "h_cd2_fmm":
            self.allocator.ensure_fmm_metadata()
        if self.lru is not None:
            self.lru.clear_entries(reset_stats=True)
            self.lru.set_policy(
                budget_policy="munch" if decode_policy == "h_cd4_munch_physarum" else "uniform",
                enable_physarum=(decode_policy == "h_cd4_munch_physarum"),
                dense_layers=self.dense_layers,
            )
        self._physarum_pending.clear()
        self._step_pages_fetched = 0
        self._step_dequant_pages = 0
        self._last_k_budgets.clear()

    def snapshot_prefill(self) -> None:
        """Save lightweight CPU snapshot at the end of prefill for zero-cost decode rollbacks."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._prefill_snapshot = {
            "pcie_h2d_bytes": self.allocator.pcie_h2d_bytes,
            "layers": [layer.snapshot_state() for layer in self.allocator.layers],
        }

    def restore_prefill(self) -> None:
        """Roll back decode state/LRU/telemetry to the saved prefill snapshot."""
        if self._prefill_snapshot is None:
            raise RuntimeError("restore_prefill() called before snapshot_prefill().")
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.end_speculative_draft()
        self._spec_verify_active = False
        self._spec_saved_policy = None
        layer_snaps = self._prefill_snapshot["layers"]
        for layer, snap in zip(self.allocator.layers, layer_snaps):
            layer.restore_state(snap)
        self.allocator.pcie_h2d_bytes = int(self._prefill_snapshot["pcie_h2d_bytes"])
        for slot in self.allocator.staging_slots:
            slot.reset()
        self._h2d_events = [None, None]
        self._physarum_pending.clear()
        if self.lru is not None:
            self.lru.clear_entries(reset_stats=True)
        self._step_pages_fetched = 0
        self._step_dequant_pages = 0
        self._last_k_budgets.clear()

    def prepare_layer(
        self,
        layer_idx: int,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cache_kwargs: Optional[dict[str, Any]] = None,
        allow_flush: bool = True,
    ) -> LayerStagingSlot | None:
        """Append new KV states, wait on prefetched staging slot, and prefetch layer+1 (dense path)."""
        wrapper = self._ensure_layer_wrapper(layer_idx)
        state = wrapper.state
        state.append(key_states, value_states, allow_flush=(allow_flush and not self._spec_verify_active))
        self.allocator.maybe_auto_calibrate(expected_num_layers=self.num_layers)

        device = key_states.device
        slot_idx = layer_idx % 2

        if device.type == "cuda":
            self._ensure_cuda_stream(device)
            ev = self._h2d_events[slot_idx]
            if ev is not None:
                torch.cuda.current_stream(device).wait_event(ev)
                self._h2d_events[slot_idx] = None

            slot: LayerStagingSlot | None = None
            if state.has_offloaded_pages:
                prev_h2d = self.allocator.pcie_h2d_bytes
                slot = self.allocator.stage_layer(layer_idx, slot_idx, non_blocking=False)
                if self.allocator.pcie_h2d_bytes > prev_h2d:
                    self._step_pages_fetched += state.offloaded_page_count
                if state.mode != "h_cd1_stratified":
                    self._step_dequant_pages += state.offloaded_page_count

            total_layers = self.num_layers or len(self.allocator.layers)
            if self.enable_async_prefetch and total_layers > 1 and len(self.allocator.layers) > 1:
                if self.decode_policy == "dense" or key_states.shape[-2] > 1:
                    next_idx = (layer_idx + 1) % len(self.allocator.layers)
                    do_prefetch = next_idx != layer_idx and self.allocator.layers[next_idx].has_offloaded_pages
                else:
                    next_idx = (layer_idx + 1) % max(1, self.dense_layers)
                    do_prefetch = (
                        self.dense_layers > 1
                        and next_idx != layer_idx
                        and next_idx < len(self.allocator.layers)
                        and self.allocator.layers[next_idx].has_offloaded_pages
                    )
                if do_prefetch:
                    next_slot = next_idx % 2
                    cur_stream = torch.cuda.current_stream(device)
                    assert self.prefetch_stream is not None
                    self.prefetch_stream.wait_stream(cur_stream)
                    with torch.cuda.stream(self.prefetch_stream):
                        self.allocator.stage_layer(next_idx, next_slot, non_blocking=True)
                        self._h2d_events[next_slot] = self.prefetch_stream.record_event()

            return slot

        if state.has_offloaded_pages:
            self._step_pages_fetched += state.offloaded_page_count
            self._step_dequant_pages += state.offloaded_page_count
            return self.allocator.stage_layer(layer_idx, slot_idx, non_blocking=False)
        return None

    def _consume_physarum_prefetch(self, layer_idx: int, state: LayerPagedState, lru: VRAMPageLRU) -> None:
        pending = self._physarum_pending.pop(layer_idx, None)
        if pending is None:
            return
        pids, kb, vb, ev = pending
        if ev is not None and state.device.type == "cuda":
            torch.cuda.current_stream(state.device).wait_event(ev)
        if not pids:
            return
        k_fp16 = dequantize_keys_pages(kb, out_dtype=state.dtype)
        v_fp16 = dequantize_values_pages(vb, out_dtype=state.dtype)
        m = len(pids)
        k_5d = k_fp16.reshape(state.batch_size, state.num_kv_heads, m, state.page_size, state.head_dim).permute(2, 0, 1, 3, 4)
        v_5d = v_fp16.reshape(state.batch_size, state.num_kv_heads, m, state.page_size, state.head_dim).permute(2, 0, 1, 3, 4)
        lru.insert_pages(layer_idx, pids, k_5d, v_5d, count_fetch=True)

    def _schedule_physarum_prefetch(
        self,
        layer_idx: int,
        state: LayerPagedState,
        lru: VRAMPageLRU,
        seed_pages: list[int],
    ) -> None:
        if layer_idx in self._physarum_pending or self.physarum_max_prefetch <= 0:
            return
        cached_set = set(lru.layer_caches[layer_idx].keys())
        cand_cap = state.candidate_page_count
        next_pids = lru.physarum.predict_neighbors(
            layer_idx,
            seed_pages=seed_pages,
            exclude_pages=cached_set,
            max_prefetch=self.physarum_max_prefetch,
        )
        next_pids = [p for p in next_pids if 0 <= p < cand_cap]
        if not next_pids or "main" not in state.slabs:
            return

        if state.device.type == "cuda" and self.enable_async_prefetch:
            self._ensure_cuda_stream(state.device)
            assert self.prefetch_stream is not None
            with torch.cuda.stream(self.prefetch_stream):
                kb, vb, h2d = state.slabs["main"].gather_pages(next_pids, device=state.device, non_blocking=True)
                self.allocator.pcie_h2d_bytes += h2d
                ev = self.prefetch_stream.record_event()
            self._physarum_pending[layer_idx] = (next_pids, kb, vb, ev)
        else:
            kb, vb, h2d = state.slabs["main"].gather_pages(next_pids, device=state.device, non_blocking=False)
            self.allocator.pcie_h2d_bytes += h2d
            self._physarum_pending[layer_idx] = (next_pids, kb, vb, None)
        lru.physarum_prefetches += len(next_pids)

    def prepare_sparse_decode(
        self,
        layer_idx: int,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        num_kv_groups: int,
        scaling: float,
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], tuple[torch.Tensor, torch.Tensor] | None]:
        """Execute query-aware sparse page selection + VRAM LRU + optional FMM for decode."""
        wrapper = self._ensure_layer_wrapper(layer_idx)
        state = wrapper.state
        state.append(key_states, value_states, allow_flush=not self._spec_verify_active)

        lru = self._ensure_lru(state)
        self._consume_physarum_prefetch(layer_idx, state, lru)

        n_cand = state.candidate_page_count
        fmm_far: tuple[torch.Tensor, torch.Tensor] | None = None
        hit_pages: list[int] = []
        hit_slots: list[int] = []
        miss_pages: list[int] = []
        selected_pages: list[int] = []
        k_deq: torch.Tensor | None = None
        v_deq: torch.Tensor | None = None

        if n_cand > 0 and "main" in state.slabs and state.meta.k_min is not None and state.meta.k_max is not None:
            k_min = state.meta.k_min[:n_cand]
            k_max = state.meta.k_max[:n_cand]
            kv_scores = quest_score_pages(
                query_states,
                k_min=k_min,
                k_max=k_max,
                num_kv_groups=num_kv_groups,
                scaling=scaling,
            )

            base_top_k = (
                self.early_layer_top_k
                if (self.early_layer_top_k is not None and layer_idx < self.early_layer_count)
                else self.top_k_pages
            )

            sparse_head_mask: torch.Tensor | None = None
            if self.decode_policy == "quest_lru":
                k_eff = min(base_top_k, n_cand)
                selected_pages = select_topk_pages_fair(kv_scores, k=k_eff)
            elif self.decode_policy == "h_cd3_seismic":
                ref_k = state.local_k if (state.local_k is not None and state.local_k.shape[-2] > 0) else state.res_k
                assert ref_k is not None and ref_k.shape[-2] > 0
                q_g = query_states.reshape(state.batch_size, state.num_kv_heads, num_kv_groups, state.head_dim)
                s_loc = torch.matmul(q_g * (scaling * 0.25), ref_k.transpose(-2, -1)).float() * 4.0
                local_ref = s_loc.amax(dim=(-2, -1))
                eff_k_max = (
                    max(self.seismic_k_max, base_top_k)
                    if (self.early_layer_top_k is not None and layer_idx < self.early_layer_count)
                    else self.seismic_k_max
                )
                k_eff, _ = seismic_dynamic_k(
                    kv_scores,
                    local_scores_ref=local_ref,
                    k_min=self.seismic_k_min,
                    k_max=eff_k_max,
                    tau_seis=self.seismic_tau,
                )
                selected_pages = select_topk_pages_fair(kv_scores, k=k_eff)
            elif self.decode_policy == "h_cd2_fmm":
                if state.head_entropy is not None:
                    kv_ent = state.head_entropy.reshape(state.num_kv_heads, num_kv_groups).amin(dim=-1)
                    sparse_head_mask = kv_ent <= self.fmm_entropy_threshold
                k_eff = min(base_top_k, n_cand)
                selected_pages = select_topk_pages_fair(kv_scores, k=k_eff, head_mask=sparse_head_mask)
                if state.meta.k_mean is not None and state.meta.v_mean is not None:
                    fmm_far = fmm_far_field_contribution(
                        query_states=query_states,
                        k_mean=state.meta.k_mean[:n_cand],
                        v_mean=state.meta.v_mean[:n_cand],
                        page_size=state.page_size,
                        num_kv_groups=num_kv_groups,
                        scaling=scaling,
                        selected_indices=selected_pages,
                    )
            elif self.decode_policy == "h_cd4_munch_physarum":
                k_eff = min(base_top_k, n_cand)
                selected_pages = select_topk_pages_fair(kv_scores, k=k_eff)
            else:
                raise ValueError(f"Unexpected decode_policy {self.decode_policy!r}")

            self._last_k_budgets.append(len(selected_pages))
            if len(self._last_k_budgets) > 128:
                self._last_k_budgets = self._last_k_budgets[-128:]

            if selected_pages:
                hit_pages, hit_slots, miss_pages = lru.lookup(layer_idx, selected_pages)
                if miss_pages:
                    kb_m, vb_m, h2d = state.slabs["main"].gather_pages(
                        miss_pages,
                        device=state.device,
                        non_blocking=False,
                    )
                    self.allocator.pcie_h2d_bytes += h2d
                    k_deq = dequantize_keys_pages(kb_m, out_dtype=state.dtype)
                    v_deq = dequantize_values_pages(vb_m, out_dtype=state.dtype)

                if self.decode_policy == "h_cd4_munch_physarum":
                    lru.physarum.reinforce_and_decay(layer_idx, selected_pages)
                    self._schedule_physarum_prefetch(layer_idx, state, lru, seed_pages=hit_pages or selected_pages)

        k_cat, v_cat = lru.assemble_sparse_kv(
            layer_idx=layer_idx,
            sink_k=state.sink_k,
            sink_v=state.sink_v,
            hit_slots=hit_slots,
            miss_pages=miss_pages,
            k_miss_flat=k_deq,
            v_miss_flat=v_deq,
            local_k=state.local_k,
            local_v=state.local_v,
            res_k=state.res_k,
            res_v=state.res_v,
        )
        tiles: list[tuple[torch.Tensor, torch.Tensor]] = [(k_cat, v_cat)] if k_cat.shape[-2] > 0 else []

        total_layers = self.num_layers or len(self.allocator.layers)
        if layer_idx == total_layers - 1:
            lru.end_decode_step()

        return tiles, fmm_far

    def update_prefill_entropy(
        self,
        layer_idx: int,
        query_states: torch.Tensor,
        num_kv_groups: int,
        scaling: float,
    ) -> None:
        """Calibrate normalized Boltzmann head entropy H_h during prefill chunks."""
        if layer_idx >= len(self.allocator.layers):
            return
        state = self.allocator.layers[layer_idx]
        n_cand = state.candidate_page_count
        if n_cand < 8:
            return
        if state.meta.k_mean is not None:
            k_sum = state.meta.k_mean[:n_cand]
        elif state.meta.k_min is not None and state.meta.k_max is not None:
            k_sum = 0.5 * (state.meta.k_min[:n_cand] + state.meta.k_max[:n_cand])
        else:
            return
        ent = compute_boltzmann_head_entropy(query_states, k_sum, num_kv_groups=num_kv_groups, scaling=scaling)
        if state.head_entropy is None:
            state.head_entropy = ent.detach()
        else:
            state.head_entropy = 0.7 * state.head_entropy + 0.3 * ent.detach()

    def iter_fp16_kv_tiles(
        self,
        layer_idx: int,
        slot: LayerStagingSlot | None,
        tile_size: int = 8192,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, int, int]]:
        """Yield FP16 ``(k_tile, v_tile, start_pos, end_pos)`` tiles for ``layer_idx``."""
        state = self.allocator.layers[layer_idx]
        return state.iter_fp16_kv_tiles(slot=slot, tile_size=tile_size)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: Optional[dict[str, Any]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Standard ``Cache.update`` returning full FP16 (K, V) tensors for compatibility."""
        slot = self.prepare_layer(layer_idx, key_states, value_states, cache_kwargs)
        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        for kt, vt, _, _ in self.iter_fp16_kv_tiles(layer_idx, slot=slot, tile_size=16384):
            k_parts.append(kt)
            v_parts.append(vt)
        if len(k_parts) == 1:
            return k_parts[0], v_parts[0]
        return torch.cat(k_parts, dim=-2), torch.cat(v_parts, dim=-2)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if layer_idx >= len(self.allocator.layers):
            return 0
        base = self.allocator.layers[layer_idx].total_tokens
        if self._spec_draft_active and layer_idx in self._spec_draft_k:
            base += int(self._spec_draft_k[layer_idx].shape[-2])
        return base

    def get_mask_sizes(self, cache_position: torch.Tensor, layer_idx: int) -> tuple[int, int]:
        if layer_idx >= len(self.allocator.layers):
            return int(cache_position.shape[0]), 0
        return self.layers[layer_idx].get_mask_sizes(cache_position)

    def get_max_cache_shape(self, layer_idx: int = 0) -> int:
        return -1

    def reset(self) -> None:
        self._h2d_events = [None, None]
        self._physarum_pending.clear()
        self.end_speculative_draft()
        self._spec_verify_active = False
        self._spec_saved_policy = None
        self.allocator.reset()
        if self.lru is not None:
            self.lru.clear_entries(reset_stats=True)
        self._step_pages_fetched = 0
        self._step_dequant_pages = 0
        self._last_k_budgets.clear()
        self._prefill_snapshot = None

    @property
    def is_speculative_draft_active(self) -> bool:
        return self._spec_draft_active

    def prepare_speculative_draft_pool(self, draft_top_k_pages: int = 32) -> None:
        if draft_top_k_pages <= 0 or self.lru is not None:
            return
        init_state = next((l for l in self.allocator.layers if l.is_initialized), None)
        if init_state is None:
            return
        n_layers = max(self.num_layers or 0, len(self.allocator.layers), 1)
        total_slots = max(n_layers * max(16, min(draft_top_k_pages, 64)), n_layers * 16)
        self.lru = VRAMPageLRU(
            num_layers=n_layers,
            total_slots=total_slots,
            dense_layers=0,
            budget_policy="uniform",
            enable_physarum=False,
        )
        self.lru.ensure_allocated(
            batch_size=init_state.batch_size,
            num_kv_heads=init_state.num_kv_heads,
            page_size=init_state.page_size,
            head_dim=init_state.head_dim,
            dtype=init_state.dtype,
            device=init_state.device,
        )

    def begin_speculative_draft(self, draft_top_k_pages: int = 32) -> None:
        self._spec_draft_active = True
        self._spec_draft_top_k = draft_top_k_pages
        self._spec_draft_k.clear()
        self._spec_draft_v.clear()
        for layer in self.layers:
            if isinstance(layer, StrataCacheLayer):
                layer.draft_tokens = 0

    def end_speculative_draft(self) -> None:
        self._spec_draft_active = False
        self._spec_draft_k.clear()
        self._spec_draft_v.clear()
        for layer in self.layers:
            if isinstance(layer, StrataCacheLayer):
                layer.draft_tokens = 0

    def begin_speculative_verify(
        self,
        target_policy: str | None = None,
        populate_draft_lru: bool = True,
        draft_top_k_pages: int = 32,
    ) -> None:
        if target_policy is not None:
            if target_policy not in VALID_DECODE_POLICIES:
                raise ValueError(f"Unsupported target_policy {target_policy!r}")
            if target_policy != self.decode_policy:
                self._spec_saved_policy = self.decode_policy
                self.decode_policy = target_policy
                if target_policy == "h_cd2_fmm":
                    self.allocator.ensure_fmm_metadata()
        self._spec_verify_active = True
        self._spec_populate_draft_lru = populate_draft_lru
        self._spec_verify_top_k = draft_top_k_pages

    def end_speculative_verify(self, n_reject: int = 0) -> None:
        for layer in self.allocator.layers:
            if n_reject > 0:
                layer.rollback_unflushed(n_reject)
            layer.flush_residual_pages()
        if self._spec_saved_policy is not None:
            self.decode_policy = self._spec_saved_policy
            self._spec_saved_policy = None
        self._spec_verify_active = False

    def prepare_draft_step(
        self,
        layer_idx: int,
        query_states: torch.Tensor,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        num_kv_groups: int,
        scaling: float,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        wrapper = self._ensure_layer_wrapper(layer_idx)
        state = wrapper.state
        prev_k = self._spec_draft_k.get(layer_idx)
        if prev_k is None:
            cur_dk = key_states
            cur_dv = value_states
        else:
            cur_dk = torch.cat([prev_k, key_states], dim=-2)
            cur_dv = torch.cat([self._spec_draft_v[layer_idx], value_states], dim=-2)
        self._spec_draft_k[layer_idx] = cur_dk
        self._spec_draft_v[layer_idx] = cur_dv
        wrapper.draft_tokens = int(cur_dk.shape[-2])

        tiles: list[tuple[torch.Tensor, torch.Tensor]] = []
        if state.sink_k is not None and state.sink_v is not None and state.sink_k.shape[-2] > 0:
            tiles.append((state.sink_k, state.sink_v))

        if self.lru is not None and self._spec_draft_top_k > 0 and layer_idx < len(self.lru.layer_caches):
            cached = self.lru.layer_caches[layer_idx]
            if cached:
                if len(cached) <= self._spec_draft_top_k:
                    sel_slots = list(cached.values())
                elif state.meta.k_min is not None and state.meta.k_max is not None:
                    cached_pids = list(cached.keys())
                    pid_t = torch.tensor(cached_pids, device=state.device, dtype=torch.long)
                    sub_scores = quest_score_pages(
                        query_states,
                        k_min=state.meta.k_min.index_select(0, pid_t),
                        k_max=state.meta.k_max.index_select(0, pid_t),
                        num_kv_groups=num_kv_groups,
                        scaling=scaling,
                    )
                    top_local = select_topk_pages_fair(sub_scores, k=min(self._spec_draft_top_k, len(cached_pids)))
                    sel_slots = [cached[cached_pids[idx]] for idx in top_local]
                else:
                    sel_slots = list(cached.values())[-self._spec_draft_top_k :]
                k_lru, v_lru = self.lru.gather_kv(sel_slots)
                if k_lru.shape[-2] > 0:
                    tiles.append((k_lru, v_lru))

        if state.local_k is not None and state.local_v is not None and state.local_k.shape[-2] > 0:
            tiles.append((state.local_k, state.local_v))
        if state.res_k is not None and state.res_v is not None and state.res_k.shape[-2] > 0:
            tiles.append((state.res_k, state.res_v))
        tiles.append((cur_dk, cur_dv))
        return tiles

    def iter_verify_tiles_and_seed_lru(
        self,
        layer_idx: int,
        slot: LayerStagingSlot | None,
        query_states: torch.Tensor,
        num_kv_groups: int,
        scaling: float,
        tile_size: int = 8192,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, int, int]]:
        base_iter = self.iter_fp16_kv_tiles(layer_idx, slot=slot, tile_size=tile_size)
        if not (self._spec_verify_active and self._spec_populate_draft_lru and self._spec_verify_top_k > 0):
            yield from base_iter
            return

        state = self.allocator.layers[layer_idx]
        if self.lru is None:
            self.prepare_speculative_draft_pool(self._spec_verify_top_k)
        if (
            self.lru is None
            or layer_idx >= len(self.lru.layer_budgets)
            or self.lru.layer_budgets[layer_idx] <= 0
            or state.candidate_page_count <= 0
            or state.meta.k_min is None
            or state.meta.k_max is None
        ):
            yield from base_iter
            return

        n_cand = state.candidate_page_count
        q_last = query_states[:, :, -1:, :]
        kv_scores = quest_score_pages(
            q_last,
            k_min=state.meta.k_min[:n_cand],
            k_max=state.meta.k_max[:n_cand],
            num_kv_groups=num_kv_groups,
            scaling=scaling,
        )
        k_seed = min(self._spec_verify_top_k, self.lru.layer_budgets[layer_idx], n_cand)
        top_pids = select_topk_pages_fair(kv_scores, k=k_seed)
        _, _, miss_pages = self.lru.lookup(layer_idx, top_pids, touch=True, count_stats=False)
        miss_set = set(miss_pages)
        if not miss_set:
            yield from base_iter
            return

        s_len = int(state.sink_k.shape[-2]) if state.sink_k is not None else 0
        p_size = state.page_size
        offload_end = s_len + state.offloaded_page_count * p_size
        for kt, vt, start_pos, end_pos in base_iter:
            if start_pos >= s_len and end_pos <= offload_end and (end_pos - start_pos) % p_size == 0:
                p0 = (start_pos - s_len) // p_size
                p1 = (end_pos - s_len) // p_size
                local_hits = [p for p in miss_pages if p0 <= p < p1]
                if local_hits:
                    n_tile_pages = p1 - p0
                    rel_idx = torch.tensor([p - p0 for p in local_hits], device=kt.device, dtype=torch.long)
                    kt_p = kt.reshape(state.batch_size, state.num_kv_heads, n_tile_pages, p_size, state.head_dim)
                    vt_p = vt.reshape(state.batch_size, state.num_kv_heads, n_tile_pages, p_size, state.head_dim)
                    k_seed_blk = kt_p.index_select(2, rel_idx).permute(2, 0, 1, 3, 4)
                    v_seed_blk = vt_p.index_select(2, rel_idx).permute(2, 0, 1, 3, 4)
                    self.lru.insert_pages(layer_idx, local_hits, k_seed_blk, v_seed_blk, count_fetch=False)
            yield kt, vt, start_pos, end_pos

    def calibrate_water_filling(self) -> list[list[int]]:
        return self.allocator.calibrate_water_filling()

    @property
    def vram_kv_bytes(self) -> int:
        lru_bytes = self.lru.allocated_bytes if self.lru is not None else 0
        return self.allocator.vram_kv_bytes + lru_bytes

    @property
    def ram_kv_bytes(self) -> int:
        return self.allocator.ram_kv_bytes

    @property
    def pcie_h2d_bytes(self) -> int:
        return self.allocator.pcie_h2d_bytes

    @property
    def pcie_d2h_bytes(self) -> int:
        return self.allocator.pcie_d2h_bytes

    def telemetry(self) -> dict[str, Any]:
        mib = 1024.0 * 1024.0
        seq_len = self.get_seq_length(0)
        lru = self.lru
        lru_hits = lru.lru_hits if lru is not None else 0
        lru_misses = lru.lru_misses if lru is not None else 0
        lru_hit_rate = lru.lru_hit_rate if lru is not None else 0.0
        pages_fetched = self._step_pages_fetched + (lru.pages_fetched if lru is not None else 0)
        dequant_pages = self._step_dequant_pages + (lru.dequant_pages if lru is not None else 0)
        lru_bytes = lru.allocated_bytes if lru is not None else 0
        meta_bytes = sum(l.meta.vram_bytes for l in self.allocator.layers)

        return {
            "mode": self.mode,
            "decode_policy": self.decode_policy,
            "dense_layers": self.dense_layers,
            "early_layer_count": self.early_layer_count,
            "early_layer_top_k": self.early_layer_top_k,
            "seq_len": seq_len,
            "num_layers": len(self.allocator.layers),
            "vram_kv_bytes": self.vram_kv_bytes,
            "ram_kv_bytes": self.ram_kv_bytes,
            "pcie_h2d_bytes": self.pcie_h2d_bytes,
            "pcie_d2h_bytes": self.pcie_d2h_bytes,
            "vram_kv_mib": round(self.vram_kv_bytes / mib, 3),
            "ram_kv_mib": round(self.ram_kv_bytes / mib, 3),
            "pcie_h2d_mib": round(self.pcie_h2d_bytes / mib, 3),
            "pcie_d2h_mib": round(self.pcie_d2h_bytes / mib, 3),
            "lru_vram_mib": round(lru_bytes / mib, 3),
            "metadata_vram_mib": round(meta_bytes / mib, 3),
            "lru_hits": lru_hits,
            "lru_misses": lru_misses,
            "lru_hit_rate": round(lru_hit_rate, 4),
            "pages_fetched": pages_fetched,
            "dequant_pages": dequant_pages,
            "rebalance_count": lru.rebalance_count if lru is not None else 0,
            "physarum_prefetches": lru.physarum_prefetches if lru is not None else 0,
            "mean_k_budget": round(sum(self._last_k_budgets) / len(self._last_k_budgets), 2)
            if self._last_k_budgets
            else None,
            "layer_budgets": list(lru.layer_budgets) if lru is not None else [],
        }


def _build_tile_bias(
    attention_mask: Optional[torch.Tensor],
    q_len: int,
    kv_len: int,
    start_pos: int,
    end_pos: int,
    is_causal: bool,
    batch_size: int,
    num_kv_heads: int,
    num_kv_groups: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[bool, Optional[torch.Tensor]]:
    """Return ``(skip_tile, attn_bias)`` expanded for GQA-native ``[B, H_kv, G*q_len, tile_len]``."""
    tile_len = end_pos - start_pos
    neg_inf = -1e9 if dtype == torch.float32 else float(torch.finfo(dtype).min)

    if attention_mask is not None:
        tile_mask = attention_mask[:, :, :, start_pos:end_pos]
        if tile_mask.dtype == torch.bool:
            if bool(tile_mask.all()):
                return False, None
            if not bool(tile_mask.any()):
                return True, None
            tile_f = torch.zeros(tile_mask.shape, dtype=dtype, device=device).masked_fill(~tile_mask, neg_inf)
        else:
            tile_f = tile_mask.to(dtype=dtype, device=device)

        bias = (
            tile_f.unsqueeze(2)
            .expand(batch_size, 1, num_kv_groups, q_len, tile_len)
            .reshape(batch_size, 1, num_kv_groups * q_len, tile_len)
            .expand(batch_size, num_kv_heads, num_kv_groups * q_len, tile_len)
        )
        return False, bias

    if q_len <= 1 or not is_causal:
        return False, None

    q_start = kv_len - q_len
    if start_pos >= kv_len:
        return True, None
    if end_pos <= q_start:
        return False, None

    q_pos = torch.arange(q_start, kv_len, device=device).unsqueeze(1)
    k_pos = torch.arange(start_pos, end_pos, device=device).unsqueeze(0)
    allowed = k_pos <= q_pos
    if bool(allowed.all()):
        return False, None
    if not bool(allowed.any()):
        return True, None

    tile_f = torch.zeros((1, 1, q_len, tile_len), dtype=dtype, device=device).masked_fill(
        ~allowed.unsqueeze(0).unsqueeze(0), neg_inf
    )
    bias = (
        tile_f.unsqueeze(2)
        .expand(batch_size, 1, num_kv_groups, q_len, tile_len)
        .reshape(batch_size, 1, num_kv_groups * q_len, tile_len)
        .expand(batch_size, num_kv_heads, num_kv_groups * q_len, tile_len)
    )
    return False, bias


def _merge_online_softmax(
    acc_o: torch.Tensor | None,
    acc_lse: torch.Tensor | None,
    out_t_f: torch.Tensor,
    lse_t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if acc_o is None:
        return out_t_f, lse_t
    assert acc_lse is not None
    m_new = torch.maximum(acc_lse, lse_t)
    w1 = torch.exp(acc_lse - m_new)
    w2 = torch.exp(lse_t - m_new)
    denom = w1 + w2
    return (acc_o * w1 + out_t_f * w2) / denom, m_new + torch.log(denom)


def _sparse_decode_gqa_sdpa(
    query_states: torch.Tensor,
    tiles: list[tuple[torch.Tensor, torch.Tensor]],
    fmm_far: tuple[torch.Tensor, torch.Tensor] | None,
    num_kv_groups: int,
    scaling: float,
) -> torch.Tensor:
    """Fast GQA-native decode attention over selected sparse tiles + optional FMM monopoles."""
    bsz, num_q_heads, q_len, head_dim = query_states.shape
    assert q_len == 1
    num_kv_heads = num_q_heads // num_kv_groups
    q_grouped = query_states.reshape(bsz, num_kv_heads, num_kv_groups, head_dim)
    is_cuda = query_states.is_cuda

    acc_o: torch.Tensor | None = None
    acc_lse: torch.Tensor | None = None

    if tiles:
        k_cat = tiles[0][0] if len(tiles) == 1 else torch.cat([t[0] for t in tiles], dim=-2)
        v_cat = tiles[0][1] if len(tiles) == 1 else torch.cat([t[1] for t in tiles], dim=-2)
        if is_cuda:
            q_dec = q_grouped * (scaling * 0.25)
            scores = torch.matmul(q_dec, k_cat.transpose(-2, -1)).float() * 4.0
            lse_t = torch.logsumexp(scores, dim=-1, keepdim=True)
            probs = torch.exp(scores - lse_t).to(query_states.dtype)
            out_t_f = torch.matmul(probs, v_cat).float()
        else:
            scores = torch.matmul(q_grouped.float(), k_cat.float().transpose(-2, -1)) * scaling
            lse_t = torch.logsumexp(scores, dim=-1, keepdim=True)
            probs = torch.exp(scores - lse_t)
            out_t_f = torch.matmul(probs, v_cat.float())
        acc_o, acc_lse = _merge_online_softmax(acc_o, acc_lse, out_t_f, lse_t)

    if fmm_far is not None:
        fmm_out, fmm_lse = fmm_far
        acc_o, acc_lse = _merge_online_softmax(acc_o, acc_lse, fmm_out, fmm_lse)

    if acc_o is None:
        return torch.zeros((bsz, 1, num_q_heads, head_dim), dtype=query_states.dtype, device=query_states.device)

    return (
        acc_o.to(query_states.dtype)
        .reshape(bsz, num_q_heads, 1, head_dim)
        .transpose(1, 2)
        .contiguous()
    )


def _tiled_gqa_sdpa(
    query_states: torch.Tensor,
    tile_iter: Iterator[tuple[torch.Tensor, torch.Tensor, int, int]],
    attention_mask: Optional[torch.Tensor],
    kv_len: int,
    num_kv_groups: int,
    scaling: float,
    dropout_p: float,
    is_causal: bool,
) -> torch.Tensor:
    """Online-softmax tiled attention using GQA-native query reshaping (zero repeat_kv)."""
    bsz, num_q_heads, q_len, head_dim = query_states.shape
    num_kv_heads = num_q_heads // num_kv_groups
    g_q_len = num_kv_groups * q_len

    q_grouped = query_states.reshape(bsz, num_kv_heads, g_q_len, head_dim).contiguous()
    is_cuda = query_states.is_cuda
    use_cuda_decode_gemv = is_cuda and q_len <= 16 and dropout_p == 0.0
    use_cuda_efficient_fp32 = is_cuda and not use_cuda_decode_gemv

    q_eff_fp32 = q_grouped.float() if use_cuda_efficient_fp32 else None
    bias_dtype = torch.float32 if use_cuda_efficient_fp32 else query_states.dtype

    acc_o: torch.Tensor | None = None
    acc_lse: torch.Tensor | None = None

    for k_tile, v_tile, start_pos, end_pos in tile_iter:
        skip, tile_bias = _build_tile_bias(
            attention_mask=attention_mask,
            q_len=q_len,
            kv_len=kv_len,
            start_pos=start_pos,
            end_pos=end_pos,
            is_causal=is_causal,
            batch_size=bsz,
            num_kv_heads=num_kv_heads,
            num_kv_groups=num_kv_groups,
            dtype=bias_dtype,
            device=query_states.device,
        )
        if skip:
            continue

        k_t = k_tile.contiguous()
        v_t = v_tile.contiguous()

        if use_cuda_decode_gemv:
            q_dec = q_grouped * (scaling * 0.25)
            scores = torch.matmul(q_dec, k_t.transpose(-2, -1)).float() * 4.0
            if tile_bias is not None:
                scores = scores + tile_bias.float()
            lse_t = torch.logsumexp(scores, dim=-1, keepdim=True)
            probs = torch.exp(scores - lse_t).to(query_states.dtype)
            out_t_f = torch.matmul(probs, v_t).float()
        elif use_cuda_efficient_fp32:
            assert q_eff_fp32 is not None
            tile_len = int(k_t.shape[-2])
            if tile_bias is not None and (tile_len % 4 != 0 or tile_bias.stride(-2) % 4 != 0):
                if tile_len <= 512 and q_len <= 512:
                    scores = torch.matmul(q_eff_fp32, k_t.float().transpose(-2, -1)) * scaling
                    scores = scores + tile_bias
                    lse_t = torch.logsumexp(scores, dim=-1, keepdim=True)
                    probs = torch.exp(scores - lse_t)
                    out_t_f = torch.matmul(probs, v_t.float())
                else:
                    pad = (4 - (tile_len % 4)) % 4
                    k_pad = torch.nn.functional.pad(k_t.float(), (0, 0, 0, pad))
                    v_pad = torch.nn.functional.pad(v_t.float(), (0, 0, 0, pad))
                    b_pad = torch.nn.functional.pad(tile_bias, (0, pad), value=-1e9).contiguous()
                    out_t_f, lse_t, _, _ = torch.ops.aten._scaled_dot_product_efficient_attention(
                        q_eff_fp32,
                        k_pad,
                        v_pad,
                        b_pad,
                        True,
                        dropout_p=dropout_p,
                        is_causal=False,
                        scale=scaling,
                    )
                    lse_t = lse_t[:, :, :g_q_len].unsqueeze(-1)
            else:
                out_t_f, lse_t, _, _ = torch.ops.aten._scaled_dot_product_efficient_attention(
                    q_eff_fp32,
                    k_t.float(),
                    v_t.float(),
                    tile_bias,
                    True,
                    dropout_p=dropout_p,
                    is_causal=False,
                    scale=scaling,
                )
                lse_t = lse_t[:, :, :g_q_len].unsqueeze(-1)
        else:
            scores = torch.matmul(q_grouped.float(), k_t.float().transpose(-2, -1)) * scaling
            if tile_bias is not None:
                scores = scores + tile_bias.float()
            lse_t = torch.logsumexp(scores, dim=-1, keepdim=True)
            probs = torch.exp(scores - lse_t)
            out_t_f = torch.matmul(probs, v_t.float())

        acc_o, acc_lse = _merge_online_softmax(acc_o, acc_lse, out_t_f, lse_t)

    if acc_o is None:
        return torch.zeros((bsz, q_len, num_q_heads, head_dim), dtype=query_states.dtype, device=query_states.device)

    return (
        acc_o.to(query_states.dtype)
        .reshape(bsz, num_kv_heads, num_kv_groups, q_len, head_dim)
        .reshape(bsz, num_q_heads, q_len, head_dim)
        .transpose(1, 2)
        .contiguous()
    )


def _iter_tensor_tiles(
    keys: torch.Tensor,
    values: torch.Tensor,
    tile_size: int,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, int, int]]:
    kv_len = int(keys.shape[-2])
    for start in range(0, kv_len, tile_size):
        end = min(kv_len, start + tile_size)
        yield keys[:, :, start:end, :], values[:, :, start:end, :], start, end


class _Qwen2TiledSDPAPatcher:
    """Applies tiled GQA-native SDPA immediately and optionally restores on __exit__."""

    def __init__(self, model: nn.Module, tile_size: int = 8192) -> None:
        if tile_size <= 0:
            raise ValueError(f"tile_size must be positive, got {tile_size}.")
        self.model = model
        self.tile_size = tile_size
        self._originals: list[tuple[nn.Module, Any]] = []
        self._apply()

    def _apply(self) -> None:
        tile_size = self.tile_size
        for mod in self.model.modules():
            if isinstance(mod, Qwen2Attention):
                if getattr(mod, "_stratakv_tiled_patched", False):
                    continue
                orig_forward = mod.forward
                self._originals.append((mod, orig_forward))
                mod._stratakv_tiled_patched = True  # type: ignore[attr-defined]

                @wraps(orig_forward)
                def tiled_forward(
                    hidden_states: torch.Tensor,
                    position_embeddings: tuple[torch.Tensor, torch.Tensor],
                    attention_mask: Optional[torch.Tensor],
                    past_key_values: Optional[Cache] = None,
                    cache_position: Optional[torch.LongTensor] = None,
                    _self: Qwen2Attention = mod,
                    _orig_forward: Any = orig_forward,
                    **kwargs: Any,
                ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
                    if past_key_values is None and "past_key_value" in kwargs:
                        past_key_values = kwargs.pop("past_key_value")
                    if kwargs.get("output_attentions", False):
                        return _orig_forward(
                            hidden_states=hidden_states,
                            position_embeddings=position_embeddings,
                            attention_mask=attention_mask,
                            past_key_values=past_key_values,
                            cache_position=cache_position,
                            **kwargs,
                        )

                    input_shape = hidden_states.shape[:-1]
                    hidden_shape = (*input_shape, -1, _self.head_dim)

                    query_states = _self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                    key_states = _self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
                    value_states = _self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

                    cos, sin = position_embeddings
                    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

                    q_len = int(query_states.shape[-2])
                    cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
                    dropout_p = 0.0 if not _self.training else _self.attention_dropout

                    if isinstance(past_key_values, StrataKVCache):
                        if past_key_values.is_speculative_draft_active and q_len == 1:
                            draft_tiles = past_key_values.prepare_draft_step(
                                _self.layer_idx,
                                query_states=query_states,
                                key_states=key_states,
                                value_states=value_states,
                                num_kv_groups=_self.num_key_value_groups,
                                scaling=float(_self.scaling),
                            )
                            attn_output = _sparse_decode_gqa_sdpa(
                                query_states=query_states,
                                tiles=draft_tiles,
                                fmm_far=None,
                                num_kv_groups=_self.num_key_value_groups,
                                scaling=float(_self.scaling),
                            )
                            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                            attn_output = _self.o_proj(attn_output)
                            return attn_output, None

                        is_sparse_decode = (
                            q_len == 1
                            and past_key_values.decode_policy != "dense"
                            and _self.layer_idx >= past_key_values.dense_layers
                            and past_key_values.get_seq_length(_self.layer_idx) > 0
                            and past_key_values.mode != "h_cd1_stratified"
                            and attention_mask is None
                        )
                        if is_sparse_decode:
                            sparse_tiles, fmm_far = past_key_values.prepare_sparse_decode(
                                _self.layer_idx,
                                query_states=query_states,
                                key_states=key_states,
                                value_states=value_states,
                                num_kv_groups=_self.num_key_value_groups,
                                scaling=float(_self.scaling),
                            )
                            attn_output = _sparse_decode_gqa_sdpa(
                                query_states=query_states,
                                tiles=sparse_tiles,
                                fmm_far=fmm_far,
                                num_kv_groups=_self.num_key_value_groups,
                                scaling=float(_self.scaling),
                            )
                            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                            attn_output = _self.o_proj(attn_output)
                            return attn_output, None

                        slot = past_key_values.prepare_layer(_self.layer_idx, key_states, value_states, cache_kwargs)
                        if q_len > 1 and not past_key_values._spec_verify_active and past_key_values.allocator.enable_fmm_metadata:
                            past_key_values.update_prefill_entropy(
                                _self.layer_idx,
                                query_states=query_states,
                                num_kv_groups=_self.num_key_value_groups,
                                scaling=float(_self.scaling),
                            )
                        kv_len = past_key_values.get_seq_length(_self.layer_idx)
                        if past_key_values._spec_verify_active:
                            tile_iter = past_key_values.iter_verify_tiles_and_seed_lru(
                                _self.layer_idx,
                                slot=slot,
                                query_states=query_states,
                                num_kv_groups=_self.num_key_value_groups,
                                scaling=float(_self.scaling),
                                tile_size=tile_size,
                            )
                        else:
                            tile_iter = past_key_values.iter_fp16_kv_tiles(
                                _self.layer_idx,
                                slot=slot,
                                tile_size=tile_size,
                            )
                        eff_mask = (
                            None
                            if (past_key_values._spec_verify_active and q_len <= 16 and input_shape[0] == 1)
                            else attention_mask
                        )
                    elif past_key_values is not None:
                        full_k, full_v = past_key_values.update(
                            key_states,
                            value_states,
                            _self.layer_idx,
                            cache_kwargs,
                        )
                        kv_len = int(full_k.shape[-2])
                        tile_iter = _iter_tensor_tiles(full_k, full_v, tile_size=tile_size)
                        eff_mask = attention_mask
                    else:
                        kv_len = int(key_states.shape[-2])
                        tile_iter = _iter_tensor_tiles(key_states, value_states, tile_size=tile_size)
                        eff_mask = attention_mask

                    attn_output = _tiled_gqa_sdpa(
                        query_states=query_states,
                        tile_iter=tile_iter,
                        attention_mask=eff_mask,
                        kv_len=kv_len,
                        num_kv_groups=_self.num_key_value_groups,
                        scaling=float(_self.scaling),
                        dropout_p=float(dropout_p),
                        is_causal=bool(getattr(_self, "is_causal", True)),
                    )
                    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                    attn_output = _self.o_proj(attn_output)
                    return attn_output, None

                mod.forward = tiled_forward  # type: ignore[method-assign]

    def restore(self) -> None:
        for mod, orig_forward in self._originals:
            mod.forward = orig_forward  # type: ignore[method-assign]
            if hasattr(mod, "_stratakv_tiled_patched"):
                delattr(mod, "_stratakv_tiled_patched")
        self._originals.clear()

    def __enter__(self) -> nn.Module:
        return self.model

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.restore()


def patch_qwen2_tiled_sdpa(model: nn.Module, tile_size: int = 8192) -> _Qwen2TiledSDPAPatcher:
    """Patch ``Qwen2Attention`` modules on ``model`` to use GQA-native tiled online-softmax SDPA.

    Applies immediately upon call and also supports ``with patch_qwen2_tiled_sdpa(model): ...``.
    """
    return _Qwen2TiledSDPAPatcher(model=model, tile_size=tile_size)
