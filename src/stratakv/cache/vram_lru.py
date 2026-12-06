"""VRAM Dequantized FP16 Page LRU Cache, Munch Layer Budgeting, and Physarum Prefetch.

Implements:
- InfLLM-style bounded VRAM FP16 page LRU cache (P3-03) skipping both PCIe H2D
  transfer and 4-bit dequantization on temporal cache hits.
- H-CD4 Munch source-sink dynamic VRAM slot budgeting (P6-05) conserving
  ``sum(B_l) == B_total`` across sparse layers proportional to rolling miss pressure.
- H-CD4 Physarum adaptive co-access graph (k_out <= 4 neighbors/page in Host RAM)
  predicting neighbor pages for asynchronous CUDA Stream prefetch.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Sequence

import torch


class PhysarumPrefetchGraph:
    """Bounded sparse co-access conductance graph (k_out <= 4 neighbors per page)."""

    def __init__(
        self,
        num_layers: int,
        k_out: int = 4,
        gamma: float = 0.15,
        mu: float = 1.0,
        min_conductance: float = 1e-3,
    ) -> None:
        self.k_out = k_out
        self.gamma = gamma
        self.mu = mu
        self.min_conductance = min_conductance
        self._adj: list[dict[int, dict[int, float]]] = [{} for _ in range(num_layers)]
        self._prev_pages: list[list[int]] = [[] for _ in range(num_layers)]

    def ensure_layers(self, num_layers: int) -> None:
        while len(self._adj) < num_layers:
            self._adj.append({})
            self._prev_pages.append([])

    def reinforce_and_decay(
        self,
        layer_idx: int,
        current_pages: Sequence[int],
        flux_scale: float = 1.0,
    ) -> None:
        """Apply Tero et al. (2010) conductance update dD_ij/dt = f(|Q_ij|) - gamma * D_ij."""
        self.ensure_layers(layer_idx + 1)
        prev = self._prev_pages[layer_idx]
        cur_list = [int(p) for p in current_pages]
        adj = self._adj[layer_idx]

        anchors_prev = prev[:8]
        anchors_cur = cur_list[:8]

        for src in anchors_prev:
            nbrs = adj.setdefault(src, {})
            dead: list[int] = []
            for dst, val in nbrs.items():
                new_val = val * (1.0 - self.gamma)
                if new_val < self.min_conductance:
                    dead.append(dst)
                else:
                    nbrs[dst] = new_val
            for d in dead:
                del nbrs[d]

            for rank, dst in enumerate(anchors_cur):
                if dst == src:
                    continue
                q_ij = flux_scale / float(1 + rank)
                q_pow = q_ij**self.mu
                f_q = q_pow / (1.0 + q_pow)
                nbrs[dst] = nbrs.get(dst, 0.0) + f_q

            if len(nbrs) > self.k_out:
                top = sorted(nbrs.items(), key=lambda kv: kv[1], reverse=True)[: self.k_out]
                adj[src] = dict(top)

        self._prev_pages[layer_idx] = cur_list

    def predict_neighbors(
        self,
        layer_idx: int,
        seed_pages: Sequence[int],
        exclude_pages: set[int],
        max_prefetch: int = 8,
    ) -> list[int]:
        """Return top-conductance uncached neighbor page IDs for async prefetch."""
        if layer_idx >= len(self._adj) or max_prefetch <= 0:
            return []
        adj = self._adj[layer_idx]
        scores: dict[int, float] = {}
        for src in seed_pages[:8]:
            nbrs = adj.get(int(src))
            if not nbrs:
                continue
            for dst, cond in nbrs.items():
                if dst in exclude_pages:
                    continue
                prev = scores.get(dst, 0.0)
                if cond > prev:
                    scores[dst] = cond
        if not scores:
            return []
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return [dst for dst, _ in ranked[:max_prefetch]]

    def get_neighbors(self, layer_idx: int, page_id: int) -> dict[int, float]:
        if layer_idx >= len(self._adj):
            return {}
        return dict(self._adj[layer_idx].get(page_id, {}))

    def truncate_above(self, layer_idx: int, max_page_id: int) -> None:
        if layer_idx >= len(self._adj):
            return
        adj = self._adj[layer_idx]
        for src in [k for k in adj if k >= max_page_id]:
            del adj[src]
        for src, nbrs in adj.items():
            for dst in [k for k in nbrs if k >= max_page_id]:
                del nbrs[dst]
        self._prev_pages[layer_idx] = [p for p in self._prev_pages[layer_idx] if p < max_page_id]

    def reset(self) -> None:
        for i in range(len(self._adj)):
            self._adj[i].clear()
            self._prev_pages[i].clear()


class VRAMPageLRU:
    """Unified global VRAM FP16 page LRU pool with optional Munch budgeting and Physarum prefetch."""

    def __init__(
        self,
        num_layers: int,
        total_slots: int = 4480,
        dense_layers: int = 2,
        budget_policy: str = "uniform",
        rebalance_interval: int = 16,
        min_slots_per_sparse_layer: int = 16,
        munch_alpha: float = 1.0,
        ema_beta: float = 0.25,
        enable_physarum: bool = False,
        physarum_k_out: int = 4,
    ) -> None:
        if total_slots <= 0:
            raise ValueError(f"total_slots must be positive, got {total_slots}.")
        if budget_policy not in ("uniform", "munch"):
            raise ValueError(f"budget_policy must be 'uniform' or 'munch', got {budget_policy!r}.")

        self.num_layers = num_layers
        self.total_slots = total_slots
        self.dense_layers = dense_layers
        self.budget_policy = budget_policy
        self.rebalance_interval = rebalance_interval
        self.min_slots_per_sparse_layer = min_slots_per_sparse_layer
        self.munch_alpha = munch_alpha
        self.ema_beta = ema_beta
        self.enable_physarum = enable_physarum

        self.k_pool: torch.Tensor | None = None
        self.v_pool: torch.Tensor | None = None
        self.device: torch.device | None = None
        self.dtype: torch.dtype | None = None
        self.is_allocated: bool = False

        self.free_slots: list[int] = list(range(total_slots - 1, -1, -1))
        self.layer_caches: list[OrderedDict[int, int]] = [OrderedDict() for _ in range(num_layers)]
        self.layer_budgets: list[int] = self._compute_uniform_budgets(num_layers, total_slots, dense_layers)

        self.miss_ema: list[float] = [0.5] * num_layers
        self._window_accesses: list[int] = [0] * num_layers
        self._window_misses: list[int] = [0] * num_layers
        self._decode_steps_seen: int = 0
        self.rebalance_count: int = 0

        self.physarum = PhysarumPrefetchGraph(num_layers=num_layers, k_out=physarum_k_out)
        self.physarum_prefetches: int = 0

        self.lru_hits: int = 0
        self.lru_misses: int = 0
        self.pages_fetched: int = 0
        self.dequant_pages: int = 0

        self._slot_pin_buf: torch.Tensor | None = None
        self._slot_gpu_buf: torch.Tensor | None = None
        self._slot_ring_stride: int = 256
        self._slot_ring_slots: int = max(96, 2 * num_layers + 16)
        self._slot_ring_idx: int = 0
        self._k_assemble_buf: torch.Tensor | None = None
        self._v_assemble_buf: torch.Tensor | None = None

    @staticmethod
    def _compute_uniform_budgets(num_layers: int, total_slots: int, dense_layers: int) -> list[int]:
        budgets = [0] * num_layers
        sparse_indices = [i for i in range(num_layers) if i >= dense_layers]
        if not sparse_indices:
            sparse_indices = list(range(num_layers))
        n_s = len(sparse_indices)
        if n_s == 0:
            return budgets
        base = total_slots // n_s
        rem = total_slots % n_s
        for rank, l_idx in enumerate(sparse_indices):
            budgets[l_idx] = base + (1 if rank < rem else 0)
        return budgets

    def ensure_allocated(
        self,
        batch_size: int,
        num_kv_heads: int,
        page_size: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        if self.is_allocated and self.device == device and self.dtype == dtype:
            if self.k_pool is not None and self.k_pool.shape[1:] == (batch_size, num_kv_heads, page_size, head_dim):
                return
        self.k_pool = torch.empty(
            (self.total_slots, batch_size, num_kv_heads, page_size, head_dim),
            dtype=dtype,
            device=device,
        )
        self.v_pool = torch.empty(
            (self.total_slots, batch_size, num_kv_heads, page_size, head_dim),
            dtype=dtype,
            device=device,
        )
        self.device = device
        self.dtype = dtype
        self.is_allocated = True

    def ensure_num_layers(self, num_layers: int) -> None:
        if num_layers <= self.num_layers:
            return
        while len(self.layer_caches) < num_layers:
            self.layer_caches.append(OrderedDict())
            self.miss_ema.append(0.5)
            self._window_accesses.append(0)
            self._window_misses.append(0)
        self.num_layers = num_layers
        self.physarum.ensure_layers(num_layers)
        self._slot_ring_slots = max(self._slot_ring_slots, 2 * num_layers + 16)
        new_budgets = self._compute_uniform_budgets(num_layers, self.total_slots, self.dense_layers)
        self._apply_budgets(new_budgets)

    def _apply_budgets(self, new_budgets: list[int]) -> None:
        assert sum(new_budgets) == self.total_slots, "Munch/LRU slot conservation violated!"
        for l_idx, new_b in enumerate(new_budgets):
            cache = self.layer_caches[l_idx]
            while len(cache) > new_b:
                _, evicted_slot = cache.popitem(last=False)
                self.free_slots.append(evicted_slot)
        self.layer_budgets = new_budgets

    def set_policy(
        self,
        budget_policy: str | None = None,
        enable_physarum: bool | None = None,
        dense_layers: int | None = None,
    ) -> None:
        if budget_policy is not None:
            if budget_policy not in ("uniform", "munch"):
                raise ValueError(f"Unknown budget_policy {budget_policy!r}")
            self.budget_policy = budget_policy
        if enable_physarum is not None:
            self.enable_physarum = enable_physarum
        if dense_layers is not None and dense_layers != self.dense_layers:
            self.dense_layers = dense_layers
            self._apply_budgets(self._compute_uniform_budgets(self.num_layers, self.total_slots, self.dense_layers))
        elif self.budget_policy == "uniform":
            self._apply_budgets(self._compute_uniform_budgets(self.num_layers, self.total_slots, self.dense_layers))

    def lookup(
        self,
        layer_idx: int,
        page_ids: Sequence[int],
        touch: bool = True,
        count_stats: bool = True,
    ) -> tuple[list[int], list[int], list[int]]:
        """Check which ``page_ids`` are cached in VRAM LRU."""
        self.ensure_num_layers(layer_idx + 1)
        cache = self.layer_caches[layer_idx]
        hit_pages: list[int] = []
        hit_slots: list[int] = []
        miss_pages: list[int] = []

        for pid in page_ids:
            p = int(pid)
            slot = cache.get(p)
            if slot is not None:
                if touch:
                    cache.move_to_end(p)
                hit_pages.append(p)
                hit_slots.append(slot)
            else:
                miss_pages.append(p)

        if count_stats:
            self.lru_hits += len(hit_pages)
            self.lru_misses += len(miss_pages)
            self._window_accesses[layer_idx] += len(page_ids)
            self._window_misses[layer_idx] += len(miss_pages)

        return hit_pages, hit_slots, miss_pages

    def _slots_to_tensor(self, slots: Sequence[int]) -> torch.Tensor:
        """Transfer slot indices to pool device using a race-free pinned/GPU ring buffer."""
        assert self.k_pool is not None
        dev = self.k_pool.device
        n = len(slots)
        if dev.type != "cuda":
            return torch.tensor(slots, device=dev, dtype=torch.long)
        if n > self._slot_ring_stride or self._slot_pin_buf is None or self._slot_gpu_buf is None:
            self._slot_ring_stride = max(self._slot_ring_stride, n, 256)
            cap = self._slot_ring_slots * self._slot_ring_stride
            self._slot_pin_buf = torch.empty(cap, dtype=torch.long, pin_memory=True)
            self._slot_gpu_buf = torch.empty(cap, dtype=torch.long, device=dev)
        slot_id = self._slot_ring_idx
        self._slot_ring_idx = (slot_id + 1) % self._slot_ring_slots
        base = slot_id * self._slot_ring_stride
        cpu_view = self._slot_pin_buf[base : base + n]
        cpu_view.copy_(torch.as_tensor(slots, dtype=torch.long))
        gpu_view = self._slot_gpu_buf[base : base + n]
        gpu_view.copy_(cpu_view, non_blocking=True)
        return gpu_view

    def _alloc_miss_slots(
        self,
        layer_idx: int,
        page_ids: Sequence[int],
        count_fetch: bool = True,
    ) -> list[int]:
        """Assign LRU slots (evicting LRU entries if at budget) and update fetch telemetry."""
        self.ensure_num_layers(layer_idx + 1)
        cache = self.layer_caches[layer_idx]
        budget = self.layer_budgets[layer_idx]
        if budget <= 0:
            raise RuntimeError(f"Layer {layer_idx} has 0 LRU budget; cannot insert sparse pages.")

        if len(page_ids) > budget:
            page_ids = page_ids[:budget]

        slots: list[int] = []
        for pid in page_ids:
            p = int(pid)
            existing = cache.get(p)
            if existing is not None:
                cache.move_to_end(p)
                slots.append(existing)
                continue
            if len(cache) >= budget:
                _, slot = cache.popitem(last=False)
            elif self.free_slots:
                slot = self.free_slots.pop()
            else:
                slot = self._reclaim_emergency_slot(exclude_layer=layer_idx)
            cache[p] = slot
            slots.append(slot)

        if count_fetch:
            self.pages_fetched += len(slots)
            self.dequant_pages += len(slots)
        return slots

    def insert_pages(
        self,
        layer_idx: int,
        page_ids: Sequence[int],
        k_pages: torch.Tensor,
        v_pages: torch.Tensor,
        count_fetch: bool = True,
    ) -> list[int]:
        """Insert dequantized FP16 ``(k_pages, v_pages)`` ``[M, B, H_kv, P, D]`` into VRAM LRU."""
        if not page_ids:
            return []
        assert self.k_pool is not None and self.v_pool is not None
        slots = self._alloc_miss_slots(layer_idx, page_ids, count_fetch=count_fetch)
        m_eff = len(slots)
        slot_t = self._slots_to_tensor(slots)
        self.k_pool.index_copy_(0, slot_t, k_pages[:m_eff].to(device=self.k_pool.device, dtype=self.k_pool.dtype))
        self.v_pool.index_copy_(0, slot_t, v_pages[:m_eff].to(device=self.v_pool.device, dtype=self.v_pool.dtype))
        return slots

    def _reclaim_emergency_slot(self, exclude_layer: int) -> int:
        for l_idx, c in enumerate(self.layer_caches):
            if l_idx != exclude_layer and len(c) > 0:
                _, slot = c.popitem(last=False)
                return slot
        cache = self.layer_caches[exclude_layer]
        _, slot = cache.popitem(last=False)
        return slot

    def gather_kv(self, slots: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather cached FP16 KV pages ``[B, H_kv, len(slots)*P, D]`` from the VRAM LRU pool."""
        assert self.k_pool is not None and self.v_pool is not None
        if not slots:
            _, b, h, _, d = self.k_pool.shape
            return (
                torch.empty((b, h, 0, d), dtype=self.k_pool.dtype, device=self.k_pool.device),
                torch.empty((b, h, 0, d), dtype=self.v_pool.dtype, device=self.v_pool.device),
            )
        slot_t = self._slots_to_tensor(slots)
        k_sel = self.k_pool.index_select(0, slot_t)
        v_sel = self.v_pool.index_select(0, slot_t)
        n_s, b, h, p, d = k_sel.shape
        return (
            k_sel.permute(1, 2, 0, 3, 4).reshape(b, h, n_s * p, d),
            v_sel.permute(1, 2, 0, 3, 4).reshape(b, h, n_s * p, d),
        )

    def assemble_sparse_kv(
        self,
        layer_idx: int,
        sink_k: torch.Tensor | None,
        sink_v: torch.Tensor | None,
        hit_slots: Sequence[int],
        miss_pages: Sequence[int],
        k_miss_flat: torch.Tensor | None,
        v_miss_flat: torch.Tensor | None,
        local_k: torch.Tensor | None,
        local_v: torch.Tensor | None,
        res_k: torch.Tensor | None,
        res_v: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Insert misses (skipping re-gather) and assemble all sparse tiles into one contiguous buffer."""
        assert self.k_pool is not None and self.v_pool is not None
        _, b, h, p, d = self.k_pool.shape

        miss_slots: list[int] = []
        m_cache = 0
        n_miss_tok = (
            int(k_miss_flat.shape[-2])
            if (miss_pages and k_miss_flat is not None and v_miss_flat is not None)
            else 0
        )
        if miss_pages and k_miss_flat is not None and v_miss_flat is not None:
            miss_slots = self._alloc_miss_slots(layer_idx, miss_pages, count_fetch=True)
            m_cache = len(miss_slots)
            extra_uncached = max(0, len(miss_pages) - m_cache)
            if extra_uncached > 0:
                self.pages_fetched += extra_uncached
                self.dequant_pages += extra_uncached
                self.lru_misses += 0  # already counted per-page in lookup

        n_sink = int(sink_k.shape[-2]) if sink_k is not None else 0
        nh = len(hit_slots)
        n_local = int(local_k.shape[-2]) if local_k is not None else 0
        n_res = int(res_k.shape[-2]) if res_k is not None else 0
        total_t = n_sink + nh * p + n_miss_tok + n_local + n_res

        if total_t == 0:
            return (
                torch.empty((b, h, 0, d), dtype=self.k_pool.dtype, device=self.k_pool.device),
                torch.empty((b, h, 0, d), dtype=self.v_pool.dtype, device=self.v_pool.device),
            )

        if self._k_assemble_buf is None or self._v_assemble_buf is None or self._k_assemble_buf.shape[-2] < total_t:
            cap = max(total_t, 4096)
            self._k_assemble_buf = torch.empty((b, h, cap, d), dtype=self.k_pool.dtype, device=self.k_pool.device)
            self._v_assemble_buf = torch.empty((b, h, cap, d), dtype=self.v_pool.dtype, device=self.v_pool.device)

        k_buf = self._k_assemble_buf
        v_buf = self._v_assemble_buf
        pos = 0

        if n_sink > 0 and sink_k is not None and sink_v is not None:
            k_buf[:, :, pos : pos + n_sink, :].copy_(sink_k)
            v_buf[:, :, pos : pos + n_sink, :].copy_(sink_v)
            pos += n_sink

        if nh > 0:
            hit_t = self._slots_to_tensor(hit_slots)
            k_sel = self.k_pool.index_select(0, hit_t)
            v_sel = self.v_pool.index_select(0, hit_t)
            k_buf[:, :, pos : pos + nh * p, :].reshape(b, h, nh, p, d).copy_(k_sel.permute(1, 2, 0, 3, 4))
            v_buf[:, :, pos : pos + nh * p, :].reshape(b, h, nh, p, d).copy_(v_sel.permute(1, 2, 0, 3, 4))
            pos += nh * p

        if n_miss_tok > 0 and k_miss_flat is not None and v_miss_flat is not None:
            k_buf[:, :, pos : pos + n_miss_tok, :].copy_(k_miss_flat)
            v_buf[:, :, pos : pos + n_miss_tok, :].copy_(v_miss_flat)
            pos += n_miss_tok

            if m_cache > 0:
                n_cache_tok = m_cache * p
                miss_t = self._slots_to_tensor(miss_slots)
                k_5d = k_miss_flat[:, :, :n_cache_tok, :].reshape(b, h, m_cache, p, d).permute(2, 0, 1, 3, 4)
                v_5d = v_miss_flat[:, :, :n_cache_tok, :].reshape(b, h, m_cache, p, d).permute(2, 0, 1, 3, 4)
                self.k_pool.index_copy_(0, miss_t, k_5d.to(device=self.k_pool.device, dtype=self.k_pool.dtype))
                self.v_pool.index_copy_(0, miss_t, v_5d.to(device=self.v_pool.device, dtype=self.v_pool.dtype))

        if n_local > 0 and local_k is not None and local_v is not None:
            k_buf[:, :, pos : pos + n_local, :].copy_(local_k)
            v_buf[:, :, pos : pos + n_local, :].copy_(local_v)
            pos += n_local

        if n_res > 0 and res_k is not None and res_v is not None:
            k_buf[:, :, pos : pos + n_res, :].copy_(res_k)
            v_buf[:, :, pos : pos + n_res, :].copy_(res_v)
            pos += n_res

        return k_buf[:, :, :pos, :], v_buf[:, :, :pos, :]

    def end_decode_step(self) -> None:
        """Update rolling miss pressure EMA and rebalance Munch layer budgets if due."""
        for l_idx in range(self.num_layers):
            acc = self._window_accesses[l_idx]
            if acc > 0:
                rate = self._window_misses[l_idx] / float(acc)
                self.miss_ema[l_idx] = (1.0 - self.ema_beta) * self.miss_ema[l_idx] + self.ema_beta * rate
                self._window_accesses[l_idx] = 0
                self._window_misses[l_idx] = 0

        self._decode_steps_seen += 1
        if self.budget_policy == "munch" and self._decode_steps_seen % self.rebalance_interval == 0:
            self.rebalance_munch()

    def rebalance_munch(self) -> list[int]:
        """Redistribute global VRAM LRU slots proportional to Psi_l^alpha (conserving sum)."""
        sparse_indices = [i for i in range(self.num_layers) if i >= self.dense_layers]
        if not sparse_indices:
            sparse_indices = list(range(self.num_layers))
        n_s = len(sparse_indices)
        if n_s == 0:
            return list(self.layer_budgets)

        b_min = min(self.min_slots_per_sparse_layer, self.total_slots // n_s)
        rem = self.total_slots - n_s * b_min

        weights = [(self.miss_ema[l] + 1e-3) ** self.munch_alpha for l in sparse_indices]
        w_sum = sum(weights)
        if w_sum <= 0.0:
            return list(self.layer_budgets)

        raw = [rem * (w / w_sum) for w in weights]
        floors = [int(x) for x in raw]
        leftover = rem - sum(floors)
        order = sorted(range(n_s), key=lambda i: raw[i] - floors[i], reverse=True)
        for idx in order[:leftover]:
            floors[idx] += 1

        new_budgets = [0] * self.num_layers
        for idx, l_idx in enumerate(sparse_indices):
            new_budgets[l_idx] = b_min + floors[idx]

        self._apply_budgets(new_budgets)
        self.rebalance_count += 1
        return list(self.layer_budgets)

    def invalidate_above(self, layer_idx: int, max_page_id: int) -> None:
        if layer_idx < len(self.layer_caches):
            cache = self.layer_caches[layer_idx]
            for pid in [p for p in cache if p >= max_page_id]:
                slot = cache.pop(pid)
                self.free_slots.append(slot)
        self.physarum.truncate_above(layer_idx, max_page_id)

    def clear_entries(self, reset_stats: bool = True) -> None:
        for cache in self.layer_caches:
            cache.clear()
        self.free_slots = list(range(self.total_slots - 1, -1, -1))
        self.physarum.reset()
        self._window_accesses = [0] * self.num_layers
        self._window_misses = [0] * self.num_layers
        self.miss_ema = [0.5] * self.num_layers
        self._decode_steps_seen = 0
        if reset_stats:
            self.reset_telemetry()

    def reset_telemetry(self) -> None:
        self.lru_hits = 0
        self.lru_misses = 0
        self.pages_fetched = 0
        self.dequant_pages = 0
        self.rebalance_count = 0
        self.physarum_prefetches = 0

    @property
    def lru_hit_rate(self) -> float:
        total = self.lru_hits + self.lru_misses
        return float(self.lru_hits) / float(total) if total > 0 else 0.0

    @property
    def allocated_bytes(self) -> int:
        total = 0
        if self.k_pool is not None:
            total += self.k_pool.numel() * self.k_pool.element_size()
        if self.v_pool is not None:
            total += self.v_pool.numel() * self.v_pool.element_size()
        return int(total)
