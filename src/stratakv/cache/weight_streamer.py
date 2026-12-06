"""Double-buffered async CUDA-stream 4-bit NF4 weight streaming & low-RAM tiered loader.

Enables running 7B+ (e.g. ``Qwen/Qwen2.5-7B-Instruct``, 7.6B params) alongside 100k
``kivi_4bit`` KV context strictly inside 4 GB VRAM (GTX 1050 Ti ``sm_61``) by:
1. Loading ``safetensors`` shards layer-by-layer from a ``meta``-device skeleton so
   Host RAM never spikes during initialization.
2. Keeping ``embed_tokens`` on CPU (`0 MiB` VRAM, transferring only `[B, q_len, H]` activations).
3. Pinning ``num_resident_layers`` NF4 decoder layers + ``lm_head`` in VRAM while offloading
   remaining decoder layers' ``uint8`` NF4 weights to ``pin_memory=True`` host buffers
   (with ``quant_state`` & LayerNorms kept resident in VRAM).
4. Double-buffering 2 GPU staging slots on a dedicated async ``weight_stream`` overlapped
   with decoder layer compute.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

from accelerate import init_empty_weights
import bitsandbytes as bnb
from safetensors import safe_open
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding


class StrataWeightStreamer:
    """Double-buffered async CUDA-stream streamer for offloaded 4-bit NF4 decoder layers."""

    def __init__(
        self,
        model: nn.Module,
        num_resident_layers: int,
        device: str | torch.device = "cuda:0",
        pre_offloaded: dict[int, dict[str, torch.Tensor]] | None = None,
    ) -> None:
        self.model = model
        self.device = torch.device(device)
        self.layers: nn.ModuleList = model.model.layers  # type: ignore[attr-defined]
        self.num_layers = len(self.layers)
        self.num_resident_layers = max(0, min(int(num_resident_layers), self.num_layers))
        self.offloaded_layer_indices: list[int] = list(range(self.num_resident_layers, self.num_layers))

        self.pinned_layers: dict[int, dict[str, torch.Tensor]] = {}
        self._layer_linears: dict[int, list[tuple[str, bnb.nn.Linear4bit]]] = {}
        self._staging_slots: list[dict[str, torch.Tensor]] = []
        self._slot_events: list[torch.cuda.Event | None] = [None, None]
        self._compute_done_events: list[torch.cuda.Event | None] = [None, None]
        self._slot_loaded_layer: list[int] = [-1, -1]
        self._handles: list[Any] = []
        self._orig_lm_head_forward: Any = None

        self.weight_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=self.device) if (self.device.type == "cuda" and self.offloaded_layer_indices) else None
        )

        self.weight_pcie_h2d_bytes: int = 0
        self._pinned_weight_bytes: int = 0
        self._staging_vram_bytes: int = 0

        if pre_offloaded is not None:
            self.pinned_layers = pre_offloaded
            for l_idx in self.offloaded_layer_indices:
                linears: list[tuple[str, bnb.nn.Linear4bit]] = []
                for name, mod in self.layers[l_idx].named_modules():
                    if isinstance(mod, bnb.nn.Linear4bit):
                        linears.append((name, mod))
                self._layer_linears[l_idx] = linears
                self._pinned_weight_bytes += sum(
                    t.numel() * t.element_size() for t in self.pinned_layers[l_idx].values()
                )
        else:
            for l_idx in self.offloaded_layer_indices:
                self._offload_layer(l_idx)

        self._allocate_staging_slots()
        self._resident_weight_bytes = self._measure_resident_weight_bytes()
        self._cpu_embed_bytes = self._measure_cpu_embed_bytes()

    def _offload_layer(self, layer_idx: int) -> None:
        layer = self.layers[layer_idx]
        pinned_map: dict[str, torch.Tensor] = {}
        linears: list[tuple[str, bnb.nn.Linear4bit]] = []
        for name, mod in layer.named_modules():
            if isinstance(mod, bnb.nn.Linear4bit):
                w_data = mod.weight.data
                w_pin = w_data.detach().to("cpu", non_blocking=False).contiguous()
                if torch.cuda.is_available():
                    w_pin = w_pin.pin_memory()
                pinned_map[name] = w_pin
                linears.append((name, mod))
                self._pinned_weight_bytes += int(w_pin.numel() * w_pin.element_size())
                mod.weight.data = torch.empty((0,), dtype=w_data.dtype, device=w_data.device)
        self.pinned_layers[layer_idx] = pinned_map
        self._layer_linears[layer_idx] = linears
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _allocate_staging_slots(self) -> None:
        if not self.offloaded_layer_indices:
            return
        max_shapes: dict[str, tuple[int, ...]] = {}
        dtypes: dict[str, torch.dtype] = {}
        for l_idx in self.offloaded_layer_indices:
            for name, w_pin in self.pinned_layers[l_idx].items():
                prev = max_shapes.get(name)
                if prev is None or w_pin.numel() > int(torch.tensor(prev).prod().item()):
                    max_shapes[name] = tuple(w_pin.shape)
                    dtypes[name] = w_pin.dtype
        for _ in range(2):
            slot: dict[str, torch.Tensor] = {}
            for name, shape in max_shapes.items():
                buf = torch.empty(shape, dtype=dtypes[name], device=self.device)
                slot[name] = buf
                self._staging_vram_bytes += int(buf.numel() * buf.element_size())
            self._staging_slots.append(slot)

    def _measure_resident_weight_bytes(self) -> int:
        total = 0
        seen_ptrs: set[int] = set()
        for name, mod in self.model.named_modules():
            if name == "model.embed_tokens":
                continue
            if isinstance(mod, bnb.nn.Linear4bit):
                w = mod.weight
                if w.data.numel() > 0 and w.data.device.type == "cuda":
                    ptr = w.data.data_ptr()
                    if ptr not in seen_ptrs:
                        seen_ptrs.add(ptr)
                        total += int(w.data.numel() * w.data.element_size())
                qs = getattr(w, "quant_state", None)
                total += _quant_state_vram_bytes(qs, seen_ptrs)
                if mod.bias is not None and mod.bias.device.type == "cuda":
                    total += int(mod.bias.numel() * mod.bias.element_size())
            else:
                for p in mod.parameters(recurse=False):
                    if p.device.type == "cuda" and p.data_ptr() not in seen_ptrs:
                        seen_ptrs.add(p.data_ptr())
                        total += int(p.numel() * p.element_size())
        return total

    def _measure_cpu_embed_bytes(self) -> int:
        emb = getattr(getattr(self.model, "model", self.model), "embed_tokens", None)
        if emb is None or not hasattr(emb, "weight"):
            return 0
        w = emb.weight
        return int(w.numel() * w.element_size())

    def _enqueue_layer(self, layer_idx: int, slot_idx: int) -> None:
        if self._slot_loaded_layer[slot_idx] == layer_idx:
            return
        slot = self._staging_slots[slot_idx]
        pinned_map = self.pinned_layers[layer_idx]
        if self.device.type == "cuda" and self.weight_stream is not None:
            done_ev = self._compute_done_events[slot_idx]
            if done_ev is not None:
                self.weight_stream.wait_event(done_ev)
            with torch.cuda.stream(self.weight_stream):
                for name, w_pin in pinned_map.items():
                    dst = slot[name]
                    if dst.numel() == w_pin.numel():
                        dst.copy_(w_pin, non_blocking=True)
                    else:
                        dst.view(-1)[: w_pin.numel()].copy_(w_pin.view(-1), non_blocking=True)
                    self.weight_pcie_h2d_bytes += int(w_pin.numel() * w_pin.element_size())
                self._slot_events[slot_idx] = self.weight_stream.record_event()
        else:
            for name, w_pin in pinned_map.items():
                dst = slot[name]
                dst.view(-1)[: w_pin.numel()].copy_(w_pin.view(-1), non_blocking=False)
                self.weight_pcie_h2d_bytes += int(w_pin.numel() * w_pin.element_size())
        self._slot_loaded_layer[slot_idx] = layer_idx

    def _bind_slot(self, layer_idx: int, slot_idx: int) -> None:
        slot = self._staging_slots[slot_idx]
        pinned_map = self.pinned_layers[layer_idx]
        for name, mod in self._layer_linears[layer_idx]:
            w_pin = pinned_map[name]
            buf = slot[name]
            if buf.shape == w_pin.shape:
                mod.weight.data = buf
            else:
                mod.weight.data = buf.view(-1)[: w_pin.numel()].view(w_pin.shape)

    def attach(self) -> "StrataWeightStreamer":
        """Register forward pre/post hooks for CPU embeddings and double-buffered weight streaming."""
        self.detach()
        base_model = getattr(self.model, "model", self.model)
        emb = getattr(base_model, "embed_tokens", None)
        if emb is not None and hasattr(emb, "weight") and emb.weight.device.type == "cpu" and self.device.type == "cuda":
            def _emb_pre(_mod: nn.Module, args: tuple[Any, ...]) -> tuple[Any, ...]:
                return tuple(a.cpu() if isinstance(a, torch.Tensor) and a.is_cuda else a for a in args)

            def _emb_post(_mod: nn.Module, _args: tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
                return output.to(self.device, non_blocking=False)

            self._handles.append(emb.register_forward_pre_hook(_emb_pre))
            self._handles.append(emb.register_forward_hook(_emb_post))

        if not self.offloaded_layer_indices:
            return self

        first_off = self.offloaded_layer_indices[0]
        if self.num_resident_layers > 0:
            def _last_res_pre(_mod: nn.Module, _args: tuple[Any, ...], _target: int = first_off) -> None:
                self._enqueue_layer(_target, 0)

            self._handles.append(self.layers[self.num_resident_layers - 1].register_forward_pre_hook(_last_res_pre))

        for l_idx in self.offloaded_layer_indices:
            slot_idx = (l_idx - self.num_resident_layers) % 2
            next_idx = l_idx + 1

            def _off_pre(_mod: nn.Module, _args: tuple[Any, ...], _li: int = l_idx, _si: int = slot_idx, _ni: int = next_idx) -> None:
                if self._slot_loaded_layer[_si] != _li:
                    self._enqueue_layer(_li, _si)
                ev = self._slot_events[_si]
                if ev is not None and self.device.type == "cuda":
                    torch.cuda.current_stream(self.device).wait_event(ev)
                    self._slot_events[_si] = None
                self._bind_slot(_li, _si)
                if _ni < self.num_layers:
                    self._enqueue_layer(_ni, 1 - _si)

            def _off_post(_mod: nn.Module, _args: tuple[Any, ...], _out: Any, _si: int = slot_idx) -> None:
                if self.device.type == "cuda":
                    self._compute_done_events[_si] = torch.cuda.current_stream(self.device).record_event()

            self._handles.append(self.layers[l_idx].register_forward_pre_hook(_off_pre))
            self._handles.append(self.layers[l_idx].register_forward_hook(_off_post))

        lm_head = getattr(self.model, "lm_head", None)
        if isinstance(lm_head, bnb.nn.Linear4bit) and self.device.type == "cuda":
            orig_lm_fwd = lm_head.forward
            self._orig_lm_head_forward = orig_lm_fwd
            fp16_bytes = int(lm_head.out_features) * int(lm_head.in_features) * 2
            headroom_bytes = fp16_bytes + 300 * 1024 * 1024

            def _safe_lm_head_forward(x: torch.Tensor) -> torch.Tensor:
                m = int(x.numel() // max(1, x.shape[-1]))
                if m <= 1:
                    return orig_lm_fwd(x)
                free_bytes, _ = torch.cuda.mem_get_info(self.device)
                if free_bytes > headroom_bytes:
                    return orig_lm_fwd(x)
                x_2d = x.reshape(m, x.shape[-1])
                chunks = [orig_lm_fwd(x_2d[i : i + 1]) for i in range(m)]
                return torch.cat(chunks, dim=0).reshape(*x.shape[:-1], int(lm_head.out_features))

            lm_head.forward = _safe_lm_head_forward  # type: ignore[method-assign]

        return self

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        if self._orig_lm_head_forward is not None:
            lm_head = getattr(self.model, "lm_head", None)
            if lm_head is not None:
                lm_head.forward = self._orig_lm_head_forward  # type: ignore[method-assign]
            self._orig_lm_head_forward = None

    @property
    def resident_layers(self) -> int:
        return self.num_resident_layers

    @property
    def offloaded_layers(self) -> int:
        return len(self.offloaded_layer_indices)

    @property
    def resident_weight_mib(self) -> float:
        return self._resident_weight_bytes / (1024.0 * 1024.0)

    @property
    def pinned_weight_mib(self) -> float:
        return self._pinned_weight_bytes / (1024.0 * 1024.0)

    @property
    def staging_vram_mib(self) -> float:
        return self._staging_vram_bytes / (1024.0 * 1024.0)

    def reset_telemetry(self) -> None:
        self.weight_pcie_h2d_bytes = 0

    def telemetry(self) -> dict[str, Any]:
        mib = 1024.0 * 1024.0
        return {
            "num_layers": self.num_layers,
            "resident_layers": self.resident_layers,
            "offloaded_layers": self.offloaded_layers,
            "resident_weight_mib": round(self._resident_weight_bytes / mib, 3),
            "pinned_weight_mib": round(self._pinned_weight_bytes / mib, 3),
            "staging_vram_mib": round(self._staging_vram_bytes / mib, 3),
            "cpu_embed_mib": round(self._cpu_embed_bytes / mib, 3),
            "weight_pcie_h2d_bytes": self.weight_pcie_h2d_bytes,
            "weight_pcie_h2d_mib": round(self.weight_pcie_h2d_bytes / mib, 3),
        }


def _quant_state_vram_bytes(qs: Any, seen_ptrs: set[int]) -> int:
    if qs is None:
        return 0
    total = 0
    for attr in ("absmax", "code", "offset"):
        t = getattr(qs, attr, None)
        if isinstance(t, torch.Tensor) and t.device.type == "cuda" and t.data_ptr() not in seen_ptrs:
            seen_ptrs.add(t.data_ptr())
            total += int(t.numel() * t.element_size())
    s2 = getattr(qs, "state2", None)
    if s2 is not None:
        total += _quant_state_vram_bytes(s2, seen_ptrs)
    return total


def _make_linear4bit_from_fp16(
    w_fp16: torch.Tensor,
    bias_fp16: torch.Tensor | None,
    device: torch.device,
    compress_statistics: bool = True,
) -> bnb.nn.Linear4bit:
    out_features, in_features = w_fp16.shape
    lin = bnb.nn.Linear4bit(
        in_features,
        out_features,
        bias=bias_fp16 is not None,
        compute_dtype=torch.float16,
        quant_type="nf4",
        compress_statistics=compress_statistics,
    )
    lin.weight = bnb.nn.Params4bit(
        w_fp16.to(dtype=torch.float16, device="cpu").contiguous(),
        requires_grad=False,
        quant_type="nf4",
        compress_statistics=compress_statistics,
    )
    if bias_fp16 is not None:
        lin.bias = nn.Parameter(bias_fp16.to(dtype=torch.float16, device=device).contiguous(), requires_grad=False)
    return lin.to(device)


class _ShardReader:
    """Memory-mapped safetensors tensor reader keeping Host RAM flat during shard loading."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        index_path = model_dir / "model.safetensors.index.json"
        single_path = model_dir / "model.safetensors"
        if index_path.exists():
            data = json.loads(index_path.read_text())
            self.weight_map: dict[str, str] = data["weight_map"]
        elif single_path.exists():
            with safe_open(str(single_path), framework="pt", device="cpu") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}
        else:
            raise FileNotFoundError(f"No safetensors index or weights found in {model_dir}")
        self._handles: dict[str, Any] = {}

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def get(self, key: str) -> torch.Tensor:
        shard_name = self.weight_map[key]
        handle = self._handles.get(shard_name)
        if handle is None:
            if len(self._handles) >= 2:
                old_k = next(iter(self._handles))
                old_ctx, _ = self._handles.pop(old_k)
                old_ctx.__exit__(None, None, None)
            ctx = safe_open(str(self.model_dir / shard_name), framework="pt", device="cpu")
            handle = ctx.__enter__()
            self._handles[shard_name] = (ctx, handle)
        _, h = self._handles[shard_name]
        return h.get_tensor(key)

    def close(self) -> None:
        for val in self._handles.values():
            if isinstance(val, tuple):
                val[0].__exit__(None, None, None)
        self._handles.clear()


def load_qwen_tiered_4bit(
    model_path: str | Path,
    num_resident_layers: int | str = "auto",
    use_yarn: bool = False,
    max_position_embeddings: int | None = None,
    yarn_factor: float = 4.0,
    device: str | torch.device = "cuda:0",
    local_files_only: bool = True,
    attn_implementation: str = "sdpa",
    bnb_4bit_use_double_quant: bool = True,
    reserve_vram_mib: float = 1350.0,
) -> tuple[Any, Any, StrataWeightStreamer]:
    """Load Qwen2.5 shard-by-shard in 4-bit NF4 with CPU embeddings and double-buffered layer streaming.

    Returns ``(model, tokenizer, streamer)`` and attaches ``model.weight_streamer = streamer``.
    """
    model_dir = Path(model_path)
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.init()
        torch.cuda.empty_cache()

    config = AutoConfig.from_pretrained(str(model_dir), local_files_only=local_files_only)
    orig_max_pos = int(getattr(config, "max_position_embeddings", 32768))
    if max_position_embeddings is not None:
        config.max_position_embeddings = int(max_position_embeddings)
    elif use_yarn:
        config.max_position_embeddings = int(round(orig_max_pos * float(yarn_factor)))

    if use_yarn:
        config.rope_scaling = {
            "rope_type": "yarn",
            "factor": float(yarn_factor),
            "original_max_position_embeddings": orig_max_pos,
        }

    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(
            config,
            attn_implementation=attn_implementation,
            dtype=torch.float16,
        )

    reader = _ShardReader(model_dir)
    pre_offloaded: dict[int, dict[str, torch.Tensor]] = {}
    num_layers = int(config.num_hidden_layers)

    try:
        emb_w = reader.get("model.embed_tokens.weight").to(dtype=torch.float16, device="cpu").contiguous()
        model.model.embed_tokens.weight = nn.Parameter(emb_w, requires_grad=False)

        norm_w = reader.get("model.norm.weight").to(dtype=torch.float16, device=dev).contiguous()
        model.model.norm.weight = nn.Parameter(norm_w, requires_grad=False)
        model.model.rotary_emb = Qwen2RotaryEmbedding(config=config, device=dev)

        if reader.has("lm_head.weight"):
            lm_w = reader.get("lm_head.weight")
        else:
            lm_w = emb_w
        model.lm_head = _make_linear4bit_from_fp16(
            lm_w,
            bias_fp16=None,
            device=dev,
            compress_statistics=bnb_4bit_use_double_quant,
        )
        del lm_w

        proj_specs = [
            ("self_attn", "q_proj"),
            ("self_attn", "k_proj"),
            ("self_attn", "v_proj"),
            ("self_attn", "o_proj"),
            ("mlp", "gate_proj"),
            ("mlp", "up_proj"),
            ("mlp", "down_proj"),
        ]
        resolved_resident: int | None = None if num_resident_layers == "auto" else int(num_resident_layers)

        for l_idx in range(num_layers):
            layer = model.model.layers[l_idx]
            prefix = f"model.layers.{l_idx}"

            ln_in = reader.get(f"{prefix}.input_layernorm.weight").to(dtype=torch.float16, device=dev).contiguous()
            ln_post = reader.get(f"{prefix}.post_attention_layernorm.weight").to(dtype=torch.float16, device=dev).contiguous()
            layer.input_layernorm.weight = nn.Parameter(ln_in, requires_grad=False)
            layer.post_attention_layernorm.weight = nn.Parameter(ln_post, requires_grad=False)

            layer_uint8_bytes = 0
            layer_qstate_bytes = int(ln_in.nbytes + ln_post.nbytes)
            seen_qs: set[int] = set()

            for parent_name, proj_name in proj_specs:
                w_key = f"{prefix}.{parent_name}.{proj_name}.weight"
                b_key = f"{prefix}.{parent_name}.{proj_name}.bias"
                w_cpu = reader.get(w_key)
                b_cpu = reader.get(b_key) if reader.has(b_key) else None
                lin4 = _make_linear4bit_from_fp16(
                    w_cpu,
                    bias_fp16=b_cpu,
                    device=dev,
                    compress_statistics=bnb_4bit_use_double_quant,
                )
                del w_cpu, b_cpu
                parent = getattr(layer, parent_name)
                setattr(parent, proj_name, lin4)
                layer_uint8_bytes += int(lin4.weight.data.numel() * lin4.weight.data.element_size())
                layer_qstate_bytes += _quant_state_vram_bytes(lin4.weight.quant_state, seen_qs)
                if lin4.bias is not None:
                    layer_qstate_bytes += int(lin4.bias.numel() * lin4.bias.element_size())

            if resolved_resident is None:
                if dev.type == "cuda":
                    total_vram_mib = torch.cuda.get_device_properties(dev).total_memory / (1024.0 * 1024.0)
                    lm_and_norm_mib = (
                        model.lm_head.weight.data.numel()
                        + _quant_state_vram_bytes(model.lm_head.weight.quant_state, set())
                        + norm_w.nbytes
                    ) / (1024.0 * 1024.0)
                    all_qstate_mib = (num_layers * layer_qstate_bytes) / (1024.0 * 1024.0)
                    layer_uint8_mib = layer_uint8_bytes / (1024.0 * 1024.0)
                    staging_mib = 2.0 * layer_uint8_mib
                    avail_mib = total_vram_mib - lm_and_norm_mib - all_qstate_mib - staging_mib - reserve_vram_mib
                    resolved_resident = max(0, min(num_layers, int(avail_mib // max(1e-6, layer_uint8_mib))))
                else:
                    resolved_resident = num_layers

            if l_idx >= resolved_resident:
                pinned_map: dict[str, torch.Tensor] = {}
                for parent_name, proj_name in proj_specs:
                    full_name = f"{parent_name}.{proj_name}"
                    lin4 = getattr(getattr(layer, parent_name), proj_name)
                    w_data = lin4.weight.data
                    w_pin = w_data.detach().to("cpu", non_blocking=False).contiguous()
                    if dev.type == "cuda":
                        w_pin = w_pin.pin_memory()
                    pinned_map[full_name] = w_pin
                    lin4.weight.data = torch.empty((0,), dtype=w_data.dtype, device=w_data.device)
                pre_offloaded[l_idx] = pinned_map

            if (l_idx + 1) % 4 == 0 or l_idx >= resolved_resident:
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
    finally:
        reader.close()

    meta_left = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    meta_bufs = [n for n, b in model.named_buffers() if b.device.type == "meta"]
    if meta_left or meta_bufs:
        raise RuntimeError(f"Unmaterialized meta tensors remaining: params={meta_left}, bufs={meta_bufs}")

    assert resolved_resident is not None
    streamer = StrataWeightStreamer(
        model=model,
        num_resident_layers=resolved_resident,
        device=dev,
        pre_offloaded=pre_offloaded,
    ).attach()
    model.weight_streamer = streamer
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=local_files_only)
    return model, tokenizer, streamer
