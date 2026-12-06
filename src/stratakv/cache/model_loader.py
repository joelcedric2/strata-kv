"""Model loading helpers for 4-bit NF4 quantized Qwen2.5 scaling experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def load_qwen_4bit(
    model_path: str | Path,
    use_yarn: bool = False,
    max_position_embeddings: int | None = None,
    yarn_factor: float = 4.0,
    device: str | torch.device = "cuda:0",
    local_files_only: bool = True,
    attn_implementation: str = "sdpa",
    bnb_4bit_use_double_quant: bool = True,
) -> tuple[Any, Any]:
    """Load a Qwen2.5 causal LM in 4-bit NF4 weights (FP16 compute) with optional YaRN scaling.

    Returns ``(model, tokenizer)``.
    """
    path_str = str(model_path)
    config = AutoConfig.from_pretrained(path_str, local_files_only=local_files_only)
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

    quant_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=bnb_4bit_use_double_quant,
    )

    dev = torch.device(device)
    device_map: dict[str, int] | str = {"": dev.index if dev.index is not None else 0} if dev.type == "cuda" else "auto"

    model = AutoModelForCausalLM.from_pretrained(
        path_str,
        config=config,
        quantization_config=quant_cfg,
        dtype=torch.float16,
        attn_implementation=attn_implementation,
        low_cpu_mem_usage=True,
        local_files_only=local_files_only,
        device_map=device_map,
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(path_str, local_files_only=local_files_only)
    return model, tokenizer
