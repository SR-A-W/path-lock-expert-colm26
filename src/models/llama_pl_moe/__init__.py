# coding=utf-8
# Licensed under the Apache License, Version 2.0
"""LLaMA Path-Locked MoE (PL-MoE) model — production version with absolute imports."""

from .configuration_llama_pl_moe import LlamaPlMoeConfig
from .modeling_llama_pl_moe import (
    LlamaPlMoeExpertMLP,
    LlamaPlMoeForCausalLM,
    LlamaPlMoeMLP,
    LlamaPlMoeModel,
    LlamaPlMoeDecoderLayer,
    LlamaPlMoePreTrainedModel,
)

__all__ = [
    "LlamaPlMoeConfig",
    "LlamaPlMoeExpertMLP",
    "LlamaPlMoeForCausalLM",
    "LlamaPlMoeMLP",
    "LlamaPlMoeModel",
    "LlamaPlMoeDecoderLayer",
    "LlamaPlMoePreTrainedModel",
]
