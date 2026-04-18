# transformers (submodule placeholder)

This directory originally contains a **fork of HuggingFace Transformers (v4.56.2)** with added support for the Path-Locked MoE (PL-MoE) model classes.

To preserve anonymity during double-blind review, the submodule content has been **removed from this repository**.

## How to reproduce

If you need the modified transformers code to run training / inference, do one of the following:

1. **Use the official upstream** (minimal — PL-MoE inference still works via `src/models/` standalone path):

   ```bash
   git clone --branch v4.56.2 https://github.com/huggingface/transformers.git .
   pip install -e .
   ```

   The PL-MoE production code under `src/models/qwen2_pl_moe/`, `src/models/qwen3_pl_moe/`, `src/models/llama_pl_moe/`, and `src/models/phi4_mini_pl_moe/` is standalone (absolute imports from `transformers.*`) and does not require the fork.

2. **Rebuild the fork yourself**: apply the PL-MoE modular files under `src/models/<model>_pl_moe/` using the `modular_model_converter.py` workflow described in the top-level README. See `src/models/<model>_pl_moe/modular_<model>_pl_moe.py` for the source-of-truth modular definitions.

## What was in the fork

The fork adds 4 new model packages under `transformers/models/`:

- `qwen2_pl_moe/`
- `qwen3_pl_moe/`
- `llama_pl_moe/`
- `phi4_mini_pl_moe/`

Each package contains `modular_*.py` (source of truth) and `modeling_*.py` (generated via `utils/modular_model_converter.py`). All other files are identical to upstream v4.56.2.
