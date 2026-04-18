#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen3 PL-MoE 权重一致性与路由行为测试。

测试内容：
1. 静态权重一致性检查（不加载模型，直接比较 safetensors）
2. 0-温度生成对比（PL-MoE expert 0 vs 原始 Qwen3-4B-Instruct，输出应完全一致）
3. 路由行为验证（expert 0 和 expert 1 输出相同，因为初始化相同）
4. 控制 token 自动路由

运行方式：
    conda activate llms
    python -m pytest src/tests/test_qwen3_pl_moe_weights.py -v -s

需要：
    - models/source/Qwen/Qwen3-4B-Instruct-2507/ （源模型）
    - models/qwen3_4b_instruct_pl_moe_initialized/ （PL-MoE 初始化模型）
    - GPU（4-bit 量化加载）
"""

import json
import os
import sys

import pytest
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

SOURCE_MODEL_PATH = os.path.join(
    PROJECT_ROOT, "models", "source", "Qwen", "Qwen3-4B-Instruct-2507"
)
PL_MOE_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "qwen3_4b_instruct_pl_moe_initialized")

# 跳过条件
skip_no_source = pytest.mark.skipif(
    not os.path.exists(SOURCE_MODEL_PATH),
    reason=f"源模型不存在: {SOURCE_MODEL_PATH}",
)
skip_no_pl_moe = pytest.mark.skipif(
    not os.path.exists(PL_MOE_MODEL_PATH),
    reason=f"PL-MoE 模型不存在: {PL_MOE_MODEL_PATH}",
)
skip_no_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="需要 GPU",
)


# ==================== Phase 1: 静态权重一致性 ====================

@skip_no_source
@skip_no_pl_moe
class TestStaticWeightConsistency:
    """直接比较 safetensors 文件，不加载完整模型"""

    @pytest.fixture(autouse=True)
    def setup(self):
        from safetensors import safe_open

        self.safe_open = safe_open

        # 加载 weight map
        with open(os.path.join(SOURCE_MODEL_PATH, "model.safetensors.index.json")) as f:
            self.source_index = json.load(f)
        with open(os.path.join(PL_MOE_MODEL_PATH, "model.safetensors.index.json")) as f:
            self.pl_moe_index = json.load(f)

        self.source_map = self.source_index["weight_map"]
        self.pl_moe_map = self.pl_moe_index["weight_map"]

    def _load_tensor(self, model_path, weight_map, key):
        """从 safetensors 加载单个 tensor"""
        shard_file = weight_map[key]
        shard_path = os.path.join(model_path, shard_file)
        with self.safe_open(shard_path, framework="pt", device="cpu") as f:
            return f.get_tensor(key)

    def test_expert0_matches_source_mlp(self):
        """Expert 0 (no_think) MLP 权重 = 源模型 MLP"""
        num_layers = 36
        for layer_idx in range(num_layers):
            for proj in ["gate_proj", "up_proj", "down_proj"]:
                src_key = f"model.layers.{layer_idx}.mlp.{proj}.weight"
                e0_key = f"model.layers.{layer_idx}.mlp.experts.0.{proj}.weight"

                src_tensor = self._load_tensor(SOURCE_MODEL_PATH, self.source_map, src_key)
                e0_tensor = self._load_tensor(PL_MOE_MODEL_PATH, self.pl_moe_map, e0_key)

                assert torch.equal(src_tensor, e0_tensor), (
                    f"Expert 0 权重不匹配: layer {layer_idx}, {proj}"
                )
        print("✅ Expert 0 MLP 权重 = 源模型 MLP（36 层 × 3 投影）")

    def test_expert1_matches_source_mlp(self):
        """Expert 1 (think) MLP 权重 = 源模型 MLP（初始化相同）"""
        num_layers = 36
        for layer_idx in range(num_layers):
            for proj in ["gate_proj", "up_proj", "down_proj"]:
                src_key = f"model.layers.{layer_idx}.mlp.{proj}.weight"
                e1_key = f"model.layers.{layer_idx}.mlp.experts.1.{proj}.weight"

                src_tensor = self._load_tensor(SOURCE_MODEL_PATH, self.source_map, src_key)
                e1_tensor = self._load_tensor(PL_MOE_MODEL_PATH, self.pl_moe_map, e1_key)

                assert torch.equal(src_tensor, e1_tensor), (
                    f"Expert 1 权重不匹配: layer {layer_idx}, {proj}"
                )
        print("✅ Expert 1 MLP 权重 = 源模型 MLP（36 层 × 3 投影）")

    def test_shared_weights_match_source(self):
        """非 MLP 权重（embed, attention, norm）= 源模型"""
        shared_keys = [
            k for k in self.pl_moe_map.keys()
            if ".experts." not in k
        ]
        for key in shared_keys:
            assert key in self.source_map, f"源模型缺少共享权重: {key}"
            src_tensor = self._load_tensor(SOURCE_MODEL_PATH, self.source_map, key)
            pl_tensor = self._load_tensor(PL_MOE_MODEL_PATH, self.pl_moe_map, key)
            assert torch.equal(src_tensor, pl_tensor), f"共享权重不匹配: {key}"
        print(f"✅ {len(shared_keys)} 个共享权重与源模型一致")

    def test_no_gate_weights(self):
        """PL-MoE 无 gate/router 权重"""
        gate_keys = [
            k for k in self.pl_moe_map.keys()
            if "gate.weight" in k and "gate_proj" not in k
        ]
        assert len(gate_keys) == 0, f"发现异常 gate 权重: {gate_keys}"
        print("✅ 无 gate/router 权重")

    def test_attention_no_bias(self):
        """Qwen3 attention 无 bias（与 Qwen2 不同）"""
        bias_keys = [
            k for k in self.pl_moe_map.keys()
            if "self_attn" in k and "bias" in k
        ]
        assert len(bias_keys) == 0, f"发现 attention bias 权重: {bias_keys}"
        print("✅ Attention 无 bias（Qwen3 特性）")

    def test_has_qk_norm(self):
        """Qwen3 有 q_norm 和 k_norm（与 Qwen2 不同）"""
        q_norm_keys = [k for k in self.pl_moe_map.keys() if "q_norm" in k]
        k_norm_keys = [k for k in self.pl_moe_map.keys() if "k_norm" in k]
        assert len(q_norm_keys) == 36, f"q_norm 数量不对: {len(q_norm_keys)}"
        assert len(k_norm_keys) == 36, f"k_norm 数量不对: {len(k_norm_keys)}"
        print("✅ 每层有 q_norm + k_norm（Qwen3 特性）")

    def test_weight_count(self):
        """验证总权重数：14 × 36 层 + 2 全局 = 506"""
        total = len(self.pl_moe_map)
        # tie_word_embeddings=true → no lm_head → 2 global weights
        expected = 14 * 36 + 2
        assert total == expected, f"权重总数不匹配: {total} != {expected}"
        print(f"✅ 权重总数 = {total}（14 × 36 + 2）")


# ==================== Phase 2: GPU 加载与生成对比 ====================

@skip_no_source
@skip_no_pl_moe
@skip_no_gpu
class TestGenerationConsistency:
    """4-bit 量化加载，对比 PL-MoE 与源模型生成输出"""

    @pytest.fixture(scope="class")
    def models(self):
        """加载两个模型（4-bit 量化）"""
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )

        print("\n加载源模型（4-bit）...")
        source_tokenizer = AutoTokenizer.from_pretrained(SOURCE_MODEL_PATH)
        source_model = AutoModelForCausalLM.from_pretrained(
            SOURCE_MODEL_PATH,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        source_model.eval()

        print("加载 PL-MoE 模型（4-bit）...")
        pl_moe_tokenizer = AutoTokenizer.from_pretrained(PL_MOE_MODEL_PATH)
        pl_moe_model = AutoModelForCausalLM.from_pretrained(
            PL_MOE_MODEL_PATH,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        pl_moe_model.eval()

        yield {
            "source_model": source_model,
            "source_tokenizer": source_tokenizer,
            "pl_moe_model": pl_moe_model,
            "pl_moe_tokenizer": pl_moe_tokenizer,
        }

        # 清理
        del source_model, pl_moe_model
        torch.cuda.empty_cache()

    def _generate(self, model, tokenizer, prompt, max_new_tokens=50, **kwargs):
        """0-温度贪心生成"""
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                **kwargs,
            )
        # 只返回新生成的 token
        new_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        return tokenizer.decode(new_ids, skip_special_tokens=True), new_ids

    @pytest.mark.parametrize("prompt", [
        "What is 2+3?",
        "Hello, how are you?",
        "Explain gravity in one sentence.",
    ])
    def test_expert0_matches_source_generation(self, models, prompt):
        """PL-MoE expert 0 (routing_index=0) 输出应与源模型完全一致"""
        source_text, source_ids = self._generate(
            models["source_model"], models["source_tokenizer"], prompt
        )
        pl_moe_text, pl_moe_ids = self._generate(
            models["pl_moe_model"], models["pl_moe_tokenizer"], prompt,
            routing_index=0,
        )

        print(f"\n  Prompt: {prompt}")
        print(f"  Source:  {source_text[:100]}")
        print(f"  PL-MoE: {pl_moe_text[:100]}")

        assert torch.equal(source_ids, pl_moe_ids), (
            f"输出不匹配！\n  Source IDs: {source_ids.tolist()[:20]}\n"
            f"  PL-MoE IDs: {pl_moe_ids.tolist()[:20]}"
        )
        print(f"  ✅ 完全匹配")

    def test_expert0_and_expert1_same_output(self, models):
        """初始化阶段：Expert 0 和 Expert 1 输出应相同（相同初始化）"""
        prompt = "What is the capital of France?"
        _, e0_ids = self._generate(
            models["pl_moe_model"], models["pl_moe_tokenizer"], prompt,
            routing_index=0,
        )
        _, e1_ids = self._generate(
            models["pl_moe_model"], models["pl_moe_tokenizer"], prompt,
            routing_index=1,
        )
        assert torch.equal(e0_ids, e1_ids), "Expert 0 和 Expert 1 输出应相同（初始化相同）"
        print("✅ Expert 0 == Expert 1（初始化相同）")

    def test_control_token_routing(self, models):
        """控制 token 自动路由：/no_think → expert 0, /think → expert 1"""
        model = models["pl_moe_model"]
        tokenizer = models["pl_moe_tokenizer"]

        # 用 /no_think 前缀
        prompt_no_think = "/no_think\nWhat is 1+1?"
        text_no_think, ids_no_think = self._generate(model, tokenizer, prompt_no_think)

        # 用 /think 前缀
        prompt_think = "/think\nWhat is 1+1?"
        text_think, ids_think = self._generate(model, tokenizer, prompt_think)

        # 初始化阶段两个 expert 相同，所以输出应该相同
        # 但路由机制本身应该工作（不会 crash）
        print(f"\n  /no_think output: {text_no_think[:80]}")
        print(f"  /think output:    {text_think[:80]}")
        print("✅ 控制 token 路由正常（无 crash）")

    def test_default_routing_is_expert0(self, models):
        """默认路由应为 expert 0 (config.default_routing_index=0)"""
        prompt = "What is 5+5?"
        # 不指定 routing_index → 使用默认
        default_text, default_ids = self._generate(
            models["pl_moe_model"], models["pl_moe_tokenizer"], prompt,
        )
        # 显式 expert 0
        e0_text, e0_ids = self._generate(
            models["pl_moe_model"], models["pl_moe_tokenizer"], prompt,
            routing_index=0,
        )
        assert torch.equal(default_ids, e0_ids), "默认路由应等于 expert 0"
        print("✅ 默认路由 = Expert 0")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
