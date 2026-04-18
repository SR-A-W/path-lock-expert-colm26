# coding=utf-8
# Copyright 2025 Anonymous Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Model module

包含：
- qwen2_tl_moe: TL-MoE (Token-Level MoE) 模型
  - 移除 shared_expert
  - 双专家架构：expert[0]=no_think, expert[1]=think
- qwen2_pl_moe: PL-MoE (Path-Locked MoE) 模型
  - 双专家架构：expert[0]=no_think, expert[1]=think
  - Attention 权重在两个专家路径间完全共享
  - MLP 层分离：每层有两个独立的 MLP 专家（expert[0] = no_think, expert[1] = think）
  - Path-Locked 路由机制:根据input的control token，决定整个序列的路由。一旦检测到 `/think` 标记，该序列所有 Token 在所有层均固定使用 Expert 1；否则使用 Expert 0。

注：模型代码先在 src/transformers/models/ 中开发和测试，
然后复制到此目录并修正 import 路径后使用。
"""
