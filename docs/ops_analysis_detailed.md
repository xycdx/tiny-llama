# Qwen3 推理算子详细说明

## 数值与存储约定

- Safetensors 中 F32、F16、BF16 浮点权重统一加载为 BF16；token ID 为 Int32。
- 模型权重、hidden states、attention probabilities 和 KV buffers 使用 BF16。
- cuBLAS GEMM 输入为 BF16，使用 FP32 累加；RMSNorm、causal softmax 和逐元素算术的中间值为 FP32。
- Attention scores 与 LM Head logits 为 FP32。FP32 logits 用于 CPU 端 greedy sampling，不代表支持 FP32 模型存储模式。

## Qwen3 前向算子

### 模型前向

1. `embedding()`：Int32 token IDs 查找 BF16 embedding。
2. 每个 Transformer 层：
   - `rms_norm()`：attention 前归一化。
   - `mha()`：Q/K/V BF16 Linear 投影、可选 QK-Norm、RoPE、GQA causal attention、O 投影。
   - `add()`：attention residual。
   - `rms_norm()`：FFN 前归一化。
   - `linear()` + `silu()` + `mul()`：SwiGLU gate/up/down 路径。
   - `add()`：FFN residual。
3. 最后一个 token 经 final RMSNorm 和 `linear_fp32()` 得到 `[1, 1, vocab_size]` FP32 logits。

### Attention 内部

`mha()` 将张量重排为 head-major 布局后调用专用 GQA 路径：

1. `attention_scores(Q, K, scale)` 计算 FP32 QKᵀ scores。
2. `attention_softmax(scores, pos_offset)` 在 FP32 中做稳定 softmax，并将未来位置屏蔽融合进 kernel，输出 BF16 概率。
3. `attention_values(probs, V)` 计算概率与 V 的分组矩阵乘，输出 BF16 attention 输出。

Q heads 按连续分组映射到 KV heads；每个 KV head 对应 `n_heads / n_kv_heads` 个 Q heads。Server 每个请求独立持有 `Qwen3KVCache`，每层各分配一个 K 和 V，形状为 `[batch, capacity, n_kv_heads, head_dim]`。K 保存 QK-Norm（如启用）和 RoPE 之后的结果，V 保存投影后的结果。Server 按 `prompt_tokens + max_tokens` 预分配，不在解码时扩容。

`forward(input_ids, &cache)` 只处理还未缓存的 token；所有层使用同一个历史长度作为 RoPE 和写入偏移，在整次前向提交后更新长度。`forward(input_ids)` 仍可跑无缓存的完整序列。模型当前只接受 `batch = 1`，batch 维度为将来组批预留。Attention 每步仍会读取并重排有效 K/V 前缀。

## 精简后的公开算子 API

- `embedding`
- `rms_norm`
- `linear`、`linear_fp32`
- `mha`
- `rope_`
- `silu`、`mul`、`add`

以下接口不属于当前 Qwen3 推理路径，已不再公开或实现：标准 LayerNorm、GELU、Bias Add、通用 MatMul/BMM、独立 Softmax、独立 causal mask、RoPE 频率预计算 API 和独立 SDPA 包装。

## 测试与限制

`test_bf16_ops` 需要 SM80+ NVIDIA GPU，以验证 BF16 GEMM 和算子数值；较老 GPU 会跳过该测试。`test_bf16_loader` 不需要 GPU，验证 BF16 原始 bits 保留、F16/F32 转 BF16 和整数权重读取。当前环境若没有 CUDA Toolkit，只能执行主机侧或 Loader 检查，不能据此宣称 CUDA 代码已编译或 GPU 数值正确。
