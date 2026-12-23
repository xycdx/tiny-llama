# Qwen3 推理算子详细说明

## 数值与存储约定

- Safetensors 中 F32、F16、BF16 浮点权重统一加载为 BF16；token ID 为 Int32。
- 模型权重、hidden states、Attention 输出和 KV buffers 使用 BF16。
- cuBLAS 线性投影使用 FP32 累加；RMSNorm 和逐元素算术的中间值为 FP32。
- FA3 写出 FP32 log-sum-exp，不分配完整的注意力分数或概率矩阵。LM Head 输出 FP32 logits，供 CPU 端 greedy sampling 使用。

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

`mha()` 仅使用 FlashAttention-3（SM90、BF16、`head_dim=128`），直接传入 `[batch, seq, heads, head_dim]` 布局的 Q/K/V。

- 多 token Prefill 使用右下对齐的因果遮罩。分块时，第 `i` 个新查询可访问截至 `pos_offset + i` 的所有键。
- 单 token Decode 可以访问全部有效键，无需额外遮罩。GQA 此时启用 PackGQA，不拆分 KV 序列。
- 使用工作区时，连续 Decode 复用 Q/K/V 投影、Q/K 归一化、FA3 输出及 log-sum-exp 缓冲区。

Q heads 按连续分组映射到 KV heads；每个 KV head 对应 `n_heads / n_kv_heads` 个 Q heads。Server 每个请求独立持有 `Qwen3KVCache`，每层各分配一个 K 和 V，形状为 `[batch, capacity, n_kv_heads, head_dim]`。K 保存 QK-Norm（如启用）和 RoPE 之后的结果，V 保存投影后的结果。Server 按 `prompt_tokens + max_tokens` 预分配，不在解码时扩容。

`forward(input_ids, &cache)` 只处理还未缓存的 token；所有层使用同一个历史长度作为 RoPE 和写入偏移，在整次前向提交后更新长度。`forward(input_ids)` 仍可跑无缓存的完整序列。模型当前只接受 `batch = 1`。FA3 按有效长度直接读取 K/V 前缀，batch 步长按缓存物理容量计算，无需重排历史 K/V。

## 精简后的公开算子 API

- `embedding`
- `rms_norm`
- `linear`、`linear_fp32`
- `mha`
- `rope_`
- `silu`、`mul`、`add`

以下接口不属于当前 Qwen3 推理路径，已不再公开或实现：标准 LayerNorm、GELU、Bias Add、通用 MatMul/BMM、独立 Softmax、独立 causal mask、RoPE 频率预计算 API 和独立 SDPA 包装。

## 测试与限制

`test_bf16_ops` 用已知权重验证 GQA 分组、因果遮罩和缩放。`test_flash_attention` 对比整段与分块前向，覆盖带空余容量的双 batch KV Cache 和连续 Decode。两项测试均要求 SM90（H800/H100）。`test_bf16_loader` 不需要 GPU，验证 BF16 原始 bits 保留、F16/F32 转 BF16 和整数权重读取。
