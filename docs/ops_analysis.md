# Qwen3 推理 Ops 分析

## 当前实现

模型推理路径固定使用 BF16 权重和激活；GEMM、归约及激活中间运算使用 FP32。LM Head 输出 FP32 logits，供 CPU 采样。

### 模型前向使用的算子

- `embedding()`：Int32 token ID 查表，输出 BF16 hidden states。
- `rms_norm()`：BF16 输入/输出，FP32 求平方和并归一化。
- `mha()`：无 bias 的 Q/K/V/O 投影、QK-Norm（若权重存在）、RoPE、GQA attention 和输出投影。
- `linear()`：BF16 输入/权重，FP32 累加，输出 BF16。
- `silu()`、`mul()`：实现 SwiGLU。
- `add()`：attention 和 FFN residual。
- `linear_fp32()`：LM Head 投影，直接输出 FP32 logits。

### Attention 内部算子

- `attention_scores()`：GQA 分组 QKᵀ，FP32 scores。
- `attention_softmax()`：融合 causal mask 的 FP32 softmax，输出 BF16 probabilities。
- `attention_values()`：probabilities 与 V 的 GQA 分组 GEMM，输出 BF16。
- `rope_()`：`mha()` 完成可选的 Q/K RMSNorm 后，调用此算子原地旋转 Q 和 K。
- KV Cache：Server 为每个请求独立持有各层 CUDA BF16 K/V，形状为 `[batch, capacity, n_kv_heads, head_dim]`。Prefill 写入完整 prompt，后续每步只追加一个 token。当前模型使用 `batch = 1`，不合并并发请求。

## 验证范围

`tests/test_bf16_ops.cc` 覆盖 BF16 Linear、FP32 LM Head 输出、RMSNorm、逐元素算子、Embedding、GQA 和可选 KV buffer。由于 CUDA 依赖，算子数值测试需要支持 BF16 的 NVIDIA GPU（SM80+）。Loader 的 BF16/F16/F32 转换测试可独立于 GPU 运行。
