# tiny-llama

A minimal LLM inference engine built from scratch in C++/CUDA.

## Status

- Qwen3 model loading from `.safetensors` (single file or sharded model).
- Qwen3 BPE tokenizer and greedy text generation.
- OpenAI-compatible HTTP server with streaming responses.
- BF16 inference operators with FP32 GEMM accumulation and reductions.
- Operator-level optional KV buffers; the current model generation path recomputes the full context and does not yet use a model-level KV cache.

## Roadmap

- [ ] Load weights from `gguf` format
- [ ] Flash Attention kernel
- [ ] CUDA Graph for static decode loop
- [ ] Benchmark suite vs llama.cpp

## Inference precision

Inference uses W16A16 (BF16), targeting NVIDIA Ampere or newer (SM80+, CUDA 11+).
`load_safetensors` copies BF16 weights directly and converts F16/F32 weights to BF16.
Hidden states, attention probabilities and optional MHA KV buffers use the
weight dtype. Attention scores and cuBLAS GEMM accumulators are FP32. Normalization,
softmax, RoPE and activation arithmetic use FP32 before rounding back to storage
precision. The LM head writes FP32 logits directly. Token IDs are Int32; causal
masking is fused into the attention softmax kernel.

The server and Qwen3 model path use BF16 storage only. FP32 remains an
internal accumulation and logits type, not a selectable model precision.

## Build

```sh

mkdir build && cd build

cmake ..

make -j8
```

## Test

```sh
# 运行所有测试
cd build
ctest

# 不依赖真实模型的精度测试
ctest -R '^(bf16_loader|bf16_ops)$' --output-on-failure
```

## VSCode Extension
```
claude code
C/C++
CMake
```

## claude code api
```
vim ~/.claude/config.json
{
"primaryApiKey": "ca"
}

vim ~/.claude/settings.json
{
  "env": {
    "ANTHROPIC_AUTH_TOKEN": "替换为您的API Key",
    "ANTHROPIC_BASE_URL": "https://claudecode.top/claude-code",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": 1
  },
  "permissions": {
    "allow": [],
    "deny": []
  }
}
```
