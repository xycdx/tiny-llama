# tiny-llama

A minimal LLM inference engine built from scratch in C++/CUDA.

## Status

- Qwen3 model loading from `.safetensors` (single file or sharded model).
- Qwen3 BPE tokenizer and greedy text generation.
- OpenAI-compatible HTTP server with streaming responses.
- BF16 inference operators with FP32 GEMM accumulation and reductions.
- Request-local BF16 KV cache: the server prefills the prompt once, then decodes one token per forward pass. Each layer reserves K/V buffers of shape `[batch, capacity, kv_heads, head_dim]`; server requests currently use `batch = 1`.


## Inference precision

Inference uses W16A16 (BF16), targeting NVIDIA Ampere or newer (SM80+, CUDA 11.2+).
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
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=90

# build all
cmake --build build -j8

#profile
cmake --build build -j8 --target server profile_qwen3_native

python3 tests/profile_qwen3_torch.py ../models/Qwen3-8B \
  '请用中文详细解释 Transformer 的注意力机制。' \
  --decode-steps 128 \
  --profile-steps 8 \
  --trace qwen3_async_pool_trace.json
```

## Test

```sh
# run all tests
cd build
ctest
```

# single request
```
./server --model ../../models/Qwen3-8B/ --port 8090

curl http://127.0.0.1:8090/v1/chat/completions   -H 'Content-Type: application/json'   -d '{
    "model": "qwen3",
    "messages": [{"role": "user", "content": "请用中文解释 Transformer 的注意力机制。"}],
    "max_tokens": 2048,
    "stream": false
  }'
```
