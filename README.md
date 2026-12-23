# tiny-llama

A minimal LLM inference engine built from scratch in C++/CUDA.

## Status

- Qwen3 model loading from `.safetensors` (single file or sharded model).
- Qwen3 BPE tokenizer and greedy text generation.
- OpenAI-compatible HTTP server with streaming responses.
- BF16 inference operators with FP32 GEMM accumulation and reductions.
- Request-local BF16 KV cache: the server prefills the prompt once, then decodes one token per forward pass. Each layer reserves K/V buffers of shape `[batch, capacity, kv_heads, head_dim]`; server requests currently use `batch = 1`.


## Inference precision

Inference uses W16A16 (BF16) on Hopper SM90 (H800/H100), with `head_dim=128`.
`load_safetensors` copies BF16 weights directly and converts F16/F32 weights to BF16.
FlashAttention-3 handles both prefill and decode, reading BF16 K/V directly in
`[batch, capacity, kv_heads, head_dim]` layout. It uses bottom-right causal
masking for prefill and PackGQA for single-token GQA decode. Linear projections
use cuBLAS with FP32 accumulation. The LM head writes FP32 logits directly.
Token IDs are Int32.

The server and Qwen3 model path use BF16 storage only. FP32 remains an
internal accumulation and logits type, not a selectable model precision.

## Decode Performance

Qwen3-8B, BF16, batch=1, greedy decode over 128 steps on NVIDIA H800 with the same prompt:

| Engine | Configuration | Decode (tok/s) |
| --- | --- | ---: |
| tiny-llama | FlashAttention-3 + workspace, no CUDA Graph | 120.5 |
| SGLang | CUDA Graph disabled | 76.36 |
| SGLang | CUDA Graph enabled | 153 |

Numbers are from `docs/devlog.week3`; SGLang uses its default serving configuration.

## Build and Run

Use NVCC 12.3+ (12.8 recommended). Set `FLASH_ATTN_DIR` to the root of the
Dao-AILab/flash-attention checkout (revision `0d037635`) or an offline header
bundle containing `hopper/` and `csrc/cutlass/include/`. For a Git checkout,
initialize CUTLASS once with `git -C ../flash-attention submodule update --init csrc/cutlass`.
The native engine does not require PyTorch or LibTorch.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
    -DFLASH_ATTN_DIR="$PWD/../flash-attention"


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
# operator tests without model weights
ctest --test-dir build -R '^(flash_attention|bf16_ops)$' --output-on-failure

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
