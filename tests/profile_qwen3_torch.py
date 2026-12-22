#!/usr/bin/env python3
"""Profile the native tiny-llama Qwen3 CUDA path with torch.profiler.

Build the profile_qwen3_native CMake target first. PyTorch is only the
profiler; the native library owns the model, tensors, and KV cache.
"""

import argparse
import ctypes
import os
from pathlib import Path
from time import perf_counter


def parse_args():
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, help="Local Qwen3 directory with tokenizer.json")
    parser.add_argument("prompt", help="User text, wrapped in the same ChatML template as the server")
    parser.add_argument("--library", type=Path, default=repo / "build/tests/libprofile_qwen3_native.so")
    parser.add_argument("--decode-steps", type=int, default=128, help="Unprofiled decode steps")
    parser.add_argument("--profile-steps", type=int, default=8, help="Subsequent decode steps to capture")
    parser.add_argument("--trace", type=Path, default=Path("qwen3_native_trace.json"))
    args = parser.parse_args()
    if min(args.decode_steps, args.profile_steps) < 1:
        parser.error("decode and profile step counts must be positive")
    if not args.model_dir.is_dir():
        parser.error("model_dir must be a local Qwen3 model directory")
    if not args.library.is_file():
        parser.error("native library not found; build profile_qwen3_native or pass --library")
    if args.trace.exists() or not args.trace.parent.is_dir():
        parser.error("--trace must name a new file in an existing directory")
    return args


def load_native(path):
    lib = ctypes.CDLL(os.fsdecode(path.resolve()))
    lib.tinyllama_profile_create.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int64)
    lib.tinyllama_profile_create.restype = ctypes.c_void_p
    lib.tinyllama_profile_step.argtypes = (ctypes.c_void_p,)
    lib.tinyllama_profile_step.restype = ctypes.c_int
    lib.tinyllama_profile_error.argtypes = ()
    lib.tinyllama_profile_error.restype = ctypes.c_char_p
    lib.tinyllama_profile_destroy.argtypes = (ctypes.c_void_p,)
    lib.tinyllama_profile_destroy.restype = None
    return lib


def main():
    args = parse_args()
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function, supported_activities

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("Run on a BF16-capable NVIDIA GPU with a CUDA-enabled PyTorch build")
    if ProfilerActivity.CUDA not in supported_activities():
        raise SystemExit("This PyTorch build does not support CUDA profiling")

    lib = load_native(args.library)
    warmup_steps = 4
    total_decode_steps = warmup_steps + args.decode_steps + args.profile_steps

    def native_error():
        return lib.tinyllama_profile_error().decode("utf-8", errors="replace")

    session = lib.tinyllama_profile_create(os.fsencode(args.model_dir), args.prompt.encode("utf-8"),
                                           total_decode_steps)
    if not session:
        raise SystemExit(f"Failed to initialize tiny-llama: {native_error()}")

    def step():
        if lib.tinyllama_profile_step(session) != 0:
            raise RuntimeError(native_error())

    try:
        print(f"device={torch.cuda.get_device_name()} backend=tiny-llama batch=1 BF16 KV cache=on")
        print("Fixed-length greedy decode uses the native CPU sampler and ignores EOS.")
        step()  # Prefill; excluded from decode timing and capture.
        for _ in range(warmup_steps):
            step()

        # Each native step already waits for its logits D2H copy.
        start = perf_counter()
        for _ in range(args.decode_steps):
            step()
        elapsed = perf_counter() - start
        print(f"decode_steps={args.decode_steps} decode_ms_per_token={1000 * elapsed / args.decode_steps:.3f} "
              f"decode_tok/s={args.decode_steps / elapsed:.2f} (unprofiled)")

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(args.profile_steps):
                with record_function("tinyllama_decode_step"):
                    step()
        print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=20))
        prof.export_chrome_trace(str(args.trace))
        print(f"Trace: {args.trace} (inspect CUDA Runtime calls and GPU kernels in Perfetto)")
    finally:
        lib.tinyllama_profile_destroy(session)


if __name__ == "__main__":
    main()
