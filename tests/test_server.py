#!/usr/bin/env python3
"""
test_server.py — 测试 server HTTP 层
用法：
  1. 先启动 server：
       ./build/server --model models/Qwen3-8B --port 8080
  2. 运行测试：
       python3 tests/test_server.py [--port 8080]
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:{port}"
TIMEOUT = 120   # 8B 模型完整 forward 每步可能较慢
PASS = "\033[32mPASS\033[0m"
FAIL = "\033[31mFAIL\033[0m"

failures = 0


def _parse_body(raw: bytes):
    """Try JSON; on non-JSON (e.g. a 404 from another service) keep the raw text."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"_raw": raw.decode("utf-8", errors="replace")}


def request(method: str, url: str, body: dict | None = None):
    data = json.dumps(body).encode() if body else None
    headers = {"Content-Type": "application/json"} if data else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            return resp.status, _parse_body(resp.read())
    except urllib.error.HTTPError as e:
        return e.code, _parse_body(e.read())


def request_stream(url: str, body: dict):
    """POST 并解析 SSE 流，返回 (status, content_type, chunks, content, finish_reason, usage, done)。"""
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    chunks, content = [], []
    finish_reason, usage, done = None, None, False
    status, ctype = None, ""
    started = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            status = resp.status
            ctype = resp.headers.get("Content-Type", "")
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    done = True
                    break
                obj = json.loads(payload)
                if not chunks:
                    print(f"  First SSE event: {time.monotonic() - started:.3f}s", flush=True)
                if "error" in obj:
                    print(f"  SSE error: {obj['error']}", flush=True)
                chunks.append(obj)
                for choice in obj.get("choices", []):
                    delta = choice.get("delta", {}) or {}
                    if isinstance(delta.get("content"), str) and delta["content"]:
                        if not content:
                            print(f"  First content: {time.monotonic() - started:.3f}s", flush=True)
                        content.append(delta["content"])
                    if choice.get("finish_reason") is not None:
                        finish_reason = choice["finish_reason"]
                if obj.get("usage"):
                    usage = obj["usage"]
    except urllib.error.HTTPError as e:
        status = e.code
        ctype = e.headers.get("Content-Type", "")
    return status, ctype, chunks, "".join(content), finish_reason, usage, done


def check(name: str, cond: bool, detail: str = ""):
    global failures
    tag = PASS if cond else FAIL
    print(f"  [{tag}] {name}" + (f"  ({detail})" if detail and not cond else ""))
    if not cond:
        failures += 1


def run_tests(base: str):
    print(f"\n=== Server: {base} ===\n")

    # ── GET /health ──────────────────────────────────────────────────────────
    print("GET /health")
    status, body = request("GET", f"{base}/health")
    check("status 200", status == 200, str(status))
    check("body.status == 'ok'", body.get("status") == "ok", str(body))

    # ── GET /v1/models ───────────────────────────────────────────────────────
    print("\nGET /v1/models")
    status, body = request("GET", f"{base}/v1/models")
    check("status 200", status == 200, str(status))
    check("object == 'list'", body.get("object") == "list")
    check("data is list", isinstance(body.get("data"), list))
    check("data[0].id exists", bool(body.get("data", [{}])[0].get("id")))

    # ── POST — 流式输出（SSE）────────────────────────────────────────────────
    print("\nPOST /v1/chat/completions (stream=true, SSE)")
    status, ctype, chunks, text, finish_reason, usage, done = request_stream(
        f"{base}/v1/chat/completions", {
            "model": "qwen3",
            "messages": [{"role": "user", "content": "Say hi in one word."}],
            "max_tokens": 8,
            "stream": True,
        })
    check("status 200", status == 200, str(status))
    check("content-type is text/event-stream",
          ctype.startswith("text/event-stream"), ctype)
    check("received chunks", len(chunks) > 0, str(len(chunks)))
    check("all objects are chat.completion.chunk",
          all(c.get("object") == "chat.completion.chunk" for c in chunks))
    check("all chunks share same id",
          len({c.get("id") for c in chunks}) <= 1)
    first = chunks[0].get("choices", [{}])[0].get("delta", {}) if chunks else {}
    check("first event is assistant role without content",
          first.get("role") == "assistant" and not first.get("content"), repr(first))
    check("received nonempty content", bool(text), repr(text))
    check("finish_reason in ('stop', 'length')",
          finish_reason in ("stop", "length"), str(finish_reason))
    check("stream respects max_tokens=8",
          0 < (usage or {}).get("completion_tokens", -1) <= 8, str(usage))
    check("terminal [DONE] received", done)

    # ── POST /v1/chat/completions — 正常请求 ─────────────────────────────────
    print("\nPOST /v1/chat/completions (normal)")
    status, body = request("POST", f"{base}/v1/chat/completions", {
        "model": "qwen3",
        "messages": [{"role": "user", "content": "Hello!"}],
        "max_tokens": 1,
    })
    check("status 200", status == 200, str(status))
    check("object == 'chat.completion'", body.get("object") == "chat.completion")
    check("choices[0].message.role == 'assistant'",
          body.get("choices", [{}])[0].get("message", {}).get("role") == "assistant")
    check("choices[0].message.content is str",
          isinstance(body.get("choices", [{}])[0].get("message", {}).get("content"), str))
    check("choices[0].finish_reason present",
          body.get("choices", [{}])[0].get("finish_reason") in ("stop", "length"))
    check("usage.prompt_tokens > 0",
          body.get("usage", {}).get("prompt_tokens", 0) > 0)
    check("respects max_tokens=1", body.get("usage", {}).get("completion_tokens") in (0, 1))

    # ── POST — system + user messages ────────────────────────────────────────
    print("\nPOST /v1/chat/completions (system+user)")
    status, body = request("POST", f"{base}/v1/chat/completions", {
        "model": "qwen3",
        "max_tokens": 1,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user",   "content": "What is 2+2?"},
        ],
    })
    check("status 200", status == 200, str(status))
    check("has choices", len(body.get("choices", [])) == 1)

    # ── POST — 缺少 messages 字段（期望 400） ────────────────────────────────
    print("\nPOST /v1/chat/completions (missing messages → 400)")
    status, body = request("POST", f"{base}/v1/chat/completions", {
        "model": "qwen3",
    })
    check("status 400", status == 400, str(status))
    check("error.type == 'invalid_request_error'",
          body.get("error", {}).get("type") == "invalid_request_error")

    # ── POST — 非法 JSON（期望 400） ─────────────────────────────────────────
    print("\nPOST /v1/chat/completions (invalid JSON → 400)")
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=b"not-json",
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            status, body = resp.status, _parse_body(resp.read())
    except urllib.error.HTTPError as e:
        status, body = e.code, _parse_body(e.read())
    check("status 400", status == 400, str(status))

    # ── POST — messages 为空数组（期望成功）──────────────────────────────────
    print("\nPOST /v1/chat/completions (empty messages)")
    status, body = request("POST", f"{base}/v1/chat/completions", {
        "model": "qwen3",
        "messages": [],
        "max_tokens": 1,
    })
    check("status 200", status == 200, str(status))

    # ── 结果汇总 ─────────────────────────────────────────────────────────────
    print(f"\n{'='*40}")
    if failures == 0:
        print(f"All tests {PASS}")
    else:
        print(f"{FAIL}: {failures} test(s) failed")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    opt = parser.parse_args()
    run_tests(BASE.format(port=opt.port))
    sys.exit(1 if failures else 0)
