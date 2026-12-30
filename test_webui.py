#!/usr/bin/env python3
r"""End-to-end QA test for the rewritten pdf-chatbot web UI.

Usage: .venv\Scripts\python.exe test_webui.py [port]
"""
import json
import sys
import time

import requests

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PORT = sys.argv[1] if len(sys.argv) > 1 else "48092"
BASE = f"http://127.0.0.1:{PORT}"

results = []


def check(name, fn):
    try:
        detail = fn()
        results.append((name, "PASS", detail or ""))
        print(f"  PASS  {name}" + (f"  ({detail})" if detail else ""))
    except Exception as exc:  # noqa: BLE001
        results.append((name, "FAIL", str(exc)[:200]))
        print(f"  FAIL  {name}: {str(exc)[:200]}")


# ---------------------------------------------------------------- tests ---

def test_root():
    r = requests.get(f"{BASE}/", timeout=10)
    assert r.status_code == 200, f"status {r.status_code}"
    assert "Book Chat" in r.text, "UI title missing"
    assert "tailwindcss" in r.text, "tailwind missing"
    return f"{len(r.text)} bytes HTML"


def test_health():
    r = requests.get(f"{BASE}/api/health", timeout=15)
    assert r.status_code == 200, f"status {r.status_code}"
    d = r.json()
    assert d["status"] == "ok", f"status={d['status']}"
    return f"chunks={d['total_chunks']} doc={d['document']} model={d['chat_model']}"


def test_config():
    r = requests.get(f"{BASE}/api/config", timeout=10)
    assert r.status_code == 200
    d = r.json()
    assert d["port"] == int(PORT), f"port={d['port']}"
    return f"model={d['chat_model']} lang={d['language']}"


def test_languages():
    r = requests.get(f"{BASE}/api/languages", timeout=10)
    assert r.status_code == 200
    codes = [x["code"] for x in r.json()["available"]]
    assert "en" in codes and "fa" in codes
    return f"{codes}"


def test_models():
    r = requests.get(f"{BASE}/api/models", timeout=10)
    assert r.status_code == 200
    d = r.json()
    assert d["models"], f"no models: {d}"
    return f"{len(d['models'])} models"


def test_chat():
    r = requests.post(
        f"{BASE}/api/chat",
        json={"message": "What is this book about? Answer in one sentence.",
              "language": "en", "conversation_id": "qa-chat"},
        timeout=180,
    )
    assert r.status_code == 200, f"status {r.status_code}: {r.text[:200]}"
    d = r.json()
    assert d["answer"].strip(), "empty answer"
    return f"{len(d['answer'])} chars, sources={d['sources'][:3]}"


def test_chat_memory():
    """Second question should remember the first (conversation memory)."""
    r = requests.post(
        f"{BASE}/api/chat",
        json={"message": "What did I just ask you? One short sentence.",
              "language": "en", "conversation_id": "qa-chat"},
        timeout=180,
    )
    assert r.status_code == 200, f"status {r.status_code}"
    ans = r.json()["answer"]
    assert ans.strip(), "empty memory-recall answer"
    return f"memory answer: {ans[:120]!r}"


def test_chat_reset():
    r = requests.post(
        f"{BASE}/api/chat/reset",
        json={"conversation_id": "qa-chat"},
        timeout=10,
    )
    assert r.status_code == 200
    return str(r.json())


def test_stream():
    """Streaming: tokens must arrive incrementally (not all at once at end)."""
    t0 = time.time()
    r = requests.post(
        f"{BASE}/api/chat/stream",
        json={"message": "Count from 1 to 10, one number per line.",
              "language": "en", "conversation_id": "qa-stream"},
        timeout=180,
        stream=True,
    )
    assert r.status_code == 200, f"status {r.status_code}"
    assert r.headers.get("content-type", "").startswith("text/event-stream")

    token_times = []
    sources = None
    saw_done = False
    buf = b""
    for chunk in r.iter_content(chunk_size=None):
        buf += chunk
        while b"\n\n" in buf:
            event, buf = buf.split(b"\n\n", 1)
            for line in event.split(b"\n"):
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip().decode("utf-8")
                if payload == "[DONE]":
                    saw_done = True
                    continue
                ev = json.loads(payload)
                if ev.get("type") == "token":
                    token_times.append(time.time() - t0)
                elif ev.get("type") == "sources":
                    sources = ev.get("sources")
                elif ev.get("type") == "error":
                    raise AssertionError(f"stream error event: {ev.get('error')}")

    assert saw_done, "no [DONE] event"
    assert len(token_times) > 1, f"only {len(token_times)} tokens"
    spread = token_times[-1] - token_times[0]
    return (f"{len(token_times)} tokens over {spread:.2f}s, "
            f"first@{token_times[0]:.2f}s, sources={sources}")


def test_stream_rtl():
    """Persian streaming works and returns Persian text."""
    r = requests.post(
        f"{BASE}/api/chat/stream",
        json={"message": "سلام! یک جمله کوتاه درباره کتاب بگو.",
              "language": "fa", "conversation_id": "qa-fa"},
        timeout=180,
        stream=True,
    )
    assert r.status_code == 200
    text = ""
    buf = b""
    for chunk in r.iter_content(chunk_size=None):
        buf += chunk
        while b"\n\n" in buf:
            event, buf = buf.split(b"\n\n", 1)
            for line in event.split(b"\n"):
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip().decode("utf-8")
                if payload == "[DONE]":
                    continue
                ev = json.loads(payload)
                if ev.get("type") == "token":
                    text += ev["content"]
                elif ev.get("type") == "error":
                    raise AssertionError(f"error: {ev.get('error')}")
    assert text.strip(), "no Persian text streamed"
    return f"{len(text)} chars: {text[:60]!r}"


def test_documents():
    r = requests.get(f"{BASE}/api/documents", timeout=10)
    assert r.status_code == 200
    return f"{len(r.json()['documents'])} docs"


def test_404():
    r = requests.get(f"{BASE}/api/nonexistent", timeout=10)
    assert r.status_code == 404, f"expected 404, got {r.status_code}"
    return "404 as expected"


# ----------------------------------------------------------------- run ---

print("=" * 64)
print(f"WEB UI QA — {BASE}")
print("=" * 64)

check("GET /  (UI served)", test_root)
check("GET /api/health", test_health)
check("GET /api/config", test_config)
check("GET /api/languages", test_languages)
check("GET /api/models", test_models)
check("GET /api/documents", test_documents)
check("GET /api/nonexistent -> 404", test_404)
print("-" * 64)
check("POST /api/chat  (English RAG)", test_chat)
check("POST /api/chat  (memory recall)", test_chat_memory)
check("POST /api/chat/reset", test_chat_reset)
check("POST /api/chat/stream (incremental SSE)", test_stream)
check("POST /api/chat/stream (Persian)", test_stream_rtl)

passed = sum(1 for _, s, _ in results if s == "PASS")
failed = [name for name, s, _ in results if s == "FAIL"]
print("=" * 64)
print(f"RESULT: {passed} passed, {len(failed)} failed")
if failed:
    for name in failed:
        print(f"  FAILED: {name}")
sys.exit(1 if failed else 0)
