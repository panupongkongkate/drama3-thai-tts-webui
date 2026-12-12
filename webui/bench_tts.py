"""Benchmark TTS speed through the WebUI: N requests, report wall time per request.

Usage:
    python webui/bench_tts.py            # 3 runs, default voice
    python webui/bench_tts.py 5 my_voice # 5 runs with a saved voice

Prints the HTTP body when a request fails — a bare `raise_for_status()`
hides the engine's real error message (see README "Gotchas").
"""
import sys
import time

import requests

URL = "http://127.0.0.1:8777/api/tts"
TEXT = "<|speaker:0|> สวัสดีครับ นี่คือข้อความทดสอบความเร็วของระบบสังเคราะห์เสียงภาษาไทย"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3
VOICE = sys.argv[2] if len(sys.argv) > 2 else "default"

times: list[float] = []
for i in range(N):
    t0 = time.time()
    r = requests.post(
        URL,
        json={"text": TEXT, "voice": VOICE, "mood": "neutral", "seed": 42},
        timeout=300,
    )
    dt = time.time() - t0
    if r.status_code != 200:
        print(f"run {i + 1}: HTTP {r.status_code} after {dt:.1f}s :: {r.text[:600]}")
        continue
    data = r.json()
    print(f"run {i + 1}: {dt:.1f}s -> {data.get('file')}")
    times.append(dt)

if times:
    print(f"avg: {sum(times) / len(times):.1f}s  min: {min(times):.1f}s  max: {max(times):.1f}s")
