#!/usr/bin/env python3
"""Drama-3 Thai WebUI — end-to-end test suite.

Tests:
  1. Health endpoint
  2. TTS with default voice (Thai text)
  3. TTS with mood variants
  4. TTS with speaker tags
  5. TTS with emotion tags
  6. TTS with numbers/dates (frontend expansion)
  7. Voice save / list / delete
  8. TTS with saved voice
  9. WAV file integrity (valid, correct duration)
 10. Concurrent requests
 11. Error handling (empty text, invalid voice)
 12. Static page serving
"""
from __future__ import annotations

import io
import json
import pathlib
import sys
import time
import urllib.error
import urllib.request
import wave

import numpy as np
import soundfile as sf

BASE = "http://127.0.0.1:8777"
PASS = 0
FAIL = 0
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, fn):
    global PASS, FAIL
    t0 = time.perf_counter()
    try:
        detail = fn()
        dt = time.perf_counter() - t0
        RESULTS.append((name, True, detail or ""))
        PASS += 1
        print(f"  ✅ {name} ({dt:.2f}s) {detail or ''}")
    except Exception as e:
        dt = time.perf_counter() - t0
        RESULTS.append((name, False, str(e)))
        FAIL += 1
        print(f"  ❌ {name} ({dt:.2f}s) {e}")


def api(path: str, method: str = "GET", body: dict | None = None, timeout: int = 300) -> tuple[int, dict | bytes]:
    url = f"{BASE}{path}"
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json; charset=utf-8"}, method=method)
    else:
        req = urllib.request.Request(url, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
            ct = r.headers.get("Content-Type", "")
            if "json" in ct:
                return r.status, json.loads(raw)
            return r.status, raw
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, raw


def tts(text: str, voice: str = "default", mood: str = "neutral", seed: int = 42, timeout: int = 300) -> dict:
    status, body = api("/api/tts", "POST", {"text": text, "voice": voice, "mood": mood, "seed": seed}, timeout=timeout)
    if status != 200 or not isinstance(body, dict) or not body.get("ok"):
        raise RuntimeError(f"HTTP {status}: {body}")
    return body


def wav_info(url: str) -> tuple[int, float, int]:
    """Return (sample_rate, duration_s, file_size)."""
    status, raw = api(url)
    if status != 200 or not isinstance(raw, bytes):
        raise RuntimeError(f"HTTP {status}")
    bio = io.BytesIO(raw)
    data, sr = sf.read(bio, dtype="float32")
    return sr, round(len(data) / sr, 2), len(raw)


# --------------------------------------------------------------------------- #
print("=" * 70)
print("Drama-3 Thai WebUI — Test Suite")
print("=" * 70)

# 1. Health
print("\n[1] Health endpoint")
check("GET /api/health returns ok", lambda: (
    lambda s, b: (s == 200 and b.get("ok") is True and b.get("engine", {}).get("backend") == "cuda") or (_ for _ in ()).throw(RuntimeError(f"{s} {b}"))
)(*api("/api/health")))

# 2. TTS default voice
print("\n[2] TTS — default voice, Thai text")
def test_tts_default():
    r = tts("สวัสดีครับ ยินดีต้อนรับสู่ Drama-3 Thai")
    sr, dur, size = wav_info(r["url"])
    assert dur > 1.0, f"duration too short: {dur}"
    assert sr >= 16000, f"sample rate too low: {sr}"
    return f"sr={sr} dur={dur}s size={size}"
check("TTS default voice", test_tts_default)

# 3. TTS mood variants
print("\n[3] TTS — mood variants")
for mood in ("explain_crisp", "warm_sad", "urgent_peak"):
    check(f"TTS mood={mood}", lambda m=mood: (
        lambda r: f"dur={wav_info(r['url'])[1]}s"
    )(tts("ทดสอบอารมณ์ " + mood, mood=m)))

# 4. TTS with speaker tags
print("\n[4] TTS — speaker tags")
def test_speaker_tags():
    r = tts("<|speaker:0|> ผู้บรรยาย: นี่คือเสียงผู้บรรยาย")
    sr, dur, _ = wav_info(r["url"])
    assert dur > 0.5
    return f"dur={dur}s"
check("TTS with <|speaker:0|> tag", test_speaker_tags)

# 5. TTS with emotion tags
print("\n[5] TTS — emotion tags")
def test_emotion_tags():
    r = tts("[calmly] ข้อความทดสอบอารมณ์สงบ")
    sr, dur, _ = wav_info(r["url"])
    assert dur > 0.5
    return f"dur={dur}s"
check("TTS with [calmly] tag", test_emotion_tags)

# 6. TTS with numbers/dates
print("\n[6] TTS — numbers/dates frontend expansion")
def test_numbers():
    r = tts("วันที่ 7/12/2569 เวลา 08:45 น. อุณหภูมิ 36.5°C ราคา 1,250 บาท")
    sr, dur, _ = wav_info(r["url"])
    assert dur > 1.0
    return f"dur={dur}s"
check("TTS with numbers/dates", test_numbers)

# 7. Voice save / list / delete
print("\n[7] Voice management")
def test_voice_lifecycle():
    # Create a test WAV
    sr = 24000
    t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False)
    y = 0.3 * np.sin(2 * np.pi * 200 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))
    bio = io.BytesIO()
    sf.write(bio, y.astype(np.float32), sr, subtype="PCM_16", format="WAV")
    wav_bytes = bio.getvalue()

    # Save voice via multipart
    boundary = "----TestBoundary123"
    parts = []
    parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"name\"\r\n\r\ntest_voice\r\n".encode())
    parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"transcript\"\r\n\r\nสวัสดีครับ\r\n".encode())
    parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"ref.wav\"\r\nContent-Type: audio/wav\r\n\r\n".encode())
    parts.append(wav_bytes)
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    body = b"".join(parts)

    req = urllib.request.Request(
        f"{BASE}/api/voices",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        assert r.status == 200
        d = json.loads(r.read())
        assert d.get("ok") is True and d.get("name") == "test_voice", d

    # List voices
    status, d = api("/api/voices")
    assert status == 200 and any(v["name"] == "test_voice" for v in d.get("voices", [])), d

    # Delete voice
    status, d = api("/api/voices/test_voice", "DELETE")
    assert status == 200 and d.get("ok") is True, d

    # Verify deleted
    status, d = api("/api/voices")
    assert not any(v["name"] == "test_voice" for v in d.get("voices", [])), d

    return "save → list → delete OK"
check("Voice lifecycle (save/list/delete)", test_voice_lifecycle)

# 8. TTS with saved voice
print("\n[8] TTS with saved voice")
def test_tts_with_voice():
    # Save a voice first
    sr = 24000
    t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False)
    y = 0.3 * np.sin(2 * np.pi * 200 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))
    bio = io.BytesIO()
    sf.write(bio, y.astype(np.float32), sr, subtype="PCM_16", format="WAV")
    wav_bytes = bio.getvalue()

    boundary = "----TestBoundary456"
    parts = []
    parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"name\"\r\n\r\nclone_test\r\n".encode())
    parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"transcript\"\r\n\r\nสวัสดีครับ\r\n".encode())
    parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"ref.wav\"\r\nContent-Type: audio/wav\r\n\r\n".encode())
    parts.append(wav_bytes)
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    body = b"".join(parts)
    req = urllib.request.Request(f"{BASE}/api/voices", data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        assert r.status == 200

    # TTS with this voice
    r = tts("ทดสอบเสียงที่บันทึกไว้", voice="clone_test")
    sr2, dur, _ = wav_info(r["url"])
    assert dur > 0.5

    # Cleanup
    api("/api/voices/clone_test", "DELETE")
    return f"dur={dur}s"
check("TTS with saved voice", test_tts_with_voice)

# 9. WAV integrity
print("\n[9] WAV file integrity")
def test_wav_integrity():
    r = tts("ทดสอบความสมบูรณ์ของไฟล์เสียง")
    status, raw = api(r["url"])
    assert status == 200 and isinstance(raw, bytes)
    # Verify it's a valid WAV
    bio = io.BytesIO(raw)
    data, sr = sf.read(bio, dtype="float32")
    assert len(data) > 0
    assert not np.any(np.isnan(data)), "NaN in audio"
    assert np.max(np.abs(data)) <= 1.0, "clipping"
    return f"sr={sr} samples={len(data)} max={np.max(np.abs(data)):.3f}"
check("WAV integrity", test_wav_integrity)

# 10. Concurrent requests
print("\n[10] Concurrent requests")
def test_concurrent():
    import concurrent.futures
    texts = [
        "ข้อความทดสอบที่หนึ่ง",
        "ข้อความทดสอบที่สอง",
        "ข้อความทดสอบที่สาม",
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(tts, t) for t in texts]
        results = [f.result(timeout=300) for f in futs]
    assert len(results) == 3
    for r in results:
        assert r.get("ok") is True
    return f"3 concurrent OK"
check("Concurrent TTS (3 parallel)", test_concurrent)

# 11. Error handling
print("\n[11] Error handling")
def test_empty_text():
    status, body = api("/api/tts", "POST", {"text": "", "voice": "default"})
    assert status == 400, f"expected 400, got {status}"
    return "empty text → 400"
check("Empty text → 400", test_empty_text)

def test_invalid_voice():
    status, body = api("/api/tts", "POST", {"text": "ทดสอบ", "voice": "nonexistent_voice_xyz"})
    assert status == 404, f"expected 404, got {status}"
    return "invalid voice → 404"
check("Invalid voice → 404", test_invalid_voice)

# 12. Static page
print("\n[12] Static page serving")
def test_static():
    status, raw = api("/")
    assert status == 200 and isinstance(raw, bytes)
    html = raw.decode("utf-8")
    assert "Drama-3 Thai WebUI" in html
    assert "<textarea" in html
    return f"HTML {len(raw)} bytes"
check("Static index.html", test_static)

# --------------------------------------------------------------------------- #
print("\n" + "=" * 70)
print(f"RESULTS: {PASS} passed, {FAIL} failed, {PASS + FAIL} total")
print("=" * 70)
if FAIL:
    print("\nFailed tests:")
    for name, ok, detail in RESULTS:
        if not ok:
            print(f"  ❌ {name}: {detail}")
    sys.exit(1)
else:
    print("\n🎉 All tests passed!")
    sys.exit(0)
