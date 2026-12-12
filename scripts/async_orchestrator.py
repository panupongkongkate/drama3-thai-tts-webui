#!/usr/bin/env python3
"""V3 Tier-1 Async Dubbing Orchestrator for Fish Audio Drama 3 (Thai, Cross-Platform).

Unifies BOTH warm inference engines behind a true producer-consumer async QA pipeline:
  1. `audio.cpp` (`POST /v1/tasks/stream` SSE with exact
     `{"type":"task.stream.event","event":{"audio":...,"is_final":bool}}` unwrap, PLUS
     optional Tier-2 `POST /v1/tasks/microbatch` and `POST /v1/tasks/batch` hooks with
     automatic HTTP 404/405/501 fallback to SSE!).
  2. `Orbiq` (`POST /v1/audio/speech` w/ automatic multi-speaker `<|speaker:N|>` turn
     splitting, **40 ms equal-power cosine crossfade**, `max_audio_frames=1024` default,
     and strict dual-RTF tracking: `rtf = wall/audio` vs `orbiq_audio_rtf = audio/decode`).

Key V3 Tier-1 Speed & Quality Upgrades:
  - **True Async ASR Pipelining:** GPU producer feeds beats continuously sorted by
    `(ref_signature, mood_slot, orig_idx)` to maximize speaker-reference prefix/KV cache
    reuse. Completed takes immediately dispatch to `ThreadPoolExecutor(max_workers=6)` for
    Canto-2 `raw` (**STRICTLY `dictionary=None` — NO dictionary hints!**) + tone-preserving
    Central Thai 5-tone IPA PER verification (`v2/thai_ipa_verifier.py`) concurrently while
    the GPU synthesizes the next beat!
  - **Selective Multi-Pass Reroll (only failed beats):** Only beats failing `per_pct > thresh`
    or acoustic guardrails (`reached_limit`, dead-air `>1.5s`, `ch/s`, clipping, near-silent)
    enter Pass 2, and only Pass-2 failures enter Pass 3.
  - **Smart Escalation (`level=0 -> 1 -> 2`):**
      * Pass 1 (`level=0`): raw Thai orthography + `expand_numbers=True` + cue-matched
        high-confidence Royal Institute homographs (configurable `--smart-homographs` /
        `--start-level 0|1`). Zero over-respelling of words the model already reads right!
      * Pass 2 (`level=1`): full glossary unhyphenated (`temp=0.65`, `seed + 101`).
      * Pass 3 (`level=2`): hyphenated syllable splits (`temp=0.60`, `seed + 202`).
  - **Long-Beat Auto-Splitter:** Splits beats exceeding `--max-chars-per-chunk` (default
    `320` visible chars, `~27s`) at sentence punctuation / spaces / Thai word boundaries
    (preserving `<|speaker:N|>` and `[direction]` tags) and stitches chunks with **40 ms
    equal-power cosine crossfade** (zero 30s truncation!).
  - **Per-Stage Timing Breakdown:** Reports `gpu_s`, `asr_serial_s`, `asr_tail_s`,
    `asr_overlap_saved_s`, `polish_s`, `wall_s`, `total_audio_s`, `effective_rtf`,
    `gpu_only_rtf`, and `prefill_cache_hits`.

Reuses verified `v2/thai_frontend.py`, `v2/thai_ipa_verifier.py`, and
`v2/pronunciation_dict.json` strictly read-only. 100% public-safe (zero private paths).
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import copy
import http.server
import io
import json
import math
import os
import pathlib
import re
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import wave
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Iterable

import numpy as np

V3_DIR = pathlib.Path(__file__).resolve().parent
WORK_ROOT = V3_DIR.parent
V2_DIR = WORK_ROOT / "v2"
DEFAULT_TMP_DIR = V3_DIR / "tmp"
DEFAULT_DICT_PATH = V2_DIR / "pronunciation_dict.json"
DEFAULT_BRIDGE_URL = os.environ.get("WISPR_BRIDGE_URL", "http://127.0.0.1:8766")

# Enforce project-local temp & PyThaiNLP cache directories (never C:/D:!)
os.environ.setdefault("TEMP", str(DEFAULT_TMP_DIR))
os.environ.setdefault("TMP", str(DEFAULT_TMP_DIR))
os.environ.setdefault("PYTHAINLP_DATA_DIR", str(WORK_ROOT / "cache" / "pythainlp"))

if str(V2_DIR) not in sys.path:
    sys.path.insert(0, str(V2_DIR))
if str(V3_DIR) not in sys.path:
    sys.path.insert(0, str(V3_DIR))

import thai_frontend as tf  # noqa: E402
import thai_ipa_verifier as tiv  # noqa: E402

try:
    import soundfile as sf  # type: ignore
except Exception:
    sf = None  # type: ignore

try:
    import scipy.signal as spsig  # type: ignore
except Exception:
    spsig = None  # type: ignore

# --------------------------------------------------------------------------- #
# Constants & Regexes
# --------------------------------------------------------------------------- #
NARRATOR_SLOTS = (
    "neutral",
    "explain_crisp",
    "suspense_low",
    "warm_sad",
    "action_fast",
    "urgent_peak",
)
AUDIO_DICT_KEYS = ("event", "audio", "chunk", "delta", "data", "pcm", "payload", "output")
B64_FIELD_KEYS = (
    "data_base64",
    "data",
    "pcm",
    "pcm16_base64",
    "pcm_base64",
    "f32_base64",
    "audio_base64",
    "samples_base64",
    "payload",
    "bytes",
    "audio",
    "chunk",
    "delta",
)
RE_SPEAKER_SPLIT = re.compile(r"<\|speaker:(\d+)\|>")
RE_STRIP_TAGS = re.compile(r"<\|speaker:\d+\|>|<[^>]+>|\[[^\]]+\]")
RE_LEADING_BRACKETS = re.compile(r"^((?:\[[^\]]+\]\s*)+)(.*)$", re.S)
# Thai combining vowel/tone/diacritic codepoints that must NEVER start a split chunk
THAI_COMBINING_CHARS = frozenset(
    "\u0E31\u0E34\u0E35\u0E36\u0E37\u0E38\u0E39\u0E3A"
    "\u0E47\u0E48\u0E49\u0E4A\u0E4B\u0E4C\u0E4D\u0E4E"
)
CODEC_FPS = 21.533203125  # 44100 / 2048 Fish DAC frame rate


def configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def posix_path(p: str | pathlib.Path) -> str:
    return str(pathlib.Path(p).expanduser().resolve()).replace("\\", "/")


# --------------------------------------------------------------------------- #
# Audio I/O, Equal-Power Cosine Crossfade & Tone-Safe Post-Polish
# --------------------------------------------------------------------------- #
def write_wav_f32(path: pathlib.Path, samples: np.ndarray, sr: int, subtype: str = "PCM_16") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1).astype(np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
    if sf is not None:
        sf.write(str(path), x, int(sr), subtype=subtype)
        return
    pcm16 = np.clip(np.round(x * 32767.0), -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm16.tobytes())


def read_wav_f32(path: pathlib.Path | str) -> tuple[np.ndarray, int]:
    p = pathlib.Path(path)
    if sf is not None:
        data, sr = sf.read(str(p), dtype="float32", always_2d=False)
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1).astype(np.float32)
        return arr, int(sr)
    with wave.open(str(p), "rb") as wf:
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        nch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width {sw}: {p}")
    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1).astype(np.float32)
    return arr, int(sr)


def encode_wav_bytes_pcm16(samples: np.ndarray, sr: int) -> bytes:
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1).astype(np.float32)
    pcm16 = np.clip(np.round(np.nan_to_num(x) * 32767.0), -32768, 32767).astype("<i2")
    bio = io.BytesIO()
    with wave.open(bio, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm16.tobytes())
    return bio.getvalue()


def resample_mono(mono: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    x = np.asarray(mono, dtype=np.float32)
    if src_sr == dst_sr or x.size == 0:
        return x
    if spsig is not None:
        g = math.gcd(int(src_sr), int(dst_sr))
        return spsig.resample_poly(x.astype(np.float64), int(dst_sr) // g, int(src_sr) // g).astype(np.float32)
    new_len = max(1, int(round(len(x) * float(dst_sr) / float(src_sr))))
    xp = np.linspace(0.0, 1.0, len(x), endpoint=False)
    xq = np.linspace(0.0, 1.0, new_len, endpoint=False)
    return np.interp(xq, xp, x).astype(np.float32)


def trim_edge_silence(
    mono: np.ndarray,
    sr: int,
    keep_pad_ms: float = 50.0,
    thresh_dbfs: float = -45.0,
) -> np.ndarray:
    if mono.size == 0 or sr <= 0 or keep_pad_ms < 0:
        return mono
    hop = max(1, int(round(sr * 0.010)))
    n_fr = mono.size // hop
    if n_fr < 3:
        return mono
    view = mono[: n_fr * hop].reshape(n_fr, hop)
    rms = np.sqrt(np.mean(view.astype(np.float64) ** 2, axis=1))
    act = np.flatnonzero(rms >= (10.0 ** (thresh_dbfs / 20.0)))
    if act.size == 0:
        return mono
    pad = int(round(sr * keep_pad_ms / 1000.0))
    start = max(0, int(act[0]) * hop - pad)
    end = min(mono.size, (int(act[-1]) + 1) * hop + pad)
    return np.ascontiguousarray(mono[start:end], dtype=np.float32)


def crossfade_equal_power_cosine(
    segments: list[tuple[np.ndarray, int]],
    *,
    xfade_ms: float = 40.0,
    trim_inner_silence: bool = False,
    trim_pad_ms: float = 55.0,
) -> tuple[np.ndarray, int]:
    """Concatenate mono segments using equal-power cosine crossfade (`fade_in² + fade_out² == 1`).

    `fade_in = sqrt(0.5 * (1 - cos(pi * t))) = sin(pi * t / 2)`
    `fade_out = sqrt(0.5 * (1 + cos(pi * t))) = cos(pi * t / 2)`
    Guarantees constant RMS power and click-free seams across split chunks or dialogue turns.
    """
    if not segments:
        return np.zeros(0, dtype=np.float32), 44100
    target_sr = int(segments[0][1])
    monos: list[np.ndarray] = []
    for arr, sr in segments:
        m = np.asarray(arr, dtype=np.float32)
        if m.ndim > 1:
            m = m.mean(axis=1).astype(np.float32)
        if int(sr) != target_sr:
            m = resample_mono(m, int(sr), target_sr)
        if trim_inner_silence and len(segments) > 1 and trim_pad_ms >= 0:
            mt = trim_edge_silence(m, target_sr, keep_pad_ms=max(trim_pad_ms, xfade_ms + 10.0))
            if mt.size >= int(round(target_sr * 0.12)):
                m = mt
        if m.size > 0:
            monos.append(m)
    if not monos:
        return np.zeros(0, dtype=np.float32), target_sr
    if len(monos) == 1:
        return np.ascontiguousarray(monos[0], dtype=np.float32), target_sr

    n_xfade = max(0, int(round(target_sr * xfade_ms / 1000.0)))
    acc = monos[0].astype(np.float64)
    for nxt_f32 in monos[1:]:
        nxt = nxt_f32.astype(np.float64)
        ov = min(n_xfade, acc.size // 2, nxt.size // 2)
        if ov <= 1:
            acc = np.concatenate([acc, nxt], axis=0)
            continue
        t = np.linspace(0.0, 1.0, ov, endpoint=True, dtype=np.float64)
        fade_in = np.sqrt(0.5 * (1.0 - np.cos(np.pi * t)))
        fade_out = np.sqrt(0.5 * (1.0 + np.cos(np.pi * t)))
        blended = acc[-ov:] * fade_out + nxt[:ov] * fade_in
        acc = np.concatenate([acc[:-ov], blended, nxt[ov:]], axis=0)
    pk = float(np.max(np.abs(acc))) if acc.size else 0.0
    if pk > 0.995:
        acc *= 0.995 / pk
    return np.ascontiguousarray(acc, dtype=np.float32), target_sr


def dynamic_deess_dsp(
    mono: np.ndarray,
    sr: int,
    *,
    lo_hz: float = 6000.0,
    hi_hz: float = 9000.0,
    thresh_ratio: float = 0.14,
    max_atten_db: float = 4.5,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Gentle linear-phase overlap-add STFT dynamic de-esser on 6-9 kHz (100% Thai tone safe)."""
    x = np.asarray(mono, dtype=np.float32)
    n = x.size
    if n < 1024 or sr < 20000:
        return x.copy(), {"applied": False, "frames_attenuated": 0}
    nfft = 1024 if sr <= 48000 else 2048
    hop = nfft // 2
    win = np.hanning(nfft).astype(np.float64)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / float(sr))
    skirt = 600.0
    mask = np.zeros_like(freqs, dtype=np.float64)
    mask[(freqs >= lo_hz) & (freqs <= hi_hz)] = 1.0
    left = (freqs >= (lo_hz - skirt)) & (freqs < lo_hz)
    mask[left] = 0.5 * (1.0 - np.cos(np.pi * (freqs[left] - (lo_hz - skirt)) / skirt))
    right = (freqs > hi_hz) & (freqs <= min(hi_hz + skirt, sr * 0.49))
    if np.any(right):
        mask[right] = 0.5 * (1.0 + np.cos(np.pi * (freqs[right] - hi_hz) / skirt))

    full_band = (freqs >= 80.0) & (freqs <= min(16000.0, sr * 0.48))
    sib_band = (freqs >= lo_hz) & (freqs <= hi_hz)
    min_gain = 10.0 ** (-abs(max_atten_db) / 20.0)
    pad_len = ((max(0, n - nfft) + hop - 1) // hop) * hop + nfft
    padded = np.zeros(pad_len, dtype=np.float64)
    padded[:n] = x.astype(np.float64)
    out = np.zeros(pad_len, dtype=np.float64)
    wsum = np.zeros(pad_len, dtype=np.float64)
    atten_dbs: list[float] = []
    for st in range(0, pad_len - nfft + 1, hop):
        spec = np.fft.rfft(padded[st : st + nfft] * win)
        pwr = spec.real * spec.real + spec.imag * spec.imag
        e_full = float(np.sum(pwr[full_band]))
        if e_full > 1e-10:
            ratio = float(np.sum(pwr[sib_band])) / e_full
            if ratio > thresh_ratio:
                excess = (ratio - thresh_ratio) / max(thresh_ratio, 1e-6)
                g_band = max(min_gain, 1.0 / (1.0 + 0.65 * excess))
                spec *= 1.0 - mask * (1.0 - g_band)
                atten_dbs.append(20.0 * math.log10(g_band))
        out[st : st + nfft] += np.fft.irfft(spec, n=nfft) * win
        wsum[st : st + nfft] += win * win
    nz = wsum > 1e-8
    out[nz] /= wsum[nz]
    return out[:n].astype(np.float32), {
        "applied": True,
        "frames_attenuated": len(atten_dbs),
        "avg_atten_db": round(float(np.mean(atten_dbs)), 3) if atten_dbs else 0.0,
    }


def normalize_loudness_soft_limit(
    mono: np.ndarray,
    *,
    target_rms_dbfs: float = -18.0,
    ceiling_dbtp: float = -1.5,
) -> tuple[np.ndarray, dict[str, Any]]:
    x = np.asarray(mono, dtype=np.float64)
    if x.size == 0:
        return np.zeros(0, dtype=np.float32), {"gain_db": 0.0, "mode": "empty"}
    x = x - float(np.mean(x))
    rms = math.sqrt(float(np.mean(x * x)))
    if rms < 1e-7:
        return np.zeros(x.size, dtype=np.float32), {"gain_db": 0.0, "mode": "silent"}
    gain_lin = (10.0 ** (target_rms_dbfs / 20.0)) / rms
    gain_db = 20.0 * math.log10(max(gain_lin, 1e-9))
    y = x * gain_lin
    ceiling = 10.0 ** (ceiling_dbtp / 20.0)
    knee = ceiling * 0.80
    headroom = ceiling - knee
    mag = np.abs(y)
    over = mag > knee
    if np.any(over) and headroom > 1e-9:
        y[over] = np.sign(y[over]) * (knee + headroom * np.tanh((mag[over] - knee) / headroom))
    y = np.clip(y, -ceiling, ceiling).astype(np.float32)
    out_rms = math.sqrt(float(np.mean(y.astype(np.float64) ** 2)))
    out_peak = float(np.max(np.abs(y)))
    return y, {
        "mode": f"rms_{target_rms_dbfs:.1f}",
        "gain_db": round(gain_db, 2),
        "rms_dbfs": round(20.0 * math.log10(max(out_rms, 1e-9)), 2),
        "peak_dbfs": round(20.0 * math.log10(max(out_peak, 1e-9)), 2),
    }


# --------------------------------------------------------------------------- #
# Audio.cpp SSE Stream Parser (exact v0.9.7 `task.stream.event` unwrap!)
# --------------------------------------------------------------------------- #
def _decode_raw_audio_bytes(
    raw: bytes,
    *,
    default_sr: int = 44100,
    fmt_hint: str = "",
    channels_hint: int = 1,
) -> tuple[np.ndarray, int, str]:
    if not raw:
        return np.zeros(0, dtype=np.float32), default_sr, "empty"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        if sf is not None:
            try:
                arr, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
                out = np.asarray(arr, dtype=np.float32)
                if out.ndim > 1:
                    out = out.mean(axis=1).astype(np.float32)
                return out, int(sr), "riff_wav"
            except Exception:
                pass
        with wave.open(io.BytesIO(raw), "rb") as wf:
            sr, sw, nch = wf.getframerate(), wf.getsampwidth(), wf.getnchannels()
            frames = wf.readframes(wf.getnframes())
        if sw == 2:
            out = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        elif sw == 4:
            out = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported RIFF sample width: {sw}")
        if nch > 1:
            out = out.reshape(-1, nch).mean(axis=1).astype(np.float32)
        return out, int(sr), "riff_wav"

    fh = (fmt_hint or "").lower().strip()
    is_f32 = any(tok in fh for tok in ("f32", "float32", "fp32", "float_le", "pcm_f32", "ieee"))
    if is_f32 and len(raw) % 4 == 0:
        out = np.frombuffer(raw, dtype="<f4").copy()
        kind = "raw_f32"
    else:
        usable = len(raw) - (len(raw) % 2)
        out = np.frombuffer(raw[:usable], dtype="<i2").astype(np.float32) / 32768.0
        kind = "raw_pcm16"
    if channels_hint > 1 and out.size >= channels_hint:
        usable_n = (out.size // channels_hint) * channels_hint
        out = out[:usable_n].reshape(-1, channels_hint).mean(axis=1).astype(np.float32)
    return out.astype(np.float32), int(default_sr), kind


def _extract_audio_payload_from_obj(
    obj: Any, *, default_sr: int = 44100, default_fmt: str = ""
) -> tuple[str | None, int, str, int]:
    sr, fmt, ch = default_sr, default_fmt, 1
    if isinstance(obj, str):
        return (obj if len(obj) >= 8 else None), sr, fmt, ch
    if not isinstance(obj, dict):
        return None, sr, fmt, ch
    for sk in ("sample_rate", "sr", "rate", "hz"):
        v = obj.get(sk)
        if isinstance(v, int) and 8000 <= v <= 192000:
            sr = v
            break
    for fk in ("format", "out_format", "encoding", "sample_format", "dtype", "mime_type", "codec"):
        v = obj.get(fk)
        if isinstance(v, str) and v.strip():
            fmt = v.strip()
            break
    for ck in ("channels", "num_channels"):
        v = obj.get(ck)
        if isinstance(v, int) and 1 <= v <= 8:
            ch = v
            break
    for bk in B64_FIELD_KEYS:
        val = obj.get(bk)
        if isinstance(val, str) and len(val) >= 8:
            if val.startswith("data:") and ";base64," in val:
                hdr, val = val.split(";base64,", 1)
                if not fmt:
                    fmt = hdr
            return val, sr, fmt, ch
    for dk in AUDIO_DICT_KEYS:
        sub = obj.get(dk)
        if isinstance(sub, dict):
            b64, s_sr, s_fmt, s_ch = _extract_audio_payload_from_obj(sub, default_sr=sr, default_fmt=fmt)
            if b64:
                return b64, s_sr, s_fmt or fmt, s_ch if s_ch != 1 else ch
    return None, sr, fmt, ch


def _b64_decode_audio(s: str) -> bytes | None:
    clean = re.sub(r"\s+", "", s)
    if len(clean) < 8:
        return None
    try:
        raw = base64.b64decode(clean, validate=True)
        return raw if len(raw) >= 4 else None
    except Exception:
        pad = (-len(clean)) % 4
        try:
            raw = base64.b64decode(clean + ("=" * pad), validate=True)
            return raw if len(raw) >= 4 else None
        except Exception:
            return None


def parse_sse_stream_lines(
    raw_lines: Iterable[bytes | str],
    *,
    requested_out_format: str = "pcm16",
    default_sr: int = 44100,
    on_first_audio: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Parse SSE stream from `POST /v1/tasks/stream` into mono float32 audio + metadata.

    Handles verified `audio.cpp v0.9.7` wrapper:
      `{"type":"task.stream.event","event":{"audio":<dict|b64_str>,"is_final":bool}}`
    plus `task.stream.done` (`result.audio` / `result.artifacts`) fallbacks.
    """
    chunks_f32: list[np.ndarray] = []
    chunk_formats: list[str] = []
    sr = int(default_sr)
    evt_types: dict[str, int] = {}
    done_evt: dict[str, Any] | None = None
    err_evts: list[dict[str, Any]] = []
    first_audio_seen = False
    is_final_seen = False

    def _append_b64(b64: str, c_sr: int, c_fmt: str, c_ch: int, label_prefix: str = "") -> bool:
        nonlocal sr, first_audio_seen
        raw = _b64_decode_audio(b64)
        if not raw:
            return False
        arr, dec_sr, dec_kind = _decode_raw_audio_bytes(raw, default_sr=c_sr, fmt_hint=c_fmt, channels_hint=c_ch)
        if arr.size == 0:
            return False
        if not first_audio_seen:
            first_audio_seen = True
            if on_first_audio is not None:
                on_first_audio()
        if chunks_f32 and dec_sr != sr:
            arr = resample_mono(arr, dec_sr, sr)
        else:
            sr = dec_sr
        chunks_f32.append(arr)
        chunk_formats.append(f"{label_prefix}{dec_kind}")
        return True

    def _handle_event(payload_str: str) -> bool:
        nonlocal done_evt, is_final_seen
        ps = payload_str.strip()
        if not ps:
            return False
        if ps == "[DONE]":
            return True
        try:
            evt = json.loads(ps)
        except json.JSONDecodeError:
            return False
        if not isinstance(evt, dict):
            return False
        raw_et = evt.get("type") or (evt.get("event") if isinstance(evt.get("event"), str) else "")
        et = str(raw_et or "")
        evt_types[et] = evt_types.get(et, 0) + 1
        inner = evt.get("event") if isinstance(evt.get("event"), dict) else evt

        if et in ("task.stream.done", "task.done", "done", "completed"):
            done_evt = evt
            return True
        if "error" in et.lower() or "fail" in et.lower() or evt.get("error") or inner.get("error"):
            err_evts.append(evt)
            return False
        if inner.get("is_final") is True:
            is_final_seen = True

        audio_keys = ("audio", "chunk", "delta", "pcm", "pcm16_base64", "audio_base64", "payload", "data")
        has_hint = (
            et == "task.stream.event"
            or any(w in et.lower() for w in ("audio", "chunk", "delta", "data", "output", "pcm", "wav", "stream.event"))
            or any(k in inner for k in audio_keys)
            or any(k in evt for k in audio_keys)
        )
        if not has_hint:
            return False

        target = inner.get("audio") if ("audio" in inner and inner.get("audio") is not None) else inner
        b64, c_sr, c_fmt, c_ch = _extract_audio_payload_from_obj(
            target,
            default_sr=int(inner["sample_rate"]) if isinstance(inner.get("sample_rate"), int) else sr,
            default_fmt=str(inner.get("format") or inner.get("out_format") or requested_out_format),
        )
        if not b64 and target is not inner:
            b64, c_sr, c_fmt, c_ch = _extract_audio_payload_from_obj(
                inner, default_sr=sr, default_fmt=requested_out_format
            )
        if b64:
            _append_b64(b64, c_sr, c_fmt, c_ch)
        return False

    data_lines: list[str] = []
    cur_event_name = ""
    for raw_line in raw_lines:
        line = (
            raw_line.decode("utf-8", errors="replace")
            if isinstance(raw_line, (bytes, bytearray))
            else str(raw_line)
        ).rstrip("\r\n")
        if line.startswith("event:"):
            cur_event_name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
        elif line == "":
            if data_lines:
                ps = "\n".join(data_lines)
                data_lines.clear()
                if cur_event_name and ps.startswith("{"):
                    try:
                        tmp_e = json.loads(ps)
                        if isinstance(tmp_e, dict) and "type" not in tmp_e:
                            tmp_e["type"] = cur_event_name
                            ps = json.dumps(tmp_e, ensure_ascii=False)
                    except json.JSONDecodeError:
                        pass
                cur_event_name = ""
                if _handle_event(ps):
                    break
            else:
                cur_event_name = ""
    if data_lines:
        _handle_event("\n".join(data_lines))

    res_obj = (done_evt or {}).get("result") if isinstance((done_evt or {}).get("result"), dict) else {}
    final_source = "stream_chunks" if chunks_f32 else "none"
    if not chunks_f32 and res_obj:
        ra = res_obj.get("audio")
        if ra is not None:
            if isinstance(ra, dict) and isinstance(ra.get("path"), str) and pathlib.Path(ra["path"]).is_file():
                arr, sr = read_wav_f32(ra["path"])
                chunks_f32.append(arr)
                chunk_formats.append("result_audio_path")
                final_source = "result.audio.path"
            else:
                b64, c_sr, c_fmt, c_ch = _extract_audio_payload_from_obj(ra, default_sr=sr, default_fmt=requested_out_format)
                if b64 and _append_b64(b64, c_sr, c_fmt, c_ch, "result_audio:"):
                    final_source = "result.audio"
        if not chunks_f32 and isinstance(res_obj.get("artifacts"), list):
            for art in res_obj["artifacts"]:
                if not isinstance(art, dict):
                    continue
                if isinstance(art.get("path"), str) and art["path"].lower().endswith(".wav") and pathlib.Path(art["path"]).is_file():
                    arr, sr = read_wav_f32(art["path"])
                    chunks_f32.append(arr)
                    chunk_formats.append("result_artifact_path")
                    final_source = "result.artifacts"
                    break
                b64, c_sr, c_fmt, c_ch = _extract_audio_payload_from_obj(art, default_sr=sr, default_fmt=requested_out_format)
                if b64 and _append_b64(b64, c_sr, c_fmt, c_ch, "artifact:"):
                    final_source = "result.artifacts"
                    break

    audio_f32 = np.concatenate(chunks_f32).astype(np.float32) if chunks_f32 else np.zeros(0, dtype=np.float32)
    cso = res_obj.get("custom_schema_output") if isinstance(res_obj.get("custom_schema_output"), dict) else {}
    cdata = cso.get("data") if isinstance(cso.get("data"), dict) else {}
    metrics = res_obj.get("metrics") if isinstance(res_obj.get("metrics"), dict) else {}
    reached_limit: bool | None = None
    for container in (res_obj, cdata, metrics, done_evt or {}):
        if isinstance(container, dict) and "reached_limit" in container:
            reached_limit = bool(container["reached_limit"])
            break

    return {
        "audio_f32": audio_f32,
        "sample_rate": int(sr),
        "chunks": len(chunks_f32),
        "chunk_formats": sorted(set(chunk_formats)),
        "audio_source": final_source,
        "is_final_seen": is_final_seen,
        "evt_types": evt_types,
        "reached_limit": reached_limit,
        "metrics": metrics if metrics else None,
        "errors": err_evts,
    }


# --------------------------------------------------------------------------- #
# Voice Reference Router (6-Slot Mood + Multi-Speaker, Zero Hardcoded Private Paths)
# --------------------------------------------------------------------------- #
@dataclass
class RefEntry:
    slot: str
    speaker: str
    transcript: str
    audio_path: str | None = None
    vq_codes_path: str | None = None
    vq_codes: list[list[int]] | None = None
    _b64_cache: str | None = field(default=None, repr=False, compare=False)

    def to_audiocpp_ref(self, *, prefer_vq_codes: bool = True) -> dict[str, Any]:
        if prefer_vq_codes:
            codes = self.vq_codes
            if codes is None and self.vq_codes_path:
                cp = pathlib.Path(self.vq_codes_path)
                if cp.is_file():
                    codes = np.load(str(cp)).astype(int).tolist()
                    self.vq_codes = codes
            if codes is not None:
                return {"text": self.transcript, "vq_codes": codes}
        if not self.audio_path:
            return {"text": self.transcript}
        return {"text": self.transcript, "audio_path": posix_path(self.audio_path)}

    def to_orbiq_b64(self) -> tuple[str | None, str]:
        if self._b64_cache is not None:
            return self._b64_cache, self.transcript
        if self.audio_path and pathlib.Path(self.audio_path).is_file():
            raw = pathlib.Path(self.audio_path).read_bytes()
            self._b64_cache = base64.b64encode(raw).decode("ascii")
            return self._b64_cache, self.transcript
        return None, self.transcript


def _normalize_ref_dict(slot_key: str, raw: dict[str, Any], default_speaker: str = "narrator") -> RefEntry | None:
    wav_p = raw.get("wav_path") or raw.get("audio_path")
    vq_p = raw.get("vq_codes_path") or raw.get("codes_path")
    vq_inline = raw.get("vq_codes") if isinstance(raw.get("vq_codes"), list) else None
    text = str(raw.get("transcript") or raw.get("normalized_text") or raw.get("text") or "").strip()
    if not (wav_p or vq_p or vq_inline) or not text:
        return None
    spk = str(raw.get("speaker") or raw.get("speaker_name") or default_speaker)
    return RefEntry(
        slot=slot_key,
        speaker=spk,
        transcript=text,
        audio_path=str(wav_p) if wav_p else None,
        vq_codes_path=str(vq_p) if vq_p else None,
        vq_codes=vq_inline,
    )


class ReferenceBankRouter:
    """Routes `(speaker, mood_slot, tags)` to the best voice reference slot."""

    def __init__(self, slots: dict[str, RefEntry] | None = None) -> None:
        self.slots: dict[str, RefEntry] = dict(slots or {})

    @classmethod
    def load(
        cls,
        ref_bank_path: pathlib.Path | str | None = None,
        *,
        fallback_suite_path: pathlib.Path | str | None = None,
        ref0_wav: str | None = None,
        ref0_text: str | None = None,
        ref0_codes: str | None = None,
        ref1_wav: str | None = None,
        ref1_text: str | None = None,
        ref1_codes: str | None = None,
    ) -> "ReferenceBankRouter":
        slots: dict[str, RefEntry] = {}

        if fallback_suite_path and pathlib.Path(fallback_suite_path).is_file():
            sdata = json.loads(pathlib.Path(fallback_suite_path).read_text(encoding="utf-8"))
            refs = sdata.get("references") or {}
            if isinstance(refs, dict):
                for rk, rv in refs.items():
                    if not isinstance(rv, dict):
                        continue
                    if rk in ("speaker:0", "0", "narrator", "neutral"):
                        e0 = _normalize_ref_dict("neutral", rv, "narrator")
                        if e0:
                            slots["neutral"] = e0
                            slots["narrator_neutral"] = e0
                    elif rk in ("speaker:1", "1", "secondary", "pen"):
                        e1 = _normalize_ref_dict("speaker1_tense", rv, "speaker1")
                        if e1:
                            slots["speaker1_tense"] = e1
                            slots["pen_tense"] = e1
                            slots.setdefault("pen_warm", e1)
                            slots.setdefault("speaker1_warm", e1)
                        if isinstance(rv.get("alternate_ref"), dict):
                            alt = _normalize_ref_dict("speaker1_warm", rv["alternate_ref"], "speaker1")
                            if alt:
                                slots["speaker1_warm"] = alt
                                slots["pen_warm"] = alt
                    else:
                        ent = _normalize_ref_dict(rk, rv, rk)
                        if ent:
                            slots[rk] = ent

        if ref_bank_path and pathlib.Path(ref_bank_path).is_file():
            data = json.loads(pathlib.Path(ref_bank_path).read_text(encoding="utf-8"))
            raw_slots = data.get("slots") if isinstance(data.get("slots"), dict) else data
            for k, v in raw_slots.items():
                if not isinstance(v, dict) or k in ("schema_version", "metadata", "excluded_test_beats", "source_stats"):
                    continue
                chosen = v
                if isinstance(v.get("candidates"), list) and v["candidates"]:
                    chosen = v["candidates"][0]
                elif isinstance(v.get("selected"), dict):
                    chosen = v["selected"]
                ent = _normalize_ref_dict(k, chosen, default_speaker="narrator")
                if ent:
                    slots[k] = ent
                    if k.startswith("narrator_"):
                        slots[k[len("narrator_"):]] = ent
                    elif k in NARRATOR_SLOTS:
                        slots[f"narrator_{k}"] = ent

        if ref0_wav or ref0_codes:
            base0 = slots.get("neutral")
            e0 = RefEntry(
                slot="neutral",
                speaker="narrator",
                transcript=ref0_text or (base0.transcript if base0 else ""),
                audio_path=ref0_wav or (base0.audio_path if base0 else None),
                vq_codes_path=ref0_codes or (base0.vq_codes_path if base0 else None),
            )
            slots["neutral"] = e0
            slots["narrator_neutral"] = e0
        if ref1_wav or ref1_codes:
            base1 = slots.get("pen_tense") or slots.get("speaker1_tense")
            e1 = RefEntry(
                slot="speaker1_tense",
                speaker="speaker1",
                transcript=ref1_text or (base1.transcript if base1 else ""),
                audio_path=ref1_wav or (base1.audio_path if base1 else None),
                vq_codes_path=ref1_codes or (base1.vq_codes_path if base1 else None),
            )
            slots["speaker1_tense"] = e1
            slots["pen_tense"] = e1
            slots.setdefault("speaker1_warm", e1)
            slots.setdefault("pen_warm", e1)
        return cls(slots)

    def select_narrator(self, mood_slot: str, *, raw_only: bool = False) -> RefEntry:
        if raw_only:
            order = ["neutral", "narrator_neutral"]
        else:
            chains: dict[str, list[str]] = {
                "urgent_peak": ["urgent_peak", "narrator_urgent_peak", "action_fast", "suspense_low", "neutral"],
                "action_fast": ["action_fast", "narrator_action_fast", "urgent_peak", "explain_crisp", "neutral"],
                "explain_crisp": ["explain_crisp", "narrator_explain_crisp", "neutral"],
                "suspense_low": ["suspense_low", "narrator_suspense_low", "neutral"],
                "warm_sad": ["warm_sad", "narrator_warm_sad", "neutral"],
                "neutral": ["neutral", "narrator_neutral", "explain_crisp"],
            }
            order = chains.get(mood_slot, [mood_slot, f"narrator_{mood_slot}", "neutral"])
        for k in order:
            if k in self.slots:
                return self.slots[k]
        if self.slots:
            return next(iter(self.slots.values()))
        return RefEntry(slot=mood_slot or "neutral", speaker="narrator", transcript="")

    def select_speaker(
        self, speaker_name: str, tags: list[str] | None = None, mood_slot: str = "neutral", *, raw_only: bool = False
    ) -> RefEntry:
        sn = (speaker_name or "narrator").strip().lower()
        if sn in ("narrator", "speaker:0", "0", "ผู้บรรยาย", "แสงมณี"):
            return self.select_narrator(mood_slot, raw_only=raw_only)
        blob = " ".join(tags or []).lower()
        if sn in ("pen", "pa_pen", "ป้าเพ็ญ", "speaker:1", "1", "speaker1"):
            is_warm = any(w in blob for w in ("warm", "soft", "gentle", "sad", "tender", "quiet", "อบอุ่น", "เศร้า"))
            is_tense = any(w in blob for w in ("tense", "shout", "fear", "urgent", "panic", "angry", "fast", "ตึงเครียด"))
            pref = (
                ("pen_warm", "speaker1_warm", "pen_tense", "speaker1_tense")
                if (is_warm and not is_tense and not raw_only)
                else ("pen_tense", "speaker1_tense", "pen_warm", "speaker1_warm")
            )
            for k in pref:
                if k in self.slots:
                    return self.slots[k]
        if sn in self.slots:
            return self.slots[sn]
        return self.select_narrator(mood_slot, raw_only=raw_only)


# --------------------------------------------------------------------------- #
# Smart Escalation Front-End (`level=0 -> 1 -> 2` built cleanly on v2!)
# --------------------------------------------------------------------------- #
def build_cue_only_homograph_glossary(glossary: dict[str, Any]) -> dict[str, Any]:
    """Keep ONLY Royal Institute homographs with `apply_default_on_take1=False` (cue-regex only!).

    Preserves exact `v2/pronunciation_dict.json` Royal Institute rules (e.g., `เพลาเย็น -> เพ-ลา`
    [time], while `เพลาลง` [abate] and `เพลาหัก` [axle] stay `เพลา` /pʰlaw0/).
    Never modifies the caller's glossary dict.
    """
    h_src = glossary.get("homographs") or {}
    h_out: dict[str, Any] = {}
    for word, spec in h_src.items():
        if not isinstance(spec, dict):
            continue
        sc = copy.deepcopy(spec)
        sc["apply_default_on_take1"] = False
        senses = [sn for sn in (sc.get("senses") or []) if isinstance(sn, dict) and sn.get("cue_regex")]
        if not senses:
            continue
        sc["senses"] = senses
        h_out[word] = sc
    return {"global_fixed": {}, "homographs": h_out}


def normalize_smart_v3(
    text: str,
    glossary: dict[str, Any],
    *,
    v3_level: int = 0,
    smart_homographs: bool = True,
    expand_numbers: bool = True,
    expand_bangkok: bool = False,
    target_words: set[str] | None = None,
    cue_homograph_glossary: dict[str, Any] | None = None,
    selective_level1: bool = False,
) -> tf.FrontendResult:
    """V3 Smart Escalation wrapper around `v2/thai_frontend.py` (never mutates v2 files!).

    V3 Escalation levels:
      * `v3_level == 0` (Pass 1 default): raw Thai orthography + `expand_numbers=True`
        + cue-matched high-confidence Royal Institute homographs (when `smart_homographs=True`).
      * `v3_level == 1` (Pass 2): full glossary unhyphenated (`tf level=2`), or selective
        `apply_on_take1` (`tf level=1`) when `selective_level1=True`.
      * `v3_level == 2` (Pass 3): hyphenated syllable escalation (`tf level=3`).
    Always sets `canonical_eval_text` to expanded standard Thai (NO phonetic respellings!).
    """
    canon_eval = tf.normalize_for_drama3(
        text,
        glossary,
        level=1,
        expand_bangkok=expand_bangkok,
        expand_numbers=expand_numbers,
    ).canonical_eval_text

    if v3_level <= 0:
        cleaned = tf.unicode_clean_thai(text)
        changes: list[dict[str, str]] = []
        unresolved: list[dict[str, Any]] = []
        h_gl = (
            cue_homograph_glossary
            if cue_homograph_glossary is not None
            else build_cue_only_homograph_glossary(glossary)
        )
        parts = tf.RE_TAG_SPLIT.split(cleaned)
        out_parts: list[str] = []
        for p in parts:
            if not p:
                continue
            if tf.RE_TAG_SPLIT.fullmatch(p):
                out_parts.append(p)
                continue
            t1 = tf.expand_tier1_plain(
                p,
                expand_bangkok=expand_bangkok,
                expand_numbers=expand_numbers,
                changes=changes,
            )
            if smart_homographs:
                t1 = tf.apply_glossary_and_homographs(
                    t1,
                    h_gl,
                    level=1,
                    changes=changes,
                    unresolved_homographs=unresolved,
                )
            out_parts.append(t1)
        out_text = re.sub(r"[ \t]{2,}", " ", "".join(out_parts)).strip()
        return tf.FrontendResult(
            input_text=text,
            output_text=out_text,
            canonical_eval_text=canon_eval,
            level=0,
            changes=changes,
            rare_tokens=tf.detect_rare_thai_tokens(out_text, glossary),
            unresolved_homographs=unresolved,
        )

    tf_level = (1 if selective_level1 else 2) if v3_level == 1 else 3
    res = tf.normalize_for_drama3(
        text,
        glossary,
        level=tf_level,
        expand_bangkok=expand_bangkok,
        expand_numbers=expand_numbers,
        target_words=target_words,
    )
    res.canonical_eval_text = canon_eval
    res.level = v3_level
    return res


# --------------------------------------------------------------------------- #
# Long-Beat Auto-Splitter (prevents 30s truncation; Thai word-boundary safe!)
# --------------------------------------------------------------------------- #
def visible_char_len(text: str) -> int:
    return len(RE_STRIP_TAGS.sub("", text or "").strip())


def split_speaker_turns(text: str, default_speaker_id: int = 0) -> list[tuple[int, str]]:
    s = (text or "").strip()
    if not s:
        return []
    matches = list(RE_SPEAKER_SPLIT.finditer(s))
    if not matches:
        return [(int(default_speaker_id), s)]
    turns: list[tuple[int, str]] = []
    lead = s[: matches[0].start()].strip()
    if lead:
        turns.append((int(default_speaker_id), lead))
    for i, m in enumerate(matches):
        sid = int(m.group(1))
        end = matches[i + 1].start() if (i + 1) < len(matches) else len(s)
        body = s[m.end() : end].strip()
        if body:
            turns.append((sid, body))
    return turns


def _find_split_index(body: str, limit: int) -> int:
    """Choose best Thai-safe split position `<= limit` (punctuation -> space -> comma -> word)."""
    n = len(body)
    if n <= limit:
        return n
    min_pos = max(1, int(limit * 0.42))
    window = body[:limit]

    # 1. Strong sentence/clause punctuation or newline
    for i in range(limit - 1, min_pos - 1, -1):
        if window[i] in "\n.!?…;:":
            return i + 1
    # 2. Thai clause whitespace
    sp = window.rfind(" ", min_pos, limit)
    if sp >= min_pos:
        return sp + 1
    # 3. Soft punctuation / dash / closing paren
    for i in range(limit - 1, min_pos - 1, -1):
        if window[i] in ",—–)]”\"":
            return i + 1
    # 4. PyThaiNLP word boundary (never slices inside a Thai word!)
    if tf.HAS_PYTHAINLP and tf.word_tokenize is not None:
        try:
            toks = tf.word_tokenize(body[: min(n, limit + 32)], engine="newmm", keep_whitespace=True)
            acc = 0
            best = 0
            for tok in toks:
                if acc + len(tok) <= limit:
                    acc += len(tok)
                    best = acc
                else:
                    break
            if best >= min_pos:
                return best
        except Exception:
            pass
    # 5. Grapheme-safe fallback (never leave a Thai combining mark at start of next chunk)
    cut = limit
    while cut > min_pos and cut < n and body[cut] in THAI_COMBINING_CHARS:
        cut -= 1
    return max(1, cut)


def _split_plain_turn_body(body: str, max_chars: int) -> list[str]:
    clean = body.strip()
    if len(clean) <= max_chars:
        return [clean] if clean else []
    tag_prefix = ""
    rest = clean
    m = RE_LEADING_BRACKETS.match(clean)
    if m:
        tag_prefix = m.group(1).strip()
        rest = m.group(2).strip()
    if not rest:
        return [clean]

    pieces: list[str] = []
    while len(rest) > max_chars:
        cut = _find_split_index(rest, max_chars)
        head = rest[:cut].strip()
        tail = rest[cut:].strip()
        if not head:
            head = rest[:max_chars].strip()
            tail = rest[max_chars:].strip()
        if head:
            pieces.append(f"{tag_prefix} {head}".strip() if tag_prefix else head)
        rest = tail
    if rest:
        pieces.append(f"{tag_prefix} {rest}".strip() if tag_prefix else rest)
    return pieces


def split_long_beat_text(text: str, max_chars_per_chunk: int = 320) -> list[str]:
    """Split a prompt only if visible text exceeds `max_chars_per_chunk` (~27s at 12 ch/s).

    Preserves `<|speaker:N|>` and leading `[direction]` tags on every emitted chunk.
    """
    s = (text or "").strip()
    if not s or max_chars_per_chunk <= 0 or visible_char_len(s) <= max_chars_per_chunk:
        return [s] if s else []

    has_speaker_tags = bool(RE_SPEAKER_SPLIT.search(s))
    turns = split_speaker_turns(s, default_speaker_id=0)
    chunks: list[str] = []
    buf_lines: list[str] = []
    buf_chars = 0

    def _flush() -> None:
        nonlocal buf_chars
        if buf_lines:
            chunks.append("\n".join(buf_lines))
            buf_lines.clear()
            buf_chars = 0

    for sid, body in turns:
        sub_bodies = _split_plain_turn_body(body, max_chars_per_chunk)
        for sb in sub_bodies:
            sb_len = visible_char_len(sb)
            line = f"<|speaker:{sid}|> {sb}" if has_speaker_tags else sb
            if buf_lines and (buf_chars + sb_len > max_chars_per_chunk):
                _flush()
            buf_lines.append(line)
            buf_chars += sb_len
            if buf_chars >= max_chars_per_chunk:
                _flush()
    _flush()
    return chunks or [s]


# --------------------------------------------------------------------------- #
# Engine Clients (`audio.cpp` SSE + Tier-2 Batch Hook, `Orbiq` HTTP)
# --------------------------------------------------------------------------- #
class AudioCppClient:
    """HTTP client for `audiocpp_server` (`/v1/tasks/stream` SSE + Tier-2 microbatch/batch hooks)."""

    def __init__(
        self,
        base_url: str,
        *,
        model_id: str = "drama-3",
        out_format: str = "pcm16",
        top_p: float = 0.9,
        top_k: int = 4097,
        max_tokens: int = 960,
        text_chunk_size: int = 2000,
        request_timeout_s: float = 360.0,
        batch_endpoint: str = "none",  # "none" | "auto" | "microbatch" | "batch"
        offline: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        # Offline sessions (`--mode offline`) cannot serve `/v1/tasks/stream`; they must use
        # `/v1/tasks/run`. That path is what enables `reuse_reference_prefill` (reference-prefix
        # prefill reuse), which cuts ~10 s of backbone prefill on every request.
        self.offline = bool(offline)
        self.model_id = model_id
        self.out_format = out_format
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.max_tokens = int(max_tokens)
        self.text_chunk_size = int(text_chunk_size)
        self.request_timeout_s = float(request_timeout_s)
        self.batch_endpoint = (batch_endpoint or "none").strip().lower()
        self._batch_disabled = self.batch_endpoint == "none"

    def _build_opts(
        self,
        refs: list[dict[str, Any]],
        temperature: float,
        seed: int,
        max_tokens: int | None = None,
        previous_takes_file: pathlib.Path | None = None,
    ) -> dict[str, str]:
        opts: dict[str, str] = {
            "multi_reference_cond": json.dumps(refs, ensure_ascii=False),
            "temperature": str(round(float(temperature), 4)),
            "top_p": str(self.top_p),
            "top_k": str(self.top_k),
            "seed": str(int(seed)),
            "max_tokens": str(int(max_tokens or self.max_tokens)),
            "text_chunk_size": str(self.text_chunk_size),
        }
        if previous_takes_file is not None and previous_takes_file.is_file():
            opts["previous_takes_file"] = posix_path(previous_takes_file)
        return opts

    def _synthesize_offline(
        self,
        *,
        text: str,
        refs: list[dict[str, Any]],
        temperature: float,
        seed: int,
        max_tokens: int | None = None,
        previous_takes_file: pathlib.Path | None = None,
    ) -> dict[str, Any]:
        """Offline session path: `POST /v1/tasks/run` -> single JSON body with base64 WAV.

        Slower to first byte than SSE (no streaming), but ~25-30% faster overall on a
        4 GB GPU because the engine can reuse the reference-prefix prefill.
        """
        body = {
            "model": self.model_id,
            "request": {
                "text": text,
                "options": self._build_opts(refs, temperature, seed, max_tokens, previous_takes_file),
            },
        }
        req = urllib.request.Request(
            f"{self.base_url}/v1/tasks/run",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8", "Accept": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.request_timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                pass
            raise RuntimeError(f"audio.cpp /v1/tasks/run HTTP {exc.code}: {detail}") from exc
        wall_s = round(time.perf_counter() - t0, 4)

        err = data.get("error") if isinstance(data, dict) else None
        if err:
            raise RuntimeError(f"audio.cpp /v1/tasks/run error: {json.dumps(err)[:400]}")
        audio_b64 = data.get("audio") or ""
        if not audio_b64:
            raise RuntimeError(f"audio.cpp /v1/tasks/run returned no audio (keys={list(data)})")
        raw = base64.b64decode(audio_b64)
        with wave.open(io.BytesIO(raw), "rb") as wf:
            sr = int(wf.getframerate())
            ch = int(wf.getnchannels())
            sw = int(wf.getsampwidth())
            frames = wf.readframes(wf.getnframes())
        if sw != 2:
            raise RuntimeError(f"Unsupported WAV sample width {sw} from /v1/tasks/run")
        audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        if ch > 1:
            audio = audio.reshape(-1, ch).mean(axis=1)
        elif audio.size == 0:
            raise RuntimeError("audio.cpp /v1/tasks/run returned an empty WAV")

        timing = data.get("timing") or {}
        schema = (data.get("custom_schema_output") or {}).get("data") or {}
        dur_s = round(audio.size / float(sr), 4) if sr > 0 else 0.0
        return {
            "engine": "audiocpp",
            "mode": "offline_run",
            "audio_f32": audio,
            "sample_rate": sr,
            "duration_s": dur_s,
            "wall_s": wall_s,
            "ttfa_s": None,
            "rtf": round(wall_s / dur_s, 4) if dur_s > 0 else None,
            "reached_limit": schema.get("reached_limit"),
            "chunks": 1,
            "is_final_seen": True,
            "chunk_formats": ["wav"],
            "engine_timing": timing,
        }

    def synthesize_single(
        self,
        *,
        text: str,
        refs: list[dict[str, Any]],
        temperature: float,
        seed: int,
        max_tokens: int | None = None,
        previous_takes_file: pathlib.Path | None = None,
    ) -> dict[str, Any]:
        if self.offline:
            try:
                return self._synthesize_offline(
                    text=text,
                    refs=refs,
                    temperature=temperature,
                    seed=seed,
                    max_tokens=max_tokens,
                    previous_takes_file=previous_takes_file,
                )
            except RuntimeError as exc:
                if "requires a streaming session" not in str(exc):
                    raise
                # Engine is a streaming session: switch back and remember for later calls.
                self.offline = False

        body = {
            "model": self.model_id,
            "stream_format": "sse",
            "out_format": self.out_format,
            "request": {
                "text": text,
                "options": self._build_opts(refs, temperature, seed, max_tokens, previous_takes_file),
            },
        }
        req = urllib.request.Request(
            f"{self.base_url}/v1/tasks/stream",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8", "Accept": "text/event-stream"},
            method="POST",
        )
        t0 = time.perf_counter()
        ttfa_box: list[float | None] = [None]

        def _mark() -> None:
            ttfa_box[0] = round(time.perf_counter() - t0, 3)

        with urllib.request.urlopen(req, timeout=self.request_timeout_s) as resp:
            parsed = parse_sse_stream_lines(
                resp, requested_out_format=self.out_format, default_sr=44100, on_first_audio=_mark
            )
        wall_s = round(time.perf_counter() - t0, 4)
        audio = parsed["audio_f32"]
        sr = int(parsed["sample_rate"])
        if audio.size == 0:
            raise RuntimeError(
                f"audio.cpp SSE returned 0 samples (evts={parsed['evt_types']}, errors={parsed['errors'][:2]})"
            )
        dur_s = round(audio.size / float(sr), 4)
        return {
            "engine": "audiocpp",
            "mode": "streaming_sse",
            "audio_f32": audio,
            "sample_rate": sr,
            "duration_s": dur_s,
            "wall_s": wall_s,
            "ttfa_s": ttfa_box[0],
            "rtf": round(wall_s / dur_s, 4) if dur_s > 0 else None,
            "reached_limit": parsed["reached_limit"],
            "chunks": parsed["chunks"],
            "is_final_seen": parsed["is_final_seen"],
            "chunk_formats": parsed["chunk_formats"],
        }

    def can_batch(self) -> bool:
        return not self._batch_disabled

    def synthesize_batch(self, items: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
        """Optional Tier-2 hook (`POST /v1/tasks/microbatch` or `/v1/tasks/batch`).

        Returns list of synth result dicts matching `items` order, OR `None` if server
        returns 404/405/501 (disabling batching cleanly so caller falls back to SSE).
        """
        if self._batch_disabled or not items:
            return None
        path = "/v1/tasks/batch" if self.batch_endpoint == "batch" else "/v1/tasks/microbatch"
        payload: dict[str, Any] = {
            "model": self.model_id,
            "out_format": self.out_format,
            "max_batch_size": max(1, min(8, len(items))),
            "requests": [
                {
                    "id": str(it["req_id"]),
                    "text": str(it["text"]),
                    "options": self._build_opts(
                        it["refs"], it["temperature"], it["seed"], it.get("max_tokens"), it.get("previous_takes_file")
                    ),
                }
                for it in items
            ],
        }
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8", "Accept": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.request_timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            err_txt = ""
            if exc.code == 400:
                try:
                    err_txt = exc.read().decode("utf-8", errors="replace").lower()
                except Exception:
                    err_txt = ""
            unsupported_400 = exc.code == 400 and ("does not provide native micro-batching" in err_txt or "unsupported" in err_txt)
            if exc.code in (404, 405, 501) or unsupported_400:
                if self.batch_endpoint == "auto" and path == "/v1/tasks/microbatch":
                    # Try /v1/tasks/batch once before falling back to SSE
                    self.batch_endpoint = "batch"
                    return self.synthesize_batch(items)
                self._batch_disabled = True
                return None
            raise
        batch_wall_s = time.perf_counter() - t0
        raw_results = data.get("results") or data.get("items") or data.get("outputs") or []
        if not isinstance(raw_results, list) or len(raw_results) != len(items):
            self._batch_disabled = True
            return None

        # Align by explicit `index` if server emitted out-of-order entries
        ordered_entries: list[Any] = list(raw_results)
        if all(isinstance(e, dict) and isinstance(e.get("index"), int) for e in raw_results):
            idxs = [int(e["index"]) for e in raw_results]
            if sorted(idxs) == list(range(len(items))):
                ordered_entries = [None] * len(items)
                for e in raw_results:
                    ordered_entries[int(e["index"])] = e

        server_timing = data.get("timing") if isinstance(data.get("timing"), dict) else None
        per_item_wall = round(batch_wall_s / float(len(items)), 4)
        out: list[dict[str, Any]] = []
        for entry in ordered_entries:
            if not isinstance(entry, dict):
                self._batch_disabled = True
                return None
            sr = int(entry.get("sample_rate") or 44100)
            ch_hint = int(entry.get("channels") or 1)
            audio: np.ndarray | None = None
            dec_kind = "unknown"
            aud_obj = entry.get("audio")
            if aud_obj is None:
                aud_obj = entry
            if isinstance(aud_obj, str):
                # Exact `0001-tier2-microbatch.patch` (`task_result_json_with_timing`) wire format:
                # `"audio": "<base64 RIFF/WAVE string>"` (also strips optional data URI prefix)
                s_val = aud_obj.split(";base64,", 1)[1] if (aud_obj.startswith("data:") and ";base64," in aud_obj) else aud_obj
                raw = _b64_decode_audio(s_val)
                if raw:
                    audio, sr, dec_kind = _decode_raw_audio_bytes(
                        raw, default_sr=sr, fmt_hint=str(entry.get("format") or self.out_format), channels_hint=ch_hint
                    )
            elif isinstance(aud_obj, dict) and isinstance(aud_obj.get("path"), str) and pathlib.Path(aud_obj["path"]).is_file():
                audio, sr = read_wav_f32(aud_obj["path"])
                dec_kind = "path_wav"
            else:
                b64, c_sr, c_fmt, c_ch = _extract_audio_payload_from_obj(
                    aud_obj, default_sr=sr, default_fmt=str(entry.get("format") or self.out_format)
                )
                if b64:
                    raw = _b64_decode_audio(b64)
                    if raw:
                        audio, sr, dec_kind = _decode_raw_audio_bytes(
                            raw, default_sr=c_sr, fmt_hint=c_fmt, channels_hint=(c_ch if c_ch != 1 else ch_hint)
                        )
            if audio is None or audio.size == 0:
                self._batch_disabled = True
                return None
            cso = entry.get("custom_schema_output") if isinstance(entry.get("custom_schema_output"), dict) else {}
            cdata = cso.get("data") if isinstance(cso.get("data"), dict) else None
            reached_lim = entry.get("reached_limit")
            if reached_lim is None and isinstance(cdata, dict) and "reached_limit" in cdata:
                reached_lim = bool(cdata["reached_limit"])
            dur_s = round(audio.size / float(sr), 4)
            out.append({
                "engine": "audiocpp",
                "mode": f"batch:{path}",
                "audio_format": dec_kind,
                "batch_size": len(items),
                "batch_wall_s": round(batch_wall_s, 4),
                "server_timing": server_timing,
                "cdata": cdata,
                "audio_f32": audio,
                "sample_rate": sr,
                "duration_s": dur_s,
                "wall_s": per_item_wall,
                "ttfa_s": None,
                "rtf": round(per_item_wall / dur_s, 4) if dur_s > 0 else None,
                "reached_limit": reached_lim,
                "chunks": 1,
            })
        return out


class OrbiqClient:
    """HTTP client for `orbiq-server` (`POST /v1/audio/speech` w/ 40ms cosine turn crossfade)."""

    def __init__(
        self,
        base_url: str,
        *,
        model_id: str = "drama-3-oq2m",
        top_p: float = 0.9,
        top_k: int = 4097,
        repetition_penalty: float = 1.05,
        max_audio_frames: int = 1024,  # Verified V2 fix: prevents ~29.7s cut on long beats!
        response_format: str = "wav",
        xfade_ms: float = 40.0,
        request_timeout_s: float = 600.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self.top_p = float(top_p)
        self.top_k = int(top_k)
        self.repetition_penalty = float(repetition_penalty)
        self.max_audio_frames = int(max_audio_frames)
        self.response_format = response_format
        self.xfade_ms = float(xfade_ms)
        self.request_timeout_s = float(request_timeout_s)

    def _call_turn(
        self,
        *,
        prompt_text: str,
        ref_entry: RefEntry | None,
        temperature: float,
        seed: int,
        max_audio_frames: int | None = None,
    ) -> tuple[np.ndarray, int, float, float | None, bool | None]:
        mf = int(max_audio_frames or self.max_audio_frames)
        payload: dict[str, Any] = {
            "model": self.model_id,
            "input": prompt_text,
            "response_format": self.response_format,
            "temperature": round(float(temperature), 4),
            "top_p": self.top_p,
            "top_k": self.top_k,
            "repetition_penalty": self.repetition_penalty,
            "max_audio_frames": mf,
            "seed": int(seed),
        }
        if ref_entry is not None:
            ref_b64, ref_text = ref_entry.to_orbiq_b64()
            if ref_b64:
                payload["voice_ref_base64"] = ref_b64
                if ref_text:
                    payload["ref_text"] = ref_text
        req = urllib.request.Request(
            f"{self.base_url}/v1/audio/speech",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json; charset=utf-8", "Accept": "audio/wav, application/octet-stream"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.request_timeout_s) as resp:
            body = resp.read()
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
        wall_s = time.perf_counter() - t0
        hdr_sr = int(hdrs["x-orbiq-sample-rate"]) if hdrs.get("x-orbiq-sample-rate", "").isdigit() else 44100
        arr, sr, _ = _decode_raw_audio_bytes(body, default_sr=hdr_sr, fmt_hint=self.response_format)
        decode_ms: float | None = None
        if "x-orbiq-decode-ms" in hdrs:
            try:
                decode_ms = float(hdrs["x-orbiq-decode-ms"])
            except ValueError:
                pass
        gen_frames: int | None = None
        for hk in ("x-orbiq-frames", "x-orbiq-generated-tokens"):
            if hk in hdrs:
                try:
                    gen_frames = int(float(hdrs[hk]))
                    break
                except ValueError:
                    pass
        reached = (gen_frames >= mf) if gen_frames is not None else None
        return arr, sr, wall_s, decode_ms, reached

    def synthesize_single(
        self,
        *,
        text: str,
        ref_entries: list[RefEntry],
        temperature: float,
        seed: int,
        max_audio_frames: int | None = None,
    ) -> dict[str, Any]:
        """Synthesize single- or multi-speaker text (splits `<|speaker:N|>` w/ 40ms cosine crossfade)."""
        turns = split_speaker_turns(text, default_speaker_id=0)
        if not turns:
            raise ValueError("Empty prompt for OrbiqClient")
        distinct = {sid for sid, _ in turns}
        # Merge single-speaker segments so we don't split unnecessarily
        if len(distinct) == 1 and len(turns) > 1:
            sid0 = turns[0][0]
            turns = [(sid0, " ".join(b for _, b in turns))]

        segs: list[tuple[np.ndarray, int]] = []
        total_wall = 0.0
        total_decode_ms = 0.0
        has_decode_ms = False
        any_limit: bool | None = None
        for ti, (sid, body) in enumerate(turns):
            ref = ref_entries[sid] if (0 <= sid < len(ref_entries)) else (ref_entries[0] if ref_entries else None)
            sent = f"<|speaker:0|> {body}".strip()
            arr, sr, w_s, d_ms, r_lim = self._call_turn(
                prompt_text=sent,
                ref_entry=ref,
                temperature=temperature,
                seed=seed + ti,
                max_audio_frames=max_audio_frames,
            )
            segs.append((arr, sr))
            total_wall += w_s
            if d_ms is not None:
                total_decode_ms += d_ms
                has_decode_ms = True
            if r_lim is True:
                any_limit = True
            elif r_lim is False and any_limit is None:
                any_limit = False

        merged, out_sr = crossfade_equal_power_cosine(
            segs, xfade_ms=self.xfade_ms, trim_inner_silence=(len(segs) > 1)
        )
        dur_s = round(merged.size / float(out_sr), 4) if out_sr > 0 else 0.0
        wall_r = round(total_wall, 4)
        # Dual RTF logging (NEVER conflated!):
        #   `rtf`             = wall_s / audio_s (<1.0 faster than RT)
        #   `orbiq_audio_rtf` = audio_s / decode_s (>1.0 faster than RT)
        orbiq_audio_rtf = round(dur_s / (total_decode_ms * 1e-3), 4) if (has_decode_ms and total_decode_ms > 0 and dur_s > 0) else None
        return {
            "engine": "orbiq",
            "mode": "orbiq_turn_split" if len(segs) > 1 else "orbiq_http",
            "turns_count": len(segs),
            "audio_f32": merged,
            "sample_rate": out_sr,
            "duration_s": dur_s,
            "wall_s": wall_r,
            "decode_ms": round(total_decode_ms, 2) if has_decode_ms else None,
            "rtf": round(wall_r / dur_s, 4) if dur_s > 0 else None,
            "orbiq_audio_rtf": orbiq_audio_rtf,
            "reached_limit": any_limit,
            "max_audio_frames": int(max_audio_frames or self.max_audio_frames),
        }


# --------------------------------------------------------------------------- #
# Beat Specification, Ranking & Orchestrator Config
# --------------------------------------------------------------------------- #
@dataclass
class BeatItem:
    beat_id: str
    raw_text: str
    speakers: list[str] = field(default_factory=lambda: ["narrator"])
    tags: list[str] = field(default_factory=list)
    mood_hint: str = ""
    category: str = ""
    expected_canonical: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class OrchestratorConfig:
    engine: str = "audiocpp"  # "audiocpp" | "orbiq"
    server_url: str = "http://127.0.0.1:18781"
    model_id: str = "drama-3"
    out_dir: pathlib.Path = field(default_factory=lambda: V3_DIR / "out" / "run")
    dict_path: pathlib.Path = DEFAULT_DICT_PATH
    bridge_url: str = DEFAULT_BRIDGE_URL
    # Escalation & Front-End
    start_level: int = 0  # 0 (raw + numbers + smart homographs) | 1 (glossary)
    smart_homographs: bool = True
    expand_numbers: bool = True
    expand_bangkok: bool = False
    apply_scoped_tags: bool = False
    raw_only: bool = False
    max_takes: int = 3
    per_thresh: float = 0.0  # Pass if per_pct <= per_thresh (0.0 = strict exact tonal IPA match)
    # Long-beat Auto-Splitter
    max_chars_per_chunk: int = 320
    crossfade_ms: float = 40.0
    # Async pipelining & prefix cache grouping
    asr_workers: int = 6
    sort_by_mood: bool = True
    skip_asr: bool = False
    asr_timeout_s: float = 120.0
    # Tier-2 batching hook (audio.cpp only)
    batch_endpoint: str = "none"  # "none" | "auto" | "microbatch" | "batch"
    batch_size: int = 1
    # Offline session (`POST /v1/tasks/run`) enables reference-prefill reuse -> ~25-30% faster
    offline: bool = False
    # Sampling
    base_seed: int = 42
    temp_calm: float = 0.70
    temp_action: float = 0.82
    temp_urgent: float = 0.85
    temp_take2: float = 0.65
    temp_take3: float = 0.60
    top_p: float = 0.9
    top_k: int = 4097
    max_tokens: int = 960
    max_audio_frames: int = 1024  # Orbiq default
    repetition_penalty: float = 1.05
    prefer_vq_codes: bool = True
    use_previous_takes: bool = False
    # Acoustic guardrails
    max_internal_silence_s: float = 1.5
    min_cps: float = 8.0
    max_cps: float = 17.5
    metallic_thresh: float = 0.16
    # Tone-safe pure-DSP post-polish
    enable_polish: bool = True
    enable_deess: bool = True
    deess_max_atten_db: float = 4.5
    target_rms_dbfs: float = -18.0
    ceiling_dbtp: float = -1.5
    dry_run: bool = False


def choose_temperature(take_idx: int, mood_slot: str, tags: list[str], cfg: OrchestratorConfig) -> float:
    if cfg.raw_only:
        return round(cfg.temp_calm, 3)
    if take_idx == 2:
        return round(cfg.temp_take2, 3)
    if take_idx >= 3:
        return round(cfg.temp_take3, 3)
    blob = " ".join(tags or []).lower()
    if mood_slot == "urgent_peak" or any(w in blob for w in ("shout", "scream", "panic", "urgent")):
        return round(cfg.temp_urgent, 3)
    if mood_slot == "action_fast" or any(w in blob for w in ("excited", "thrill", "fast", "soar", "action", "forceful")):
        return round(cfg.temp_action, 3)
    return round(cfg.temp_calm, 3)


def _cps_band(mood_slot: str, lo: float, hi: float) -> tuple[float, float]:
    if mood_slot in ("suspense_low", "warm_sad"):
        return min(lo, 7.2), hi
    if mood_slot in ("action_fast", "urgent_peak"):
        return max(lo, 8.5), max(hi, 18.5)
    return lo, hi


def _extract_suspect_words(canonical: str, char_diffs: list[dict[str, str]], glossary: dict[str, Any]) -> set[str]:
    suspect: set[str] = set()
    snippets = [d.get("ref", "") for d in char_diffs if d.get("ref")]
    if not snippets:
        return suspect
    keys = list((glossary.get("global_fixed") or {}).keys()) + list((glossary.get("homographs") or {}).keys())
    for k in keys:
        if k not in canonical:
            continue
        for sn in snippets:
            if sn in k or k in sn or (len(sn) >= 2 and len(set(sn) & set(k)) >= min(2, len(sn))):
                suspect.add(k)
                break
    return suspect


def _take_rank_key(trec: dict[str, Any]) -> tuple[Any, ...]:
    qa = trec.get("asr_qa") or {}
    ac = trec.get("acoustic") or {}
    passed_per = bool(qa.get("passed")) if qa else True
    ac_ok = bool(ac.get("ok", True))
    per = float(qa.get("per_pct", 0.0)) if qa else 0.0
    cer = float(qa.get("cer_pct", 0.0)) if qa else 0.0
    max_sil = float(ac.get("max_silence_s", 0.0))
    return (
        1 if (passed_per and ac_ok) else 0,
        1 if passed_per else 0,
        1 if ac_ok else 0,
        -per,
        -cer,
        -max_sil,
    )


def _attach_tags_if_missing(text: str, tags: list[str], mood_slot: str, cfg: OrchestratorConfig) -> str:
    if cfg.raw_only or not tags:
        return text
    if not re.search(r"\[[^\]]+\]", text):
        m_sp = re.match(r"^(<\|speaker:\d+\|>\s*)(.*)$", text, re.S)
        if m_sp:
            body = tf.map_drama3_tags(m_sp.group(2), tags, mood_slot=mood_slot, apply_scoped=cfg.apply_scoped_tags)
            return m_sp.group(1) + body
        return tf.map_drama3_tags(text, tags, mood_slot=mood_slot, apply_scoped=cfg.apply_scoped_tags)
    return text


def _v3_level_for_pass(pass_idx: int, cfg: OrchestratorConfig) -> tuple[int, bool]:
    """Return `(v3_level, selective_level1)` for Pass 1, 2, or 3."""
    if cfg.raw_only:
        return 0, False
    if cfg.start_level == 1:
        if pass_idx == 1:
            return 1, True   # selective apply_on_take1
        if pass_idx == 2:
            return 1, False  # full glossary unhyphenated
        return 2, False      # hyphenated
    # Default start_level == 0: 0 -> 1 -> 2
    if pass_idx == 1:
        return 0, False
    if pass_idx == 2:
        return 1, False
    return 2, False


# --------------------------------------------------------------------------- #
# Main Async Pipeline Engine
# --------------------------------------------------------------------------- #
def run_async_dub(
    beats: list[BeatItem],
    *,
    router: ReferenceBankRouter,
    cfg: OrchestratorConfig,
    glossary: dict[str, Any] | None = None,
    asr_fn: Callable[[pathlib.Path], dict[str, Any]] | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run true async GPU+ASR pipelined dubbing with mood_slot sorting & selective escalation."""
    t_pipe0 = time.perf_counter()
    gl = glossary if glossary is not None else tf.load_pronunciation_dict(cfg.dict_path)
    cue_h_gl = build_cue_only_homograph_glossary(gl)
    n_takes = 1 if cfg.raw_only else max(1, min(3, int(cfg.max_takes)))

    # Pre-compute beat routing, mood_slot, ref_signature, and canonical eval text
    states: list[dict[str, Any]] = []
    for idx, b in enumerate(beats):
        mood = "neutral" if cfg.raw_only else tf.infer_mood_slot(b.tags, b.raw_text, b.mood_hint)
        ref_entries = [router.select_speaker(sp, tags=b.tags, mood_slot=mood, raw_only=cfg.raw_only) for sp in (b.speakers or ["narrator"])]
        ref_sig = "|".join(r.slot for r in ref_entries)
        l1, sel1 = _v3_level_for_pass(1, cfg)
        fe1 = normalize_smart_v3(
            b.raw_text, gl, v3_level=l1,
            smart_homographs=(cfg.smart_homographs and not cfg.raw_only),
            expand_numbers=(cfg.expand_numbers and not cfg.raw_only),
            expand_bangkok=cfg.expand_bangkok,
            cue_homograph_glossary=cue_h_gl,
            selective_level1=sel1,
        )
        prompt1 = _attach_tags_if_missing(fe1.output_text, b.tags, mood, cfg)
        chunks1 = split_long_beat_text(prompt1, cfg.max_chars_per_chunk)
        canonical = b.expected_canonical or fe1.canonical_eval_text
        states.append({
            "orig_idx": idx,
            "beat": b,
            "mood_slot": mood,
            "ref_entries": ref_entries,
            "ref_slots": [r.slot for r in ref_entries],
            "ref_sig": ref_sig,
            "canonical_eval": canonical,
            "fe_pass1": fe1,
            "prompt_pass1": prompt1,
            "chunks_pass1": chunks1,
            "takes": [],
            "suspect_words": set(),
            "done": False,
        })

    if cfg.dry_run:
        ordered = (
            sorted(states, key=lambda s: (s["ref_sig"], s["mood_slot"], s["orig_idx"]))
            if cfg.sort_by_mood
            else list(states)
        )
        dry_items: list[dict[str, Any]] = []
        for s in states:
            b = s["beat"]
            l2, sel2 = _v3_level_for_pass(2, cfg)
            l3, sel3 = _v3_level_for_pass(3, cfg)
            p2 = _attach_tags_if_missing(
                normalize_smart_v3(b.raw_text, gl, v3_level=l2, expand_numbers=cfg.expand_numbers,
                                   expand_bangkok=cfg.expand_bangkok, selective_level1=sel2).output_text,
                b.tags, s["mood_slot"], cfg,
            ) if n_takes >= 2 else None
            p3 = _attach_tags_if_missing(
                normalize_smart_v3(b.raw_text, gl, v3_level=l3, expand_numbers=cfg.expand_numbers,
                                   expand_bangkok=cfg.expand_bangkok, selective_level1=sel3).output_text,
                b.tags, s["mood_slot"], cfg,
            ) if n_takes >= 3 else None
            dry_items.append({
                "id": b.beat_id,
                "mood_slot": s["mood_slot"],
                "ref_slots": s["ref_slots"],
                "take1_temp": choose_temperature(1, s["mood_slot"], b.tags, cfg),
                "take1_level": _v3_level_for_pass(1, cfg)[0],
                "take1_prompt": s["prompt_pass1"],
                "take1_chunks": len(s["chunks_pass1"]),
                "take1_chunk_texts": s["chunks_pass1"],
                "take1_changes": s["fe_pass1"].changes,
                "take2_prompt": p2,
                "take3_prompt": p3,
                "canonical_eval_text": s["canonical_eval"],
            })
        return {
            "schema_version": "v3.1",
            "dry_run": True,
            "engine": cfg.engine,
            "beat_count": len(beats),
            "start_level": cfg.start_level,
            "smart_homographs": cfg.smart_homographs,
            "max_chars_per_chunk": cfg.max_chars_per_chunk,
            "gpu_planned_order": [{"id": s["beat"].beat_id, "mood_slot": s["mood_slot"], "ref_sig": s["ref_sig"]} for s in ordered],
            "results": dry_items,
        }

    out_dir = pathlib.Path(cfg.out_dir)
    takes_dir = out_dir / "takes"
    out_dir.mkdir(parents=True, exist_ok=True)
    takes_dir.mkdir(parents=True, exist_ok=True)

    ac_client: AudioCppClient | None = None
    oq_client: OrbiqClient | None = None
    if cfg.engine == "audiocpp":
        ac_client = AudioCppClient(
            cfg.server_url,
            model_id=cfg.model_id,
            top_p=cfg.top_p,
            top_k=cfg.top_k,
            max_tokens=cfg.max_tokens,
            batch_endpoint=cfg.batch_endpoint,
            offline=cfg.offline,
        )
    elif cfg.engine == "orbiq":
        oq_client = OrbiqClient(
            cfg.server_url,
            model_id=cfg.model_id,
            top_p=cfg.top_p,
            top_k=cfg.top_k,
            repetition_penalty=cfg.repetition_penalty,
            max_audio_frames=cfg.max_audio_frames,
            xfade_ms=cfg.crossfade_ms,
        )
    else:
        raise ValueError(f"Unsupported engine {cfg.engine!r}")

    effective_asr_fn: Callable[[pathlib.Path], dict[str, Any]] | None = None
    if not cfg.skip_asr:
        if asr_fn is not None:
            effective_asr_fn = asr_fn
        else:
            def _default_canto2(wav_p: pathlib.Path) -> dict[str, Any]:
                # STRICTLY formatting='raw' & dictionary=None (NO dictionary hints!)
                return tiv.transcribe_canto2_raw(
                    wav_p, bridge_url=cfg.bridge_url, language="th", timeout_s=cfg.asr_timeout_s
                )
            effective_asr_fn = _default_canto2

    gpu_execution_order: list[dict[str, Any]] = []
    total_gpu_s = 0.0
    total_asr_serial_s = 0.0
    total_asr_tail_s = 0.0
    prefill_hits = 0
    prefill_misses = 0
    last_ref_sig: str | None = None
    pass_counts: dict[str, int] = {}
    batch_calls_used = 0

    def _run_asr_job(wav_path: pathlib.Path, canonical_text: str) -> tuple[dict[str, Any], dict[str, Any], float]:
        ta0 = time.perf_counter()
        assert effective_asr_fn is not None
        out = effective_asr_fn(wav_path)
        asr_text = str(out.get("text") or "").strip()
        qa = tiv.compute_cer_and_per(canonical_text, asr_text, glossary=gl, fair_expand=True)
        # Apply configurable `per_thresh` (default 0.0 == exact tonal IPA match)
        qa["per_thresh"] = float(cfg.per_thresh)
        qa["passed"] = bool(qa["passed"] or float(qa["per_pct"]) <= float(cfg.per_thresh))
        dt = time.perf_counter() - ta0
        meta = {"engine": out.get("engine", "canto_2.0"), "text": asr_text, "wall_s": round(dt, 4)}
        return meta, qa, dt

    def _synth_chunks_single(
        st: dict[str, Any],
        pass_idx: int,
        chunks: list[str],
        temp: float,
        seed: int,
        prev_file: pathlib.Path | None,
    ) -> dict[str, Any]:
        segs: list[tuple[np.ndarray, int]] = []
        wall_sum = 0.0
        any_limit: bool | None = None
        last_meta: dict[str, Any] = {}
        decode_ms_sum = 0.0
        has_decode = False
        ac_refs = [r.to_audiocpp_ref(prefer_vq_codes=cfg.prefer_vq_codes) for r in st["ref_entries"]]
        for ci, ctext in enumerate(chunks):
            if ac_client is not None:
                res = ac_client.synthesize_single(
                    text=ctext, refs=ac_refs, temperature=temp, seed=seed + ci * 7,
                    previous_takes_file=(prev_file if ci == 0 else None),
                )
            else:
                assert oq_client is not None
                res = oq_client.synthesize_single(
                    text=ctext, ref_entries=st["ref_entries"], temperature=temp, seed=seed + ci * 7
                )
                if res.get("decode_ms") is not None:
                    decode_ms_sum += float(res["decode_ms"])
                    has_decode = True
            segs.append((res.pop("audio_f32"), int(res["sample_rate"])))
            wall_sum += float(res.get("wall_s") or 0.0)
            if res.get("reached_limit") is True:
                any_limit = True
            elif res.get("reached_limit") is False and any_limit is None:
                any_limit = False
            last_meta = res

        if len(segs) > 1:
            merged, out_sr = crossfade_equal_power_cosine(segs, xfade_ms=cfg.crossfade_ms, trim_inner_silence=False)
        else:
            merged, out_sr = segs[0]
        dur_s = round(merged.size / float(out_sr), 4) if out_sr > 0 else 0.0
        out_res: dict[str, Any] = {
            **last_meta,
            "audio_f32": merged,
            "sample_rate": out_sr,
            "duration_s": dur_s,
            "wall_s": round(wall_sum, 4),
            "rtf": round(wall_sum / dur_s, 4) if dur_s > 0 else None,
            "reached_limit": any_limit,
            "chunks_split": len(chunks),
        }
        if has_decode and decode_ms_sum > 0 and dur_s > 0:
            out_res["decode_ms"] = round(decode_ms_sum, 2)
            out_res["orbiq_audio_rtf"] = round(dur_s / (decode_ms_sum * 1e-3), 4)
        return out_res

    def _prepare_pass_item(st: dict[str, Any], pass_idx: int) -> dict[str, Any]:
        b: BeatItem = st["beat"]
        v3_lvl, sel_l1 = _v3_level_for_pass(pass_idx, cfg)
        seed = int(cfg.base_seed + (pass_idx - 1) * 101)
        temp = choose_temperature(pass_idx, st["mood_slot"], b.tags, cfg)
        if pass_idx == 1:
            fe = st["fe_pass1"]
            prompt = st["prompt_pass1"]
            chunks = st["chunks_pass1"]
        else:
            fe = normalize_smart_v3(
                b.raw_text, gl, v3_level=v3_lvl,
                smart_homographs=cfg.smart_homographs,
                expand_numbers=cfg.expand_numbers,
                expand_bangkok=cfg.expand_bangkok,
                target_words=(st["suspect_words"] or None),
                cue_homograph_glossary=cue_h_gl,
                selective_level1=sel_l1,
            )
            prompt = _attach_tags_if_missing(fe.output_text, b.tags, st["mood_slot"], cfg)
            chunks = split_long_beat_text(prompt, cfg.max_chars_per_chunk)
        prev_file: pathlib.Path | None = None
        if pass_idx == 3 and cfg.use_previous_takes and st["takes"]:
            t1 = st["takes"][0]
            t1_wav = pathlib.Path(t1["raw_wav"])
            t1_edits = int((t1.get("asr_qa") or {}).get("per_edits", 0))
            if t1_wav.is_file() and (t1.get("acoustic") or {}).get("ok", False) and 0 < t1_edits <= 8:
                prev_file = takes_dir / f"{b.beat_id}_p3_prev.json"
                prev_file.write_text(
                    json.dumps([{"text": (t1.get("asr") or {}).get("text") or t1["prompt_text"], "audio_path": posix_path(t1_wav)}],
                               ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
        return {
            "state": st,
            "pass_idx": pass_idx,
            "v3_level": v3_lvl,
            "seed": seed,
            "temp": temp,
            "fe": fe,
            "prompt": prompt,
            "chunks": chunks,
            "prev_file": prev_file,
        }

    # Execute passes 1..n_takes with true concurrent ASR ThreadPoolExecutor!
    pool_workers = max(1, int(cfg.asr_workers))
    with concurrent.futures.ThreadPoolExecutor(max_workers=pool_workers, thread_name_prefix="v3_asr") as executor:
        for pass_idx in range(1, n_takes + 1):
            pending = [s for s in states if not s["done"]]
            if not pending:
                break
            if cfg.sort_by_mood:
                pending.sort(key=lambda s: (s["ref_sig"], s["mood_slot"], s["orig_idx"]))
            pass_counts[f"pass_{pass_idx}"] = len(pending)
            prepared = [_prepare_pass_item(s, pass_idx) for s in pending]

            futures: list[tuple[dict[str, Any], dict[str, Any], concurrent.futures.Future[Any] | None]] = []

            def _record_and_dispatch(pitem: dict[str, Any], s_res: dict[str, Any]) -> None:
                nonlocal last_ref_sig, prefill_hits, prefill_misses
                st = pitem["state"]
                b: BeatItem = st["beat"]
                if last_ref_sig == st["ref_sig"]:
                    prefill_hits += 1
                else:
                    prefill_misses += 1
                    last_ref_sig = st["ref_sig"]
                gpu_execution_order.append({
                    "pass": pass_idx,
                    "id": b.beat_id,
                    "mood_slot": st["mood_slot"],
                    "ref_sig": st["ref_sig"],
                    "v3_level": pitem["v3_level"],
                    "chunks_split": len(pitem["chunks"]),
                    "mode": s_res.get("mode"),
                })

                raw_wav = takes_dir / f"{b.beat_id}_t{pass_idx}_raw.wav"
                audio_f32 = s_res.pop("audio_f32")
                sr = int(s_res["sample_rate"])
                write_wav_f32(raw_wav, audio_f32, sr, subtype="PCM_16")

                lo_cps, hi_cps = _cps_band(st["mood_slot"], cfg.min_cps, cfg.max_cps)
                acoustic = tiv.check_acoustic_guardrails(
                    audio_f32, sr,
                    ref_text=st["canonical_eval"],
                    reached_limit=s_res.get("reached_limit"),
                    max_internal_silence_s=cfg.max_internal_silence_s,
                    min_cps=lo_cps,
                    max_cps=hi_cps,
                    metallic_hf_ratio_warn=cfg.metallic_thresh,
                )
                trec: dict[str, Any] = {
                    "take": pass_idx,
                    "level": pitem["v3_level"],
                    "seed": pitem["seed"],
                    "temperature": pitem["temp"],
                    "prompt_text": pitem["prompt"],
                    "chunks_split": len(pitem["chunks"]),
                    "frontend_changes": pitem["fe"].changes,
                    "raw_wav": str(raw_wav),
                    "synth": s_res,
                    "acoustic": acoustic,
                    "asr": None,
                    "asr_qa": None,
                }
                fut = (
                    executor.submit(_run_asr_job, raw_wav, st["canonical_eval"])
                    if effective_asr_fn is not None
                    else None
                )
                futures.append((st, trec, fut))

            # Producer loop: continuously feed GPU without waiting for ASR futures!
            cursor = 0
            while cursor < len(prepared):
                cur = prepared[cursor]
                # Try Tier-2 batching for consecutive single-chunk beats sharing exact `ref_sig`
                if (
                    ac_client is not None
                    and cfg.batch_size > 1
                    and ac_client.can_batch()
                    and len(cur["chunks"]) == 1
                ):
                    group = [cur]
                    while (
                        len(group) < cfg.batch_size
                        and (cursor + len(group)) < len(prepared)
                        and prepared[cursor + len(group)]["state"]["ref_sig"] == cur["state"]["ref_sig"]
                        and len(prepared[cursor + len(group)]["chunks"]) == 1
                    ):
                        group.append(prepared[cursor + len(group)])
                    if len(group) > 1:
                        tg0 = time.perf_counter()
                        b_reqs = [
                            {
                                "req_id": f"{g['state']['beat'].beat_id}_t{pass_idx}",
                                "text": g["chunks"][0],
                                "refs": [r.to_audiocpp_ref(prefer_vq_codes=cfg.prefer_vq_codes) for r in g["state"]["ref_entries"]],
                                "temperature": g["temp"],
                                "seed": g["seed"],
                                "previous_takes_file": g["prev_file"],
                            }
                            for g in group
                        ]
                        b_res = ac_client.synthesize_batch(b_reqs)
                        if b_res is not None:
                            total_gpu_s += time.perf_counter() - tg0
                            batch_calls_used += 1
                            for g, sr_item in zip(group, b_res):
                                sr_item["chunks_split"] = 1
                                _record_and_dispatch(g, sr_item)
                            cursor += len(group)
                            continue

                tg0 = time.perf_counter()
                s_res = _synth_chunks_single(
                    cur["state"], pass_idx, cur["chunks"], cur["temp"], cur["seed"], cur["prev_file"]
                )
                total_gpu_s += time.perf_counter() - tg0
                _record_and_dispatch(cur, s_res)
                cursor += 1

            # Wait ONLY for remaining in-flight ASR futures after GPU finished the pass
            t_tail0 = time.perf_counter()
            for st, trec, fut in futures:
                if fut is not None:
                    asr_meta, asr_qa, asr_dt = fut.result()
                    trec["asr"] = asr_meta
                    trec["asr_qa"] = asr_qa
                    total_asr_serial_s += asr_dt
                    if pass_idx == 1 and not asr_qa["passed"]:
                        st["suspect_words"] = _extract_suspect_words(
                            st["canonical_eval"], asr_qa.get("char_diffs") or [], gl
                        )
                    passed_per = bool(asr_qa["passed"])
                else:
                    passed_per = True
                st["takes"].append(trec)
                ac_ok = bool((trec.get("acoustic") or {}).get("ok", True))
                if passed_per and ac_ok:
                    st["done"] = True
                if progress_cb:
                    progress_cb(
                        f"pass={pass_idx} beat={st['beat'].beat_id} mood={st['mood_slot']} "
                        f"lvl={trec['level']} per={trec['asr_qa']['per_pct'] if trec['asr_qa'] else 'skip'} "
                        f"ac_ok={ac_ok} done={st['done']}"
                    )
            if effective_asr_fn is not None and futures:
                total_asr_tail_s += time.perf_counter() - t_tail0

    # Finalize best take + gentle tone-safe pure-DSP post-polish (preserving input order!)
    t_pol0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    total_audio_s = 0.0
    for st in states:
        b: BeatItem = st["beat"]
        best = max(st["takes"], key=_take_rank_key)
        best_audio, best_sr = read_wav_f32(best["raw_wav"])
        pol_rep: dict[str, Any] = {"enabled": cfg.enable_polish}
        if cfg.enable_polish:
            y = best_audio
            if cfg.enable_deess:
                y, pol_rep["deess"] = dynamic_deess_dsp(y, best_sr, max_atten_db=cfg.deess_max_atten_db)
            y, pol_rep["loudness"] = normalize_loudness_soft_limit(
                y, target_rms_dbfs=cfg.target_rms_dbfs, ceiling_dbtp=cfg.ceiling_dbtp
            )
            final_audio = y
        else:
            final_audio = best_audio
        out_wav = out_dir / f"{b.beat_id}.wav"
        write_wav_f32(out_wav, final_audio, best_sr, subtype="PCM_16")
        dur_s = round(final_audio.size / float(best_sr), 4) if best_sr > 0 else 0.0
        total_audio_s += dur_s
        b_qa = best.get("asr_qa") or {}
        b_ac = best.get("acoustic") or {}
        b_synth = best.get("synth") or {}
        results.append({
            "id": b.beat_id,
            "category": b.category,
            "mood_slot": st["mood_slot"],
            "ref_slots": st["ref_slots"],
            "canonical_eval_text": st["canonical_eval"],
            "selected_take": best["take"],
            "selected_level": best["level"],
            "takes_run": len(st["takes"]),
            "chunks_split": best["chunks_split"],
            "out_wav": str(out_wav),
            "duration_s": dur_s,
            "sample_rate": best_sr,
            "best_synth_wall_s": b_synth.get("wall_s"),
            "best_rtf": b_synth.get("rtf"),
            "best_orbiq_audio_rtf": b_synth.get("orbiq_audio_rtf"),
            "passed_per": b_qa.get("passed") if b_qa else None,
            "cer_pct": b_qa.get("cer_pct") if b_qa else None,
            "per_pct": b_qa.get("per_pct") if b_qa else None,
            "homophone_equivalent": b_qa.get("homophone_equivalent") if b_qa else None,
            "acoustic_ok": b_ac.get("ok"),
            "acoustic_flags": b_ac.get("flags"),
            "chars_per_sec": b_ac.get("chars_per_sec"),
            "metallic_triggered": bool(b_ac.get("metallic_polish_recommended")),
            "polish": pol_rep,
            "metadata": b.metadata,
            "takes": st["takes"],
        })
    polish_s = time.perf_counter() - t_pol0
    wall_s = time.perf_counter() - t_pipe0
    overlap_saved_s = max(0.0, total_asr_serial_s - total_asr_tail_s)

    n_beats = len(results)
    per_vals = [float(r["per_pct"]) for r in results if r["per_pct"] is not None]
    cer_vals = [float(r["cer_pct"]) for r in results if r["cer_pct"] is not None]
    passed_all = sum(
        1 for r in results if (r["passed_per"] is not False) and (r["acoustic_ok"] is not False)
    )
    timings = {
        "gpu_s": round(total_gpu_s, 4),
        "asr_serial_s": round(total_asr_serial_s, 4),
        "asr_tail_s": round(total_asr_tail_s, 4),
        "asr_overlap_saved_s": round(overlap_saved_s, 4),
        "polish_s": round(polish_s, 4),
        "wall_s": round(wall_s, 4),
        "total_audio_s": round(total_audio_s, 4),
        "effective_rtf": round(wall_s / total_audio_s, 4) if total_audio_s > 0 else None,
        "gpu_only_rtf": round(total_gpu_s / total_audio_s, 4) if total_audio_s > 0 else None,
    }
    summary = {
        "schema_version": "v3.1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dry_run": False,
        "engine": cfg.engine,
        "server_url": cfg.server_url,
        "model_id": cfg.model_id,
        "start_level": cfg.start_level,
        "smart_homographs": cfg.smart_homographs,
        "per_thresh": cfg.per_thresh,
        "max_chars_per_chunk": cfg.max_chars_per_chunk,
        "asr_workers": pool_workers,
        "sort_by_mood": cfg.sort_by_mood,
        "batch_endpoint": cfg.batch_endpoint,
        "batch_size": cfg.batch_size,
        "batch_calls_used": batch_calls_used,
        "beat_count": n_beats,
        "passed_count": passed_all,
        "pass_rate_pct": round(100.0 * passed_all / n_beats, 2) if n_beats else 0.0,
        "pass_counts": pass_counts,
        "reroll_count": sum(max(0, r["takes_run"] - 1) for r in results),
        "mean_per_pct": round(sum(per_vals) / len(per_vals), 3) if per_vals else None,
        "mean_cer_pct": round(sum(cer_vals) / len(cer_vals), 3) if cer_vals else None,
        "prefill_cache_hits": prefill_hits,
        "prefill_cache_misses": prefill_misses,
        "timings": timings,
        "gpu_execution_order": gpu_execution_order,
        "results": results,
    }
    summary_path = out_dir / "summary_v3.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["summary_path"] = str(summary_path)
    return summary


# --------------------------------------------------------------------------- #
# 100% CPU-Only Self-Test with Local Mock Servers (GPU + Orbiq + Canto-2!)
# --------------------------------------------------------------------------- #
def _make_speech_like_sine(dur_s: float, sr: int = 44100, freq_hz: float = 220.0) -> np.ndarray:
    """Generate clean speech-band tone (passes dead-air, clipping, silence & 6-12kHz hiss checks)."""
    n = max(1, int(round(dur_s * sr)))
    t = np.linspace(0.0, dur_s, n, endpoint=False, dtype=np.float32)
    sig = (0.18 * np.sin(2.0 * np.pi * freq_hz * t) + 0.08 * np.sin(2.0 * np.pi * (freq_hz * 2.0) * t)).astype(np.float32)
    return sig


def run_self_test() -> int:
    print("[async_orchestrator] Running 100% CPU-only self-test suite with mock HTTP servers...")
    passed = 0

    def _ok(name: str) -> None:
        nonlocal passed
        passed += 1
        print(f"  PASS [{name}]")

    gl = tf.load_pronunciation_dict(DEFAULT_DICT_PATH)

    # 1. Smart Escalation level 0 -> 1 -> 2 verification (raw + numbers + Royal Institute cue homographs!)
    s_hom = (
        "ราคา 250 บาท ถึงเพลาเย็น ฝนค่อยๆ เพลาลง เด็กน้อยตากลมโตชี้ว่าวบนท้องฟ้า "
        "ช่วงค่ำลุงออกไปนั่งตากลมเย็นฝั่งชายหาด ก่อนซ่อมล้อรถเกวียนที่เพลาหัก "
        "แล้วแวะชมรูปสลักคชสีห์ในพิพิธภัณฑ์"
    )
    r0 = normalize_smart_v3(s_hom, gl, v3_level=0, smart_homographs=True, expand_numbers=True)
    assert "สองร้อยห้าสิบบาท" in r0.output_text, r0.output_text
    assert "ถึงเพ-ลาเย็น" in r0.output_text, f"Time เพลา must map to เพ-ลา: {r0.output_text}"
    assert "เพลาลง" in r0.output_text, f"Royal Institute abate เพลาลง must stay เพลา (/pʰlaw0/): {r0.output_text}"
    assert "เพลาหัก" in r0.output_text, f"Axle เพลา must stay raw: {r0.output_text}"
    assert "ตา-กลม" in r0.output_text and "ตาก-ลม" in r0.output_text, r0.output_text
    assert "คชสีห์" in r0.output_text and "พิพิธภัณฑ์" in r0.output_text, f"level=0 must keep raw orthography: {r0.output_text}"
    r0_noh = normalize_smart_v3(s_hom, gl, v3_level=0, smart_homographs=False, expand_numbers=True)
    assert "เพ-ลา" not in r0_noh.output_text and "สองร้อยห้าสิบบาท" in r0_noh.output_text
    r1 = normalize_smart_v3(s_hom, gl, v3_level=1, expand_numbers=True)
    assert "คดชะสี" in r1.output_text and "พิพิดทะพัน" in r1.output_text, r1.output_text
    r2 = normalize_smart_v3(s_hom, gl, v3_level=2, expand_numbers=True)
    assert "คด-ชะ-สี" in r2.output_text and "พิพิด-ทะพัน" in r2.output_text, r2.output_text
    assert "คชสีห์" in r0.canonical_eval_text and "คดชะสี" not in r0.canonical_eval_text
    _ok("smart_escalation_l0_l1_l2_and_homographs")

    # 2. Exact audio.cpp v0.9.7 SSE unwrap (`{"type":"task.stream.event","event":{"audio":...,"is_final":bool}}`)
    tone = _make_speech_like_sine(0.20, 44100)
    p_b64 = base64.b64encode((tone[:4410] * 32767.0).astype("<i2").tobytes()).decode("ascii")
    p_b64_2 = base64.b64encode((tone[4410:] * 32767.0).astype("<i2").tobytes()).decode("ascii")
    sse_dict = [
        'data: {"type":"task.stream.start"}\n', "\n",
        f'data: {{"type":"task.stream.event","event":{{"audio":{{"sample_rate":44100,"format":"pcm16","data":"{p_b64}"}},"is_final":false}}}}\n', "\n",
        f'data: {{"type":"task.stream.event","event":{{"audio":"{p_b64_2}","is_final":true}}}}\n', "\n",
        'data: {"type":"task.stream.done","result":{"reached_limit":false}}\n', "\n",
    ]
    parsed = parse_sse_stream_lines(sse_dict, requested_out_format="pcm16")
    assert parsed["chunks"] == 2 and parsed["audio_f32"].size == tone.size
    assert parsed["is_final_seen"] is True and parsed["reached_limit"] is False
    assert float(np.max(np.abs(parsed["audio_f32"] - tone))) < 1e-3
    _ok("sse_exact_task_stream_event_unwrap")

    # 3. Long-beat auto-splitter + 40ms equal-power cosine crossfade
    clause = "นักเดินทางเดินลัดเลาะริมแม่น้ำเจ้าพระยาอย่างระมัดระวังท่ามกลางสายหมอกยามเช้า "
    long_prompt = "<|speaker:0|> [calmly, clear and steady] " + (clause * 10).strip()
    assert visible_char_len(long_prompt) > 700
    chunks = split_long_beat_text(long_prompt, max_chars_per_chunk=320)
    assert len(chunks) >= 3, f"Expected >=3 chunks, got {len(chunks)}"
    for ch in chunks:
        assert ch.startswith("<|speaker:0|> [calmly, clear and steady] "), ch[:60]
        assert visible_char_len(ch) <= 320, visible_char_len(ch)
        body_start = ch.split("] ", 1)[1][0]
        assert body_start not in THAI_COMBINING_CHARS
    # Verify equal-power cosine crossfade length & constant power on correlated constant signal
    sr = 44100
    seg_a = np.ones(sr // 2, dtype=np.float32) * 0.5
    seg_b = np.ones(sr // 2, dtype=np.float32) * 0.5
    ov = int(round(sr * 0.040))
    xf, x_sr = crossfade_equal_power_cosine([(seg_a, sr), (seg_b, sr)], xfade_ms=40.0)
    assert x_sr == sr and xf.size == seg_a.size + seg_b.size - ov
    assert np.all(np.isfinite(xf)) and float(np.max(np.abs(xf))) <= 0.995
    _ok("long_beat_auto_splitter_and_40ms_cosine_xfade")

    # 4. Async GPU+ASR overlap + mood_slot grouping + selective Pass 2 & Pass 3 reroll + mock Canto-2 server!
    gpu_delay_s = 0.20
    asr_delay_s = 0.15
    gpu_lock = threading.Lock()
    ac_state = {"calls": [], "microbatch_calls": 0, "enable_microbatch": False}
    asr_state = {"calls": [], "dict_was_none": True, "formatting_raw": True}

    class MockAudioCppHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/v1/tasks/microbatch":
                if not ac_state["enable_microbatch"]:
                    self.send_response(404)
                    self.end_headers()
                    return
                with gpu_lock:
                    time.sleep(gpu_delay_s * 0.65)
                ac_state["microbatch_calls"] += 1
                results_out = []
                for idx_r, rq in enumerate(body.get("requests", [])):
                    vis = max(12, visible_char_len(rq["text"]))
                    dur = max(0.8, vis / 12.0)
                    wav = _make_speech_like_sine(dur, 24000, freq_hz=260.0 + idx_r * 20.0)
                    if ac_state.get("microbatch_fmt") == "data_base64":
                        b64 = base64.b64encode((wav * 32767.0).astype("<i2").tobytes()).decode("ascii")
                        aud_field: Any = {"sample_rate": 24000, "format": "pcm16", "data_base64": b64}
                    else:
                        # Exact `0001-tier2-microbatch.patch` wire format: direct base64 RIFF WAV string!
                        aud_field = base64.b64encode(encode_wav_bytes_pcm16(wav, 24000)).decode("ascii")
                    results_out.append({
                        "index": idx_r,
                        "id": rq["id"],
                        "audio": aud_field,
                        "sample_rate": 24000,
                        "channels": 1,
                        "timing": None,
                        "reached_limit": False,
                        "custom_schema_output": {
                            "schema": "fish_drama3",
                            "data": {"reached_limit": False, "drama3.batch_ar_ms": 120.0},
                        },
                    })
                resp_b = json.dumps({
                    "type": "task.microbatch.done",
                    "result_count": len(results_out),
                    "results": list(reversed(results_out)),  # also verify out-of-order `index` realignment!
                    "timing": {"wall_ms": 130.0, "audio_duration_ms": 2000.0, "rtf": 0.065},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp_b)))
                self.end_headers()
                self.wfile.write(resp_b)
                return

            if self.path != "/v1/tasks/stream":
                self.send_response(404)
                self.end_headers()
                return

            req_obj = body.get("request", {})
            txt = req_obj.get("text", "")
            opts = req_obj.get("options", {})
            seed = int(opts.get("seed", 42))
            temp = float(opts.get("temperature", 0.7))
            with gpu_lock:
                time.sleep(gpu_delay_s)
                ac_state["calls"].append({"text": txt, "seed": seed, "temp": temp})
            # Simulate realistic duration (~12 Thai chars/s so acoustic ch/s guardrail passes!)
            vis = max(12, visible_char_len(txt))
            dur = max(0.8, vis / 12.0)
            sig = _make_speech_like_sine(dur, 24000, freq_hz=220.0)
            mid = sig.size // 2
            c1 = base64.b64encode((sig[:mid] * 32767.0).astype("<i2").tobytes()).decode("ascii")
            c2 = base64.b64encode((sig[mid:] * 32767.0).astype("<i2").tobytes()).decode("ascii")
            # Force acoustic guardrail hit (`reached_limit=True`) on beat `b_eos` Pass 1 (seed==42)
            hit_lim = ("ทดสอบตัดจบ" in txt) and (seed == 42)
            lines = [
                'data: {"type":"task.stream.start"}\n\n',
                f'data: {{"type":"task.stream.event","event":{{"audio":{{"sample_rate":24000,"format":"pcm16","data":"{c1}"}},"is_final":false}}}}\n\n',
                f'data: {{"type":"task.stream.event","event":{{"audio":{{"sample_rate":24000,"format":"pcm16","data":"{c2}"}},"is_final":true}}}}\n\n',
                f'data: {{"type":"task.stream.done","result":{{"reached_limit":{str(hit_lim).lower()}}}}}\n\n',
            ]
            raw = "".join(lines).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args: Any) -> None:
            pass

    beat_truth = {
        "b01_neu": "ท้องฟ้าวันนี้แจ่มใสมากครับ",
        "b02_urg": "รีบวิ่งหนีออกจากอาคารเดี๋ยวนี้",
        "b03_p2": "รูปสลักคชสีห์อยู่หน้าประตู",
        "b04_p3": "ตำนานเหราคาบแก้วโบราณ",
        "b05_eos": "ทดสอบตัดจบสัญญาณเสียงชัด",
        "b06_warm": "ขอบใจนะที่คอยอยู่เคียงข้างกัน",
    }

    class MockCanto2Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if body.get("dictionary") is not None:
                asr_state["dict_was_none"] = False
            if body.get("formatting") != "raw":
                asr_state["formatting_raw"] = False
            time.sleep(asr_delay_s)
            wav_name = pathlib.Path(body.get("audio", "")).name
            asr_state["calls"].append(wav_name)
            bid = wav_name.split("_t")[0]
            take = int(wav_name.split("_t")[1].split("_")[0]) if "_t" in wav_name else 1
            text_out = beat_truth.get(bid, "สวัสดีครับ")
            # Fail b03_p2 on Take 1 -> pass Take 2 (level=1 unhyphenated)
            if bid == "b03_p2" and take == 1:
                text_out = "รูปสลักคัชสีอยู่หน้าประตู"
            # Fail b04_p3 on Take 1 & 2 -> pass Take 3 (level=2 hyphenated)
            if bid == "b04_p3" and take in (1, 2):
                text_out = "ตำนานหาวราคาบแก้วโบราณ"
            resp_b = json.dumps({"raw_text": text_out, "text": text_out}, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_b)))
            self.end_headers()
            self.wfile.write(resp_b)

        def log_message(self, *args: Any) -> None:
            pass

    orbiq_state = {"calls": []}

    class MockOrbiqHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            orbiq_state["calls"].append(body)
            sig = _make_speech_like_sine(1.2, 24000, freq_hz=240.0)
            wb = encode_wav_bytes_pcm16(sig, 24000)
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("X-Orbiq-Sample-Rate", "24000")
            self.send_header("X-Orbiq-Decode-Ms", "400.0")
            self.send_header("X-Orbiq-Frames", "26")
            self.send_header("Content-Length", str(len(wb)))
            self.end_headers()
            self.wfile.write(wb)

        def log_message(self, *args: Any) -> None:
            pass

    srv_ac = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockAudioCppHandler)
    srv_asr = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockCanto2Handler)
    srv_oq = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockOrbiqHandler)
    for s in (srv_ac, srv_asr, srv_oq):
        threading.Thread(target=s.serve_forever, daemon=True).start()

    try:
        DEFAULT_TMP_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="v3_orch_test_", dir=str(DEFAULT_TMP_DIR)) as td:
            td_p = pathlib.Path(td)
            # Create dummy ref WAVs strictly inside F: temp dir
            ref0_wav = td_p / "ref0.wav"
            ref1_wav = td_p / "ref1.wav"
            write_wav_f32(ref0_wav, _make_speech_like_sine(0.3, 24000), 24000)
            write_wav_f32(ref1_wav, _make_speech_like_sine(0.3, 24000, 310.0), 24000)

            router = ReferenceBankRouter({
                "neutral": RefEntry("neutral", "narrator", "ตัวอย่างปกติ", audio_path=str(ref0_wav)),
                "urgent_peak": RefEntry("urgent_peak", "narrator", "ตัวอย่างเร่งด่วน", audio_path=str(ref0_wav)),
                "warm_sad": RefEntry("warm_sad", "narrator", "ตัวอย่างอบอุ่น", audio_path=str(ref0_wav)),
                "pen_tense": RefEntry("pen_tense", "pen", "ตัวอย่างตัวละคร", audio_path=str(ref1_wav)),
            })

            # Shuffled mood slots to test grouping (`neutral`, `urgent_peak`, `warm_sad` interleaved!)
            beats_6 = [
                BeatItem("b01_neu", f"<|speaker:0|> {beat_truth['b01_neu']}", mood_hint="neutral"),
                BeatItem("b02_urg", f"<|speaker:0|> {beat_truth['b02_urg']}", mood_hint="urgent_peak"),
                BeatItem("b03_p2", f"<|speaker:0|> {beat_truth['b03_p2']}", mood_hint="neutral"),
                BeatItem("b04_p3", f"<|speaker:0|> {beat_truth['b04_p3']}", mood_hint="warm_sad"),
                BeatItem("b05_eos", f"<|speaker:0|> {beat_truth['b05_eos']}", mood_hint="urgent_peak"),
                BeatItem("b06_warm", f"<|speaker:0|> {beat_truth['b06_warm']}", mood_hint="warm_sad"),
            ]
            # 4a. Pure async overlap test (6 passing beats -> verify wall_s << sequential 6*(0.20+0.15)=2.10s!)
            beats_pass_only = [
                BeatItem("b01_neu", f"<|speaker:0|> {beat_truth['b01_neu']}", mood_hint="neutral"),
                BeatItem("b02_urg", f"<|speaker:0|> {beat_truth['b02_urg']}", mood_hint="urgent_peak"),
                BeatItem("b06_warm", f"<|speaker:0|> {beat_truth['b06_warm']}", mood_hint="warm_sad"),
                BeatItem("b01_neu", f"<|speaker:0|> {beat_truth['b01_neu']}", mood_hint="neutral"),
                BeatItem("b02_urg", f"<|speaker:0|> {beat_truth['b02_urg']}", mood_hint="urgent_peak"),
                BeatItem("b06_warm", f"<|speaker:0|> {beat_truth['b06_warm']}", mood_hint="warm_sad"),
            ]
            for i, bi in enumerate(beats_pass_only):
                bi.beat_id = f"ov{i+1}_{bi.beat_id}"
                beat_truth[bi.beat_id] = beat_truth[bi.beat_id.split("_", 1)[1]]
            cfg_ov = OrchestratorConfig(
                engine="audiocpp",
                server_url=f"http://127.0.0.1:{srv_ac.server_address[1]}",
                bridge_url=f"http://127.0.0.1:{srv_asr.server_address[1]}",
                out_dir=td_p / "out_ov",
                max_takes=1,
                asr_workers=6,
                sort_by_mood=True,
                enable_polish=False,
            )
            sum_ov = run_async_dub(beats_pass_only, router=router, cfg=cfg_ov, glossary=gl)
            tm_ov = sum_ov["timings"]
            seq_est = tm_ov["gpu_s"] + tm_ov["asr_serial_s"]
            pipe_stage_s = tm_ov["gpu_s"] + tm_ov["asr_tail_s"]
            assert tm_ov["asr_overlap_saved_s"] > 0.45, f"Expected significant ASR overlap saving: {tm_ov}"
            assert tm_ov["asr_tail_s"] < tm_ov["asr_serial_s"] * 0.50, f"ASR tail not hidden behind GPU: {tm_ov}"
            assert pipe_stage_s < seq_est * 0.85, (
                f"Pipelined stage (gpu+asr_tail)={pipe_stage_s:.3f}s not faster than seq={seq_est:.3f}s ({tm_ov})"
            )
            assert sum_ov["prefill_cache_hits"] == 3 and sum_ov["prefill_cache_misses"] == 3, sum_ov
            # Output order preserved despite mood_slot GPU grouping!
            assert [r["id"] for r in sum_ov["results"]] == [b.beat_id for b in beats_pass_only]
            p1_moods = [x["mood_slot"] for x in sum_ov["gpu_execution_order"]]
            assert p1_moods == sorted(p1_moods), f"GPU execution not grouped by mood_slot: {p1_moods}"
            print(
                f"  [timing overlap 6-beat] gpu_s={tm_ov['gpu_s']:.3f} asr_serial_s={tm_ov['asr_serial_s']:.3f} "
                f"asr_tail_s={tm_ov['asr_tail_s']:.3f} asr_overlap_saved_s={tm_ov['asr_overlap_saved_s']:.3f} "
                f"wall_s={tm_ov['wall_s']:.3f} (vs seq~{seq_est:.3f}s) effective_rtf={tm_ov['effective_rtf']:.3f}"
            )
            _ok("async_overlap_speedup_and_mood_grouping")

            # 4b. Selective Pass 1 -> Pass 2 -> Pass 3 reroll + acoustic guardrail reroll + strict Canto-2 raw contract
            ac_state["calls"].clear()
            cfg_esc = OrchestratorConfig(
                engine="audiocpp",
                server_url=f"http://127.0.0.1:{srv_ac.server_address[1]}",
                bridge_url=f"http://127.0.0.1:{srv_asr.server_address[1]}",
                out_dir=td_p / "out_esc",
                start_level=0,
                max_takes=3,
                asr_workers=6,
                sort_by_mood=True,
                enable_polish=True,
            )
            sum_esc = run_async_dub(beats_6, router=router, cfg=cfg_esc, glossary=gl)
            assert asr_state["dict_was_none"] is True, "Canto-2 MUST pass dictionary=None!"
            assert asr_state["formatting_raw"] is True, "Canto-2 MUST pass formatting='raw'!"
            assert sum_esc["pass_counts"] == {"pass_1": 6, "pass_2": 3, "pass_3": 1}, sum_esc["pass_counts"]
            assert sum_esc["passed_count"] == 6, sum_esc
            by_id = {r["id"]: r for r in sum_esc["results"]}
            assert by_id["b01_neu"]["selected_take"] == 1 and by_id["b01_neu"]["takes_run"] == 1
            assert by_id["b03_p2"]["selected_take"] == 2 and by_id["b03_p2"]["selected_level"] == 1
            assert by_id["b03_p2"]["takes"][1]["temperature"] == 0.65 and by_id["b03_p2"]["takes"][1]["seed"] == 143
            assert "คดชะสี" in by_id["b03_p2"]["takes"][1]["prompt_text"]
            assert by_id["b04_p3"]["selected_take"] == 3 and by_id["b04_p3"]["selected_level"] == 2
            assert by_id["b04_p3"]["takes"][2]["temperature"] == 0.60 and by_id["b04_p3"]["takes"][2]["seed"] == 244
            assert "เห-รา" in by_id["b04_p3"]["takes"][2]["prompt_text"]
            assert by_id["b05_eos"]["selected_take"] == 2  # failed reached_limit on Pass 1!
            assert pathlib.Path(by_id["b01_neu"]["out_wav"]).is_file()
            tm_e = sum_esc["timings"]
            print(
                f"  [timing 3-pass reroll] gpu_s={tm_e['gpu_s']:.3f} asr_overlap_saved_s={tm_e['asr_overlap_saved_s']:.3f} "
                f"wall_s={tm_e['wall_s']:.3f} effective_rtf={tm_e['effective_rtf']:.3f} passes={sum_esc['pass_counts']}"
            )
            _ok("selective_reroll_pass1_pass2_pass3_and_canto2_raw")

            # 4c. Tier-2 microbatch hook (auto fallback on 404 -> then active when enabled!)
            cfg_fb = OrchestratorConfig(
                engine="audiocpp",
                server_url=f"http://127.0.0.1:{srv_ac.server_address[1]}",
                out_dir=td_p / "out_fb",
                skip_asr=True,
                batch_endpoint="auto",
                batch_size=2,
                enable_polish=False,
            )
            s_fb = run_async_dub(beats_6[:2], router=router, cfg=cfg_fb, glossary=gl)
            assert s_fb["batch_calls_used"] == 0 and len(s_fb["results"]) == 2

            ac_state["enable_microbatch"] = True
            same_mood = [
                BeatItem("mb1", "<|speaker:0|> วันนี้อากาศดีมากครับ", mood_hint="neutral"),
                BeatItem("mb2", "<|speaker:0|> ลมพัดเย็นสบายตลอดวัน", mood_hint="neutral"),
            ]
            cfg_mb = OrchestratorConfig(
                engine="audiocpp",
                server_url=f"http://127.0.0.1:{srv_ac.server_address[1]}",
                out_dir=td_p / "out_mb",
                skip_asr=True,
                batch_endpoint="microbatch",
                batch_size=2,
                enable_polish=False,
            )
            # 1) Exact `0001-tier2-microbatch.patch` direct base64 RIFF WAV string + out-of-order index realignment
            ac_state["microbatch_fmt"] = "riff_wav_str"
            s_mb = run_async_dub(same_mood, router=router, cfg=cfg_mb, glossary=gl)
            assert s_mb["batch_calls_used"] == 1 and ac_state["microbatch_calls"] == 1
            assert s_mb["results"][0]["takes"][0]["synth"]["audio_format"] == "riff_wav"
            assert s_mb["results"][0]["takes"][0]["synth"]["server_timing"]["rtf"] == 0.065
            assert s_mb["results"][0]["takes"][0]["synth"]["cdata"]["drama3.batch_ar_ms"] == 120.0
            # 2) Nested dict `audio.data_base64` fallback shape
            ac_state["microbatch_fmt"] = "data_base64"
            s_mb2 = run_async_dub(same_mood, router=router, cfg=cfg_mb, glossary=gl)
            assert s_mb2["batch_calls_used"] == 1 and ac_state["microbatch_calls"] == 2
            assert s_mb2["results"][0]["takes"][0]["synth"]["audio_format"] == "raw_pcm16"
            _ok("tier2_microbatch_hook_and_404_sse_fallback")

            # 4d. Long-beat end-to-end split synthesis + Orbiq multi-speaker turn split + max_audio_frames=1024
            ac_state["enable_microbatch"] = False
            s_long = run_async_dub(
                [BeatItem("long01", long_prompt, mood_hint="explain_crisp")],
                router=router,
                cfg=OrchestratorConfig(
                    engine="audiocpp",
                    server_url=f"http://127.0.0.1:{srv_ac.server_address[1]}",
                    out_dir=td_p / "out_long",
                    skip_asr=True,
                    max_chars_per_chunk=320,
                    enable_polish=False,
                ),
                glossary=gl,
            )
            assert s_long["results"][0]["chunks_split"] >= 3 and s_long["results"][0]["duration_s"] > 5.0

            dlg_beat = BeatItem(
                "dlg01",
                "<|speaker:0|> เสียงอะไรดังข้างนอก\n<|speaker:1|> ระวังตัวด้วยนะ",
                speakers=["narrator", "pen"],
                mood_hint="suspense_low",
            )
            s_oq = run_async_dub(
                [dlg_beat],
                router=router,
                cfg=OrchestratorConfig(
                    engine="orbiq",
                    server_url=f"http://127.0.0.1:{srv_oq.server_address[1]}",
                    model_id="drama-3-oq2m",
                    out_dir=td_p / "out_oq",
                    skip_asr=True,
                    enable_polish=False,
                ),
                glossary=gl,
            )
            assert len(orbiq_state["calls"]) == 2
            assert all(c["max_audio_frames"] == 1024 for c in orbiq_state["calls"])
            assert s_oq["results"][0]["best_orbiq_audio_rtf"] is not None
            assert s_oq["results"][0]["best_orbiq_audio_rtf"] > 1.0  # audio_s / decode_s
            _ok("long_beat_synth_and_orbiq_multispeaker_1024frames")
    finally:
        for s in (srv_ac, srv_asr, srv_oq):
            s.shutdown()
            s.server_close()

    print(f"[async_orchestrator] ALL {passed}/{passed} SELF-TESTS PASSED!")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="V3 Tier-1 Async Dubbing Orchestrator (audio.cpp & Orbiq)")
    ap.add_argument("--self-test", action="store_true", help="Run 100%% CPU-only mock server self-test")
    ap.add_argument("--text", default=None, help="Quick single-beat Thai text to synthesize")
    ap.add_argument("--beat-id", default="beat_001")
    ap.add_argument("--mood", default="neutral")
    ap.add_argument("--engine", choices=("audiocpp", "orbiq"), default="audiocpp")
    ap.add_argument("--server-url", default="http://127.0.0.1:18781")
    ap.add_argument("--model-id", default="drama-3")
    ap.add_argument("--out-dir", default=str(V3_DIR / "out" / "async_run"))
    ap.add_argument("--ref-bank", default=None)
    ap.add_argument("--ref0-wav", default=None)
    ap.add_argument("--ref0-text", default=None)
    ap.add_argument("--ref0-codes", default=None)
    ap.add_argument("--ref1-wav", default=None)
    ap.add_argument("--ref1-text", default=None)
    ap.add_argument("--ref1-codes", default=None)
    ap.add_argument("--dict", default=str(DEFAULT_DICT_PATH))
    ap.add_argument("--bridge-url", default=DEFAULT_BRIDGE_URL)
    ap.add_argument("--start-level", type=int, choices=(0, 1), default=0)
    ap.add_argument("--smart-homographs", action="store_true", default=True)
    ap.add_argument("--no-smart-homographs", action="store_false", dest="smart_homographs")
    ap.add_argument("--max-takes", type=int, default=3)
    ap.add_argument("--per-thresh", type=float, default=0.0)
    ap.add_argument("--max-chars-per-chunk", type=int, default=320)
    ap.add_argument("--crossfade-ms", type=float, default=40.0)
    ap.add_argument("--asr-workers", type=int, default=6)
    ap.add_argument("--no-sort-mood", action="store_true")
    ap.add_argument("--skip-asr", action="store_true")
    ap.add_argument("--batch-endpoint", choices=("none", "auto", "microbatch", "batch"), default="none")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=960)
    ap.add_argument("--max-audio-frames", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-polish", action="store_true")
    ap.add_argument("--raw-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--json", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if not args.text:
        ap.error("Provide --text <thai_text> or --self-test (for batch JSON suites use saeng_episode_adapter.py or drama3_v3_cli.py).")
    txt = args.text if args.text.startswith("<|speaker:") else f"<|speaker:0|> {args.text}"
    beat = BeatItem(beat_id=args.beat_id, raw_text=txt, mood_hint=args.mood)
    router = ReferenceBankRouter.load(
        args.ref_bank,
        ref0_wav=args.ref0_wav, ref0_text=args.ref0_text, ref0_codes=args.ref0_codes,
        ref1_wav=args.ref1_wav, ref1_text=args.ref1_text, ref1_codes=args.ref1_codes,
    )
    cfg = OrchestratorConfig(
        engine=args.engine,
        server_url=args.server_url,
        model_id=args.model_id,
        out_dir=pathlib.Path(args.out_dir),
        dict_path=pathlib.Path(args.dict),
        bridge_url=args.bridge_url,
        start_level=args.start_level,
        smart_homographs=args.smart_homographs,
        max_takes=args.max_takes,
        per_thresh=args.per_thresh,
        max_chars_per_chunk=args.max_chars_per_chunk,
        crossfade_ms=args.crossfade_ms,
        asr_workers=args.asr_workers,
        sort_by_mood=not args.no_sort_mood,
        skip_asr=args.skip_asr,
        batch_endpoint=args.batch_endpoint,
        batch_size=args.batch_size,
        max_tokens=args.max_tokens,
        max_audio_frames=args.max_audio_frames,
        base_seed=args.seed,
        enable_polish=not args.no_polish,
        raw_only=args.raw_only,
        dry_run=args.dry_run,
    )
    summary = run_async_dub([beat], router=router, cfg=cfg)
    if args.json or args.dry_run:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        tm = summary["timings"]
        print(
            f"[async_orchestrator] DONE beats={summary['beat_count']} passed={summary['passed_count']} "
            f"wall={tm['wall_s']:.2f}s gpu={tm['gpu_s']:.2f}s saved={tm['asr_overlap_saved_s']:.2f}s "
            f"eff_rtf={tm['effective_rtf']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
