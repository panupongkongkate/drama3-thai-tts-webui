#!/usr/bin/env python3
"""Drama-3 Thai WebUI — FastAPI wrapper around the audio.cpp V4 engine.

Endpoints:
  GET  /api/health          -> engine health + VRAM info
  POST /api/tts             -> synthesize text -> WAV file (returns URL)
  GET  /api/voices          -> list saved voice references
  POST /api/voices          -> save a voice reference (upload wav + transcript)
  DELETE /api/voices/{name} -> delete a voice reference
  GET  /api/out/{filename} -> serve generated WAV
"""
from __future__ import annotations

import io
import json
import os
import pathlib
import re
import sys
import time
import uuid

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

SCRIPTS = pathlib.Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

import async_orchestrator as ao  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "webui" / "out"
VOICES_DIR = ROOT / "webui" / "voices"
OUT_DIR.mkdir(parents=True, exist_ok=True)
VOICES_DIR.mkdir(parents=True, exist_ok=True)

ENGINE_URL = "http://127.0.0.1:18781"
MODEL_ID = "drama-3"
# The engine must be launched with --mode offline for this to be used; start_all.ps1 sets both.
# Offline + reuse_reference_prefill is ~25-30% faster on a 4 GB GPU than SSE streaming.
ENGINE_OFFLINE = os.environ.get("DRAMA3_ENGINE_MODE", "").strip().lower() == "offline"
DICT_PATH = ROOT / "v2" / "pronunciation_dict.json"
DEFAULT_REF_WAV = ROOT / "webui" / "voices" / "default_ref.wav"
DEFAULT_REF_TEXT = "สวัสดีครับ"

app = FastAPI(title="Drama-3 Thai WebUI")


def _ensure_default_ref() -> None:
    """Create a speech-like placeholder reference WAV so the engine always has a conditioning ref."""
    if DEFAULT_REF_WAV.is_file():
        return
    DEFAULT_REF_WAV.parent.mkdir(parents=True, exist_ok=True)
    sr = 24000
    t = np.linspace(0, 0.5, int(sr * 0.5), endpoint=False)
    y = 0.3 * np.sin(2 * np.pi * 150 * t) + 0.2 * np.sin(2 * np.pi * 300 * t) + 0.1 * np.sin(2 * np.pi * 600 * t)
    y *= (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t))
    sf.write(str(DEFAULT_REF_WAV), y.astype(np.float32), sr, subtype="PCM_16")


_ensure_default_ref()


class TTSRequest(BaseModel):
    text: str
    voice: str = "default"
    mood: str = "neutral"
    seed: int = 42
    max_tokens: int = 960
    temperature: float | None = None


def _load_voice(name: str) -> ao.RefEntry | None:
    """Load a saved voice reference from voices/<name>/."""
    vdir = VOICES_DIR / name
    meta = vdir / "meta.json"
    if not meta.is_file():
        return None
    data = json.loads(meta.read_text(encoding="utf-8"))
    transcript = str(data.get("transcript") or "").strip()
    wav = vdir / "ref.wav"
    if not wav.is_file() or not transcript:
        return None
    return ao.RefEntry(slot=name, speaker="narrator", transcript=transcript, audio_path=str(wav))


def _list_voices() -> list[dict]:
    out = []
    for vdir in sorted(VOICES_DIR.iterdir()):
        meta = vdir / "meta.json"
        if vdir.is_dir() and meta.is_file():
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
                out.append({"name": vdir.name, "transcript": data.get("transcript", "")[:120]})
            except Exception:
                out.append({"name": vdir.name, "transcript": ""})
    return out


@app.get("/api/health")
def health():
    import urllib.request
    try:
        with urllib.request.urlopen(f"{ENGINE_URL}/health", timeout=5) as r:
            data = json.loads(r.read().decode())
        return {"ok": True, "engine": data}
    except Exception as e:
        return JSONResponse({"ok": False, "error": str(e)}, status_code=503)


@app.get("/api/voices")
def voices():
    return {"voices": _list_voices()}


@app.post("/api/voices")
async def save_voice(name: str = Form(...), transcript: str = Form(...), file: UploadFile = File(...)):
    name = re.sub(r"[^A-Za-z0-9_-]", "_", name.strip())
    if not name:
        raise HTTPException(400, "invalid name")
    vdir = VOICES_DIR / name
    vdir.mkdir(parents=True, exist_ok=True)
    raw = await file.read()
    (vdir / "ref.wav").write_bytes(raw)
    (vdir / "meta.json").write_text(
        json.dumps({"transcript": transcript.strip(), "created": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False),
        encoding="utf-8",
    )
    return {"ok": True, "name": name}


@app.delete("/api/voices/{name}")
def delete_voice(name: str):
    vdir = VOICES_DIR / name
    if not vdir.is_dir():
        raise HTTPException(404, "not found")
    import shutil
    shutil.rmtree(vdir)
    return {"ok": True}


@app.post("/api/tts")
def tts(req: TTSRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(400, "empty text")

    ref = _load_voice(req.voice) if req.voice != "default" else None
    if req.voice != "default" and ref is None:
        raise HTTPException(404, f"voice '{req.voice}' not found")

    # Build router: if a voice ref exists use it for all moods, else use default placeholder ref
    slots: dict[str, ao.RefEntry] = {}
    if ref is None:
        ref = ao.RefEntry(
            slot="default", speaker="narrator",
            transcript=DEFAULT_REF_TEXT, audio_path=str(DEFAULT_REF_WAV),
        )
    for mood in ("neutral", "explain_crisp", "suspense_low", "warm_sad", "action_fast", "urgent_peak"):
        slots[mood] = ref

    router = ao.ReferenceBankRouter(slots)
    gl = ao.tf.load_pronunciation_dict(DICT_PATH)

    beat = ao.BeatItem(beat_id="webui", raw_text=text, mood_hint=req.mood)
    cfg = ao.OrchestratorConfig(
        engine="audiocpp",
        server_url=ENGINE_URL,
        model_id=MODEL_ID,
        out_dir=OUT_DIR,
        dict_path=DICT_PATH,
        raw_only=True,
        skip_asr=True,
        max_takes=1,
        base_seed=req.seed,
        max_tokens=req.max_tokens,
        offline=ENGINE_OFFLINE,
    )
    if req.temperature is not None:
        cfg.temp_calm = cfg.temp_action = cfg.temp_urgent = req.temperature

    t0 = time.perf_counter()
    try:
        summary = ao.run_async_dub([beat], router=router, cfg=cfg, glossary=gl)
    except Exception as e:
        raise HTTPException(500, f"synthesis failed: {e}")

    results = summary.get("results") or []
    if not results:
        raise HTTPException(500, "no results from engine")

    audio_path = results[0].get("out_wav")
    if not audio_path or not pathlib.Path(audio_path).is_file():
        raise HTTPException(500, "no WAV produced")
    audio_path = pathlib.Path(audio_path)

    # Copy to a stable name for serving
    fname = f"tts_{uuid.uuid4().hex[:12]}.wav"
    dest = OUT_DIR / fname
    dest.write_bytes(audio_path.read_bytes())

    wall = time.perf_counter() - t0
    return {
        "ok": True,
        "file": fname,
        "url": f"/api/out/{fname}",
        "wall_s": round(wall, 2),
        "text": text,
    }


@app.get("/api/out/{filename}")
def serve_out(filename: str):
    p = OUT_DIR / filename
    if not p.is_file() or not filename.endswith(".wav"):
        raise HTTPException(404, "not found")
    return FileResponse(str(p), media_type="audio/wav")


app.mount("/", StaticFiles(directory=str(pathlib.Path(__file__).parent / "static"), html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8777, log_level="warning")
