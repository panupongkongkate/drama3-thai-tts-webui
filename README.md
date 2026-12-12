# Drama-3 Thai TTS WebUI (GTX 1050 4 GB) 🎙️

WebUI ภาษาไทย + โคลนเสียง สำหรับโมเดล Thai TTS **[SanookAi/drama-3-thai-anygpu](https://huggingface.co/SanookAi/drama-3-thai-anygpu)** (GGUF 3.05 GiB, ออกแบบให้อยู่ใน GPU 4 GB ได้) รันจริงบน **GeForce GTX 1050 4 GB / Windows 10**

![WebUI screenshot](docs/screenshot.png)

> ภาพจริงจากการกดปุ่ม «พากย์เสียง» 1 ครั้ง (ข้อความ ~90 ตัวอักษร → เสียง 7 วิ, ใช้เวลา ~20 วิ เมื่อ cache อุ่น)

## ฟีเจอร์

- พิมพ์ข้อความไทย → ได้ไฟล์ WAV (44.1 kHz mono) และเล่นในเบราว์เซอร์ทันที
- **โคลนเสียง** — อัปโหลด WAV 5–12 วิ + ข้อความตรงกับเสียง แล้วเลือกใช้เป็นเสียงอ้างอิง (ประวัติการพากย์เก็บในหน้าเดียว)
- เลือก «อารมณ์» (neutral / explain / suspense / warm-sad / action / urgent) และ `seed` เพื่อเรนเดอร์ซ้ำได้
- รองรับแท็กของโมเดล เช่น `<|speaker:0|>`, `[calmly]`, `<whisper>...</whisper>`
- REST API ง่าย ๆ (`/api/tts`) เรียกจากแอปอื่นได้

## ทำไม repo นี้ถึงมีอยู่

ตัวโมเดล/engine (`audiocpp_server.exe`) และ GGUF มาจาก HuggingFace — **repo นี้เก็บเฉพาะ “ชั้น WebUI” + patch ที่ทำให้เร็วขึ้น 34%** พร้อมบทเรียนจากของจริง (ดูหัวข้อ Gotchas) ไม่มีไฟล์โมเดล/ไบนารี/เสียงส่วนตัวอยู่ใน git

## ผลวัดจริง (ก่อน/หลัง)

ข้อความทดสอบเดียวกัน (118 ตัวอักษรไทย → เสียง 11.8–12.07 วิ) บน GTX 1050 4 GB:

| config | เวลาต่อ request | RTF |
| --- | --- | --- |
| streaming SSE (ค่าที่โมเดลให้มาแต่แรก) | 49.3 / 49.3 / 50.7 → **avg 49.8 วิ** | 4.15× realtime |
| offline + reference-prefill reuse (cache อุ่น) | 30.5 / 31.4 / 33.6 / 34.2 → **avg ~32 วิ** | **2.66–2.90×** |

แยกขั้นตอนที่หายไป (จาก `engine.log`):

| ขั้น | streaming | offline + reuse |
| --- | --- | --- |
| `drama3.backbone_prefill_ms` | 12,476–12,527 | **1,910 → 0** (`prefill_reused_rows 330–380`) |
| `drama3.codec_ms` | 6,739–6,799 | 5,497–5,672 |
| `session.wall_ms` | 45,165–46,184 | **30,080–33,697** |

## ถ้ารันบนการ์ดใหญ่ (วัดจริงบน RTX 3090 24 GB)

ข้อความเดิม 118 ตัวอักษร · เสียง 11.94 วิ · `--mode offline`:

| config | เวลาต่อ request | RTF |
| --- | --- | --- |
| ไม่มี `-ReleasePrefill` | 8.81 / 8.84 / 9.00 → **avg 8.88 วิ** (`prefill_reused_rows 0`, `backbone_prefill_ms ~4 วิ`) | 0.76× |
| **`start_all.ps1 -Mode offline -ReleasePrefill`** | **5.31 / 5.37 / 5.38 → avg 5.35 วิ** (`prefill_reused_rows 380`, `backbone_prefill_ms 0`) | **0.45×** |

⇒ บน 3090 ได้ **เร็วกว่า realtime ~2.2 เท่า** และเร็วกว่า GTX 1050 (30–34 วิ) ประมาณ **6 เท่า**; cache อยู่ที่ `.prefill_cache/fish_drama3-prefill/*.cache` (~138 MB ต่อ prompt prefix หนึ่งชุด)

> ⚠️ **อย่าเปิด `-ReleasePrefill` บนการ์ด 4 GB**: ทดสอบบน GTX 1050 แล้ว request แรกใช้ **121 วิ** (baseline ~30 วิ) — การ์ด VRAM น้อยปล่อย prefill เองอยู่แล้ว สวิตช์นี้จึงไม่ช่วยและทำให้ช้าลง

## เริ่มใช้งาน

### 1) เตรียมโมเดล + engine

```powershell
git lfs install
git clone https://huggingface.co/SanookAi/drama-3-thai-anygpu D:\repos\drama-3-thai-anygpu
cd D:\repos\drama-3-thai-anygpu
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

> `requirements.txt` รวม `fastapi`, `uvicorn[standard]`, `requests` และ **`python-multipart`** ไว้แล้ว — ตัวสุดท้ายจำเป็นสำหรับ endpoint อัปโหลดเสียง (`Form`/`File`); ถ้าขาด WebUI จะตายตั้งแต่ import และ **พอร์ต 8777 ไม่เปิด** (ดู Gotchas ข้อ 8)

### 2) วาง WebUI ทับ

```powershell
# จาก repo นี้
Copy-Item .\webui      D:\repos\drama-3-thai-anygpu\ -Recurse -Force
Copy-Item .\v2         D:\repos\drama-3-thai-anygpu\ -Recurse -Force
Copy-Item .\scripts\async_orchestrator.py D:\repos\drama-3-thai-anygpu\scripts\ -Force
```

> `v2/` คือ Thai front-end ที่ `async_orchestrator.py` import (`V2_DIR = <repo>/v2`) — เนื้อหาเดียวกับ `scripts/v2_core/` ของ upstream

### 3) เปิดทั้ง stack

```powershell
.\webui\start_all.ps1              # default: -Mode offline (โหมดเร็ว)
# หรือ
.\webui\start_all.ps1 -Mode streaming
```

เปิด <http://127.0.0.1:8777/> · ปิดด้วย `.\webui\stop_all.ps1`

## API

| Method | Path | หน้าที่ |
| --- | --- | --- |
| `GET` | `/api/health` | สถานะ engine (proxy `/health` ของ engine) |
| `POST` | `/api/tts` | `{text, voice?, mood?, seed?, max_tokens?}` → `{ok, file, url, wall_s}` |
| `GET` | `/api/voices` | รายการเสียงที่บันทึกไว้ |
| `POST` | `/api/voices` | multipart: `name`, `transcript`, `file` (WAV) |
| `DELETE` | `/api/voices/{name}` | ลบเสียง |
| `GET` | `/api/out/{file}.wav` | ไฟล์เสียงที่สร้างแล้ว |

## Gotchas (อ่านก่อนแก้)

1. **endpoint ผูกกับโหมดของ engine — ต้นตอ HTTP 500 ที่ดูเหมือนสุ่ม**
   | endpoint | โหมด | reuse ได้ |
   | --- | --- | --- |
   | `POST /v1/tasks/stream` (SSE) | `--mode streaming` เท่านั้น | ❌ |
   | `POST /v1/tasks/run` (JSON) | `offline` หรือ `streaming` | ✅ เฉพาะ `offline` |

   ถ้า engine เป็น `offline` แต่ WebUI ยิง stream จะได้:
   ```
   fish_drama3 start_stream requires a streaming session
   ```
   และ **`engine.log` จะไม่มี error นี้** (เป็น exception ฝั่ง Python) — `start_all.ps1` จึงตั้ง `DRAMA3_ENGINE_MODE` ให้ `server.py` รู้ว่าต้องเดินเส้นไหน

2. **`reuse_reference_prefill` ไม่ทำงานใน streaming session** — trace ยังเป็น `prefill_reused_rows 0` ถึงจะส่ง option ไปแล้ว

3. **อย่าปิด `codec_async_decode` / ลด `codec_batch_frames`** — default คือ `true` / `4` ซึ่งดีกว่า (`false` / `2` ทำให้ช้าลง)

4. **`dynamic_topk_ratio` (เช่น 0.05) ไม่ช่วย** — วัดแล้ว avg แย่ลง (46.2 → 56–59 วิ) และ cold run ขึ้นไป 72–81 วิ

5. **ต่อให้ error 500 จะดูดี** — `requests` + `raise_for_status()` ทิ้ง body ที่บอกสาเหตุ ให้พิมพ์ `r.text` ด้วย (`webui/bench_tts.py` ทำแล้ว)

6. **โคลนเสียงต้องมี transcript จริง** (ASR ถอดจากไฟล์เดียวกัน) — ใส่ placeholder แล้วเสียงเพี้ยน; อัปโหลด WAV ผ่าน multipart ได้ แต่ถ้าไฟล์เสียจะได้ `invalid WAV RIFF header`

7. **รอบแรกหลังล้าง cache จะช้า ~46 วิ** (สร้าง `.ref_cache` / `.prefill_cache`) หลังจากนั้นเข้าที่ ~30–34 วิ

8. **ติดตั้งไม่ครบ = WebUI ตายเงียบ ๆ** — ถ้าขาด `python-multipart` จะได้
   ```
   RuntimeError: Form data requires "python-multipart" to be installed.
   ```
   ใน `webui_run.err` แล้ว uvicorn ออกทันที (พอร์ต 8777 ไม่เปิด) — `start_all.ps1` เวอร์ชันนี้จะ `throw` พร้อมท้าย log แทนการพิมพ์ `ready` ทั้งที่ WebUI ไม่ขึ้น

9. **`release_prefill_before_codec=true` คือสวิตช์ที่ทำให้ disk prefill cache ทำงาน (`-ReleasePrefill`)** — ถ้าไม่ส่ง option นี้ engine จะ **ไม่เขียน** `.prefill_cache` เลย (`prefill_reused_rows 0`, `backbone_prefill_ms` ~4 วิ บน 3090) แม้ส่ง `reuse_prefill` / `reuse_reference_prefill` ไปแล้ว
   ```powershell
   .\webui\start_all.ps1 -Mode offline -ReleasePrefill   # การ์ด VRAM ใหญ่ (≥8 GB)
   Select-String -Path engine.log -Pattern "prefill_reused_rows|backbone_prefill_ms" | Select-Object -Last 4
   # ต้องเห็น prefill_reused_rows 380 และ backbone_prefill_ms 0
   ```
   cache อยู่ที่ `.prefill_cache\fish_drama3-prefill\*.cache` (~138 MB ต่อ reference หนึ่งชุด) — ลบทิ้งได้ถ้าเสียงอ้างอิงเปลี่ยน
   **บนการ์ด 4 GB ห้ามเปิด**: วัดแล้ว request แรกช้า 121 วิ (baseline ~30 วิ) เพราะการ์ดเล็กปล่อย prefill เองอยู่แล้ว

## โครงสร้างไฟล์

```
webui/
  server.py          FastAPI: /api/tts, /api/voices, /api/health
  static/index.html  UI ไทย (ไม่มี build step)
  start_all.ps1      เปิด engine + webui พร้อมกัน และบังคับให้ mode ตรงกัน
  stop_all.ps1       ปิดทุกอย่าง (engine, uvicorn, bench ค้าง)
  bench_tts.py       วัดความเร็ว N รอบ (พิมพ์ error body เมื่อพัง)
  test_webui.py      ชุดทดสอบ API
scripts/
  async_orchestrator.py  patch: offline path (`_synthesize_offline`) + fallback กัน 500
  auto_gpu.py, drama3_v3_cli.py, warm_daemon.py  (ของ upstream)
v2/                  Thai front-end (thai_frontend, pronunciation_dict, ...)
docs/screenshot.png  ภาพจริงจาก WebUI
```

## ข้อจำกัด

- RTF ~2.7 บน GTX 1050 (ไม่ใช่ realtime) — คอขวดคือ `backbone_step` ~22 วิ / 256 frames; ลดด้วย `max_tokens`, ข้อความสั้นลง หรือลด `active_residual_codebooks` (แลกคุณภาพ)
- VRAM ใช้ ~3.35 / 4.1 GB → ปิดแอปที่ใช้ GPU อื่นก่อนรัน
- โหมด streaming (ข้อ 1) ให้เสียงแรกเร็วกว่า แต่เวลารวมช้ากว่า

## เครดิต/สัญญาอนุญาต

- โมเดล + engine: **SanookAi/drama-3-thai-anygpu** (derivative ของ Fish Audio Drama 3) — ดู [`LICENSE`](LICENSE), [`LICENSE-AUDIOCPP-APACHE2`](LICENSE-AUDIOCPP-APACHE2), [`NOTICE.md`](NOTICE.md), [`docs/ATTRIBUTION.md`](docs/ATTRIBUTION.md)
- ชั้น WebUI ใน repo นี้เป็นงานทดลองบนเครื่องผู้พัฒนา (12 ธ.ค. 2026) — ปรับ/ใช้ต่อได้ตามสัญญาอนุญาตของ upstream
- ไม่มีไฟล์เสียง/ข้อมูลส่วนตัวใน repo (`.gitignore` กัน `webui/voices/`, `webui/out/`, `*.wav`, model/binaries, secrets ไว้ทั้งหมด)
