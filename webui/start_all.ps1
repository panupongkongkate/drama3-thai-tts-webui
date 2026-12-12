#!/usr/bin/env pwsh
<#
.SYNOPSIS
  Start the Drama-3 Thai TTS stack (engine + WebUI) with a mode that actually matches.

.DESCRIPTION
  The engine serves two different task endpoints and they are NOT interchangeable:
    --mode streaming  ->  POST /v1/tasks/stream  (SSE, first audio early, slower total)
    --mode offline    ->  POST /v1/tasks/run     (single JSON, ~25-30% faster total,
                                                   and the ONLY mode where
                                                   reuse_reference_prefill works)

  The WebUI calls whichever one matches DRAMA3_ENGINE_MODE. Starting the engine in one
  mode while the WebUI expects the other is what produces
  "fish_drama3 start_stream requires a streaming session" -> HTTP 500.

  Default mode is `offline`: on a GTX 1050 4 GB it turns ~46-50 s per 12 s utterance into
  ~33 s, because the reference-prefix prefill (12 s of reference audio) is reused instead
  of recomputed on every request.

.EXAMPLE
  ./webui/start_all.ps1                 # offline (fast path)
  ./webui/start_all.ps1 -Mode streaming # SSE path
#>
param(
  [ValidateSet("offline", "streaming")]
  [string]$Mode = "offline",
  [int]$EnginePort = 18781,
  [int]$WebuiPort = 8777,
  # Enable the disk prefill cache on cards with spare VRAM (see the note below). Off by default
  # because on a 4 GB card the release path is much slower than the default one.
  [switch]$ReleasePrefill
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$EngineExe = Join-Path $Root "bin\audiocpp_server.exe"
$Model = Join-Path $Root "drama3-thai-anygpu-4gb.gguf"
if (-not (Test-Path $Model)) { $Model = ".\drama3-thai-anygpu-4gb.gguf" }

# --- clean slate -------------------------------------------------------------
Get-Process audiocpp_server -ErrorAction SilentlyContinue | Stop-Process -Force
foreach ($p in Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
                 Where-Object { $_.CommandLine -like "*uvicorn*webui.server*" }) {
  Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
}
Start-Sleep 2

# --- engine ------------------------------------------------------------------
$engineArgs = @(
  "--no-ui", "--host", "127.0.0.1", "--port", "$EnginePort",
  "--model", $Model, "--family", "fish_drama3", "--model-id", "drama-3",
  "--task", "clon", "--mode", $Mode, "--backend", "cuda", "--threads", "4",
  "--session-option", "fish_drama3.perf_mode=cuda_perf",
  "--session-option", "fish_drama3.context_length=1536",
  "--session-option", "fish_drama3.max_batch_size=1",
  "--log", "--log-file", (Join-Path $Root "engine.log")
)

if ($Mode -eq "offline") {
  # The whole point: reuse the reference prefix + keep encoded refs on disk.
  $cacheRoot = Join-Path $Root ".prefill_cache"
  $engineArgs += @(
    "--session-option", "fish_drama3.reuse_reference_prefill=true",
    "--session-option", "fish_drama3.reuse_prefill=true",
    "--session-option", "fish_drama3.prefill_cache_dir=$cacheRoot",
    "--session-option", "fish_drama3.reference_cache_dir=$(Join-Path $Root '.ref_cache')",
    "--session-option", "fish_drama3.reference_cache_slots=8",
    "--session-option", "fish_drama3.codec_async_decode=true",
    "--session-option", "fish_drama3.codec_batch_frames=4"
  )

  if ($ReleasePrefill) {
    # Makes the engine persist the reference prefix and restore it on the next request.
    # Measured on RTX 3090 (24 GB): 8.88 s -> 5.35 s per 11.9 s utterance (prefill_reused_rows 380,
    # backbone_prefill_ms 0, cache 138 MB per reference under .prefill_cache\fish_drama3-prefill).
    # On a GTX 1050 4 GB the same flag made the first request 121 s (vs ~30 s baseline) — that card
    # already releases prefill by itself, so leave the flag off there.
    $engineArgs += @("--session-option", "fish_drama3.release_prefill_before_codec=true")
  }
}

$env:GGML_CUDA_GRAPHS_PRE_AMPERE = "1"
$engine = Start-Process -FilePath $EngineExe -ArgumentList $engineArgs -PassThru -WorkingDirectory $Root `
  -RedirectStandardOutput (Join-Path $Root "engine_run.out") `
  -RedirectStandardError (Join-Path $Root "engine_run.err")
"engine pid=$($engine.Id) mode=$Mode port=$EnginePort"

$deadline = (Get-Date).AddSeconds(180)
while ((Get-Date) -lt $deadline) {
  try {
    if ((Invoke-WebRequest -Uri "http://127.0.0.1:$EnginePort/health" -UseBasicParsing -TimeoutSec 3).StatusCode -eq 200) { break }
  } catch { Start-Sleep -Milliseconds 800 }
}
if ((Get-Date) -ge $deadline) { throw "engine did not become healthy in time (see engine_run.err)" }
"engine healthy"

# --- webui -------------------------------------------------------------------
$env:DRAMA3_ENGINE_MODE = $Mode      # this is what keeps server.py in sync with the engine
$env:PYTHONIOENCODING = "utf-8"
$webui = Start-Process -FilePath (Join-Path $Root ".venv\Scripts\python.exe") `
  -ArgumentList @("-m", "uvicorn", "webui.server:app", "--host", "127.0.0.1", "--port", "$WebuiPort", "--log-level", "warning") `
  -PassThru -WorkingDirectory $Root `
  -RedirectStandardOutput (Join-Path $Root "webui_run.out") `
  -RedirectStandardError (Join-Path $Root "webui_run.err")
"webui pid=$($webui.Id)  ->  http://127.0.0.1:$WebuiPort/"

$deadline = (Get-Date).AddSeconds(60)
$webuiUp = $false
while ((Get-Date) -lt $deadline) {
  try {
    if ((Invoke-WebRequest -Uri "http://127.0.0.1:$WebuiPort/api/health" -UseBasicParsing -TimeoutSec 3).StatusCode -eq 200) { $webuiUp = $true; break }
  } catch { Start-Sleep -Milliseconds 500 }
}
# Never print "ready" when uvicorn already died: a missing dependency (e.g. python-multipart)
# kills the app at import time and the port simply never opens.
if (-not $webuiUp) {
  $errFile = Join-Path $Root "webui_run.err"
  $tail = if (Test-Path $errFile) { (Get-Content $errFile -Tail 12) -join "`n" } else { "(no webui_run.err)" }
  throw "webui did not become healthy on port $WebuiPort. Last lines of ${errFile}:`n$tail"
}
"ready. Ctrl+C or ./webui/stop_all.ps1 to stop."
