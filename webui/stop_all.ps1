#!/usr/bin/env pwsh
# Stop the Drama-3 Thai stack (engine + WebUI) left behind by start_all.ps1.
$ErrorActionPreference = "Continue"
Get-Process audiocpp_server -ErrorAction SilentlyContinue | ForEach-Object { "stop engine pid=$($_.Id)"; Stop-Process -Id $_.Id -Force }
foreach ($p in Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
                 Where-Object { $_.CommandLine -like "*uvicorn*webui.server*" -or $_.CommandLine -like "*bench_tts*" }) {
  "stop pid=$($p.ProcessId)"
  Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
}
"stopped"
