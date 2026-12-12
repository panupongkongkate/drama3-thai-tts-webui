#!/usr/bin/env python3
"""Persistent Warm Daemon Supervisor for Drama-3 Thai V3 (`audio.cpp` & `Orbiq`).

Keeps either `audiocpp_server` (streaming SSE + optional Tier-2 `--parallel-jobs`,
persistent `--reference-cache-dir`, `--prefill-cache-dir`, and `--idle-unload-ms`)
or `orbiq-server` (`--tier`, `--vram-budget-mb`, `--uva-zero-copy`, `--dac-chunk`)
warm across CLI invocations so repeated runs pay **0.0 s model load latency**.

State file (atomic write): `v3/run/daemon_state.json`
Subcommands:
  - `start`  : launch a detached warm server & wait for `GET /health == 200`
  - `status` : inspect PID liveness + live HTTP health + matching plan metadata
  - `stop`   : gracefully stop ONLY the exact tracked PID and mark/clear state
  - `ensure` : reuse running matching server (`reused=True, load_s=0.0`), or
               restart on config mismatch / start fresh if stopped or stale

Supports `--auto-gpu` (via `v3/auto_gpu.py`), `--dry-run` (zero GPU/process launch),
`--json`, and `--self-test` (100% CPU-only using an ephemeral Python stdlib HTTP server).
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import pathlib
import platform
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

V3_DIR = pathlib.Path(__file__).resolve().parent
WORK_ROOT = V3_DIR.parent
V2_DIR = WORK_ROOT / "v2"
DEFAULT_TMP_DIR = V3_DIR / "tmp"
DEFAULT_RUN_DIR = V3_DIR / "run"
DEFAULT_STATE_FILE = DEFAULT_RUN_DIR / "daemon_state.json"
DEFAULT_LOG_DIR = DEFAULT_RUN_DIR / "logs"
DEFAULT_REF_CACHE_DIR = V2_DIR / "cache" / "refs"
DEFAULT_PREFILL_CACHE_DIR = V3_DIR / "cache" / "prefill"

os.environ.setdefault("TEMP", str(DEFAULT_TMP_DIR))
os.environ.setdefault("TMP", str(DEFAULT_TMP_DIR))
os.environ.setdefault("PYTHAINLP_DATA_DIR", str(WORK_ROOT / "cache" / "pythainlp"))

if str(V3_DIR) not in sys.path:
    sys.path.insert(0, str(V3_DIR))

import auto_gpu as ag  # noqa: E402

try:
    import psutil  # type: ignore
except Exception:
    psutil = None  # type: ignore

STATE_SCHEMA_VERSION = 1


# --------------------------------------------------------------------------- #
# Dataclasses & Executable Discovery
# --------------------------------------------------------------------------- #
@dataclass
class DaemonConfig:
    engine: str = "audiocpp"  # "audiocpp" | "orbiq"
    host: str = "127.0.0.1"
    port: int = 18781
    model_key: str = "c6b_v2"
    model_path: str = ""
    model_id: str = "drama-3"
    backend: str = "cuda"
    device_index: int = 0
    threads: int = 8
    exe_path: str = ""
    # audio.cpp server options
    parallel_jobs: bool = False
    busy_timeout_ms: int = 600000
    idle_unload_ms: int = 0
    min_free_memory_mb: int = 0
    reference_cache_dir: str = str(DEFAULT_REF_CACHE_DIR)
    reference_cache_slots: int = 16
    prefill_cache_dir: str | None = None
    reuse_reference_prefill: bool = True
    codec_backend: str = "same"
    codec_batch_frames: int = 4
    codec_async_decode: bool = True
    perf_mode: str = "cuda_perf"
    context_length: int = 1536
    backbone_prefill_cache_mb: int = 64
    tower_prefill_cache_mb: int = 0
    moe_cpu_expert_layers: int = 0
    moe_disk_experts: bool = False
    moe_pin_experts: bool = True
    moe_expert_cache_size: int = 0
    # Orbiq server options (live RTX 3070 Ti verified #38: --uva-zero-copy ON + --dac-chunk 0 auto)
    orbiq_tier: str = "h"
    orbiq_quant: str | None = None
    orbiq_vram_budget_mb: int = 5800
    orbiq_uva_zero_copy: bool = True
    orbiq_dac_chunk: int = 0
    orbiq_no_prefix_cache: bool = False
    orbiq_no_cuda_graph: bool = False
    # Runtime supervision
    startup_timeout_s: float = 480.0
    state_file: str = str(DEFAULT_STATE_FILE)
    log_dir: str = str(DEFAULT_LOG_DIR)
    tmp_dir: str = str(DEFAULT_TMP_DIR)
    plan_dict: dict[str, Any] | None = None
    extra_args: list[str] = field(default_factory=list)

    def fingerprint(self) -> str:
        """Deterministic SHA-256 fingerprint of model + launch semantics (ignoring port/log paths)."""
        canonical: dict[str, Any] = {
            "engine": self.engine,
            "model_key": self.model_key,
            "model_path": str(pathlib.Path(self.model_path).resolve()).lower() if self.model_path else "",
            "model_id": self.model_id,
            "backend": self.backend,
            "device_index": int(self.device_index),
            "exe_path": str(pathlib.Path(self.exe_path).resolve()).lower() if self.exe_path else "",
        }
        if self.engine == "audiocpp":
            canonical.update({
                "parallel_jobs": bool(self.parallel_jobs),
                "idle_unload_ms": int(self.idle_unload_ms),
                "min_free_memory_mb": int(self.min_free_memory_mb),
                "reference_cache_dir": posix_path(self.reference_cache_dir) if self.reference_cache_dir else "",
                "reference_cache_slots": int(self.reference_cache_slots),
                "prefill_cache_dir": posix_path(self.prefill_cache_dir) if self.prefill_cache_dir else "",
                "reuse_reference_prefill": bool(self.reuse_reference_prefill),
                "codec_backend": self.codec_backend,
                "codec_batch_frames": int(self.codec_batch_frames),
                "codec_async_decode": bool(self.codec_async_decode),
                "perf_mode": self.perf_mode,
                "context_length": int(self.context_length),
                "moe_cpu_expert_layers": int(self.moe_cpu_expert_layers),
                "moe_disk_experts": bool(self.moe_disk_experts),
                "moe_pin_experts": bool(self.moe_pin_experts) if self.moe_disk_experts else False,
                "moe_expert_cache_size": int(self.moe_expert_cache_size) if self.moe_disk_experts else 0,
            })
        else:
            canonical.update({
                "orbiq_tier": self.orbiq_tier,
                "orbiq_quant": self.orbiq_quant or "",
                "orbiq_vram_budget_mb": int(self.orbiq_vram_budget_mb),
                "orbiq_uva_zero_copy": bool(self.orbiq_uva_zero_copy),
                "orbiq_dac_chunk": int(self.orbiq_dac_chunk),
                "orbiq_no_prefix_cache": bool(self.orbiq_no_prefix_cache),
                "orbiq_no_cuda_graph": bool(self.orbiq_no_cuda_graph),
            })
        if self.extra_args:
            canonical["extra_args"] = list(self.extra_args)
        raw = json.dumps(canonical, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]


VALID_AUDIOCPP_PERF_MODES = ("off", "cuda_perf")


def sanitize_perf_mode(perf_mode: str | None, backend: str) -> str:
    """Return a valid `audio.cpp v0.9.7` `fish_drama3.perf_mode` (`'off'` | `'cuda_perf'`)."""
    pm = (perf_mode or "").strip().lower()
    if (backend or "").strip().lower() == "cuda":
        return "cuda_perf" if pm in ("cuda_perf", "") else ("off" if pm == "off" else "cuda_perf")
    return "off"


def query_pid_gpu_vram_mib(pid: int | None, stored_plan: dict[str, Any] | None = None) -> int:
    """Estimate GPU VRAM (MiB) held by our own tracked daemon PID (read-only NVML / plan fallback)."""
    if pid and pid > 0 and shutil.which("nvidia-smi"):
        try:
            r = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,used_gpu_memory",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=4,
            )
            if r.returncode == 0:
                total = 0
                for line in r.stdout.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == int(pid):
                        val = ag._safe_int(parts[1])
                        if val and val > 0:
                            total += val
                if total > 0:
                    return total
        except Exception:
            pass
    if isinstance(stored_plan, dict):
        est = stored_plan.get("estimated_peak_vram_mib")
        if isinstance(est, (int, float)) and est > 0:
            return int(round(est))
    return 0


def posix_path(p: str | pathlib.Path) -> str:
    return str(pathlib.Path(p).expanduser().resolve()).replace("\\", "/")


def is_windows() -> bool:
    return platform.system().lower().startswith("win")


def resolve_audiocpp_server_exe(override: str | pathlib.Path | None = None) -> pathlib.Path:
    if override:
        return pathlib.Path(override).expanduser().resolve()
    name = "audiocpp_server.exe" if is_windows() else "audiocpp_server"
    # Prefer custom Tier 2/3 compiled binary in v3/bin/ when present
    for cand in (
        V3_DIR / "bin" / name,
        WORK_ROOT / "audiocpp" / "bin" / name,
    ):
        if cand.is_file():
            return cand.resolve()
    found = shutil.which(name)
    if found:
        return pathlib.Path(found).resolve()
    return (WORK_ROOT / "audiocpp" / "bin" / name).resolve()


def resolve_orbiq_server_exe(override: str | pathlib.Path | None = None) -> pathlib.Path:
    if override:
        return pathlib.Path(override).expanduser().resolve()
    name = "orbiq-server.exe" if is_windows() else "orbiq-server"
    roots = (V3_DIR / "bin", V3_DIR / "orbiq" / "bin", V2_DIR / "orbiq" / "bin")
    for r in roots:
        for cand in (r / name, r / "bin" / name):
            if cand.is_file():
                return cand.resolve()
        if r.is_dir():
            for pat in (f"*/{name}", f"*/bin/{name}"):
                hits = sorted(r.glob(pat))
                if hits:
                    return hits[0].resolve()
    found = shutil.which(name)
    if found:
        return pathlib.Path(found).resolve()
    return (V2_DIR / "orbiq" / "bin" / "bin" / name).resolve()


def find_free_port(host: str = "127.0.0.1", preferred: int = 18781) -> int:
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, int(port)))
                return int(s.getsockname()[1])
            except OSError:
                continue
    raise RuntimeError(f"No free TCP port available on {host}")


def build_subprocess_env(exe_path: pathlib.Path, tmp_dir: pathlib.Path) -> dict[str, str]:
    env = os.environ.copy()
    bin_dir = str(exe_path.resolve().parent)
    env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env["TEMP"] = str(tmp_dir.resolve())
    env["TMP"] = str(tmp_dir.resolve())
    env["PYTHAINLP_DATA_DIR"] = str((WORK_ROOT / "cache" / "pythainlp").resolve())
    env["PYTHONUTF8"] = "1"
    return env


def config_from_gpu_plan(
    plan: ag.GpuPlan,
    *,
    host: str = "127.0.0.1",
    port: int | None = None,
    model_id: str | None = None,
    exe_path: str | None = None,
    parallel_jobs: bool | None = None,
    idle_unload_ms: int = 0,
    min_free_memory_mb: int = 0,
    reference_cache_dir: str | None = None,
    prefill_cache_dir: str | None = None,
    state_file: str = str(DEFAULT_STATE_FILE),
    log_dir: str = str(DEFAULT_LOG_DIR),
    tmp_dir: str = str(DEFAULT_TMP_DIR),
    startup_timeout_s: float = 480.0,
) -> DaemonConfig:
    """Create a ready-to-launch `DaemonConfig` directly from an `auto_gpu.GpuPlan`."""
    eng = plan.engine
    resolved_exe = (
        pathlib.Path(exe_path).expanduser().resolve()
        if exe_path
        else (
            pathlib.Path(plan.server_exe).resolve()
            if (plan.server_exe and pathlib.Path(plan.server_exe).is_file())
            else (resolve_audiocpp_server_exe() if eng == "audiocpp" else resolve_orbiq_server_exe())
        )
    )
    default_port = 18781 if eng == "audiocpp" else 18820
    pj = bool(parallel_jobs) if parallel_jobs is not None else (eng == "audiocpp" and plan.recommended_batch_size > 1)
    ref_dir = reference_cache_dir or str(DEFAULT_REF_CACHE_DIR)
    return DaemonConfig(
        engine=eng,
        host=host,
        port=default_port if port is None else int(port),
        model_key=plan.model_key,
        model_path=plan.model_path or "",
        model_id=model_id or ("drama-3" if eng == "audiocpp" else "drama-3-oq2m"),
        backend=plan.backend,
        device_index=max(0, int(plan.device_index)),
        threads=int(plan.threads),
        exe_path=str(resolved_exe),
        parallel_jobs=pj,
        idle_unload_ms=max(0, int(idle_unload_ms)),
        min_free_memory_mb=max(0, int(min_free_memory_mb)),
        reference_cache_dir=ref_dir,
        prefill_cache_dir=prefill_cache_dir,
        reuse_reference_prefill=bool(prefill_cache_dir or plan.reuse_reference_prefill),
        codec_backend=plan.codec_backend,
        codec_batch_frames=int(plan.codec_batch_frames),
        codec_async_decode=bool(plan.codec_async_decode),
        perf_mode=plan.perf_mode,
        context_length=int(plan.context_length),
        backbone_prefill_cache_mb=int(plan.backbone_prefill_cache_mb),
        moe_cpu_expert_layers=int(plan.moe_cpu_expert_layers),
        moe_disk_experts=bool(plan.moe_disk_experts),
        moe_pin_experts=bool(plan.moe_pin_experts),
        moe_expert_cache_size=int(plan.moe_expert_cache_size),
        orbiq_tier=plan.orbiq_tier or "h",
        orbiq_quant="OQ2_M" if plan.model_key == "orbiq_oq2m" else None,
        orbiq_vram_budget_mb=int(plan.orbiq_vram_budget_mb),
        orbiq_uva_zero_copy=bool(plan.orbiq_uva_zero_copy),
        orbiq_dac_chunk=int(plan.orbiq_dac_chunk),
        startup_timeout_s=float(startup_timeout_s),
        state_file=state_file,
        log_dir=log_dir,
        tmp_dir=tmp_dir,
        plan_dict=plan.to_dict(),
    )


def build_launch_command(
    cfg: DaemonConfig,
    *,
    port: int,
    server_log_path: pathlib.Path,
    create_dirs: bool = True,
) -> list[str]:
    """Construct exact CLI argv for `audiocpp_server` or `orbiq-server`."""
    exe = pathlib.Path(cfg.exe_path) if cfg.exe_path else (
        resolve_audiocpp_server_exe() if cfg.engine == "audiocpp" else resolve_orbiq_server_exe()
    )
    if cfg.engine == "audiocpp":
        if create_dirs and cfg.reference_cache_dir:
            pathlib.Path(cfg.reference_cache_dir).mkdir(parents=True, exist_ok=True)
        if create_dirs and cfg.prefill_cache_dir:
            pathlib.Path(cfg.prefill_cache_dir).mkdir(parents=True, exist_ok=True)
        cmd = [
            str(exe),
            "--no-ui",
            "--host", str(cfg.host),
            "--port", str(int(port)),
            "--model", str(pathlib.Path(cfg.model_path).resolve()) if cfg.model_path else "",
            "--family", "fish_drama3",
            "--model-id", str(cfg.model_id),
            "--task", "clon",
            "--mode", "streaming",
            "--backend", str(cfg.backend),
            "--threads", str(int(cfg.threads)),
            "--busy-timeout-ms", str(int(cfg.busy_timeout_ms)),
            "--log-file", str(server_log_path),
        ]
        if cfg.backend != "cpu" and cfg.device_index > 0:
            cmd.extend(["--device", str(int(cfg.device_index))])
        if cfg.parallel_jobs:
            cmd.append("--parallel-jobs")
        if cfg.idle_unload_ms > 0:
            cmd.extend(["--idle-unload-ms", str(int(cfg.idle_unload_ms))])
        if cfg.min_free_memory_mb > 0:
            cmd.extend(["--min-free-memory-mb", str(int(cfg.min_free_memory_mb))])

        safe_perf = sanitize_perf_mode(cfg.perf_mode, cfg.backend)
        sess_opts: list[tuple[str, str]] = [
            ("fish_drama3.codec_backend", str(cfg.codec_backend)),
            ("fish_drama3.codec_batch_frames", str(int(cfg.codec_batch_frames))),
            ("fish_drama3.codec_async_decode", "true" if cfg.codec_async_decode else "false"),
            ("fish_drama3.perf_mode", safe_perf),
            ("fish_drama3.context_length", str(int(cfg.context_length))),
            ("fish_drama3.backbone_prefill_cache_mb", str(int(cfg.backbone_prefill_cache_mb))),
            ("fish_drama3.tower_prefill_cache_mb", str(int(cfg.tower_prefill_cache_mb))),
            ("fish_drama3.reference_cache_dir", posix_path(cfg.reference_cache_dir)),
            ("fish_drama3.reference_cache_slots", str(int(cfg.reference_cache_slots))),
            (
                "fish_drama3.reuse_reference_prefill",
                "true" if (cfg.reuse_reference_prefill or cfg.prefill_cache_dir) else "false",
            ),
            ("fish_drama3.profile_first_audio", "true"),
            ("moe_cpu_expert_layers", str(int(cfg.moe_cpu_expert_layers))),
            ("moe_disk_experts", "true" if cfg.moe_disk_experts else "false"),
        ]
        if cfg.moe_disk_experts:
            sess_opts.extend([
                ("moe_pin_experts", "true" if cfg.moe_pin_experts else "false"),
                ("moe_expert_cache_size", str(int(cfg.moe_expert_cache_size))),
            ])
        if cfg.prefill_cache_dir:
            sess_opts.append(("fish_drama3.prefill_cache_dir", posix_path(cfg.prefill_cache_dir)))
        for k, v in sess_opts:
            cmd.extend(["--session-option", f"{k}={v}"])
        cmd.extend(cfg.extra_args)
        return cmd

    if cfg.engine == "orbiq":
        cmd = [
            str(exe),
            "--model", str(pathlib.Path(cfg.model_path).resolve()) if cfg.model_path else "",
            "--host", str(cfg.host),
            "--port", str(int(port)),
            "--model-id", str(cfg.model_id),
            "--tier", str(cfg.orbiq_tier),
            "--cuda-device", str(max(0, int(cfg.device_index))),
        ]
        if cfg.orbiq_quant:
            cmd.extend(["--quant", str(cfg.orbiq_quant)])
        if cfg.orbiq_vram_budget_mb > 0:
            cmd.extend(["--vram-budget-mb", str(int(cfg.orbiq_vram_budget_mb))])
        if cfg.orbiq_dac_chunk >= 0:
            cmd.extend(["--dac-chunk", str(int(cfg.orbiq_dac_chunk))])
        if cfg.orbiq_uva_zero_copy:
            cmd.append("--uva-zero-copy")
        if cfg.orbiq_no_prefix_cache:
            cmd.append("--no-prefix-cache")
        if cfg.orbiq_no_cuda_graph:
            cmd.append("--no-cuda-graph")
        cmd.extend(cfg.extra_args)
        return cmd

    raise ValueError(f"Unsupported engine: {cfg.engine!r}")


# --------------------------------------------------------------------------- #
# Atomic State File & Process Liveness Helpers
# --------------------------------------------------------------------------- #
def read_state(state_file: pathlib.Path) -> dict[str, Any] | None:
    if not state_file.is_file():
        return None
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def write_state_atomic(state_file: pathlib.Path, data: dict[str, Any]) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_file.with_suffix(f".{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(str(tmp_path), str(state_file))


def clear_state(state_file: pathlib.Path) -> None:
    try:
        if state_file.exists():
            state_file.unlink()
    except OSError:
        pass


def is_pid_alive(pid: int | None, expected_exe_hint: str | None = None) -> bool:
    if not pid or pid <= 0:
        return False
    if psutil is not None:
        try:
            proc = psutil.Process(int(pid))
            if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
                return False
            if expected_exe_hint:
                hint = pathlib.Path(expected_exe_hint).stem.lower()
                pname = (proc.name() or "").lower()
                if hint and hint not in pname and "python" not in pname:
                    return False
            return True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return False
        except Exception:
            pass

    if is_windows():
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))  # type: ignore[attr-defined]
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            if ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):  # type: ignore[attr-defined]
                return code.value == STILL_ACTIVE
            return False
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)  # type: ignore[attr-defined]

    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def probe_http_health(base_url: str, timeout_s: float = 2.0) -> tuple[bool, dict[str, Any] | None]:
    url = base_url.rstrip("/") + "/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            if resp.status == 200:
                raw = resp.read().decode("utf-8", errors="replace").strip()
                try:
                    return True, json.loads(raw) if raw else {"status": "ok"}
                except json.JSONDecodeError:
                    return True, {"status": "ok", "body": raw[:120]}
    except Exception:
        pass
    return False, None


def terminate_pid(pid: int, *, expected_exe_hint: str | None = None, timeout_s: float = 10.0) -> dict[str, Any]:
    """Terminate ONLY the exact tracked PID (graceful first, then kill)."""
    if not is_pid_alive(pid, expected_exe_hint=expected_exe_hint):
        return {"stopped": True, "already_exited": True, "method": "none"}

    if psutil is not None:
        try:
            proc = psutil.Process(int(pid))
            proc.terminate()
            try:
                proc.wait(timeout=timeout_s)
                return {"stopped": True, "already_exited": False, "method": "terminate"}
            except psutil.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
                return {"stopped": True, "already_exited": False, "method": "kill"}
        except psutil.NoSuchProcess:
            return {"stopped": True, "already_exited": True, "method": "none"}
        except Exception as exc:
            return {"stopped": False, "already_exited": False, "method": "psutil_error", "error": str(exc)}

    try:
        if is_windows():
            r = subprocess.run(["taskkill", "/PID", str(int(pid)), "/T"], capture_output=True, text=True, timeout=10)
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < min(timeout_s, 4.0):
                if not is_pid_alive(pid):
                    return {"stopped": True, "already_exited": False, "method": "taskkill"}
                time.sleep(0.15)
            subprocess.run(["taskkill", "/PID", str(int(pid)), "/T", "/F"], capture_output=True, text=True, timeout=10)
            return {"stopped": not is_pid_alive(pid), "already_exited": False, "method": "taskkill_force", "rc": r.returncode}
        os.kill(int(pid), signal.SIGTERM)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout_s:
            if not is_pid_alive(pid):
                return {"stopped": True, "already_exited": False, "method": "sigterm"}
            time.sleep(0.15)
        os.kill(int(pid), signal.SIGKILL)
        return {"stopped": True, "already_exited": False, "method": "sigkill"}
    except Exception as exc:
        return {"stopped": False, "already_exited": False, "method": "error", "error": str(exc)}


# --------------------------------------------------------------------------- #
# Supervisor Operations: status / start / stop / ensure
# --------------------------------------------------------------------------- #
def daemon_status(state_file: pathlib.Path = DEFAULT_STATE_FILE, timeout_s: float = 2.0) -> dict[str, Any]:
    st = read_state(state_file)
    if not st:
        return {
            "running": False,
            "healthy": False,
            "stale": False,
            "state_file": str(state_file),
            "state": None,
        }
    pid = st.get("pid")
    base_url = str(st.get("base_url") or "")
    exe_hint = st.get("exe_path")
    alive = is_pid_alive(pid, expected_exe_hint=exe_hint)
    healthy, health_body = probe_http_health(base_url, timeout_s=timeout_s) if (alive and base_url) else (False, None)
    return {
        "running": bool(alive),
        "healthy": bool(alive and healthy),
        "stale": not alive,
        "pid": pid,
        "engine": st.get("engine"),
        "base_url": base_url,
        "port": st.get("port"),
        "model_key": st.get("model_key"),
        "model_path": st.get("model_path"),
        "model_id": st.get("model_id"),
        "backend": st.get("backend"),
        "plan_fingerprint": st.get("plan_fingerprint"),
        "started_at": st.get("started_at"),
        "load_s": st.get("load_s"),
        "health": health_body,
        "state_file": str(state_file),
        "state": st,
    }


def daemon_stop(state_file: pathlib.Path = DEFAULT_STATE_FILE, timeout_s: float = 10.0) -> dict[str, Any]:
    st = read_state(state_file)
    if not st:
        return {"ok": True, "action": "stop", "was_running": False, "state_file": str(state_file)}
    pid = st.get("pid")
    res = terminate_pid(int(pid), expected_exe_hint=st.get("exe_path"), timeout_s=timeout_s) if pid else {"stopped": True, "already_exited": True}
    if res.get("stopped"):
        clear_state(state_file)
    return {
        "ok": bool(res.get("stopped")),
        "action": "stop",
        "was_running": not bool(res.get("already_exited", True)),
        "pid": pid,
        "port": st.get("port"),
        "engine": st.get("engine"),
        "detail": res,
        "state_file": str(state_file),
    }


def daemon_start(
    cfg: DaemonConfig,
    *,
    restart: bool = False,
    dry_run: bool = False,
    custom_cmd_override: list[str] | None = None,
) -> dict[str, Any]:
    state_file = pathlib.Path(cfg.state_file)
    cur = daemon_status(state_file)
    if cur["running"]:
        if not restart and not dry_run:
            raise RuntimeError(
                f"Warm daemon already running (pid={cur['pid']}, url={cur['base_url']}, "
                f"model={cur['model_key']}). Use `ensure` to reuse or `start --restart`."
            )
        if not dry_run:
            daemon_stop(state_file)
    elif cur["stale"] and not dry_run:
        clear_state(state_file)

    exe = pathlib.Path(cfg.exe_path) if cfg.exe_path else (
        resolve_audiocpp_server_exe() if cfg.engine == "audiocpp" else resolve_orbiq_server_exe()
    )
    cfg.exe_path = str(exe)

    log_dir = pathlib.Path(cfg.log_dir)
    tmp_dir = pathlib.Path(cfg.tmp_dir)
    port = int(cfg.port) if dry_run else find_free_port(cfg.host, cfg.port)
    base_url = f"http://{cfg.host}:{port}"
    server_log = log_dir / f"{cfg.engine}_server_{port}.log"
    stderr_log = log_dir / f"{cfg.engine}_server_{port}.stderr.txt"
    stdout_log = log_dir / f"{cfg.engine}_server_{port}.stdout.txt"

    cmd = (
        list(custom_cmd_override)
        if custom_cmd_override is not None
        else build_launch_command(cfg, port=port, server_log_path=server_log, create_dirs=not dry_run)
    )
    fp = cfg.fingerprint()

    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "action": "start",
            "reused": False,
            "engine": cfg.engine,
            "base_url": base_url,
            "port": port,
            "model_key": cfg.model_key,
            "model_path": cfg.model_path,
            "model_id": cfg.model_id,
            "backend": cfg.backend,
            "plan_fingerprint": fp,
            "cmd": cmd,
            "state_file": str(state_file),
            "plan": cfg.plan_dict,
        }

    if custom_cmd_override is None:
        if not exe.is_file():
            raise FileNotFoundError(f"Server executable not found: {exe}")
        if not cfg.model_path or not pathlib.Path(cfg.model_path).exists():
            raise FileNotFoundError(f"Model path not found: {cfg.model_path}")

    log_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_fh = open(stdout_log, "w", encoding="utf-8", errors="replace")
    err_fh = open(stderr_log, "w", encoding="utf-8", errors="replace")

    popen_kwargs: dict[str, Any] = {
        "cwd": str(exe.parent) if exe.parent.is_dir() else str(V3_DIR),
        "env": build_subprocess_env(exe, tmp_dir),
        "stdin": subprocess.DEVNULL,
        "stdout": out_fh,
        "stderr": err_fh,
        "close_fds": True,
    }
    if is_windows():
        flags = (
            getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        )
        popen_kwargs["creationflags"] = flags
    else:
        popen_kwargs["start_new_session"] = True

    t0 = time.perf_counter()
    try:
        proc = subprocess.Popen(cmd, **popen_kwargs)
    finally:
        # Parent closes its handle copies so child owns logs independently
        out_fh.close()
        err_fh.close()

    # Wait for HTTP /health == 200
    while time.perf_counter() - t0 < cfg.startup_timeout_s:
        if proc.poll() is not None:
            rc = proc.returncode
            tail = stderr_log.read_text(encoding="utf-8", errors="replace")[-800:] if stderr_log.exists() else ""
            raise RuntimeError(f"{cfg.engine} server exited early (rc={rc}):\n{tail}")
        ok_h, health_body = probe_http_health(base_url, timeout_s=2.0)
        if ok_h:
            load_s = round(time.perf_counter() - t0, 3)
            state_doc = {
                "schema_version": STATE_SCHEMA_VERSION,
                "pid": int(proc.pid),
                "engine": cfg.engine,
                "host": cfg.host,
                "port": int(port),
                "base_url": base_url,
                "exe_path": str(exe),
                "model_key": cfg.model_key,
                "model_path": cfg.model_path,
                "model_id": cfg.model_id,
                "backend": cfg.backend,
                "parallel_jobs": bool(cfg.parallel_jobs),
                "idle_unload_ms": int(cfg.idle_unload_ms),
                "reference_cache_dir": cfg.reference_cache_dir,
                "prefill_cache_dir": cfg.prefill_cache_dir,
                "plan_fingerprint": fp,
                "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "load_s": load_s,
                "log_path": str(server_log),
                "stdout_path": str(stdout_log),
                "stderr_path": str(stderr_log),
                "cmd": cmd,
                "plan": cfg.plan_dict,
                "config": asdict(cfg),
            }
            write_state_atomic(state_file, state_doc)
            return {
                "ok": True,
                "action": "start",
                "reused": False,
                "pid": int(proc.pid),
                "engine": cfg.engine,
                "base_url": base_url,
                "port": int(port),
                "model_key": cfg.model_key,
                "model_id": cfg.model_id,
                "backend": cfg.backend,
                "plan_fingerprint": fp,
                "load_s": load_s,
                "health": health_body,
                "state_file": str(state_file),
            }
        time.sleep(0.15)

    terminate_pid(int(proc.pid))
    raise TimeoutError(f"{cfg.engine} server did not pass /health within {cfg.startup_timeout_s}s")


def find_reusable_daemon(
    state_file: pathlib.Path = DEFAULT_STATE_FILE,
    *,
    model: str = "auto",
    model_path: str | pathlib.Path | None = None,
    engine: str = "auto",
    backend: str | None = None,
    model_id: str | None = None,
    exe_path: str | pathlib.Path | None = None,
    parallel_jobs: bool | None = None,
    context_length: int | None = None,
    codec_backend: str | None = None,
    moe_disk_experts: bool | None = None,
    moe_expert_cache_size: int | None = None,
    tier: str | None = None,
    vram_budget_mb: int | None = None,
    uva_zero_copy: bool | None = None,
    dac_chunk: int | None = None,
    idle_unload_ms: int | None = None,
    min_free_memory_mb: int | None = None,
    prefill_cache_dir: str | None = None,
    reference_cache_dir: str | None = None,
    dry_run: bool = False,
    timeout_s: float = 2.0,
) -> dict[str, Any] | None:
    """Return a ready-to-reuse warm daemon result BEFORE probing live VRAM.

    Prevents the self-VRAM blind spot: when Run #1's healthy GPU daemon already occupies
    ~6 GiB of an 8 GB card, Run #2 sees `free_mib ~ 700 MiB` — checking the tracked healthy
    daemon FIRST reuses it in 0.0 s instead of falsely falling back to CPU and killing it!
    """
    cur = daemon_status(state_file, timeout_s=timeout_s)
    if not cur["healthy"]:
        return None
    st = cur.get("state") or {}
    st_cfg = st.get("config") or {}
    run_mk = str(st.get("model_key") or "")
    run_eng = str(st.get("engine") or "")
    run_be = str(st.get("backend") or "")

    req_mk = ag.canonical_model_key(model) if model else "auto"
    if req_mk != "auto":
        if run_mk != req_mk:
            return None
        spec_eng = ag.MODEL_SPECS[req_mk].engine
        if engine == "auto" and run_eng != spec_eng:
            return None
    else:
        # For `--model auto`, reuse an already-loaded healthy GPU daemon (avoid reusing CPU fallback if caller didn't ask for CPU)
        if run_be == "cpu" and backend != "cpu":
            return None

    if engine and engine != "auto" and run_eng != engine:
        return None
    if backend and run_be != backend:
        return None
    if model_id and str(st.get("model_id") or "") != str(model_id):
        return None
    if model_path:
        req_mp = str(pathlib.Path(model_path).expanduser().resolve()).lower()
        run_mp = str(pathlib.Path(st["model_path"]).resolve()).lower() if st.get("model_path") else ""
        if req_mp != run_mp:
            return None
    if exe_path:
        req_ex = str(pathlib.Path(exe_path).expanduser().resolve()).lower()
        run_ex = str(pathlib.Path(st["exe_path"]).resolve()).lower() if st.get("exe_path") else ""
        if req_ex != run_ex:
            return None

    # Check explicit user overrides (None = "not explicitly requested, keep daemon's running setting")
    if parallel_jobs is not None and bool(st.get("parallel_jobs", st_cfg.get("parallel_jobs", False))) != bool(parallel_jobs):
        return None
    if context_length is not None and st_cfg.get("context_length") is not None and int(st_cfg["context_length"]) != int(context_length):
        return None
    if codec_backend is not None and st_cfg.get("codec_backend") and str(st_cfg["codec_backend"]) != str(codec_backend):
        return None
    if moe_disk_experts is not None and st_cfg.get("moe_disk_experts") is not None and bool(st_cfg["moe_disk_experts"]) != bool(moe_disk_experts):
        return None
    if moe_expert_cache_size is not None and st_cfg.get("moe_expert_cache_size") is not None and int(st_cfg["moe_expert_cache_size"]) != int(moe_expert_cache_size):
        return None
    if tier is not None and st_cfg.get("orbiq_tier") and str(st_cfg["orbiq_tier"]) != str(tier):
        return None
    if vram_budget_mb is not None and st_cfg.get("orbiq_vram_budget_mb") is not None and int(st_cfg["orbiq_vram_budget_mb"]) != int(vram_budget_mb):
        return None
    if uva_zero_copy is not None and st_cfg.get("orbiq_uva_zero_copy") is not None and bool(st_cfg["orbiq_uva_zero_copy"]) != bool(uva_zero_copy):
        return None
    if dac_chunk is not None and st_cfg.get("orbiq_dac_chunk") is not None and int(st_cfg["orbiq_dac_chunk"]) != int(dac_chunk):
        return None
    if idle_unload_ms is not None and int(idle_unload_ms) > 0 and int(st.get("idle_unload_ms", 0)) != int(idle_unload_ms):
        return None
    if min_free_memory_mb is not None and int(min_free_memory_mb) > 0 and int(st_cfg.get("min_free_memory_mb", 0)) != int(min_free_memory_mb):
        return None
    if prefill_cache_dir is not None:
        run_pf = posix_path(st["prefill_cache_dir"]).lower() if st.get("prefill_cache_dir") else ""
        if posix_path(prefill_cache_dir).lower() != run_pf:
            return None
    if reference_cache_dir is not None:
        req_rc = posix_path(reference_cache_dir).lower()
        def_rc = posix_path(DEFAULT_REF_CACHE_DIR).lower()
        run_rc = posix_path(st["reference_cache_dir"]).lower() if st.get("reference_cache_dir") else ""
        if req_rc != def_rc and run_rc and req_rc != run_rc:
            return None

    return {
        "ok": True,
        "action": "ensure",
        "reused": True,
        "reused_via": "live_healthy_match_pre_probe",
        "pid": cur["pid"],
        "engine": cur["engine"],
        "base_url": cur["base_url"],
        "port": cur["port"],
        "model_key": cur["model_key"],
        "model_path": cur.get("model_path"),
        "model_id": cur["model_id"],
        "backend": cur["backend"],
        "plan_fingerprint": cur.get("plan_fingerprint"),
        "load_s": 0.0,
        "original_load_s": cur.get("load_s"),
        "health": cur.get("health"),
        "plan": st.get("plan"),
        "state_file": str(state_file),
        "dry_run": dry_run,
    }


def daemon_ensure(
    cfg: DaemonConfig,
    *,
    restart_on_mismatch: bool = True,
    dry_run: bool = False,
    custom_cmd_override: list[str] | None = None,
) -> dict[str, Any]:
    """Ensure a matching warm daemon is running (0.0 s load when reused!)."""
    state_file = pathlib.Path(cfg.state_file)
    if not cfg.exe_path:
        cfg.exe_path = str(
            resolve_audiocpp_server_exe() if cfg.engine == "audiocpp" else resolve_orbiq_server_exe()
        )
    target_fp = cfg.fingerprint()
    cur = daemon_status(state_file)

    if cur["healthy"] and cur.get("plan_fingerprint") == target_fp:
        return {
            "ok": True,
            "action": "ensure",
            "reused": True,
            "pid": cur["pid"],
            "engine": cur["engine"],
            "base_url": cur["base_url"],
            "port": cur["port"],
            "model_key": cur["model_key"],
            "model_id": cur["model_id"],
            "backend": cur["backend"],
            "plan_fingerprint": target_fp,
            "load_s": 0.0,
            "original_load_s": cur.get("load_s"),
            "health": cur.get("health"),
            "state_file": str(state_file),
            "dry_run": dry_run,
        }

    # Guard against direct callers passing a CPU-fallback `cfg` re-planned while this SAME GPU daemon held VRAM
    if (
        cur["healthy"]
        and cur.get("engine") == cfg.engine
        and cur.get("model_key") == cfg.model_key
        and cur.get("model_id") == cfg.model_id
        and str(cur.get("backend") or "") != "cpu"
        and cfg.backend == "cpu"
        and isinstance(cfg.plan_dict, dict)
        and any("falling back cleanly to backend=cpu" in str(w) for w in (cfg.plan_dict.get("warnings") or []))
    ):
        return {
            "ok": True,
            "action": "ensure",
            "reused": True,
            "reused_via": "self_vram_cpu_fallback_guard",
            "pid": cur["pid"],
            "engine": cur["engine"],
            "base_url": cur["base_url"],
            "port": cur["port"],
            "model_key": cur["model_key"],
            "model_id": cur["model_id"],
            "backend": cur["backend"],
            "plan_fingerprint": cur.get("plan_fingerprint"),
            "load_s": 0.0,
            "original_load_s": cur.get("load_s"),
            "health": cur.get("health"),
            "state_file": str(state_file),
            "dry_run": dry_run,
        }

    if dry_run:
        plan_res = daemon_start(cfg, restart=True, dry_run=True, custom_cmd_override=custom_cmd_override)
        plan_res["action"] = "ensure"
        plan_res["would_restart"] = bool(cur["running"])
        plan_res["mismatch_reason"] = (
            f"running_fp={cur.get('plan_fingerprint')} != target_fp={target_fp}"
            if cur["running"]
            else "not_running"
        )
        return plan_res

    if cur["running"] and not restart_on_mismatch:
        raise RuntimeError(
            f"Running daemon fingerprint mismatch (running={cur.get('plan_fingerprint')} vs target={target_fp}) "
            "and --no-restart-mismatch was specified."
        )

    started = daemon_start(cfg, restart=True, dry_run=False, custom_cmd_override=custom_cmd_override)
    started["action"] = "ensure"
    started["restarted_from_mismatch"] = bool(cur["running"])
    return started


# --------------------------------------------------------------------------- #
# 100% CPU-Only Self-Test (detached stdlib HTTP mock server, zero GPU!)
# --------------------------------------------------------------------------- #
_MOCK_HTTP_CODE = r"""
import http.server, json, sys
port = int(sys.argv[1])
tag = sys.argv[2]
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            b = json.dumps({"status": "ok", "tag": tag}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        else:
            self.send_response(404)
            self.end_headers()
    def log_message(self, *args):
        pass
srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), H)
srv.serve_forever()
"""


def run_self_test() -> int:
    print("[warm_daemon] Running 100% CPU-only self-test suite...")
    passed = 0

    def _ok(name: str) -> None:
        nonlocal passed
        passed += 1
        print(f"  PASS [{name}]")

    DEFAULT_TMP_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="v3_daemon_test_", dir=str(DEFAULT_TMP_DIR)) as td:
        td_p = pathlib.Path(td)
        state_file = td_p / "daemon_state.json"
        log_dir = td_p / "logs"

        # 1. Build command verification for audio.cpp (w/ --parallel-jobs, --idle-unload-ms, prefill cache)
        plan_ac = ag.auto_plan(model="fullalive", simulate_vram_mib=8192, simulate_free_mib=7495,
                               simulate_os="windows", simulate_backend="cuda")
        cfg_ac = config_from_gpu_plan(
            plan_ac,
            port=18791,
            parallel_jobs=True,
            idle_unload_ms=300000,
            min_free_memory_mb=1200,
            reference_cache_dir=str(td_p / "ref_cache"),
            prefill_cache_dir=str(td_p / "prefill_cache"),
            state_file=str(state_file),
            log_dir=str(log_dir),
            tmp_dir=str(td_p),
        )
        cmd_ac = build_launch_command(cfg_ac, port=18791, server_log_path=log_dir / "ac.log", create_dirs=False)
        assert "--parallel-jobs" in cmd_ac
        assert "--idle-unload-ms" in cmd_ac and "300000" in cmd_ac
        assert "--min-free-memory-mb" in cmd_ac and "1200" in cmd_ac
        joined_ac = " ".join(cmd_ac)
        assert "fish_drama3.reference_cache_dir=" in joined_ac
        assert "fish_drama3.prefill_cache_dir=" in joined_ac
        assert "fish_drama3.reuse_reference_prefill=true" in joined_ac
        assert "moe_disk_experts=true" in joined_ac
        assert f"moe_expert_cache_size={plan_ac.moe_expert_cache_size}" in joined_ac
        assert "fish_drama3.perf_mode=cuda_perf" in joined_ac
        # Non-CUDA / legacy "balanced" MUST sanitize to valid audio.cpp enum "off"
        cfg_cpu = DaemonConfig(engine="audiocpp", backend="cpu", perf_mode="balanced",
                               model_path=str(td_p / "m.gguf"), reference_cache_dir=str(td_p / "ref_cache"))
        cmd_cpu = build_launch_command(cfg_cpu, port=18792, server_log_path=log_dir / "cpu.log", create_dirs=False)
        assert "fish_drama3.perf_mode=off" in " ".join(cmd_cpu)
        assert "balanced" not in " ".join(cmd_cpu)
        for non_cuda in ("cpu", "vulkan", "metal", "rocm"):
            assert sanitize_perf_mode("cuda_perf", non_cuda) == "off"
            assert sanitize_perf_mode("balanced", non_cuda) == "off"
        assert sanitize_perf_mode("cuda_perf", "cuda") == "cuda_perf"
        assert sanitize_perf_mode("off", "cuda") == "off"
        _ok("build_cmd_audiocpp_flags_and_caches")

        # 2. Build command verification for Orbiq (--tier h, --vram-budget-mb, --uva-zero-copy, --dac-chunk)
        plan_oq = ag.auto_plan(model="orbiq_oq2m", simulate_vram_mib=8192, simulate_free_mib=7495,
                               simulate_os="windows", simulate_backend="cuda")
        cfg_oq = config_from_gpu_plan(plan_oq, port=18831, state_file=str(state_file), log_dir=str(log_dir), tmp_dir=str(td_p))
        cmd_oq = build_launch_command(cfg_oq, port=18831, server_log_path=log_dir / "oq.log", create_dirs=False)
        assert "--tier" in cmd_oq and "h" in cmd_oq
        assert "--vram-budget-mb" in cmd_oq and "5800" in cmd_oq
        assert "--uva-zero-copy" in cmd_oq
        assert "--dac-chunk" in cmd_oq and "0" in cmd_oq
        _ok("build_cmd_orbiq_flags")

        # 3. Dry-run ensure (zero process spawned)
        dr = daemon_ensure(cfg_ac, dry_run=True)
        assert dr["ok"] and dr["dry_run"] and not state_file.exists()
        _ok("dry_run_no_spawn")

        # 4. Detached lifecycle with pure-Python stdlib mock HTTP server
        p1 = find_free_port("127.0.0.1", 0)
        cfg_m1 = DaemonConfig(
            engine="audiocpp",
            host="127.0.0.1",
            port=p1,
            model_key="c6b_v2",
            model_path=str(td_p / "fake_model_a.gguf"),
            model_id="drama-3",
            backend="cpu",
            exe_path=sys.executable,
            startup_timeout_s=15.0,
            state_file=str(state_file),
            log_dir=str(log_dir),
            tmp_dir=str(td_p),
            reference_cache_dir=str(td_p / "ref_cache"),
        )
        try:
            r_start = daemon_start(cfg_m1, custom_cmd_override=[sys.executable, "-c", _MOCK_HTTP_CODE, str(p1), "v1"])
            assert r_start["ok"] and r_start["reused"] is False and r_start["pid"] > 0
            assert state_file.is_file()
            pid1 = r_start["pid"]
            _ok("mock_daemon_start")

            # Status check
            st1 = daemon_status(state_file)
            assert st1["running"] and st1["healthy"] and st1["pid"] == pid1
            assert st1["health"]["tag"] == "v1"
            _ok("mock_daemon_status")

            # Ensure with IDENTICAL config -> 0.0 s load reuse!
            r_reuse = daemon_ensure(cfg_m1, custom_cmd_override=[sys.executable, "-c", _MOCK_HTTP_CODE, str(p1), "should_not_run"])
            assert r_reuse["ok"] and r_reuse["reused"] is True and r_reuse["load_s"] == 0.0 and r_reuse["pid"] == pid1
            _ok("mock_daemon_ensure_zero_load_reuse")

            # Self-VRAM blind-spot regression: simulate a live CUDA daemon while GPU reports 700 MiB free!
            st_cur = read_state(state_file)
            assert st_cur is not None
            st_cur["backend"] = "cuda"
            st_cur["plan"] = ag.auto_plan(
                model="c6b_v2", simulate_vram_mib=8192, simulate_free_mib=7070,
                simulate_os="windows", simulate_backend="cuda",
            ).to_dict()
            write_state_atomic(state_file, st_cur)
            r_pre = find_reusable_daemon(state_file, model="c6b_v2", engine="auto", exe_path=sys.executable)
            assert r_pre is not None and r_pre["reused"] is True and r_pre["load_s"] == 0.0 and r_pre["backend"] == "cuda"
            # Must NOT reuse when caller switches model or overrides context_length
            assert find_reusable_daemon(state_file, model="fullalive") is None
            assert find_reusable_daemon(state_file, model="c6b_v2", context_length=2048) is None
            # Direct daemon_ensure guard against CPU-fallback plan caused by self-occupied VRAM (free=700 MiB)
            low_plan = ag.auto_plan(
                model="c6b_v2", simulate_vram_mib=8192, simulate_free_mib=700,
                simulate_os="windows", simulate_backend="cuda",
            )
            assert low_plan.backend == "cpu" and low_plan.perf_mode == "off"
            cfg_low = config_from_gpu_plan(low_plan, state_file=str(state_file), exe_path=sys.executable)
            r_guard = daemon_ensure(cfg_low, custom_cmd_override=[sys.executable, "-c", _MOCK_HTTP_CODE, str(p1), "bad"])
            assert r_guard["reused"] is True and r_guard["backend"] == "cuda" and r_guard["pid"] == pid1
            _ok("self_vram_blindspot_reuse_guard")

            # Ensure with DIFFERENT fingerprint -> stops pid1, starts pid2!
            p2 = find_free_port("127.0.0.1", 0)
            cfg_m2 = DaemonConfig(
                engine="audiocpp",
                host="127.0.0.1",
                port=p2,
                model_key="c6b_v2_k6",
                model_path=str(td_p / "fake_model_b.gguf"),
                model_id="drama-3",
                backend="cpu",
                exe_path=sys.executable,
                parallel_jobs=True,
                startup_timeout_s=15.0,
                state_file=str(state_file),
                log_dir=str(log_dir),
                tmp_dir=str(td_p),
                reference_cache_dir=str(td_p / "ref_cache"),
            )
            assert cfg_m1.fingerprint() != cfg_m2.fingerprint()
            r_swap = daemon_ensure(cfg_m2, custom_cmd_override=[sys.executable, "-c", _MOCK_HTTP_CODE, str(p2), "v2"])
            assert r_swap["ok"] and r_swap["reused"] is False and r_swap["restarted_from_mismatch"] is True
            assert r_swap["pid"] != pid1 and not is_pid_alive(pid1)
            assert r_swap["health"]["tag"] == "v2"
            _ok("mock_daemon_ensure_mismatch_restart")

            # Stop cleans process & state file
            r_stop = daemon_stop(state_file)
            assert r_stop["ok"] and r_stop["was_running"] is True
            assert not is_pid_alive(r_swap["pid"]) and not state_file.exists()
            _ok("mock_daemon_stop_and_cleanup")

            # Stale state detection & cleanup
            write_state_atomic(state_file, {"pid": 99999999, "base_url": "http://127.0.0.1:19999", "engine": "audiocpp"})
            st_stale = daemon_status(state_file)
            assert st_stale["stale"] is True and st_stale["running"] is False
            r_stop_stale = daemon_stop(state_file)
            assert r_stop_stale["ok"] and not state_file.exists()
            _ok("stale_state_detection_and_cleanup")
        finally:
            if state_file.exists():
                daemon_stop(state_file)

    print(f"[warm_daemon] ALL {passed}/{passed} SELF-TESTS PASSED!")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _add_launch_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--auto-gpu", action="store_true", help="Compute optimal server options via auto_gpu.py")
    p.add_argument("--engine", choices=("auto", "audiocpp", "orbiq"), default="auto")
    p.add_argument("--model", default="c6b_v2", help="auto | c6b_v2 | c6b_v2_k6 | fullalive | c6b_v2_w2a16 | c6b_v2_k6_w2a16 | orbiq_oq2m")
    p.add_argument("--model-path", default=None, help="Explicit .gguf or Orbiq model dir path")
    p.add_argument("--model-id", default=None, help="HTTP model id (default: drama-3)")
    p.add_argument("--exe", default=None, help="Explicit path to audiocpp_server or orbiq-server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--backend", default=None, help="Override backend (cuda|vulkan|rocm|metal|cpu)")
    p.add_argument("--gpu-index", type=int, default=None)
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--context-length", type=int, default=None)
    p.add_argument("--wddm-reserve-mib", type=int, default=None)
    # audio.cpp flags
    p.add_argument("--parallel-jobs", action="store_true", default=None, help="Pass --parallel-jobs to audiocpp_server")
    p.add_argument("--no-parallel-jobs", action="store_false", dest="parallel_jobs")
    p.add_argument("--idle-unload-ms", type=int, default=0, help="Idle model unload timeout in ms (0=keep loaded)")
    p.add_argument("--min-free-memory-mb", type=int, default=0, help="audiocpp_server --min-free-memory-mb guard")
    p.add_argument("--reference-cache-dir", default=str(DEFAULT_REF_CACHE_DIR))
    p.add_argument("--prefill-cache-dir", default=None, help="Enable persistent prefill KV cache directory")
    p.add_argument("--codec-backend", choices=("same", "cpu"), default=None)
    p.add_argument("--moe-disk-experts", action="store_true", default=None)
    p.add_argument("--moe-expert-cache-size", type=int, default=None)
    # Orbiq flags
    p.add_argument("--tier", choices=("auto", "s", "m", "h"), default=None)
    p.add_argument("--vram-budget-mb", type=int, default=None)
    p.add_argument("--uva-zero-copy", action="store_true", default=None)
    p.add_argument("--no-uva-zero-copy", action="store_false", dest="uva_zero_copy")
    p.add_argument("--dac-chunk", type=int, default=None)
    p.add_argument("--no-prefix-cache", action="store_true")
    p.add_argument("--no-cuda-graph", action="store_true")
    # Simulation for --dry-run testing without touching GPU
    p.add_argument("--simulate-vram-mib", type=int, default=None)
    p.add_argument("--simulate-free-mib", type=int, default=None)
    p.add_argument("--simulate-os", choices=("windows", "linux", "darwin"), default=None)
    p.add_argument("--simulate-backend", choices=("cuda", "vulkan", "rocm", "metal", "cpu"), default=None)
    p.add_argument("--startup-timeout", type=float, default=480.0)
    p.add_argument("--dry-run", action="store_true", help="Print launch plan & command without spawning process")
    p.add_argument("--state-file", default=str(DEFAULT_STATE_FILE))
    p.add_argument("--log-dir", default=str(DEFAULT_LOG_DIR))
    p.add_argument("--json", action="store_true")


def _build_config_from_args(args: argparse.Namespace, *, reclaim_vram_mib: int = 0) -> DaemonConfig:
    if args.auto_gpu or args.simulate_vram_mib is not None or args.model == "auto":
        plan = ag.auto_plan(
            model=args.model,
            model_path=args.model_path,
            gpu_index=args.gpu_index,
            context_length=args.context_length,
            wddm_reserve_mib=args.wddm_reserve_mib,
            threads=args.threads,
            reference_cache_dir=args.reference_cache_dir,
            prefill_cache_dir=args.prefill_cache_dir,
            simulate_vram_mib=args.simulate_vram_mib,
            simulate_free_mib=getattr(args, "simulate_free_mib", None),
            simulate_os=args.simulate_os,
            simulate_backend=args.simulate_backend,
            reclaim_vram_mib=reclaim_vram_mib,
            allow_server_probe=False,
        )
        cfg = config_from_gpu_plan(
            plan,
            host=args.host,
            port=args.port,
            model_id=args.model_id,
            exe_path=args.exe,
            parallel_jobs=args.parallel_jobs,
            idle_unload_ms=args.idle_unload_ms,
            min_free_memory_mb=args.min_free_memory_mb,
            reference_cache_dir=args.reference_cache_dir,
            prefill_cache_dir=args.prefill_cache_dir,
            state_file=args.state_file,
            log_dir=args.log_dir,
            startup_timeout_s=args.startup_timeout,
        )
    else:
        mk = ag.canonical_model_key(args.model)
        spec = ag.MODEL_SPECS[mk]
        eng = spec.engine if args.engine == "auto" else args.engine
        mp = ag.resolve_model_path(mk, override=args.model_path)
        cfg = DaemonConfig(
            engine=eng,
            host=args.host,
            port=(18781 if eng == "audiocpp" else 18820) if args.port is None else int(args.port),
            model_key=mk,
            model_path=str(mp) if mp else "",
            model_id=args.model_id or ("drama-3" if eng == "audiocpp" else "drama-3-oq2m"),
            backend=args.backend or "cuda",
            device_index=args.gpu_index or 0,
            threads=args.threads or 8,
            exe_path=str(resolve_audiocpp_server_exe(args.exe) if eng == "audiocpp" else resolve_orbiq_server_exe(args.exe)),
            parallel_jobs=bool(args.parallel_jobs),
            idle_unload_ms=args.idle_unload_ms,
            min_free_memory_mb=args.min_free_memory_mb,
            reference_cache_dir=args.reference_cache_dir,
            prefill_cache_dir=args.prefill_cache_dir,
            reuse_reference_prefill=bool(args.prefill_cache_dir),
            context_length=args.context_length or 1536,
            startup_timeout_s=args.startup_timeout,
            state_file=args.state_file,
            log_dir=args.log_dir,
        )

    # Apply explicit overrides cleanly
    if args.engine != "auto":
        cfg.engine = args.engine
        cfg.exe_path = str(resolve_audiocpp_server_exe(args.exe) if cfg.engine == "audiocpp" else resolve_orbiq_server_exe(args.exe))
    if args.backend:
        cfg.backend = args.backend
    if args.codec_backend:
        cfg.codec_backend = args.codec_backend
    if args.moe_disk_experts is not None:
        cfg.moe_disk_experts = bool(args.moe_disk_experts)
    if args.moe_expert_cache_size is not None:
        cfg.moe_disk_experts = True
        min_e = ag.MODEL_SPECS.get(cfg.model_key, ag.MODEL_SPECS["c6b_v2"]).min_experts_per_layer
        cfg.moe_expert_cache_size = max(8, min(min_e, int(args.moe_expert_cache_size)))
    if args.tier:
        cfg.orbiq_tier = args.tier
    if args.vram_budget_mb is not None:
        cfg.orbiq_vram_budget_mb = int(args.vram_budget_mb)
    if args.uva_zero_copy is not None:
        cfg.orbiq_uva_zero_copy = bool(args.uva_zero_copy)
    if args.dac_chunk is not None:
        cfg.orbiq_dac_chunk = int(args.dac_chunk)
    cfg.orbiq_no_prefix_cache = bool(args.no_prefix_cache)
    cfg.orbiq_no_cuda_graph = bool(args.no_cuda_graph)
    return cfg


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Warm Daemon Supervisor for Drama-3 Thai V3 (audio.cpp & Orbiq)")
    ap.add_argument("--self-test", action="store_true", help="Run 100%% CPU-only unit self-test suite")
    sub = ap.add_subparsers(dest="cmd")

    p_start = sub.add_parser("start", help="Start a detached warm TTS server")
    _add_launch_flags(p_start)
    p_start.add_argument("--restart", action="store_true", help="Stop any existing daemon before starting")

    p_ensure = sub.add_parser("ensure", help="Reuse matching warm server (0s load) or start/restart")
    _add_launch_flags(p_ensure)
    p_ensure.add_argument("--no-restart-mismatch", action="store_true", help="Fail instead of restarting on config change")

    p_stat = sub.add_parser("status", help="Inspect warm daemon liveness and /health")
    p_stat.add_argument("--state-file", default=str(DEFAULT_STATE_FILE))
    p_stat.add_argument("--timeout", type=float, default=2.0)
    p_stat.add_argument("--json", action="store_true")

    p_stop = sub.add_parser("stop", help="Stop tracked warm daemon gracefully")
    p_stop.add_argument("--state-file", default=str(DEFAULT_STATE_FILE))
    p_stop.add_argument("--timeout", type=float, default=10.0)
    p_stop.add_argument("--json", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    ag.configure_stdio()
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if not args.cmd:
        ap.print_help()
        return 2

    if args.cmd == "status":
        res = daemon_status(pathlib.Path(args.state_file), timeout_s=args.timeout)
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            tag = "HEALTHY" if res["healthy"] else ("STALE" if res["stale"] else ("UNHEALTHY" if res["running"] else "STOPPED"))
            print(
                f"[warm_daemon] {tag} | engine={res.get('engine')} pid={res.get('pid')} "
                f"url={res.get('base_url')} model={res.get('model_key')} fp={res.get('plan_fingerprint')}"
            )
        return 0 if res["healthy"] else 1

    if args.cmd == "stop":
        res = daemon_stop(pathlib.Path(args.state_file), timeout_s=args.timeout)
        if args.json:
            print(json.dumps(res, ensure_ascii=False, indent=2))
        else:
            print(f"[warm_daemon] stopped ok={res['ok']} was_running={res['was_running']} pid={res.get('pid')}")
        return 0 if res["ok"] else 1

    state_file = pathlib.Path(args.state_file)
    res: dict[str, Any] | None = None
    reclaim_mib = 0
    if args.cmd == "ensure":
        # Check healthy matching daemon FIRST so we never re-plan against our own occupied VRAM!
        reused = find_reusable_daemon(
            state_file,
            model=args.model,
            model_path=args.model_path,
            engine=args.engine,
            backend=args.backend,
            model_id=args.model_id,
            exe_path=args.exe,
            parallel_jobs=args.parallel_jobs,
            context_length=args.context_length,
            codec_backend=args.codec_backend,
            moe_disk_experts=args.moe_disk_experts,
            moe_expert_cache_size=args.moe_expert_cache_size,
            tier=args.tier,
            vram_budget_mb=args.vram_budget_mb,
            uva_zero_copy=args.uva_zero_copy,
            dac_chunk=args.dac_chunk,
            idle_unload_ms=args.idle_unload_ms,
            min_free_memory_mb=args.min_free_memory_mb,
            prefill_cache_dir=args.prefill_cache_dir,
            reference_cache_dir=args.reference_cache_dir,
            dry_run=bool(args.dry_run),
        )
        if reused is not None:
            res = reused
        else:
            cur = daemon_status(state_file)
            if cur["running"]:
                if args.dry_run:
                    reclaim_mib = query_pid_gpu_vram_mib(cur.get("pid"), (cur.get("state") or {}).get("plan"))
                elif not args.no_restart_mismatch:
                    # Stop outgoing mismatched daemon BEFORE probing live free VRAM!
                    daemon_stop(state_file)
                    if str(cur.get("backend") or "") != "cpu":
                        time.sleep(0.4)
    elif args.cmd == "start" and args.restart:
        cur = daemon_status(state_file)
        if cur["running"]:
            if args.dry_run:
                reclaim_mib = query_pid_gpu_vram_mib(cur.get("pid"), (cur.get("state") or {}).get("plan"))
            else:
                daemon_stop(state_file)
                if str(cur.get("backend") or "") != "cpu":
                    time.sleep(0.4)

    if res is None:
        cfg = _build_config_from_args(args, reclaim_vram_mib=reclaim_mib)
        if args.cmd == "start":
            res = daemon_start(cfg, restart=bool(args.restart), dry_run=bool(args.dry_run))
        else:
            res = daemon_ensure(cfg, restart_on_mismatch=not bool(args.no_restart_mismatch), dry_run=bool(args.dry_run))

    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        mode = "DRY-RUN" if res.get("dry_run") else ("REUSED (0.0s load)" if res.get("reused") else f"STARTED ({res.get('load_s')}s)")
        print(
            f"[warm_daemon] {mode} | engine={res.get('engine')} url={res.get('base_url')} "
            f"model={res.get('model_key')} pid={res.get('pid')} fp={res.get('plan_fingerprint')}"
        )
        if res.get("dry_run") and res.get("cmd"):
            print("  cmd:", " ".join(res["cmd"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
