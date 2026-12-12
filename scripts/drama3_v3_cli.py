#!/usr/bin/env python3
"""Drama-3 Thai V3 — Single-Command Cross-Platform Entrypoint.

End-to-end Tier-1 flow in one command:
  `auto-detect GPU -> ensure warm daemon (0s reuse) -> async dub (GPU||ASR) -> summary JSON`

Supports:
  - Direct text dub (`--text "สวัสดี..."`)
  - Any beats/episode/suite JSON (`--input <file.json>`) or `--episode-dir <dir>` (read-only!)
  - Auto-GPU self-adaptation across Windows/Linux/macOS (`<5, 6, 8, 12, 16, 24, 48+ GB` VRAM)
  - Both `audio.cpp` (`c6b_v2`, `c6b_v2_k6`, `fullalive`, `c6b_v2_w2a16`) and `Orbiq` (`orbiq_oq2m`)
  - Daemon inspection / shutdown shortcuts (`--probe-only`, `--daemon-status`, `--stop-daemon`,
    `--shutdown-after`)
  - Zero-GPU `--dry-run` plan generation & 100% CPU-only `--self-test`!
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import pathlib
import sys
import tempfile
import time
from datetime import datetime, timezone
from typing import Any

V3_DIR = pathlib.Path(__file__).resolve().parent
WORK_ROOT = V3_DIR.parent
DEFAULT_TMP_DIR = V3_DIR / "tmp"
DEFAULT_OUT_ROOT = V3_DIR / "out"

os.environ.setdefault("TEMP", str(DEFAULT_TMP_DIR))
os.environ.setdefault("TMP", str(DEFAULT_TMP_DIR))
os.environ.setdefault("PYTHAINLP_DATA_DIR", str(WORK_ROOT / "cache" / "pythainlp"))

if str(V3_DIR) not in sys.path:
    sys.path.insert(0, str(V3_DIR))

import async_orchestrator as ao  # noqa: E402
import auto_gpu as ag  # noqa: E402
import saeng_episode_adapter as sea  # noqa: E402
import warm_daemon as wd  # noqa: E402


def run_pipeline(args: argparse.Namespace, *, custom_daemon_cmd: list[str] | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    state_file = pathlib.Path(args.state_file)
    daemon_info: dict[str, Any] | None = None
    plan: ag.GpuPlan | None = None
    started_or_ensured_daemon = False
    reclaim_mib = 0
    stopped_mismatched = False

    # 1. Check live healthy tracked daemon FIRST before probing VRAM (avoids self-VRAM blind spot!)
    if not args.probe_only and not args.server_url:
        reused = wd.find_reusable_daemon(
            state_file,
            model=args.model,
            model_path=args.model_path,
            engine=args.engine,
            backend=args.backend,
            model_id=args.model_id,
            exe_path=args.exe,
            parallel_jobs=args.parallel_jobs,
            context_length=args.context_length,
            moe_expert_cache_size=args.moe_expert_cache_size,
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
            daemon_info = reused
            base_url = str(reused["base_url"])
            model_id = str(reused["model_id"])
            engine = str(reused["engine"])
            started_or_ensured_daemon = not bool(args.dry_run)
            stored_plan = reused.get("plan")
            if isinstance(stored_plan, dict):
                try:
                    plan = ag.GpuPlan(**stored_plan)
                except Exception:
                    plan = None
        else:
            # Switching models / overriding config while an older daemon occupies GPU VRAM:
            # stop it first (live) or add its VRAM back (dry-run) so auto_gpu sees TRUE free VRAM!
            cur = wd.daemon_status(state_file)
            if cur["running"]:
                if args.dry_run:
                    reclaim_mib = wd.query_pid_gpu_vram_mib(cur.get("pid"), (cur.get("state") or {}).get("plan"))
                elif args.no_restart_mismatch:
                    raise RuntimeError(
                        f"Running daemon (pid={cur['pid']}, model={cur.get('model_key')}, "
                        f"engine={cur.get('engine')}) does not match request and --no-restart-mismatch was set."
                    )
                else:
                    wd.daemon_stop(state_file)
                    stopped_mismatched = True
                    if str(cur.get("backend") or "") != "cpu" and args.simulate_vram_mib is None:
                        time.sleep(0.4)

    # 2. Auto-detect (or simulate) GPU and build optimal launch plan (only when not reusing stored plan)
    if plan is None:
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
            reclaim_vram_mib=reclaim_mib,
            allow_server_probe=False,
        )
        if args.backend:
            plan.backend = args.backend

    if args.probe_only:
        return {"schema_version": "v3.1", "mode": "probe_only", "gpu_plan": plan.to_dict()}

    # 3. Ensure warm daemon (if not already matched & reused above)
    if daemon_info is None:
        engine = plan.engine if args.engine == "auto" else args.engine
        if args.server_url:
            base_url = args.server_url.rstrip("/")
            model_id = args.model_id or ("drama-3" if engine == "audiocpp" else "drama-3-oq2m")
            daemon_info = {
                "mode": "external_server_url",
                "reused": True,
                "load_s": 0.0,
                "base_url": base_url,
                "engine": engine,
                "model_id": model_id,
            }
        else:
            dcfg = wd.config_from_gpu_plan(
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
                state_file=str(state_file),
                log_dir=args.log_dir,
                tmp_dir=str(DEFAULT_TMP_DIR),
                startup_timeout_s=args.startup_timeout,
            )
            dcfg.engine = engine
            if args.vram_budget_mb is not None:
                dcfg.orbiq_vram_budget_mb = int(args.vram_budget_mb)
            if args.uva_zero_copy is not None:
                dcfg.orbiq_uva_zero_copy = bool(args.uva_zero_copy)
            if args.dac_chunk is not None:
                dcfg.orbiq_dac_chunk = int(args.dac_chunk)
            if args.moe_expert_cache_size is not None:
                dcfg.moe_disk_experts = True
                dcfg.moe_expert_cache_size = max(8, min(plan.min_experts_per_layer, int(args.moe_expert_cache_size)))
            daemon_info = wd.daemon_ensure(
                dcfg,
                restart_on_mismatch=not bool(args.no_restart_mismatch),
                dry_run=bool(args.dry_run),
                custom_cmd_override=custom_daemon_cmd,
            )
            if stopped_mismatched:
                daemon_info["restarted_from_mismatch"] = True
            base_url = str(daemon_info["base_url"])
            model_id = str(daemon_info["model_id"])
            started_or_ensured_daemon = not bool(args.dry_run)

    # 3. Resolve output directory & orchestrator configuration
    if args.out_dir:
        out_dir = pathlib.Path(args.out_dir).expanduser().resolve()
    elif args.input:
        out_dir = (DEFAULT_OUT_ROOT / pathlib.Path(args.input).stem).resolve()
    elif args.episode_dir:
        out_dir = (DEFAULT_OUT_ROOT / pathlib.Path(args.episode_dir).name).resolve()
    else:
        out_dir = (DEFAULT_OUT_ROOT / "quick_text").resolve()

    eff_batch_size = int(args.batch_size) if args.batch_size is not None else (
        int(plan.recommended_batch_size) if (engine == "audiocpp" and args.batch_endpoint != "none") else 1
    )

    ocfg = ao.OrchestratorConfig(
        engine=engine,
        server_url=base_url,
        model_id=model_id,
        out_dir=out_dir,
        dict_path=pathlib.Path(args.dict),
        bridge_url=args.bridge_url,
        start_level=int(args.start_level),
        smart_homographs=bool(args.smart_homographs),
        expand_numbers=not bool(args.no_expand_numbers),
        expand_bangkok=bool(args.expand_bangkok),
        apply_scoped_tags=bool(args.scoped_tags),
        raw_only=bool(args.raw_only),
        max_takes=int(args.max_takes),
        per_thresh=float(args.per_thresh),
        max_chars_per_chunk=int(args.max_chars_per_chunk),
        crossfade_ms=float(args.crossfade_ms),
        asr_workers=int(args.asr_workers),
        sort_by_mood=not bool(args.no_sort_mood),
        skip_asr=bool(args.skip_asr),
        batch_endpoint=str(args.batch_endpoint),
        batch_size=max(1, eff_batch_size),
        base_seed=int(args.seed),
        max_tokens=int(args.max_tokens),
        max_audio_frames=int(args.max_audio_frames),
        prefer_vq_codes=not bool(args.no_vq_codes),
        use_previous_takes=bool(args.use_previous_takes),
        enable_polish=not bool(args.no_polish),
        dry_run=bool(args.dry_run),
    )

    progress_cb = (lambda msg: print(f"  [dub] {msg}", file=sys.stderr, flush=True)) if args.verbose else None

    try:
        if args.text:
            txt = args.text.strip()
            if not txt.startswith("<|speaker:"):
                txt = f"<|speaker:0|> {txt}"
            tags = [t.strip() for t in (args.tags or "").split(",") if t.strip()]
            beat = ao.BeatItem(
                beat_id=args.beat_id,
                raw_text=txt,
                speakers=[args.speaker],
                tags=tags,
                mood_hint=args.mood,
            )
            router = ao.ReferenceBankRouter.load(
                args.ref_bank,
                fallback_suite_path=args.fallback_suite_refs,
                ref0_wav=args.ref0_wav, ref0_text=args.ref0_text, ref0_codes=args.ref0_codes,
                ref1_wav=args.ref1_wav, ref1_text=args.ref1_text, ref1_codes=args.ref1_codes,
            )
            dub_summary = ao.run_async_dub([beat], router=router, cfg=ocfg, progress_cb=progress_cb)
        else:
            bid_list = [x.strip() for x in args.beat_ids.split(",") if x.strip()] if args.beat_ids else None
            dub_summary = sea.dub_episode(
                input_path=args.input,
                episode_dir=args.episode_dir,
                merge_voice_plan=args.merge_voice_plan,
                beat_ids=bid_list,
                limit=args.limit,
                ref_bank_path=args.ref_bank,
                fallback_suite_path=args.fallback_suite_refs,
                ref0_wav=args.ref0_wav, ref0_text=args.ref0_text, ref0_codes=args.ref0_codes,
                ref1_wav=args.ref1_wav, ref1_text=args.ref1_text, ref1_codes=args.ref1_codes,
                cfg=ocfg,
                export_manifest_path=args.export_manifest,
                progress_cb=progress_cb,
            )
    finally:
        if args.shutdown_after and started_or_ensured_daemon:
            wd.daemon_stop(state_file)

    total_cli_s = round(time.perf_counter() - t0, 4)
    report: dict[str, Any] = {
        "schema_version": "v3.1",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dry_run": bool(args.dry_run),
        "cli_wall_s": total_cli_s,
        "gpu_plan": plan.to_dict(),
        "daemon": {k: v for k, v in daemon_info.items() if k != "plan"},
        "dub": dub_summary,
    }
    if not args.dry_run or args.summary_out:
        sp = pathlib.Path(args.summary_out) if args.summary_out else (out_dir / "drama3_v3_summary.json")
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        report["summary_out"] = str(sp)
    return report


# --------------------------------------------------------------------------- #
# 100% CPU-Only End-to-End Self-Test (detached mock SSE warm daemon!)
# --------------------------------------------------------------------------- #
_MOCK_DAEMON_CODE = r"""
import base64, http.server, json, math, struct, sys
port = int(sys.argv[1])
sr = 24000
n = sr  # 1.0s clean 220Hz sine
samples = [int(max(-32767, min(32767, round(0.18 * 32767 * math.sin(2 * math.pi * 220 * i / sr))))) for i in range(n)]
b64 = base64.b64encode(struct.pack("<" + "h" * n, *samples)).decode("ascii")

class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            b = b'{"status":"ok","mock":"v3_cli"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        else:
            self.send_response(404)
            self.end_headers()
    def do_POST(self):
        ln = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(ln)
        if self.path == "/v1/tasks/stream":
            raw = (
                'data: {"type":"task.stream.start"}\n\n'
                f'data: {{"type":"task.stream.event","event":{{"audio":{{"sample_rate":{sr},"format":"pcm16","data":"{b64}"}},"is_final":true}}}}\n\n'
                'data: {"type":"task.stream.done","result":{"reached_limit":false}}\n\n'
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        else:
            self.send_response(404)
            self.end_headers()
    def log_message(self, *args):
        pass

http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
"""


def run_self_test() -> int:
    print("[drama3_v3_cli] Running 100% CPU-only end-to-end self-test...")
    passed = 0

    def _ok(name: str) -> None:
        nonlocal passed
        passed += 1
        print(f"  PASS [{name}]")

    ap = build_arg_parser()
    DEFAULT_TMP_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="v3_cli_test_", dir=str(DEFAULT_TMP_DIR)) as td:
        td_p = pathlib.Path(td)
        state_file = td_p / "daemon_state.json"
        log_dir = td_p / "logs"
        beats_json = td_p / "beats.json"
        beats_json.write_text(json.dumps({
            "beats": [
                {"id": "t01", "text": "ราคา 150 บาท ถึงเพลาเย็นแล้ว", "speaker": "narrator", "mood": "neutral", "tags": []},
                {"id": "t02", "text": "รีบวิ่งไปที่ทางออก", "speaker": "narrator", "mood": "urgent_peak", "tags": ["urgent"]},
            ]
        }, ensure_ascii=False, indent=2), encoding="utf-8")

        # 1. --probe-only (simulated 16 GB Linux)
        r_probe = run_pipeline(ap.parse_args([
            "--probe-only", "--model", "auto", "--simulate-vram-mib", "16384",
            "--simulate-os", "linux", "--simulate-backend", "cuda",
        ]))
        assert r_probe["gpu_plan"]["model_key"] == "fullalive"
        assert r_probe["gpu_plan"]["moe_disk_experts"] is False
        _ok("cli_probe_only_simulated_16gb")

        # 2. Full zero-GPU --dry-run (auto-gpu -> daemon cmd -> episode beats -> summary JSON)
        dry_out = td_p / "dry_summary.json"
        r_dry = run_pipeline(ap.parse_args([
            "--input", str(beats_json),
            "--model", "c6b_v2",
            "--simulate-vram-mib", "8192", "--simulate-os", "windows", "--simulate-backend", "cuda",
            "--state-file", str(state_file),
            "--dry-run", "--summary-out", str(dry_out),
        ]))
        assert r_dry["dry_run"] is True and dry_out.is_file()
        assert "หนึ่งร้อยห้าสิบบาท" in r_dry["dub"]["results"][0]["take1_prompt"]
        assert "เพ-ลา" in r_dry["dub"]["results"][0]["take1_prompt"]
        assert not state_file.exists()
        _ok("cli_end_to_end_dry_run")

        # 3. Live detached mock warm daemon: Run 1 starts daemon, Run 2 (`--text`) reuses with load_s == 0.0!
        port = wd.find_free_port("127.0.0.1", 0)
        mock_cmd = [sys.executable, "-c", _MOCK_DAEMON_CODE, str(port)]
        try:
            args1 = ap.parse_args([
                "--input", str(beats_json),
                "--out-dir", str(td_p / "out_run1"),
                "--model", "c6b_v2",
                "--exe", sys.executable,
                "--port", str(port),
                "--simulate-vram-mib", "8192", "--simulate-os", "windows", "--simulate-backend", "cuda",
                "--state-file", str(state_file),
                "--log-dir", str(log_dir),
                "--skip-asr", "--no-polish",
            ])
            r1 = run_pipeline(args1, custom_daemon_cmd=mock_cmd)
            assert r1["daemon"]["reused"] is False and r1["dub"]["beat_count"] == 2
            assert (td_p / "out_run1" / "t01.wav").is_file()
            assert (td_p / "out_run1" / "drama3_v3_summary.json").is_file()
            assert (td_p / "out_run1" / "episode_dub_manifest.json").is_file()
            _ok("cli_run1_start_warm_daemon_and_dub")

            # Run #2: simulate GPU reporting ONLY 700 MiB free (our own Run #1 c6b_v2 CUDA daemon!)
            # MUST reuse Run #1's healthy CUDA daemon with 0.0s load instead of falling back to CPU!
            args2 = ap.parse_args([
                "--text", "สวัสดีครับทดสอบระบบ",
                "--beat-id", "quick_01",
                "--out-dir", str(td_p / "out_run2"),
                "--model", "c6b_v2",
                "--exe", sys.executable,
                "--port", str(port),
                "--simulate-vram-mib", "8192", "--simulate-free-mib", "700",
                "--simulate-os", "windows", "--simulate-backend", "cuda",
                "--state-file", str(state_file),
                "--log-dir", str(log_dir),
                "--skip-asr", "--no-polish",
            ])
            r2 = run_pipeline(args2, custom_daemon_cmd=mock_cmd)
            assert r2["daemon"]["reused"] is True and r2["daemon"]["load_s"] == 0.0
            assert r2["daemon"]["pid"] == r1["daemon"]["pid"]
            assert r2["daemon"]["backend"] == "cuda" and r2["gpu_plan"]["backend"] == "cuda"
            assert (td_p / "out_run2" / "quick_01.wav").is_file()
            _ok("cli_run2_reuse_zero_load_despite_700mib_free")

            # Run #3: dry-run model switch (c6b_v2 -> fullalive) while free=700 MiB must reclaim outgoing VRAM!
            args3 = ap.parse_args([
                "--text", "ทดสอบสลับโมเดล",
                "--model", "fullalive",
                "--simulate-vram-mib", "8192", "--simulate-free-mib", "700",
                "--simulate-os", "windows", "--simulate-backend", "cuda",
                "--state-file", str(state_file),
                "--dry-run",
            ])
            r3 = run_pipeline(args3)
            assert r3["dry_run"] is True and r3["daemon"]["reused"] is False
            assert r3["gpu_plan"]["backend"] == "cuda" and r3["gpu_plan"]["moe_disk_experts"] is True
            assert r3["gpu_plan"]["moe_expert_cache_size"] >= 24
            # Clean shutdown via Run #4 --shutdown-after
            args4 = ap.parse_args([
                "--text", "ปิดเซิร์ฟเวอร์",
                "--beat-id", "bye_01",
                "--out-dir", str(td_p / "out_run4"),
                "--model", "c6b_v2",
                "--exe", sys.executable,
                "--simulate-vram-mib", "8192", "--simulate-free-mib", "700",
                "--simulate-os", "windows", "--simulate-backend", "cuda",
                "--state-file", str(state_file),
                "--log-dir", str(log_dir),
                "--skip-asr", "--no-polish",
                "--shutdown-after",
            ])
            r4 = run_pipeline(args4, custom_daemon_cmd=mock_cmd)
            assert r4["daemon"]["reused"] is True and not state_file.exists()
            _ok("cli_model_switch_reclaim_vram_and_shutdown")
        finally:
            if state_file.exists():
                wd.daemon_stop(state_file)

    print(f"[drama3_v3_cli] ALL {passed}/{passed} SELF-TESTS PASSED!")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Drama-3 Thai V3 Single-Command CLI (auto-GPU -> warm daemon -> async dub -> summary JSON)"
    )
    # Actions / shortcuts
    ap.add_argument("--self-test", action="store_true", help="Run 100%% CPU-only end-to-end self-test")
    ap.add_argument("--probe-only", action="store_true", help="Print auto-GPU hardware plan and exit")
    ap.add_argument("--daemon-status", action="store_true", help="Print warm daemon status and exit")
    ap.add_argument("--stop-daemon", action="store_true", help="Stop tracked warm daemon and exit")
    ap.add_argument("--shutdown-after", action="store_true", help="Stop warm daemon after dubbing completes")
    # Inputs
    ap.add_argument("--text", default=None, help="Single Thai text line to synthesize")
    ap.add_argument("--beat-id", default="beat_001")
    ap.add_argument("--speaker", default="narrator")
    ap.add_argument("--mood", default="neutral")
    ap.add_argument("--tags", default="", help="Comma-separated direction tags for --text")
    ap.add_argument("--input", "-i", default=None, help="Beats / voice_plan / script / test_suite JSON")
    ap.add_argument("--episode-dir", default=None, help="Episode directory (read-only auto-discovery)")
    ap.add_argument("--merge-voice-plan", default=None)
    ap.add_argument("--beat-ids", default=None, help="Comma-separated beat IDs filter")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--export-manifest", default=None)
    ap.add_argument("--out-dir", "-o", default=None)
    ap.add_argument("--summary-out", default=None)
    # Auto-GPU & model
    ap.add_argument("--model", default="auto", help="auto | c6b_v2 | c6b_v2_k6 | fullalive | c6b_v2_w2a16 | c6b_v2_k6_w2a16 | orbiq_oq2m")
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--engine", choices=("auto", "audiocpp", "orbiq"), default="auto")
    ap.add_argument("--backend", default=None, help="Override backend (cuda|vulkan|rocm|metal|cpu)")
    ap.add_argument("--gpu-index", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--context-length", type=int, default=None)
    ap.add_argument("--wddm-reserve-mib", type=int, default=None)
    ap.add_argument("--moe-expert-cache-size", type=int, default=None)
    ap.add_argument("--vram-budget-mb", type=int, default=None, help="Orbiq --vram-budget-mb override")
    ap.add_argument("--uva-zero-copy", action="store_true", default=None)
    ap.add_argument("--no-uva-zero-copy", action="store_false", dest="uva_zero_copy")
    ap.add_argument("--dac-chunk", type=int, default=None, help="Orbiq --dac-chunk override (0=auto, verified fastest)")
    ap.add_argument("--simulate-vram-mib", type=int, default=None)
    ap.add_argument("--simulate-free-mib", type=int, default=None)
    ap.add_argument("--simulate-os", choices=("windows", "linux", "darwin"), default=None)
    ap.add_argument("--simulate-backend", choices=("cuda", "vulkan", "rocm", "metal", "cpu"), default=None)
    # Warm daemon
    ap.add_argument("--server-url", default=None, help="Connect directly to an already-running server URL")
    ap.add_argument("--exe", default=None, help="Override audiocpp_server or orbiq-server executable")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--parallel-jobs", action="store_true", default=None)
    ap.add_argument("--no-parallel-jobs", action="store_false", dest="parallel_jobs")
    ap.add_argument("--idle-unload-ms", type=int, default=0)
    ap.add_argument("--min-free-memory-mb", type=int, default=0)
    ap.add_argument("--reference-cache-dir", default=str(wd.DEFAULT_REF_CACHE_DIR))
    ap.add_argument("--prefill-cache-dir", default=None)
    ap.add_argument("--no-restart-mismatch", action="store_true")
    ap.add_argument("--startup-timeout", type=float, default=480.0)
    ap.add_argument("--state-file", default=str(wd.DEFAULT_STATE_FILE))
    ap.add_argument("--log-dir", default=str(wd.DEFAULT_LOG_DIR))
    # Voice references
    ap.add_argument("--ref-bank", default=None)
    ap.add_argument("--fallback-suite-refs", default=None)
    ap.add_argument("--ref0-wav", default=None)
    ap.add_argument("--ref0-text", default=None)
    ap.add_argument("--ref0-codes", default=None)
    ap.add_argument("--ref1-wav", default=None)
    ap.add_argument("--ref1-text", default=None)
    ap.add_argument("--ref1-codes", default=None)
    ap.add_argument("--no-vq-codes", action="store_true")
    # Async orchestrator & escalation
    ap.add_argument("--dict", default=str(ao.DEFAULT_DICT_PATH))
    ap.add_argument("--bridge-url", default=ao.DEFAULT_BRIDGE_URL)
    ap.add_argument("--start-level", type=int, choices=(0, 1), default=0)
    ap.add_argument("--smart-homographs", action="store_true", default=True)
    ap.add_argument("--no-smart-homographs", action="store_false", dest="smart_homographs")
    ap.add_argument("--no-expand-numbers", action="store_true")
    ap.add_argument("--expand-bangkok", action="store_true")
    ap.add_argument("--scoped-tags", action="store_true")
    ap.add_argument("--raw-only", action="store_true")
    ap.add_argument("--max-takes", type=int, default=3)
    ap.add_argument("--per-thresh", type=float, default=0.0)
    ap.add_argument("--max-chars-per-chunk", type=int, default=320)
    ap.add_argument("--crossfade-ms", type=float, default=40.0)
    ap.add_argument("--asr-workers", type=int, default=6)
    ap.add_argument("--no-sort-mood", action="store_true")
    ap.add_argument("--skip-asr", action="store_true")
    ap.add_argument("--batch-endpoint", choices=("none", "auto", "microbatch", "batch"), default="none")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=960)
    ap.add_argument("--max-audio-frames", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--use-previous-takes", action="store_true")
    ap.add_argument("--no-polish", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--verbose", "-v", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    ag.configure_stdio()
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.daemon_status:
        st = wd.daemon_status(pathlib.Path(args.state_file))
        print(json.dumps(st, ensure_ascii=False, indent=2))
        return 0 if st["healthy"] else 1
    if args.stop_daemon:
        st = wd.daemon_stop(pathlib.Path(args.state_file))
        print(json.dumps(st, ensure_ascii=False, indent=2))
        return 0 if st["ok"] else 1
    if not args.probe_only and not (args.text or args.input or args.episode_dir):
        ap.error("Provide --text, --input, --episode-dir, --probe-only, --daemon-status, --stop-daemon, or --self-test.")

    rep = run_pipeline(args)
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=2))
    elif args.probe_only:
        gp = ag.GpuPlan(**rep["gpu_plan"])
        print(ag.format_plan_human(gp))
    elif args.dry_run:
        gp = rep["gpu_plan"]
        dm = rep["daemon"]
        db = rep["dub"]
        print(
            f"[drama3_v3] DRY-RUN model={gp['model_key']} ({gp['engine']}/{gp['backend']}) "
            f"tier={gp['vram_tier']} reserve={gp['wddm_reserve_mib']}MiB "
            f"disk_exp={gp['moe_disk_experts']} cache={gp['moe_expert_cache_size']}/{gp['min_experts_per_layer']} "
            f"beats={db['beat_count']} url={dm.get('base_url')}"
        )
        if rep.get("summary_out"):
            print(f"  summary: {rep['summary_out']}")
    else:
        tm = rep["dub"]["timings"]
        dm = rep["daemon"]
        print(
            f"[drama3_v3] DONE model={rep['gpu_plan']['model_key']} ({dm.get('engine')}) "
            f"reused={dm.get('reused')} load={dm.get('load_s')}s "
            f"beats={rep['dub']['beat_count']} passed={rep['dub']['passed_count']}/{rep['dub']['beat_count']} "
            f"gpu={tm['gpu_s']:.2f}s asr_saved={tm['asr_overlap_saved_s']:.2f}s "
            f"wall={tm['wall_s']:.2f}s eff_rtf={tm['effective_rtf']} "
            f"summary={rep.get('summary_out')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
