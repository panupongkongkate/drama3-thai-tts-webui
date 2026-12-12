#!/usr/bin/env python3
"""Auto-GPU Hardware Prober & Self-Adapting Launch Planner for Drama-3 Thai V3.

Probes live GPU(s) and system RAM across Windows, Linux, and macOS:
  1. `nvidia-smi` (free/total/used MiB, compute capability `sm_XX`, driver & max CUDA version,
     PCIe link gen/width; supports both classic `CUDA Version:` and `CUDA UMD Version:` headers).
  2. Optional fallback `audiocpp_server --list-devices --json` (read-only device enumeration).
  3. Fallback `rocm-smi` (AMD ROCm GPUs).
  4. Fallback macOS `system_profiler SPDisplaysDataType -json` (Apple Silicon unified Metal).
  5. Host CPU RAM & core count via `psutil` (with stdlib OS fallback).

Computes a safe, self-adapting `GpuPlan` for ANY VRAM tier (`<5`, `6`, `8`, `12`, `16`, `24+` GB)
and any Drama-3 V2/V3 model variant (`c6b_v2`, `c6b_v2_k6`, `fullalive`, `c6b_v2_w2a16`,
`orbiq_oq2m`).

Empirical Windows WDDM guardrail (RTX 3070 Ti 8 GB, `nvidia-smi` verified):
  - Note: `nvidia-smi` `memory.free` **already excludes** active Windows desktop usage
    (DWM/Chrome/apps ~500-1,122 MiB), so reserves apply on top of live free VRAM without
    double-counting desktop allocations.
  - `C6b-v2` 40/40 GPU-resident (`disk_experts=False`) peaks at ~6,765/8,192 MiB (~5.7-5.9 GiB
    delta, ~1,253 MiB free, 0 spill, 0.348-0.378x RTF) -> `900 MiB` static resident reserve.
  - `V2-FullAlive` at `moe_expert_cache_size=72` dropped free VRAM to `692 MiB` -> Windows WDDM
    shared-memory thrash caused **12.0-13.4x RTF stalls**. Reducing to `cache=56` kept `968 MiB`
    free -> **0.855-0.894x RTF with ZERO stalls** -> `1000 MiB` paged reserve (`950 MiB` Orbiq).
  - `moe_expert_cache_size = floor((free - reserve - base_mib) / per_exp_mib)` is strictly clamped
    to `<= min(E_l)` (`46` for `C6b-v2`, `234` for `V2-FullAlive`)!

100% public-safe (zero private paths, zero secrets, strictly cross-platform & F:-local temp).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import pathlib
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from typing import Any

V3_DIR = pathlib.Path(__file__).resolve().parent
WORK_ROOT = V3_DIR.parent
V2_DIR = WORK_ROOT / "v2"
V4_DIR = WORK_ROOT / "v4"
DEFAULT_TMP_DIR = V3_DIR / "tmp"

# Enforce local temp directory (avoids polluting system drive on portable installs)
os.environ.setdefault("TEMP", str(DEFAULT_TMP_DIR))
os.environ.setdefault("TMP", str(DEFAULT_TMP_DIR))

try:
    import psutil  # type: ignore
except Exception:
    psutil = None  # type: ignore

# --------------------------------------------------------------------------- #
# Constants & Empirical Model Specifications
# --------------------------------------------------------------------------- #
# Note: `nvidia-smi` memory.free already excludes active desktop VRAM (DWM/browsers/apps).
WINDOWS_WDDM_RESIDENT_RESERVE_MIB = 900   # Static 40/40 GPU-resident models (zero dynamic paging)
WINDOWS_WDDM_PAGED_RESERVE_MIB = 1000     # Paged `moe_disk_experts=True` models (prevents 12-13.4x stall)
WINDOWS_WDDM_4GB_V4_RESERVE_MIB = 128     # V4 static 40/40 resident models on 4 GB tier (free already excludes DWM)
V4_CONVT_Q4_VS_Q8_SAVINGS_MIB = 13.57     # Prepacked ConvTranspose1d col2im Q8_0 (28.83M) -> Q4_0 (15.26M)
MIN_WINDOWS_WDDM_RESERVE_MIB = WINDOWS_WDDM_RESIDENT_RESERVE_MIB
DEFAULT_RESERVE_BY_OS: dict[str, int] = {
    "windows": 950,
    "linux": 400,
    "darwin": 512,
}

# DeltaNet SSM (60.0 MiB) + conv1d (1.41 MiB) are constant w.r.t. context length;
# full-attn backbone KV (30.0 MiB @ 1536) + audio tower KV (39.0 MiB @ 1536) scale linearly.
BASE_CTX_REF = 1536
SSM_CONV_CONST_MIB = 61.41
ATTN_KV_AT_1536_MIB = 69.0
BATCH_SLOT_WORKSPACE_MIB = 40.0
MIN_GPU_DAC_CACHE_SLOTS = 24
MIN_VIABLE_CACHE_SLOTS = 8


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    engine: str  # "audiocpp" | "orbiq"
    quant_label: str
    top_k: int
    total_experts: int
    min_experts_per_layer: int
    num_paged_layers: int
    non_expert_mib: float
    l00_experts_mib: float
    routed_l1_39_mib: float
    per_expert_slot_mib: float  # MiB across all paged layers per +1 `moe_expert_cache_size`
    gpu_dac_mib: float
    runtime_scratch_mib: float
    paged_runtime_overhead_mib: float  # Extra pinned staging / CUDA runtime overhead when paging
    approx_disk_mib: float
    requires_sm_min: tuple[int, int] | None = None
    default_rel_candidates: tuple[str, ...] = ()
    notes: str = ""
    is_v4: bool = False
    cpu_dac_extra_savings_mib: float = 0.0


MODEL_SPECS: dict[str, ModelSpec] = {
    "c6b_v2": ModelSpec(
        key="c6b_v2",
        display_name="C6b-v2-gpudac (open IQ2_XS + Q6_K tower, top_k=8)",
        engine="audiocpp",
        quant_label="iq2_xs",
        top_k=8,
        total_experts=2934,
        min_experts_per_layer=46,
        num_paged_layers=39,
        non_expert_mib=1808.74,
        l00_experts_mib=432.00,
        routed_l1_39_mib=2322.33,
        per_expert_slot_mib=33.8203,  # 39 * 0.8671875 MiB
        gpu_dac_mib=856.00,
        runtime_scratch_mib=220.00,  # Calibrated w/ 900 MiB free-VRAM reserve: 40/40 resident down to ~6,670 MiB free
        paged_runtime_overhead_mib=520.00,
        approx_disk_mib=6056.92,
        default_rel_candidates=(
            "v3/models/C6b-v2-gpudac_open_iq2xs_tq6k.gguf",
            "v2/models/C6b-v2-gpudac_open_iq2xs_tq6k.gguf",
        ),
        notes="40/40 GPU-resident on 8 GB VRAM with zero PCIe paging (~6.2-6.4 GiB delta).",
    ),
    "c6b_v2_k6": ModelSpec(
        key="c6b_v2_k6",
        display_name="C6b-v2-gpudac top_k=6 (open IQ2_XS + Q6_K tower)",
        engine="audiocpp",
        quant_label="iq2_xs",
        top_k=6,
        total_experts=2934,
        min_experts_per_layer=46,
        num_paged_layers=39,
        non_expert_mib=1808.74,
        l00_experts_mib=432.00,
        routed_l1_39_mib=2322.33,
        per_expert_slot_mib=33.8203,
        gpu_dac_mib=856.00,
        runtime_scratch_mib=205.00,
        paged_runtime_overhead_mib=490.00,
        approx_disk_mib=6056.92,
        default_rel_candidates=(
            "v3/models/C6b-v2-gpudac_k6_open_iq2xs_tq6k.gguf",
            "v2/models/C6b-v2-gpudac_k6_open_iq2xs_tq6k.gguf",
        ),
        notes="Same footprint as c6b_v2 with 25% fewer active routed experts per step (k=6 vs k=8).",
    ),
    "fullalive": ModelSpec(
        key="fullalive",
        display_name="V2-FullAlive (100% alive 9,899/10,240 exp, open IQ2_XS + Q6_K tower)",
        engine="audiocpp",
        quant_label="iq2_xs",
        top_k=8,
        total_experts=9899,
        min_experts_per_layer=234,
        num_paged_layers=40,
        non_expert_mib=1863.16,
        l00_experts_mib=432.00,
        routed_l1_39_mib=8362.29,
        # Empirical RTX 3070 Ti calibration: cache=56 -> 6527 MiB delta (968 MiB free, 0.855-0.894x RTF);
        # cache=72 -> 692 MiB free -> 12-13.4x WDDM thrash stall!
        per_expert_slot_mib=35.5078,  # 39 * 0.8671875 + 1.6875 (L00 Q4_K slot)
        gpu_dac_mib=856.00,
        runtime_scratch_mib=600.00,
        paged_runtime_overhead_mib=1520.00,  # Calibrated w/ 1000 MiB paged reserve: cache 47-59 across 7070-7495 free (0 stalls)
        approx_disk_mib=12151.30,
        default_rel_candidates=(
            "v3/models/V2-FullAlive_open_iq2xs_tq6k.gguf",
            "v2/models/V2-FullAlive_open_iq2xs_tq6k.gguf",
        ),
        notes="Full 9,899-expert fidelity; uses pinned-RAM LRU hot-expert paging on <=12 GB VRAM.",
    ),
    "c6b_v2_w2a16": ModelSpec(
        key="c6b_v2_w2a16",
        display_name="C6b-v2-W2A16 (Tier-3 lookup-free Q2_LF 2.50 bpw, top_k=8 + Q6_K tower)",
        engine="audiocpp",
        quant_label="q2_lf",
        top_k=8,
        total_experts=2934,
        min_experts_per_layer=46,
        num_paged_layers=39,
        non_expert_mib=1808.74,
        l00_experts_mib=432.00,
        routed_l1_39_mib=2510.62,  # Verified: 2942.62 - 432.00 MiB (+188.3 MiB vs IQ2_XS, 80B/256 16B-aligned)
        per_expert_slot_mib=36.5625,  # 33.8203 * (2.50 / 2.3125)
        gpu_dac_mib=856.00,
        runtime_scratch_mib=220.00,  # Matches c6b_v2 calibration (40/40 resident down to ~6,858 MiB free)
        paged_runtime_overhead_mib=460.00,
        approx_disk_mib=6245.22,  # Verified: 6,548,588,256 B = 6.099 GiB
        requires_sm_min=(6, 1),
        default_rel_candidates=(
            "v3/models/C6b-v2-gpudac_open_q2lf_tq6k.gguf",
        ),
        notes="Lookup-free ALU Q2_LF (opt1 80B/256, 0B LUT, -23.2% hMSE vs IQ2_XS); sm_61+ with patched server.",
    ),
    "c6b_v2_k6_w2a16": ModelSpec(
        key="c6b_v2_k6_w2a16",
        display_name="C6b-v2-W2A16 top_k=6 (Tier-3 lookup-free Q2_LF 2.50 bpw + Q6_K tower)",
        engine="audiocpp",
        quant_label="q2_lf",
        top_k=6,
        total_experts=2934,
        min_experts_per_layer=46,
        num_paged_layers=39,
        non_expert_mib=1808.74,
        l00_experts_mib=432.00,
        routed_l1_39_mib=2510.62,
        per_expert_slot_mib=36.5625,
        gpu_dac_mib=856.00,
        runtime_scratch_mib=205.00,
        paged_runtime_overhead_mib=440.00,
        approx_disk_mib=6245.22,  # 1-byte top_k=8->6 sibling of C6b-v2-gpudac_open_q2lf_tq6k.gguf
        requires_sm_min=(6, 1),
        default_rel_candidates=(
            "v3/models/C6b-v2-gpudac_k6_open_q2lf_tq6k.gguf",
        ),
        notes="Same Q2_LF 6.099 GiB footprint with 25% fewer active routed experts per frame (top_k=6); sm_61+.",
    ),
    "c6b_v4_anygpu": ModelSpec(
        key="c6b_v4_anygpu",
        display_name="Drama-3 Thai Any GPU (V4 L4c-AnyGPU 3.05 GiB, 1,980 exp k=6, Q4_K+Q4/Q8 DAC)",
        engine="audiocpp",
        quant_label="q2_lf",
        top_k=6,
        total_experts=1980,
        min_experts_per_layer=24,
        num_paged_layers=39,
        non_expert_mib=1235.41,   # bb_dense+router 712.28 + tower 523.13 (CPU packed13312 cb_emb 27.625 MiB in RAM)
        l00_experts_mib=150.00,   # L0: 160 Q2_LF experts
        routed_l1_39_mib=1299.83, # L1..39: 1,820 exp (666 prot L1..11,36..39 iq2_xxs/q2_lf + 1,154 mid L12..35 iq1_s/iq2_xxs)
        per_expert_slot_mib=27.85,
        gpu_dac_mib=153.97,       # Patch 0004: lazy CPU encoder + Q8_0 ConvT col2im (-13.57M -> 140.40M w/ q4_0 on <=4600M)
        runtime_scratch_mib=341.54,  # Live-calibrated: 3,248.0 MiB peak w/ f32 GDN + q4_0 KV + q4_0 ConvT (~3,279M w/ q8_0)
        paged_runtime_overhead_mib=360.00,
        approx_disk_mib=3125.52,  # 3,277,342,656 B (3.052 GiB)
        requires_sm_min=(6, 1),
        default_rel_candidates=(
            "v4/models/drama3-thai-anygpu-4gb.gguf",
            "v4/models/L4c-AnyGPU_s300_k6.gguf",
        ),
        notes="Official V4 flagship (0.413% 3-seed CER, 0.237% s42, 4.39x RT B=4); ~3,248 MiB peak <=3,379 MiB on GTX 1050 Ti 4 GB (sm_61+).",
        is_v4=True,
        cpu_dac_extra_savings_mib=55.0,
    ),
    "v4_l2_balanced": ModelSpec(
        key="v4_l2_balanced",
        display_name="Drama-3 Thai V4 L2-Balanced (3.08 GiB, 1,845 exp 0% 1-bit k=6, Q4_K+Q4/Q8 DAC)",
        engine="audiocpp",
        quant_label="q2_lf",
        top_k=6,
        total_experts=1845,
        min_experts_per_layer=16,
        num_paged_layers=39,
        non_expert_mib=1234.35,   # bb_dense+router 711.22 + tower 523.13 (CPU packed13312 cb_emb 27.625 MiB in RAM)
        l00_experts_mib=120.00,   # L0: 128 Q2_LF experts
        routed_l1_39_mib=1361.35, # L1..39: 1,717 experts (gate_up IQ2_XXS, protected down Q2_LF)
        per_expert_slot_mib=30.89,
        gpu_dac_mib=153.97,       # Patch 0004: lazy CPU encoder + Q8_0 ConvT col2im (-13.57M w/ q4_0)
        runtime_scratch_mib=320.00,
        paged_runtime_overhead_mib=360.00,
        approx_disk_mib=3155.99,  # 3,309,291,456 B (3.082 GiB)
        requires_sm_min=(6, 1),
        default_rel_candidates=(
            "v4/models/L2-Balanced_s300_k6.gguf",
        ),
        notes="Zero-1-bit V4 sibling (1,845 exp, 40/40 GPU-resident <=3,379 MiB peak on GTX 1050 Ti 4 GB).",
        is_v4=True,
        cpu_dac_extra_savings_mib=55.0,
    ),
    "v4_l2c_cpudac": ModelSpec(
        key="v4_l2c_cpudac",
        display_name="Drama-3 Thai V4 L2c-CpuDac (3.31 GiB, 2,135 exp k=6, CPU DAC on 4 GB / GPU DAC on 6+ GB)",
        engine="audiocpp",
        quant_label="q2_lf",
        top_k=6,
        total_experts=2135,
        min_experts_per_layer=24,
        num_paged_layers=39,
        non_expert_mib=1236.62,   # bb_dense+router 713.49 + tower 523.13
        l00_experts_mib=150.00,   # L0: 160 Q2_LF experts
        routed_l1_39_mib=1568.06, # L1..39: 1,975 experts
        per_expert_slot_mib=30.89,
        gpu_dac_mib=153.97,
        runtime_scratch_mib=320.00,
        paged_runtime_overhead_mib=360.00,
        approx_disk_mib=3394.96,  # 3,559,876,544 B (3.315 GiB)
        requires_sm_min=(6, 1),
        default_rel_candidates=(
            "v4/models/L2c-CpuDac_s300_k6.gguf",
        ),
        notes="Higher-capacity 2,135-expert V4 sibling; auto-selects 40/40 GPU backbone + CPU DAC (~3,318 MiB) on 4 GB GPUs.",
        is_v4=True,
        cpu_dac_extra_savings_mib=55.0,
    ),
    "v4_l4_mixsub2": ModelSpec(
        key="v4_l4_mixsub2",
        display_name="Drama-3 Thai V4 L4-MixSub2 (3.07 GiB, 2,080 exp sub-2bpw mix k=6, GPU DAC)",
        engine="audiocpp",
        quant_label="q2_lf",
        top_k=6,
        total_experts=2080,
        min_experts_per_layer=24,
        num_paged_layers=39,
        non_expert_mib=1236.19,
        l00_experts_mib=150.00,
        routed_l1_39_mib=1318.13,
        per_expert_slot_mib=27.35,
        gpu_dac_mib=153.97,
        runtime_scratch_mib=320.00,
        paged_runtime_overhead_mib=360.00,
        approx_disk_mib=3144.60,
        requires_sm_min=(6, 1),
        default_rel_candidates=(
            "v4/models/L4-MixSub2_s300_k6.gguf",
        ),
        notes="2,080-expert sub-2bpw V4 sibling; fits 40/40 GPU-resident + GPU DAC (~3,276 MiB) on GTX 1050 Ti 4 GB.",
        is_v4=True,
        cpu_dac_extra_savings_mib=55.0,
    ),
    "orbiq_oq2m": ModelSpec(
        key="orbiq_oq2m",
        display_name="Orbiq Drama-3 OQ2_M (256-exp zero-copy UVA + dual CUDA graphs)",
        engine="orbiq",
        quant_label="OQ2_M",
        top_k=8,
        total_experts=10240,
        min_experts_per_layer=256,
        num_paged_layers=40,
        non_expert_mib=1950.00,
        l00_experts_mib=432.00,
        routed_l1_39_mib=7528.00,
        per_expert_slot_mib=30.00,
        gpu_dac_mib=900.00,
        runtime_scratch_mib=550.00,
        paged_runtime_overhead_mib=450.00,
        approx_disk_mib=11694.00,  # 9910 MiB .omoe + 1784 MiB codec.pth
        requires_sm_min=(7, 5),
        default_rel_candidates=(
            "v3/orbiq/model",
            "v2/orbiq/model",
        ),
        notes="Orbiq Engine v0.1.1 CUDA backend; Tier H + UVA zero-copy on 6-10 GB, Tier M on 12 GB, Tier S on 16+ GB.",
    ),
}

MODEL_ALIASES: dict[str, str] = {
    "c6b": "c6b_v2",
    "c6b-v2": "c6b_v2",
    "c6b_v2": "c6b_v2",
    "c6b_v2_k8": "c6b_v2",
    "c6b-k6": "c6b_v2_k6",
    "c6b_v2_k6": "c6b_v2_k6",
    "fullalive": "fullalive",
    "full-alive": "fullalive",
    "v2-fullalive": "fullalive",
    "v2_fullalive": "fullalive",
    "w2a16": "c6b_v2_w2a16",
    "q2_lf": "c6b_v2_w2a16",
    "c6b-w2a16": "c6b_v2_w2a16",
    "c6b_v2_w2a16": "c6b_v2_w2a16",
    "c6b_v2_k8_w2a16": "c6b_v2_w2a16",
    "w2a16-k6": "c6b_v2_k6_w2a16",
    "q2_lf_k6": "c6b_v2_k6_w2a16",
    "c6b-k6-w2a16": "c6b_v2_k6_w2a16",
    "c6b_v2_k6_w2a16": "c6b_v2_k6_w2a16",
    "c6b_v2_w2a16_k6": "c6b_v2_k6_w2a16",
    "orbiq": "orbiq_oq2m",
    "oq2_m": "orbiq_oq2m",
    "orbiq-oq2m": "orbiq_oq2m",
    "orbiq_oq2m": "orbiq_oq2m",
    # Friendly product-tier aliases (Pro / Turbo / Max)
    "pro": "c6b_v2_k6_w2a16",
    "drama3-thai-pro": "c6b_v2_k6_w2a16",
    "drama3_thai_pro": "c6b_v2_k6_w2a16",
    "pro-k8": "c6b_v2_w2a16",
    "pro_k8": "c6b_v2_w2a16",
    "turbo": "c6b_v2",
    "drama3-thai-turbo": "c6b_v2",
    "drama3_thai_turbo": "c6b_v2",
    "turbo-k6": "c6b_v2_k6",
    "turbo_k6": "c6b_v2_k6",
    "max": "fullalive",
    "drama3-thai-max": "fullalive",
    "drama3_thai_max": "fullalive",
    # V4 Any GPU (4 GB GTX 1050 Ti+) & sibling aliases
    "anygpu": "c6b_v4_anygpu",
    "any-gpu": "c6b_v4_anygpu",
    "any_gpu": "c6b_v4_anygpu",
    "drama3-thai-anygpu": "c6b_v4_anygpu",
    "drama3_thai_anygpu": "c6b_v4_anygpu",
    "lite": "c6b_v4_anygpu",
    "drama3-thai-lite": "c6b_v4_anygpu",
    "drama3_thai_lite": "c6b_v4_anygpu",
    "4gb": "c6b_v4_anygpu",
    "c6b_v4_anygpu": "c6b_v4_anygpu",
    "c6b-v4-anygpu": "c6b_v4_anygpu",
    "l4c": "c6b_v4_anygpu",
    "l4c-anygpu": "c6b_v4_anygpu",
    "l4c_anygpu": "c6b_v4_anygpu",
    "v4_l2_balanced": "v4_l2_balanced",
    "v4-l2-balanced": "v4_l2_balanced",
    "l2-balanced": "v4_l2_balanced",
    "l2_balanced": "v4_l2_balanced",
    "l2": "v4_l2_balanced",
    "v4_l2c_cpudac": "v4_l2c_cpudac",
    "v4-l2c-cpudac": "v4_l2c_cpudac",
    "l2c-cpudac": "v4_l2c_cpudac",
    "l2c_cpudac": "v4_l2c_cpudac",
    "l2c": "v4_l2c_cpudac",
    "anygpu-cpudac": "v4_l2c_cpudac",
    "v4_l4_mixsub2": "v4_l4_mixsub2",
    "v4-l4-mixsub2": "v4_l4_mixsub2",
    "l4-mixsub2": "v4_l4_mixsub2",
    "l4_mixsub2": "v4_l4_mixsub2",
    "l4": "v4_l4_mixsub2",
}


# --------------------------------------------------------------------------- #
# Dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class GpuDevice:
    index: int
    name: str
    vendor: str  # "nvidia" | "amd" | "apple" | "intel" | "cpu" | "unknown"
    backend: str  # "cuda" | "rocm" | "metal" | "vulkan" | "cpu"
    vram_total_mib: int
    vram_free_mib: int
    vram_used_mib: int
    compute_cap: str | None = None
    sm_arch: str | None = None
    driver_version: str | None = None
    cuda_version: str | None = None
    pcie_gen: int | None = None
    pcie_width: int | None = None
    unified_memory: bool = False
    probe_source: str = "unknown"


@dataclass
class HostHardware:
    os_name: str  # "windows" | "linux" | "darwin"
    arch: str
    cpu_cores_physical: int
    cpu_cores_logical: int
    ram_total_mib: int
    ram_available_mib: int
    gpus: list[GpuDevice] = field(default_factory=list)
    probe_notes: list[str] = field(default_factory=list)
    simulated: bool = False


@dataclass
class GpuPlan:
    model_key: str
    model_display_name: str
    model_path: str | None
    engine: str  # "audiocpp" | "orbiq"
    os_name: str  # "windows" | "linux" | "darwin"
    backend: str  # "cuda" | "vulkan" | "rocm" | "metal" | "cpu"
    device_name: str
    device_index: int
    compute_cap: str | None
    sm_arch: str | None
    driver_version: str | None
    cuda_version: str | None
    pcie_gen: int | None
    pcie_width: int | None
    vram_total_mib: int
    vram_free_mib: int
    vram_used_mib: int
    system_ram_total_mib: int
    system_ram_available_mib: int
    vram_tier: str
    wddm_reserve_mib: int
    usable_vram_mib: int
    base_mib: float
    per_expert_slot_mib: float
    min_experts_per_layer: int
    moe_disk_experts: bool
    moe_pin_experts: bool
    moe_expert_cache_size: int
    moe_cpu_expert_layers: int
    codec_backend: str  # "same" | "cpu"
    codec_batch_frames: int
    codec_async_decode: bool
    perf_mode: str
    context_length: int
    backbone_prefill_cache_mb: int
    reuse_reference_prefill: bool
    kv_per_slot_mib: float
    recommended_batch_size: int
    estimated_peak_vram_mib: float
    estimated_free_after_load_mib: float
    threads: int
    orbiq_tier: str | None
    orbiq_vram_budget_mb: int
    orbiq_uva_zero_copy: bool
    orbiq_dac_chunk: int
    orbiq_max_audio_frames: int
    audiocpp_session_options: dict[str, str]
    orbiq_cli_flags: list[str]
    supports_w2a16_cuda: bool
    probe_source: str
    simulated: bool = False
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    server_exe: str | None = None
    server_exe_source: str | None = None
    extra_env: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def normalize_os_name(raw: str | None = None) -> str:
    s = (raw or platform.system() or "").strip().lower()
    if s.startswith("win"):
        return "windows"
    if s in ("darwin", "mac", "macos", "osx"):
        return "darwin"
    return "linux"


def parse_sm_tuple(compute_cap: str | None) -> tuple[int, int] | None:
    if not compute_cap:
        return None
    m = re.match(r"^\s*(?:sm_)?(\d+)\.(\d+)\s*$", str(compute_cap).strip(), re.I)
    if m:
        return int(m.group(1)), int(m.group(2))
    m2 = re.match(r"^\s*sm_(\d)(\d+)\s*$", str(compute_cap).strip(), re.I)
    if m2:
        return int(m2.group(1)), int(m2.group(2))
    return None


def compute_cap_to_sm_arch(compute_cap: str | None) -> str | None:
    tup = parse_sm_tuple(compute_cap)
    if not tup:
        return None
    return f"sm_{tup[0]}{tup[1]}"


def _safe_int(val: Any) -> int | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in ("n/a", "[n/a]", "[not supported]", "none", "unknown"):
        return None
    m = re.search(r"[-+]?\d+(?:\.\d+)?", s)
    if not m:
        return None
    return int(round(float(m.group(0))))


def kv_mib_for_context(context_length: int, kv_cache_type: str = "f16") -> float:
    """Compute exact per-slot KV + DeltaNet SSM/conv memory in MiB for `context_length` and `kv_cache_type`."""
    ctx = max(512, int(context_length))
    kt = (kv_cache_type or "f16").strip().lower()
    scale = {"f32": 2.0, "f16": 1.0, "q8_0": 34.0 / 64.0, "q4_0": 18.0 / 64.0}.get(kt, 1.0)
    return round(SSM_CONV_CONST_MIB + ATTN_KV_AT_1536_MIB * (ctx / float(BASE_CTX_REF)) * scale, 2)


def classify_vram_tier(total_mib: int, backend: str) -> str:
    if backend == "cpu" or total_mib <= 0:
        return "cpu"
    if total_mib < 5120:
        return "<5GB"
    if total_mib < 7168:
        return "6GB"
    if total_mib < 10752:
        return "8GB"
    if total_mib < 14336:
        return "12GB"
    if total_mib < 21504:
        return "16GB"
    return "24GB+"


def canonical_model_key(name: str) -> str:
    k = (name or "auto").strip().lower()
    if k == "auto":
        return "auto"
    if k in MODEL_ALIASES:
        return MODEL_ALIASES[k]
    raise ValueError(
        f"Unknown model key {name!r}. Valid: auto, {', '.join(sorted(MODEL_SPECS.keys()))}"
    )


def resolve_model_path(model_key: str, override: str | pathlib.Path | None = None) -> pathlib.Path | None:
    if override:
        return pathlib.Path(override).expanduser().resolve()
    spec = MODEL_SPECS.get(model_key)
    if not spec:
        return None
    for rel in spec.default_rel_candidates:
        cand = WORK_ROOT / rel
        if cand.exists():
            return cand.resolve()
    return (WORK_ROOT / spec.default_rel_candidates[0]).resolve() if spec.default_rel_candidates else None


def read_min_experts_from_meta(model_path: pathlib.Path | None) -> int | None:
    """Read `counts.min_e` from an adjacent `.gguf.meta.json` if present (read-only)."""
    if model_path is None:
        return None
    meta = pathlib.Path(str(model_path) + ".meta.json")
    if not meta.is_file():
        return None
    try:
        data = json.loads(meta.read_text(encoding="utf-8"))
        counts = data.get("counts") if isinstance(data.get("counts"), dict) else {}
        if isinstance(counts.get("min_e"), int) and counts["min_e"] >= 8:
            return int(counts["min_e"])
        ve = data.get("vram_estimate") if isinstance(data.get("vram_estimate"), dict) else {}
        if isinstance(ve.get("max_safe_expert_cache_size"), int) and ve["max_safe_expert_cache_size"] >= 8:
            return int(ve["max_safe_expert_cache_size"])
        epl = data.get("e_per_layer")
        if isinstance(epl, list) and epl and all(isinstance(x, int) and x >= 8 for x in epl):
            return int(min(epl))
    except Exception:
        return None
    return None


def v3_bin_supports_q2_lf(v3_bin_dir: pathlib.Path | None = None) -> bool:
    """Return True if `v3/bin/audiocpp_server` exists and is not explicitly a Tier-2-only build."""
    bdir = v3_bin_dir or (V3_DIR / "bin")
    exe_name = "audiocpp_server.exe" if normalize_os_name() == "windows" else "audiocpp_server"
    if not (bdir / exe_name).is_file():
        return False
    info = bdir / "BUILD_INFO.txt"
    if not info.is_file():
        return True
    try:
        txt = info.read_text(encoding="utf-8", errors="replace").lower()
    except Exception:
        return True
    if any(tok in txt for tok in ("v3-combined", "q2_lf", "0002-tier3", "tier3")):
        return True
    if "v3-tier2" in txt:
        return False
    return True


def resolve_server_exe(
    engine: str,
    *,
    quant_label: str = "",
    prefer_v4: bool = False,
) -> tuple[pathlib.Path | None, str]:
    """Resolve `audiocpp_server` (preferring `v4/bin`->`v4/bin_multi`->`v4/build/bin` for V4 models, else `v3/bin/`) or `orbiq-server`."""
    is_win = normalize_os_name() == "windows"
    if engine == "orbiq":
        name = "orbiq-server.exe" if is_win else "orbiq-server"
        for src_label, root in (("v3_bin", V3_DIR / "bin"), ("v3_orbiq", V3_DIR / "orbiq" / "bin"), ("v2_orbiq", V2_DIR / "orbiq" / "bin")):
            for cand in (root / name, root / "bin" / name):
                if cand.is_file():
                    return cand.resolve(), src_label
        found = shutil.which(name)
        return (pathlib.Path(found).resolve(), "path") if found else (None, "missing")

    name = "audiocpp_server.exe" if is_win else "audiocpp_server"
    if prefer_v4:
        for src_label, v4_cand in (
            ("v4_bin", V4_DIR / "bin" / name),
            ("v4_bin_multi", V4_DIR / "bin_multi" / name),
            ("v4_build_bin", V4_DIR / "build" / "bin" / name),
        ):
            if v4_cand.is_file():
                return v4_cand.resolve(), src_label
    v3_cand = V3_DIR / "bin" / name
    if v3_cand.is_file():
        return v3_cand.resolve(), "v3_bin"
    stock_cand = WORK_ROOT / "audiocpp" / "bin" / name
    if stock_cand.is_file():
        return stock_cand.resolve(), ("stock_missing_q2_lf" if quant_label == "q2_lf" else "stock_audiocpp_bin")
    found = shutil.which(name)
    if found:
        return pathlib.Path(found).resolve(), "path"
    if prefer_v4:
        return (V4_DIR / "bin" / name).resolve(), "missing_v4_bin"
    return (v3_cand.resolve(), "missing_v3_bin") if quant_label == "q2_lf" else (None, "missing")


def probe_system_memory_and_cpu() -> tuple[int, int, int, int]:
    """Return `(phys_cores, logical_cores, ram_total_mib, ram_avail_mib)`."""
    logical = os.cpu_count() or 4
    phys = max(1, logical // 2)
    if psutil is not None:
        try:
            vm = psutil.virtual_memory()
            phys = psutil.cpu_count(logical=False) or phys
            logical = psutil.cpu_count(logical=True) or logical
            return (
                int(phys),
                int(logical),
                int(vm.total // (1024 * 1024)),
                int(vm.available // (1024 * 1024)),
            )
        except Exception:
            pass

    os_n = normalize_os_name()
    if os_n == "windows":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
                return (
                    int(phys),
                    int(logical),
                    int(st.ullTotalPhys // (1024 * 1024)),
                    int(st.ullAvailPhys // (1024 * 1024)),
                )
        except Exception:
            pass
    elif os_n == "linux":
        try:
            mi = pathlib.Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace")
            mt = re.search(r"MemTotal:\s+(\d+)\s+kB", mi)
            ma = re.search(r"MemAvailable:\s+(\d+)\s+kB", mi)
            if mt:
                tot = int(mt.group(1)) // 1024
                avail = int(ma.group(1)) // 1024 if ma else int(tot * 0.65)
                return int(phys), int(logical), tot, avail
        except Exception:
            pass
    elif os_n == "darwin":
        try:
            r = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=3)
            if r.returncode == 0:
                tot = int(r.stdout.strip()) // (1024 * 1024)
                return int(phys), int(logical), tot, int(tot * 0.70)
        except Exception:
            pass
    return int(phys), int(logical), 16384, 10240


# --------------------------------------------------------------------------- #
# Device Probe Parsers (pure functions for deterministic unit testing)
# --------------------------------------------------------------------------- #
def parse_nvidia_smi_header_cuda(header_text: str) -> str | None:
    """Parse max driver CUDA version from `nvidia-smi` banner (classic or UMD)."""
    m = re.search(r"CUDA(?:\s+UMD)?\s+Version:\s*([0-9]+\.[0-9]+)", header_text or "", re.I)
    return m.group(1) if m else None


def parse_nvidia_smi_csv(csv_text: str, cuda_version: str | None = None) -> list[GpuDevice]:
    """Parse `nvidia-smi --query-gpu=index,name,memory.total,memory.free,memory.used,compute_cap,driver_version,pcie.link.gen.current,pcie.link.width.current`."""
    gpus: list[GpuDevice] = []
    for raw_line in (csv_text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        idx = _safe_int(parts[0])
        name = parts[1]
        tot = _safe_int(parts[2])
        free = _safe_int(parts[3])
        used = _safe_int(parts[4])
        if idx is None or tot is None:
            continue
        used_v = used if used is not None else max(0, tot - (free or 0))
        free_v = free if free is not None else max(0, tot - used_v)
        cc = parts[5].strip() if len(parts) > 5 and parts[5].strip() not in ("", "N/A", "[N/A]") else None
        drv = parts[6].strip() if len(parts) > 6 and parts[6].strip() not in ("", "N/A", "[N/A]") else None
        pcie_g = _safe_int(parts[7]) if len(parts) > 7 else None
        pcie_w = _safe_int(parts[8]) if len(parts) > 8 else None
        gpus.append(
            GpuDevice(
                index=idx,
                name=name,
                vendor="nvidia",
                backend="cuda",
                vram_total_mib=tot,
                vram_free_mib=free_v,
                vram_used_mib=used_v,
                compute_cap=cc,
                sm_arch=compute_cap_to_sm_arch(cc),
                driver_version=drv,
                cuda_version=cuda_version,
                pcie_gen=pcie_g,
                pcie_width=pcie_w,
                unified_memory=False,
                probe_source="nvidia-smi",
            )
        )
    return gpus


def parse_audiocpp_list_devices_json(raw_json: str) -> list[GpuDevice]:
    """Parse output from `audiocpp_server --list-devices --json` across schema variants."""
    text = (raw_json or "").strip()
    if not text:
        return []
    # Strip any leading log noise before `[` or `{`
    first_obj = min((i for i in (text.find("["), text.find("{")) if i >= 0), default=-1)
    if first_obj < 0:
        return []
    try:
        data = json.loads(text[first_obj:])
    except json.JSONDecodeError:
        return []
    items = data if isinstance(data, list) else (data.get("devices") or data.get("backends") or [])
    gpus: list[GpuDevice] = []
    for i, d in enumerate(items):
        if not isinstance(d, dict):
            continue
        backend_raw = str(d.get("backend") or d.get("type") or "").strip().lower()
        name = str(d.get("description") or d.get("name") or f"device-{i}").strip()
        name_l = name.lower()
        if backend_raw in ("cpu",) or ("cpu" in name_l and backend_raw == ""):
            continue
        if backend_raw in ("hip", "rocm"):
            backend = "rocm"
            vendor = "amd"
        elif backend_raw == "cuda" or "nvidia" in name_l or "geforce" in name_l or "rtx" in name_l:
            backend = "cuda"
            vendor = "nvidia"
        elif backend_raw == "metal" or "apple" in name_l:
            backend = "metal"
            vendor = "apple"
        elif backend_raw in ("vulkan", "vk"):
            backend = "vulkan"
            vendor = "amd" if ("amd" in name_l or "radeon" in name_l) else ("intel" if "intel" in name_l else "unknown")
        else:
            backend = "vulkan" if backend_raw else "cpu"
            vendor = "unknown"

        def _to_mib(obj: dict[str, Any], mb_keys: tuple[str, ...], byte_keys: tuple[str, ...]) -> int | None:
            for k in mb_keys:
                if obj.get(k) is not None:
                    v = _safe_int(obj[k])
                    if v is not None:
                        return v
            for k in byte_keys:
                if obj.get(k) is not None:
                    v = _safe_int(obj[k])
                    if v is not None:
                        return int(v // (1024 * 1024))
            return None

        tot = _to_mib(d, ("total_memory_mb", "memory_total_mb", "vram_total_mib", "memory_total_mib"),
                      ("total_memory_bytes", "memory_total_bytes", "total_memory"))
        free = _to_mib(d, ("free_memory_mb", "memory_free_mb", "vram_free_mib", "memory_free_mib"),
                       ("free_memory_bytes", "memory_free_bytes", "free_memory"))
        if tot is None or tot <= 0:
            continue
        free_v = free if free is not None else int(tot * 0.90)
        gpus.append(
            GpuDevice(
                index=int(d.get("index", len(gpus))),
                name=name,
                vendor=vendor,
                backend=backend,
                vram_total_mib=tot,
                vram_free_mib=free_v,
                vram_used_mib=max(0, tot - free_v),
                unified_memory=(backend == "metal"),
                probe_source="audiocpp_list_devices",
            )
        )
    return gpus


def parse_rocm_smi_json(raw_json: str) -> list[GpuDevice]:
    """Parse `rocm-smi --showmeminfo vram --showproductname --json`."""
    try:
        data = json.loads(raw_json)
    except Exception:
        return []
    if not isinstance(data, dict):
        return []
    gpus: list[GpuDevice] = []
    for key, card in sorted(data.items()):
        if not isinstance(card, dict) or not key.lower().startswith("card"):
            continue
        idx = _safe_int(key) or len(gpus)
        name = str(card.get("Card series") or card.get("Card model") or f"AMD ROCm {key}").strip()
        tot_b = _safe_int(card.get("VRAM Total Memory (B)"))
        used_b = _safe_int(card.get("VRAM Total Used Memory (B)"))
        if tot_b and tot_b > 0:
            tot_mib = int(tot_b // (1024 * 1024))
            used_mib = int((used_b or 0) // (1024 * 1024))
            gpus.append(
                GpuDevice(
                    index=idx,
                    name=name,
                    vendor="amd",
                    backend="rocm",
                    vram_total_mib=tot_mib,
                    vram_free_mib=max(0, tot_mib - used_mib),
                    vram_used_mib=used_mib,
                    probe_source="rocm-smi",
                )
            )
    return gpus


def parse_macos_system_profiler_json(raw_json: str, ram_total_mib: int, ram_avail_mib: int) -> list[GpuDevice]:
    """Parse `system_profiler SPDisplaysDataType -json` for Apple Silicon / discrete Metal GPUs."""
    try:
        data = json.loads(raw_json)
    except Exception:
        return []
    items = data.get("SPDisplaysDataType") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return []
    gpus: list[GpuDevice] = []
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        name = str(item.get("sppci_model") or item.get("_name") or f"Apple GPU {i}").strip()
        vendor_raw = str(item.get("spdisplays_vendor") or "").lower()
        is_apple = "apple" in name.lower() or "apple" in vendor_raw
        vram_str = str(item.get("spdisplays_vram") or item.get("spdisplays_vram_shared") or "")
        if is_apple:
            # Apple Silicon Metal recommendedMaxWorkingSetSize is ~75% of unified RAM
            tot_mib = int(ram_total_mib * 0.75)
            free_mib = min(tot_mib, max(int(ram_avail_mib * 0.85), int(tot_mib * 0.60)))
            gpus.append(
                GpuDevice(
                    index=i,
                    name=name,
                    vendor="apple",
                    backend="metal",
                    vram_total_mib=tot_mib,
                    vram_free_mib=free_mib,
                    vram_used_mib=max(0, tot_mib - free_mib),
                    unified_memory=True,
                    probe_source="system_profiler",
                )
            )
        else:
            m = re.search(r"(\d+(?:\.\d+)?)\s*(GB|MB)", vram_str, re.I)
            if m:
                val = float(m.group(1))
                tot_mib = int(round(val * 1024)) if m.group(2).upper() == "GB" else int(round(val))
                gpus.append(
                    GpuDevice(
                        index=i,
                        name=name,
                        vendor="amd" if "amd" in vendor_raw else "unknown",
                        backend="metal",
                        vram_total_mib=tot_mib,
                        vram_free_mib=int(tot_mib * 0.88),
                        vram_used_mib=int(tot_mib * 0.12),
                        unified_memory=False,
                        probe_source="system_profiler",
                    )
                )
    return gpus


# --------------------------------------------------------------------------- #
# Live Read-Only Hardware Prober (ZERO CUDA compute kernels launched!)
# --------------------------------------------------------------------------- #
def _default_server_exe() -> pathlib.Path | None:
    exe_name = "audiocpp_server.exe" if normalize_os_name() == "windows" else "audiocpp_server"
    for cand in (V3_DIR / "bin" / exe_name, WORK_ROOT / "audiocpp" / "bin" / exe_name):
        if cand.is_file():
            return cand
    found = shutil.which(exe_name)
    return pathlib.Path(found) if found else None


def probe_hardware(
    *,
    allow_server_probe: bool = True,
    server_exe: pathlib.Path | None = None,
) -> HostHardware:
    """Probe host OS, CPU RAM, and available GPUs using read-only telemetry tools."""
    os_n = normalize_os_name()
    arch = platform.machine() or "unknown"
    phys, logical, ram_tot, ram_avail = probe_system_memory_and_cpu()
    notes: list[str] = []
    gpus: list[GpuDevice] = []

    # 1. NVIDIA via nvidia-smi (NVML read-only query; never grabs compute lock!)
    if shutil.which("nvidia-smi"):
        cuda_ver: str | None = None
        try:
            rh = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=5)
            if rh.returncode == 0:
                cuda_ver = parse_nvidia_smi_header_cuda("\n".join(rh.stdout.splitlines()[:6]))
        except Exception as exc:
            notes.append(f"nvidia-smi header skipped: {exc}")
        try:
            rq = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,memory.total,memory.free,memory.used,"
                    "compute_cap,driver_version,pcie.link.gen.max,pcie.link.width.max",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if rq.returncode == 0:
                gpus = parse_nvidia_smi_csv(rq.stdout, cuda_version=cuda_ver)
                if gpus:
                    notes.append(f"Probed {len(gpus)} NVIDIA GPU(s) via nvidia-smi (CUDA {cuda_ver or '?'}).")
        except Exception as exc:
            notes.append(f"nvidia-smi query failed: {exc}")

    # 2. Fallback: AMD ROCm via rocm-smi
    if not gpus and shutil.which("rocm-smi"):
        try:
            rr = subprocess.run(
                ["rocm-smi", "--showmeminfo", "vram", "--showproductname", "--json"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if rr.returncode == 0:
                gpus = parse_rocm_smi_json(rr.stdout)
                if gpus:
                    notes.append(f"Probed {len(gpus)} AMD ROCm GPU(s) via rocm-smi.")
        except Exception as exc:
            notes.append(f"rocm-smi failed: {exc}")

    # 3. Fallback: macOS system_profiler (Apple Silicon Metal)
    if not gpus and os_n == "darwin" and shutil.which("system_profiler"):
        try:
            rm = subprocess.run(
                ["system_profiler", "SPDisplaysDataType", "-json"],
                capture_output=True,
                text=True,
                timeout=8,
            )
            if rm.returncode == 0:
                gpus = parse_macos_system_profiler_json(rm.stdout, ram_tot, ram_avail)
                if gpus:
                    notes.append(f"Probed {len(gpus)} macOS Metal GPU(s) via system_profiler.")
        except Exception as exc:
            notes.append(f"system_profiler failed: {exc}")

    # 4. Fallback: audiocpp_server --list-devices --json (only if no GPU detected yet)
    if not gpus and allow_server_probe:
        exe = server_exe or _default_server_exe()
        if exe and exe.is_file():
            try:
                env = os.environ.copy()
                env["PATH"] = str(exe.parent) + os.pathsep + env.get("PATH", "")
                ra = subprocess.run(
                    [str(exe), "--list-devices", "--json"],
                    cwd=str(exe.parent),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if ra.returncode == 0:
                    gpus = parse_audiocpp_list_devices_json(ra.stdout)
                    if gpus:
                        notes.append(f"Probed {len(gpus)} GPU(s) via {exe.name} --list-devices --json.")
            except Exception as exc:
                notes.append(f"audiocpp_server --list-devices failed: {exc}")

    if not gpus:
        notes.append("No discrete/integrated GPU detected; defaulting to CPU backend.")

    return HostHardware(
        os_name=os_n,
        arch=arch,
        cpu_cores_physical=phys,
        cpu_cores_logical=logical,
        ram_total_mib=ram_tot,
        ram_available_mib=ram_avail,
        gpus=gpus,
        probe_notes=notes,
        simulated=False,
    )


def simulate_hardware(
    *,
    vram_mib: int,
    free_mib: int | None = None,
    os_name: str = "windows",
    backend: str = "cuda",
    compute_cap: str | None = None,
    ram_mib: int = 32768,
    pcie_gen: int = 4,
    pcie_width: int = 16,
) -> HostHardware:
    """Create a deterministic simulated `HostHardware` snapshot for testing or sizing."""
    os_n = normalize_os_name(os_name)
    be = backend.strip().lower()
    if be == "hip":
        be = "rocm"
    if be not in ("cuda", "vulkan", "rocm", "metal", "cpu"):
        raise ValueError(f"Unsupported backend {backend!r}")

    tot = max(0, int(vram_mib))
    if be == "cpu" or tot == 0:
        return HostHardware(
            os_name=os_n,
            arch="x86_64" if os_n != "darwin" else "arm64",
            cpu_cores_physical=8,
            cpu_cores_logical=16,
            ram_total_mib=int(ram_mib),
            ram_available_mib=int(ram_mib * 0.72),
            gpus=[],
            probe_notes=[f"Simulated CPU-only host ({os_n}, {ram_mib} MiB RAM)."],
            simulated=True,
        )

    if free_mib is not None:
        free_v = max(0, min(tot, int(free_mib)))
    elif be == "metal":
        free_v = int(round(tot * 0.85))
    elif os_n == "windows":
        # Realistic Windows desktop overhead (~500-750 MiB, capped at 12% of small GPUs)
        desktop = min(750, max(384, int(tot * 0.095)))
        free_v = max(0, tot - desktop)
    else:
        desktop = min(384, max(128, int(tot * 0.04)))
        free_v = max(0, tot - desktop)

    cc = compute_cap if compute_cap is not None else ("8.6" if be == "cuda" else None)
    vendor = {"cuda": "nvidia", "rocm": "amd", "metal": "apple", "vulkan": "amd"}.get(be, "unknown")
    dev_name = {
        "cuda": f"Simulated NVIDIA GPU ({tot // 1024}GB)",
        "rocm": f"Simulated AMD ROCm GPU ({tot // 1024}GB)",
        "metal": f"Simulated Apple Silicon Metal ({tot // 1024}GB)",
        "vulkan": f"Simulated Vulkan GPU ({tot // 1024}GB)",
    }[be]

    gpu = GpuDevice(
        index=0,
        name=dev_name,
        vendor=vendor,
        backend=be,
        vram_total_mib=tot,
        vram_free_mib=free_v,
        vram_used_mib=max(0, tot - free_v),
        compute_cap=cc,
        sm_arch=compute_cap_to_sm_arch(cc),
        driver_version="sim-621.40" if be == "cuda" else "sim-1.0",
        cuda_version="13.5" if be == "cuda" else None,
        pcie_gen=pcie_gen if be != "metal" else None,
        pcie_width=pcie_width if be != "metal" else None,
        unified_memory=(be == "metal"),
        probe_source="simulated",
    )
    return HostHardware(
        os_name=os_n,
        arch="arm64" if be == "metal" else "x86_64",
        cpu_cores_physical=8,
        cpu_cores_logical=16,
        ram_total_mib=int(ram_mib),
        ram_available_mib=int(ram_mib * 0.72),
        gpus=[gpu],
        probe_notes=[f"Simulated {be} GPU ({tot} MiB total, {free_v} MiB free) on {os_n}."],
        simulated=True,
    )


# --------------------------------------------------------------------------- #
# Core Self-Adapting Launch Planner
# --------------------------------------------------------------------------- #
def _pick_auto_model(hw: HostHardware, gpu: GpuDevice | None) -> str:
    if gpu is None or gpu.backend == "cpu":
        return "c6b_v2"
    # On <= 4.5 GB GPUs (e.g. GTX 1050 Ti 4 GB sm_61), auto-select V4 Any GPU when available or simulated
    if gpu.vram_total_mib <= 4600:
        v4_path = resolve_model_path("c6b_v4_anygpu")
        if hw.simulated or (v4_path is not None and v4_path.is_file()):
            return "c6b_v4_anygpu"
    reserve = DEFAULT_RESERVE_BY_OS.get(hw.os_name, 512)
    usable = max(0, gpu.vram_free_mib - reserve)
    # FullAlive fits 100% GPU-resident with zero PCIe paging on >=14 GiB usable (~16+ GB cards)
    if usable >= 13200:
        return "fullalive"
    # On 8-12 GB cards prefer W2A16 if BOTH exported Q2_LF GGUF and Tier-3-capable v3/bin server exist
    w2_path = resolve_model_path("c6b_v2_w2a16")
    sm = parse_sm_tuple(gpu.compute_cap)
    if (
        gpu.backend == "cuda"
        and sm is not None
        and sm >= (6, 1)
        and w2_path
        and w2_path.is_file()
        and v3_bin_supports_q2_lf()
    ):
        return "c6b_v2_w2a16"
    return "c6b_v2"


def _default_context_length(vram_tier: str, model_key: str) -> int:
    spec = MODEL_SPECS.get(model_key)
    if vram_tier == "<5GB" and spec is not None and spec.is_v4:
        return 1536
    if vram_tier in ("cpu", "<5GB"):
        return 1024
    if vram_tier in ("6GB", "8GB"):
        return 1536
    if vram_tier == "12GB":
        return 1536 if model_key == "fullalive" else 2048
    if vram_tier == "16GB":
        return 2048 if model_key == "fullalive" else 3072
    return 4096


def _batch_cap_for_tier(vram_tier: str, os_name: str, paged: bool, *, is_v4: bool = False) -> int:
    if vram_tier in ("cpu", "<5GB"):
        return 1
    if vram_tier == "6GB":
        return 2 if (is_v4 and not paged) else 1
    if paged:
        return 1 if vram_tier == "8GB" else 2
    if vram_tier == "8GB":
        return 4 if is_v4 else (2 if os_name != "windows" else 2)
    if vram_tier == "12GB":
        return 4
    if vram_tier == "16GB":
        return 6
    return 8


def build_gpu_plan(
    hw: HostHardware,
    *,
    model: str = "auto",
    model_path: str | pathlib.Path | None = None,
    gpu_index: int | None = None,
    context_length: int | None = None,
    wddm_reserve_mib: int | None = None,
    threads: int | None = None,
    reference_cache_dir: str | None = None,
    prefill_cache_dir: str | None = None,
) -> GpuPlan:
    """Compute an optimal, stall-free `GpuPlan` for `hw` and `model`."""
    warnings: list[str] = []
    notes: list[str] = list(hw.probe_notes)

    gpu: GpuDevice | None = None
    if hw.gpus:
        if gpu_index is not None:
            matches = [g for g in hw.gpus if g.index == gpu_index]
            gpu = matches[0] if matches else hw.gpus[0]
            if not matches:
                warnings.append(f"Requested --gpu-index {gpu_index} not found; using device {gpu.index}.")
        else:
            # Prefer highest free VRAM (tie-break CUDA > ROCm > Metal > Vulkan)
            prio = {"cuda": 4, "rocm": 3, "metal": 2, "vulkan": 1, "cpu": 0}
            gpu = max(hw.gpus, key=lambda g: (g.vram_free_mib, prio.get(g.backend, 0)))

    mk_req = canonical_model_key(model)
    mk = _pick_auto_model(hw, gpu) if mk_req == "auto" else mk_req
    spec = MODEL_SPECS[mk]
    resolved_path = resolve_model_path(mk, override=model_path)

    min_e = spec.min_experts_per_layer
    meta_min_e = read_min_experts_from_meta(resolved_path) if not hw.simulated else None
    if meta_min_e is not None:
        min_e = meta_min_e
        notes.append(f"Verified min(E_l)={min_e} directly from {resolved_path.name}.meta.json.")

    backend = gpu.backend if gpu is not None else "cpu"
    vram_tot = gpu.vram_total_mib if gpu is not None else 0
    vram_free = gpu.vram_free_mib if gpu is not None else 0
    vram_used = gpu.vram_used_mib if gpu is not None else 0
    dev_name = gpu.name if gpu is not None else "CPU"
    dev_idx = gpu.index if gpu is not None else -1
    cc = gpu.compute_cap if gpu is not None else None
    sm_arch = gpu.sm_arch if gpu is not None else None
    sm_tup = parse_sm_tuple(cc)
    supports_w2a16_cuda = (backend == "cuda") and (sm_tup is not None and sm_tup >= (6, 1))
    is_v4_4gb_tier = (
        spec.is_v4
        and backend != "cpu"
        and ((3200 <= vram_tot <= 4608) or (2900 <= vram_free <= 4200))
    )

    # Reserve policy (live free_mib already excludes active Windows desktop usage!)
    #   Windows default: 900 MiB for static 40/40 resident models, 1000 MiB for paged disk_experts, 950 MiB for Orbiq.
    #   V4 4 GB tier (GTX 1050 Ti): 128 MiB static resident reserve on Windows (64 MiB non-Windows) since free_mib already excludes DWM.
    default_res = DEFAULT_RESERVE_BY_OS.get(hw.os_name, 512)
    explicit_reserve = wddm_reserve_mib is not None
    if backend == "cpu":
        reserve = 0
        reserve_resident = 0
        reserve_paged = 0
    elif explicit_reserve:
        reserve = max(0, int(wddm_reserve_mib))
        reserve_resident = reserve
        reserve_paged = reserve
        min_rec_res = WINDOWS_WDDM_4GB_V4_RESERVE_MIB if is_v4_4gb_tier else MIN_WINDOWS_WDDM_RESERVE_MIB
        if hw.os_name == "windows" and reserve < min_rec_res:
            warnings.append(
                f"Windows WDDM reserve {reserve} MiB < recommended {min_rec_res} MiB; "
                "risk of shared-VRAM paging stall (12-13.4x RTF on RTX 3070 Ti when free < 700 MiB)."
            )
    elif is_v4_4gb_tier:
        reserve_resident = WINDOWS_WDDM_4GB_V4_RESERVE_MIB if hw.os_name == "windows" else 64
        reserve_paged = WINDOWS_WDDM_PAGED_RESERVE_MIB if hw.os_name == "windows" else default_res
        reserve = reserve_resident
    elif hw.os_name == "windows":
        if vram_tot >= 16384:
            reserve = 1200
            reserve_resident = 1200
            reserve_paged = 1200
        else:
            reserve = default_res  # 950 MiB (Orbiq default)
            reserve_resident = WINDOWS_WDDM_RESIDENT_RESERVE_MIB  # 900 MiB
            reserve_paged = WINDOWS_WDDM_PAGED_RESERVE_MIB        # 1000 MiB
    else:
        reserve = default_res
        reserve_resident = default_res
        reserve_paged = default_res

    usable_mib = max(0, vram_free - reserve) if backend != "cpu" else 0
    usable_resident_mib = max(0, vram_free - reserve_resident) if backend != "cpu" else 0
    usable_paged_mib = max(0, vram_free - reserve_paged) if backend != "cpu" else 0
    vram_tier = classify_vram_tier(vram_tot, backend)

    ctx = int(context_length) if context_length is not None else _default_context_length(vram_tier, mk)
    ctx = max(1024, min(4096, ctx))
    is_v4_low_total = spec.is_v4 and backend != "cpu" and (0 < vram_tot <= 4600)
    if spec.is_v4:
        kv_cache_type = "q4_0" if is_v4_low_total else "q8_0"
        codec_convt_quant = "q4_0" if is_v4_low_total else "q8_0"
        gdn_state_type = "f32"  # Explicit safe default: preserves crisp short-turn speaker switching
    else:
        kv_cache_type = "f16"
        codec_convt_quant = "f16"
        gdn_state_type = "f32"
    kv_slot_mib = kv_mib_for_context(ctx, kv_cache_type=kv_cache_type)
    cpu_threads = int(threads) if threads is not None else max(4, min(12, hw.cpu_cores_physical))

    if spec.quant_label == "q2_lf" and not supports_w2a16_cuda:
        notes.append(
            f"W2A16 fast CUDA kernel requires sm_61+ (detected backend={backend}, sm={sm_arch}); "
            "using portable Q2_LF CPU/fallback dequant."
        )

    srv_exe_path, srv_exe_src = resolve_server_exe(spec.engine, quant_label=spec.quant_label, prefer_v4=spec.is_v4)
    if spec.is_v4:
        if srv_exe_src in ("v4_bin", "v4_bin_multi", "v4_build_bin"):
            notes.append(f"Selected V4 patched server binary ({srv_exe_src}): {srv_exe_path}")
        elif srv_exe_src == "v3_bin":
            warnings.append(
                "V4 model selected but `v4/bin/audiocpp_server` not found; fell back to `v3/bin` "
                "(missing patch 0004 lazy CPU DAC encoder, Q8_0 KV, res1024, ConvT quant)."
            )
        else:
            warnings.append(
                "V4 Any GPU model requires patched `v4/bin/audiocpp_server` (patches 0001-0004+)."
            )
    elif spec.quant_label == "q2_lf":
        if srv_exe_src in ("stock_missing_q2_lf", "missing_v3_bin", "missing"):
            warnings.append(
                "GGML_TYPE_Q2_LF (45) requires patched `v3/bin/audiocpp_server` (patches 0001+0002+0003); "
                "stock audio.cpp v0.9.7 cannot load Q2_LF GGUFs."
            )
        elif srv_exe_src == "v3_bin" and not v3_bin_supports_q2_lf() and not hw.simulated:
            warnings.append(
                "Detected `v3/bin/audiocpp_server` tagged Tier-2-only in BUILD_INFO.txt; "
                "rebuild `v3-combined` with patch 0002 before loading Q2_LF GGUFs."
            )
    elif srv_exe_src == "v3_bin":
        notes.append(f"Selected patched v3 server binary: {srv_exe_path}")

    extra_env: dict[str, str] = {}
    if backend == "cuda" and sm_tup is not None and sm_tup < (8, 0):
        extra_env["GGML_CUDA_GRAPHS_PRE_AMPERE"] = "1"
        notes.append(f"Pre-Ampere CUDA ({sm_arch}): exporting GGML_CUDA_GRAPHS_PRE_AMPERE=1 for CUDA Graph replay.")

    # Defaults
    engine = spec.engine
    codec_backend = "same" if backend != "cpu" else "cpu"
    codec_batch_frames = 2 if is_v4_4gb_tier else 4
    codec_async_decode = False if is_v4_4gb_tier else True
    release_prefill_before_codec = True if is_v4_4gb_tier else False
    perf_mode = "cuda_perf" if backend == "cuda" else "off"  # audio.cpp v0.9.7 valid enum: {"off", "cuda_perf"}
    moe_disk_experts = False
    moe_pin_experts = True
    moe_expert_cache_size = 0
    moe_cpu_expert_layers = 0
    rec_batch = 1
    base_mib = 0.0
    est_peak_mib = 0.0
    orbiq_tier: str | None = None
    orbiq_budget_mb = 0
    orbiq_uva = False
    orbiq_dac_chunk = 0  # Live GPU verified (#38): auto (0) beats --dac-chunk 4 (0.535x vs 0.638x wRTF)
    orbiq_max_frames = 1024
    backbone_prefill_cache_mb = 64 if (engine == "audiocpp" and backend != "cpu" and vram_tier not in ("<5GB", "cpu")) else 0
    reuse_reference_prefill = bool(prefill_cache_dir or backbone_prefill_cache_mb > 0)

    # ------------------------------------------------------------------ #
    # Engine branch A: Orbiq (`orbiq-server`)
    # ------------------------------------------------------------------ #
    if engine == "orbiq":
        if backend != "cuda":
            warnings.append(
                f"Orbiq Engine v0.1.1 requires NVIDIA CUDA (detected backend={backend!r}). "
                "Recommend switching --model c6b_v2 with audio.cpp for Vulkan/ROCm/Metal/CPU."
            )
            orbiq_tier = "h"
            orbiq_budget_mb = 0
            orbiq_uva = False
            orbiq_dac_chunk = 0
            codec_backend = "cpu"
            base_mib = spec.non_expert_mib + spec.runtime_scratch_mib
            est_peak_mib = 0.0
        else:
            if sm_tup is not None and sm_tup < (7, 5):
                warnings.append(f"Orbiq OQ2_M recommends sm_75+ (detected {sm_arch}).")
            base_mib = round(spec.non_expert_mib + spec.gpu_dac_mib + kv_slot_mib + spec.runtime_scratch_mib, 2)
            # Reserve small extra margin for CUDA graphs & DAC chunk buffer (~300 MiB)
            target_budget = max(0, usable_mib - 300)
            if usable_mib >= 13500:
                orbiq_tier = "s"
                orbiq_budget_mb = min(13500, target_budget)
                orbiq_uva = False
                orbiq_dac_chunk = 0  # auto
                est_peak_mib = round(min(vram_free - reserve, 11800.0 + kv_slot_mib), 1)
                notes.append("Orbiq Tier S: full GPU residency (no PCIe expert traffic).")
            elif usable_mib >= 9500:
                orbiq_tier = "m"
                orbiq_budget_mb = int((target_budget // 100) * 100)
                orbiq_uva = False
                orbiq_dac_chunk = 0  # auto
                est_peak_mib = round(orbiq_budget_mb + 450.0, 1)
                notes.append("Orbiq Tier M: high-residency GPU LFU expert cache (--dac-chunk 0 auto).")
            elif usable_mib >= 4200:
                orbiq_tier = "h"
                # Live RTX 3070 Ti verified (#38): budget=5800 + --uva-zero-copy + --dac-chunk 0 (auto)
                # achieved 0.535x wRTF (warm 0.421x, beat02 0.371x = 3.06x RT), 6577 MiB peak (1441 free)!
                orbiq_budget_mb = max(3600, min(5800 if vram_tier == "8GB" else target_budget, int((target_budget // 100) * 100)))
                pcie_ok = (gpu is None) or (gpu.pcie_gen is None) or (gpu.pcie_gen >= 3 and (gpu.pcie_width or 16) >= 8)
                orbiq_uva = bool(pcie_ok)
                orbiq_dac_chunk = 0
                est_peak_mib = round(orbiq_budget_mb + 520.0, 1)
                notes.append(
                    f"Orbiq Tier H: --vram-budget-mb {orbiq_budget_mb} + --uva-zero-copy={orbiq_uva} + "
                    "--dac-chunk 0 (auto; live RTX 3070 Ti: 0.535x all / 0.421x warm, 6577 MiB peak, 1441 MiB free)."
                )
            else:
                orbiq_tier = "h"
                orbiq_budget_mb = max(2048, int((target_budget // 100) * 100)) if target_budget > 0 else 2048
                orbiq_uva = True
                orbiq_dac_chunk = 0
                est_peak_mib = round(orbiq_budget_mb + 520.0, 1)
                warnings.append(
                    f"Usable VRAM ({usable_mib} MiB) is below safe Orbiq Tier H floor (4200 MiB). "
                    "Recommend --model c6b_v2 with audio.cpp and CPU DAC."
                )
            if hw.ram_available_mib < 12000 and orbiq_tier == "h":
                warnings.append(
                    f"Host available RAM ({hw.ram_available_mib} MiB) is tight for 10.4 GB OQ2_M pinned cache."
                )

    # ------------------------------------------------------------------ #
    # Engine branch B: audio.cpp (`audiocpp_server`)
    # ------------------------------------------------------------------ #
    else:
        eff_gpu_dac_mib = spec.gpu_dac_mib - (
            V4_CONVT_Q4_VS_Q8_SAVINGS_MIB if (spec.is_v4 and codec_convt_quant == "q4_0") else 0.0
        )
        full_gpu_dac_mib = (
            spec.non_expert_mib
            + spec.l00_experts_mib
            + spec.routed_l1_39_mib
            + eff_gpu_dac_mib
            + kv_slot_mib
            + spec.runtime_scratch_mib
        )
        full_cpu_dac_mib = full_gpu_dac_mib - eff_gpu_dac_mib - spec.cpu_dac_extra_savings_mib

        # Paged base (when `moe_disk_experts=True`):
        # For `fullalive` (40 paged layers incl. L00), L00 shares the LRU cache;
        # for `c6b_v2*` (39 paged layers), L00 Q4_K (432 MiB) stays resident for stability.
        l00_fixed_when_paged = 0.0 if spec.num_paged_layers == 40 else spec.l00_experts_mib
        paged_base_gpu_dac = (
            spec.non_expert_mib
            + l00_fixed_when_paged
            + eff_gpu_dac_mib
            + kv_slot_mib
            + spec.paged_runtime_overhead_mib
        )
        paged_base_cpu_dac = paged_base_gpu_dac - eff_gpu_dac_mib

        if backend == "cpu":
            codec_backend = "cpu"
            moe_disk_experts = False
            moe_pin_experts = False
            moe_expert_cache_size = 0
            moe_cpu_expert_layers = 0
            base_mib = round(full_cpu_dac_mib, 2)
            est_peak_mib = 0.0
            perf_mode = "off"
            rec_batch = 1
            notes.append("CPU-only mode: all weights and Fish DAC run in host RAM.")
        elif usable_resident_mib >= full_gpu_dac_mib:
            # Best case: 40/40 GPU-resident + GPU DAC, zero PCIe paging!
            reserve = reserve_resident
            usable_mib = usable_resident_mib
            codec_backend = "same"
            moe_disk_experts = False
            moe_pin_experts = False
            moe_expert_cache_size = 0
            base_mib = round(full_gpu_dac_mib, 2)
            est_peak_mib = round(full_gpu_dac_mib, 1)
            headroom = usable_resident_mib - full_gpu_dac_mib
            extra_slots = int(math.floor(max(0.0, headroom) / (kv_slot_mib + BATCH_SLOT_WORKSPACE_MIB)))
            rec_batch = 1 if is_v4_4gb_tier else max(
                1, min(_batch_cap_for_tier(vram_tier, hw.os_name, paged=False, is_v4=spec.is_v4), 1 + extra_slots)
            )
            notes.append(
                f"40/40 GPU-resident + GPU DAC (zero PCIe expert paging, reserve={reserve} MiB); "
                f"headroom={headroom:.0f} MiB -> recommended_batch_size={rec_batch}."
            )
        else:
            # Paging or CPU-DAC branch: enforce stricter paged WDDM reserve (`1000 MiB` on Windows)
            reserve = reserve_paged
            usable_mib = usable_paged_mib
            # Check GPU DAC + pinned disk experts first (GPU DAC is much faster than CPU DAC when cache >= 24)
            raw_slots_gpu_dac = int(math.floor((usable_paged_mib - paged_base_gpu_dac) / spec.per_expert_slot_mib))
            raw_slots_cpu_dac = int(math.floor((usable_paged_mib - paged_base_cpu_dac) / spec.per_expert_slot_mib))

            # If dropping GPU DAC achieves 100% resident with zero paging AND GPU DAC cache would be cramped (<28)
            if usable_resident_mib >= full_cpu_dac_mib and raw_slots_gpu_dac < 28:
                reserve = reserve_resident
                usable_mib = usable_resident_mib
                codec_backend = "cpu"
                moe_disk_experts = False
                moe_pin_experts = False
                moe_expert_cache_size = 0
                base_mib = round(full_cpu_dac_mib, 2)
                est_peak_mib = round(full_cpu_dac_mib, 1)
                headroom = usable_resident_mib - full_cpu_dac_mib
                extra_slots = int(math.floor(max(0.0, headroom) / (kv_slot_mib + BATCH_SLOT_WORKSPACE_MIB)))
                rec_batch = 1 if is_v4_4gb_tier else max(
                    1, min(_batch_cap_for_tier(vram_tier, hw.os_name, paged=False, is_v4=spec.is_v4), 1 + extra_slots)
                )
                saved_dac = eff_gpu_dac_mib + spec.cpu_dac_extra_savings_mib
                notes.append(f"40/40 backbone GPU-resident with CPU DAC (frees {saved_dac:.0f} MiB VRAM, avoids paging).")
            elif raw_slots_gpu_dac >= MIN_GPU_DAC_CACHE_SLOTS:
                codec_backend = "same"
                moe_disk_experts = True
                moe_pin_experts = hw.ram_available_mib >= int(spec.approx_disk_mib * 0.85)
                clamped = max(MIN_VIABLE_CACHE_SLOTS, min(min_e, raw_slots_gpu_dac))
                moe_expert_cache_size = clamped
                base_mib = round(paged_base_gpu_dac, 2)
                est_peak_mib = round(paged_base_gpu_dac + clamped * spec.per_expert_slot_mib, 1)
                if raw_slots_gpu_dac > min_e:
                    notes.append(f"Clamped moe_expert_cache_size {raw_slots_gpu_dac} -> {min_e} (min(E_l)).")
                if not moe_pin_experts:
                    warnings.append(
                        f"Available RAM ({hw.ram_available_mib} MiB) low for pinning {spec.approx_disk_mib:.0f} MiB; "
                        "disabled moe_pin_experts (mmap fallback)."
                    )
                if hw.os_name == "windows" and mk == "fullalive":
                    notes.append(
                        f"WDDM guard active (reserve={reserve} MiB): cache={clamped} avoids 12-13.4x stall "
                        "seen at cache=72 (692 MiB free) while matching cache=56 (0.855-0.894x RTF)."
                    )
                rec_batch = 1 if vram_tier in ("6GB", "8GB") else min(
                    _batch_cap_for_tier(vram_tier, hw.os_name, paged=True, is_v4=spec.is_v4),
                    1 + int(math.floor(max(0.0, usable_mib - est_peak_mib) / (kv_slot_mib + BATCH_SLOT_WORKSPACE_MIB))),
                )
            elif raw_slots_cpu_dac >= MIN_VIABLE_CACHE_SLOTS:
                codec_backend = "cpu"
                moe_disk_experts = True
                moe_pin_experts = hw.ram_available_mib >= int(spec.approx_disk_mib * 0.85)
                clamped = max(MIN_VIABLE_CACHE_SLOTS, min(min_e, raw_slots_cpu_dac))
                moe_expert_cache_size = clamped
                base_mib = round(paged_base_cpu_dac, 2)
                est_peak_mib = round(paged_base_cpu_dac + clamped * spec.per_expert_slot_mib, 1)
                notes.append(
                    f"Offloaded Fish DAC to CPU (saved {spec.gpu_dac_mib:.0f} MiB) + pinned expert cache={clamped}/{min_e}."
                )
                rec_batch = 1
            else:
                # Very low VRAM (<5 GB on Windows WDDM, etc.): shrink ctx to 1024 and try once more
                if ctx > 1024 and context_length is None:
                    ctx = 1024
                    kv_slot_mib = kv_mib_for_context(ctx, kv_cache_type=kv_cache_type)
                    paged_base_cpu_dac = (
                        spec.non_expert_mib
                        + l00_fixed_when_paged
                        + kv_slot_mib
                        + spec.paged_runtime_overhead_mib
                    )
                    raw_slots_cpu_dac = int(math.floor((usable_mib - paged_base_cpu_dac) / spec.per_expert_slot_mib))
                if raw_slots_cpu_dac >= MIN_VIABLE_CACHE_SLOTS:
                    codec_backend = "cpu"
                    moe_disk_experts = True
                    moe_pin_experts = hw.ram_available_mib >= int(spec.approx_disk_mib * 0.85)
                    moe_expert_cache_size = min(min_e, raw_slots_cpu_dac)
                    base_mib = round(paged_base_cpu_dac, 2)
                    est_peak_mib = round(paged_base_cpu_dac + moe_expert_cache_size * spec.per_expert_slot_mib, 1)
                    warnings.append(f"Tight VRAM ({vram_free} MiB free): reduced context_length=1024 + CPU DAC.")
                else:
                    # Fallback to safe CPU backend rather than OOMing the GPU
                    backend = "cpu"
                    codec_backend = "cpu"
                    moe_disk_experts = False
                    moe_pin_experts = False
                    moe_expert_cache_size = 0
                    moe_cpu_expert_layers = 40
                    backbone_prefill_cache_mb = 0
                    reuse_reference_prefill = bool(prefill_cache_dir)
                    perf_mode = "off"
                    base_mib = round(full_cpu_dac_mib, 2)
                    est_peak_mib = 0.0
                    warnings.append(
                        f"Usable VRAM ({usable_mib} MiB after {reserve} MiB reserve) cannot fit minimum "
                        f"GPU backbone + {MIN_VIABLE_CACHE_SLOTS} expert cache slots "
                        f"({paged_base_cpu_dac + MIN_VIABLE_CACHE_SLOTS * spec.per_expert_slot_mib:.0f} MiB); "
                        "falling back cleanly to backend=cpu."
                    )

    # Strict final safety invariant: moe_expert_cache_size <= min(E_l)
    if moe_disk_experts:
        moe_expert_cache_size = max(MIN_VIABLE_CACHE_SLOTS, min(min_e, int(moe_expert_cache_size)))
    else:
        moe_expert_cache_size = 0

    est_free_after = round(max(0.0, float(vram_free) - est_peak_mib), 1) if backend != "cpu" else float(vram_free)

    # Build ready-to-pass session options / CLI flags
    ref_dir_str = (reference_cache_dir or str((V2_DIR / "cache" / "refs").resolve())).replace("\\", "/")
    ac_opts: dict[str, str] = {}
    oq_flags: list[str] = []
    if engine == "audiocpp":
        ac_opts = {
            "fish_drama3.codec_backend": codec_backend,
            "fish_drama3.codec_batch_frames": str(codec_batch_frames),
            "fish_drama3.codec_async_decode": "true" if codec_async_decode else "false",
            "fish_drama3.perf_mode": perf_mode,
            "fish_drama3.context_length": str(ctx),
            "fish_drama3.backbone_prefill_cache_mb": str(backbone_prefill_cache_mb),
            "fish_drama3.tower_prefill_cache_mb": "0",
            "fish_drama3.reference_cache_dir": ref_dir_str,
            "fish_drama3.reference_cache_slots": "16",
            "fish_drama3.reuse_reference_prefill": "true" if reuse_reference_prefill else "false",
            "fish_drama3.profile_first_audio": "true",
            "moe_cpu_expert_layers": str(moe_cpu_expert_layers),
            "moe_disk_experts": "true" if moe_disk_experts else "false",
        }
        if spec.is_v4:
            ac_opts["fish_drama3.codec_encoder_backend"] = "lazy"
            ac_opts["fish_drama3.codec_convt_quant"] = codec_convt_quant
            ac_opts["fish_drama3.chunked_codec"] = "true"
            ac_opts["fish_drama3.release_prefill_before_codec"] = "true" if release_prefill_before_codec else "false"
            ac_opts["fish_drama3.kv_cache_type"] = kv_cache_type
            ac_opts["fish_drama3.gdn_state_type"] = gdn_state_type
            ac_opts["fish_drama3.max_batch_size"] = str(rec_batch)
        if moe_disk_experts:
            ac_opts["moe_pin_experts"] = "true" if moe_pin_experts else "false"
            ac_opts["moe_expert_cache_size"] = str(moe_expert_cache_size)
        if prefill_cache_dir:
            ac_opts["fish_drama3.prefill_cache_dir"] = str(pathlib.Path(prefill_cache_dir).resolve()).replace("\\", "/")
    else:
        oq_flags = [
            "--tier", str(orbiq_tier or "h"),
            "--vram-budget-mb", str(orbiq_budget_mb),
            "--dac-chunk", str(orbiq_dac_chunk),
            "--cuda-device", str(max(0, dev_idx)),
        ]
        if orbiq_uva:
            oq_flags.append("--uva-zero-copy")

    return GpuPlan(
        model_key=mk,
        model_display_name=spec.display_name,
        model_path=str(resolved_path) if resolved_path else None,
        engine=engine,
        os_name=hw.os_name,
        backend=backend,
        device_name=dev_name,
        device_index=dev_idx,
        compute_cap=cc,
        sm_arch=sm_arch,
        driver_version=gpu.driver_version if gpu else None,
        cuda_version=gpu.cuda_version if gpu else None,
        pcie_gen=gpu.pcie_gen if gpu else None,
        pcie_width=gpu.pcie_width if gpu else None,
        vram_total_mib=vram_tot,
        vram_free_mib=vram_free,
        vram_used_mib=vram_used,
        system_ram_total_mib=hw.ram_total_mib,
        system_ram_available_mib=hw.ram_available_mib,
        vram_tier=vram_tier,
        wddm_reserve_mib=reserve,
        usable_vram_mib=usable_mib,
        base_mib=round(base_mib, 2),
        per_expert_slot_mib=round(spec.per_expert_slot_mib, 4),
        min_experts_per_layer=min_e,
        moe_disk_experts=moe_disk_experts,
        moe_pin_experts=moe_pin_experts,
        moe_expert_cache_size=moe_expert_cache_size,
        moe_cpu_expert_layers=moe_cpu_expert_layers,
        codec_backend=codec_backend,
        codec_batch_frames=codec_batch_frames,
        codec_async_decode=codec_async_decode,
        perf_mode=perf_mode,
        context_length=ctx,
        backbone_prefill_cache_mb=backbone_prefill_cache_mb,
        reuse_reference_prefill=reuse_reference_prefill,
        kv_per_slot_mib=kv_slot_mib,
        recommended_batch_size=rec_batch,
        estimated_peak_vram_mib=est_peak_mib,
        estimated_free_after_load_mib=est_free_after,
        threads=cpu_threads,
        orbiq_tier=orbiq_tier,
        orbiq_vram_budget_mb=orbiq_budget_mb,
        orbiq_uva_zero_copy=orbiq_uva,
        orbiq_dac_chunk=orbiq_dac_chunk,
        orbiq_max_audio_frames=orbiq_max_frames,
        audiocpp_session_options=ac_opts,
        orbiq_cli_flags=oq_flags,
        supports_w2a16_cuda=supports_w2a16_cuda,
        probe_source=gpu.probe_source if gpu else "cpu_fallback",
        simulated=hw.simulated,
        warnings=warnings,
        notes=notes,
        server_exe=str(srv_exe_path) if srv_exe_path else None,
        server_exe_source=srv_exe_src,
        extra_env=extra_env,
    )


def auto_plan(
    *,
    model: str = "auto",
    model_path: str | pathlib.Path | None = None,
    gpu_index: int | None = None,
    context_length: int | None = None,
    wddm_reserve_mib: int | None = None,
    threads: int | None = None,
    reference_cache_dir: str | None = None,
    prefill_cache_dir: str | None = None,
    simulate_vram_mib: int | None = None,
    simulate_free_mib: int | None = None,
    simulate_os: str | None = None,
    simulate_backend: str | None = None,
    simulate_sm: str | None = None,
    simulate_ram_mib: int = 32768,
    reclaim_vram_mib: int = 0,
    allow_server_probe: bool = True,
) -> GpuPlan:
    if simulate_vram_mib is not None or simulate_backend is not None or simulate_os is not None:
        hw = simulate_hardware(
            vram_mib=8192 if simulate_vram_mib is None else int(simulate_vram_mib),
            free_mib=simulate_free_mib,
            os_name=simulate_os or normalize_os_name(),
            backend=simulate_backend or "cuda",
            compute_cap=simulate_sm,
            ram_mib=simulate_ram_mib,
        )
    else:
        hw = probe_hardware(allow_server_probe=allow_server_probe)
    if reclaim_vram_mib > 0 and hw.gpus:
        target_g = hw.gpus[0]
        if gpu_index is not None:
            for g in hw.gpus:
                if g.index == gpu_index:
                    target_g = g
                    break
        before = target_g.vram_free_mib
        target_g.vram_free_mib = min(target_g.vram_total_mib, before + int(reclaim_vram_mib))
        target_g.vram_used_mib = max(0, target_g.vram_total_mib - target_g.vram_free_mib)
        hw.probe_notes.append(
            f"Added back +{int(reclaim_vram_mib)} MiB occupied by tracked outgoing daemon "
            f"(free {before} -> {target_g.vram_free_mib} MiB)."
        )
    return build_gpu_plan(
        hw,
        model=model,
        model_path=model_path,
        gpu_index=gpu_index,
        context_length=context_length,
        wddm_reserve_mib=wddm_reserve_mib,
        threads=threads,
        reference_cache_dir=reference_cache_dir,
        prefill_cache_dir=prefill_cache_dir,
    )


def format_plan_human(plan: GpuPlan) -> str:
    lines = [
        f"[auto_gpu] model={plan.model_key} ({plan.engine}) | os={plan.os_name} | "
        f"backend={plan.backend} | tier={plan.vram_tier}" + (" [SIMULATED]" if plan.simulated else " [LIVE]"),
        f"  device: {plan.device_name} (idx={plan.device_index}, sm={plan.sm_arch or 'n/a'}, "
        f"cuda={plan.cuda_version or 'n/a'}, pcie=Gen{plan.pcie_gen or '?'}x{plan.pcie_width or '?'})",
        f"  vram  : {plan.vram_free_mib} free / {plan.vram_total_mib} total MiB | "
        f"reserve={plan.wddm_reserve_mib} MiB | usable={plan.usable_vram_mib} MiB | "
        f"est_peak={plan.estimated_peak_vram_mib:.0f} MiB (free_after={plan.estimated_free_after_load_mib:.0f} MiB)",
        f"  ram   : {plan.system_ram_available_mib} avail / {plan.system_ram_total_mib} total MiB | threads={plan.threads}",
    ]
    if plan.engine == "audiocpp":
        lines.append(
            f"  plan  : disk_experts={plan.moe_disk_experts} pin={plan.moe_pin_experts} "
            f"cache={plan.moe_expert_cache_size}/{plan.min_experts_per_layer} "
            f"codec={plan.codec_backend} (batch={plan.codec_batch_frames}) "
            f"ctx={plan.context_length} kv/slot={plan.kv_per_slot_mib:.1f} MiB "
            f"rec_batch={plan.recommended_batch_size}"
        )
    else:
        lines.append(
            f"  orbiq : flags={' '.join(plan.orbiq_cli_flags)} | max_audio_frames={plan.orbiq_max_audio_frames}"
        )
    if plan.extra_env:
        env_s = " ".join(f"{k}={v}" for k, v in sorted(plan.extra_env.items()))
        lines.append(f"  env   : {env_s}")
    for w in plan.warnings:
        lines.append(f"  WARN  : {w}")
    for n in plan.notes:
        lines.append(f"  note  : {n}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 100% CPU-Only Self-Test Suite (read-only nvidia-smi probe, zero GPU lock!)
# --------------------------------------------------------------------------- #
def run_self_test() -> int:
    print("[auto_gpu] Running 100% CPU-only self-test suite...")
    passed = 0

    def _ok(name: str) -> None:
        nonlocal passed
        passed += 1
        print(f"  PASS [{name}]")

    # 1. Sweep all 7 required VRAM tiers: 4, 6, 8, 12, 16, 24, 48 GB x all 6 models (Windows CUDA)
    tiers_gb = (4, 6, 8, 12, 16, 24, 48)
    for gb in tiers_gb:
        vram_mib = gb * 1024
        for mk in ("c6b_v2", "c6b_v2_k6", "fullalive", "c6b_v2_w2a16", "c6b_v2_k6_w2a16", "orbiq_oq2m"):
            p = auto_plan(model=mk, simulate_vram_mib=vram_mib, simulate_os="windows", simulate_backend="cuda")
            assert p.simulated is True
            assert 1024 <= p.context_length <= 4096, (gb, mk, p.context_length)
            assert 1 <= p.recommended_batch_size <= 8, (gb, mk, p.recommended_batch_size)
            assert p.codec_batch_frames == 4
            if p.backend != "cpu":
                assert p.wddm_reserve_mib >= 900, (gb, mk, p.wddm_reserve_mib)
                if p.moe_disk_experts:
                    assert p.wddm_reserve_mib >= 1000, (gb, mk, p.wddm_reserve_mib)
            if p.moe_disk_experts:
                assert 8 <= p.moe_expert_cache_size <= p.min_experts_per_layer, (
                    gb, mk, p.moe_expert_cache_size, p.min_experts_per_layer
                )
            else:
                assert p.moe_expert_cache_size == 0
            # Strict min(E_l) check
            if mk.startswith("c6b"):
                assert p.min_experts_per_layer == 46
                assert p.moe_expert_cache_size <= 46
            elif mk == "fullalive":
                assert p.min_experts_per_layer == 234
                assert p.moe_expert_cache_size <= 234
            if mk == "orbiq_oq2m":
                assert p.orbiq_max_audio_frames == 1024
                assert p.orbiq_tier in ("s", "m", "h")
    _ok("vram_matrix_4_6_8_12_16_24_48GB_x_6models")

    # 1b. Q2_LF model path resolution (k=8 & k=6) + v3/bin server precedence
    p_w2_k8 = auto_plan(model="c6b_v2_w2a16", simulate_vram_mib=8192, simulate_free_mib=7070, simulate_os="windows", simulate_backend="cuda")
    p_w2_k6 = auto_plan(model="c6b_v2_k6_w2a16", simulate_vram_mib=8192, simulate_free_mib=7070, simulate_os="windows", simulate_backend="cuda")
    assert p_w2_k8.model_path and p_w2_k8.model_path.endswith("C6b-v2-gpudac_open_q2lf_tq6k.gguf"), p_w2_k8.model_path
    assert p_w2_k6.model_path and p_w2_k6.model_path.endswith("C6b-v2-gpudac_k6_open_q2lf_tq6k.gguf"), p_w2_k6.model_path
    assert p_w2_k8.moe_disk_experts is False and p_w2_k6.moe_disk_experts is False
    assert canonical_model_key("w2a16-k6") == "c6b_v2_k6_w2a16"
    v3_exe_check = V3_DIR / "bin" / ("audiocpp_server.exe" if normalize_os_name() == "windows" else "audiocpp_server")
    if v3_exe_check.is_file():
        assert p_w2_k8.server_exe_source == "v3_bin"
        assert p_w2_k8.server_exe == str(v3_exe_check.resolve())
    _ok("q2_lf_k8_k6_paths_and_v3_bin_precedence")

    # 1c. GTX 1050 Ti 4 GB (sm_61 Windows) V4 Any GPU 40/40 resident + aliases + pre-Ampere env + 8 GB B=4 scaling
    assert MODEL_SPECS["c6b_v2_w2a16"].requires_sm_min == (6, 1)
    assert MODEL_SPECS["c6b_v2_k6_w2a16"].requires_sm_min == (6, 1)
    assert MODEL_SPECS["orbiq_oq2m"].requires_sm_min == (7, 5)
    for alias in (
        "anygpu", "any-gpu", "any_gpu", "drama3-thai-anygpu", "drama3_thai_anygpu",
        "lite", "drama3-thai-lite", "drama3_thai_lite", "4gb", "c6b_v4_anygpu",
        "l4c", "l4c-anygpu", "l4c_anygpu",
    ):
        assert canonical_model_key(alias) == "c6b_v4_anygpu", alias
    assert canonical_model_key("l2-balanced") == "v4_l2_balanced"
    assert canonical_model_key("l2_balanced") == "v4_l2_balanced"
    assert canonical_model_key("v4_l2_balanced") == "v4_l2_balanced"
    assert canonical_model_key("l2c") == "v4_l2c_cpudac"
    assert canonical_model_key("l4") == "v4_l4_mixsub2"
    assert canonical_model_key("pro") == "c6b_v2_k6_w2a16"
    assert canonical_model_key("turbo") == "c6b_v2"
    assert canonical_model_key("max") == "fullalive"

    p_1050_auto = auto_plan(
        model="auto", simulate_vram_mib=4096, simulate_free_mib=3450,
        simulate_os="windows", simulate_backend="cuda", simulate_sm="6.1",
    )
    assert p_1050_auto.model_key == "c6b_v4_anygpu", p_1050_auto.model_key
    assert p_1050_auto.model_path and (
        p_1050_auto.model_path.endswith("drama3-thai-anygpu-4gb.gguf")
        or p_1050_auto.model_path.endswith("L4c-AnyGPU_s300_k6.gguf")
    ), p_1050_auto.model_path
    assert p_1050_auto.backend == "cuda" and p_1050_auto.sm_arch == "sm_61"
    assert p_1050_auto.supports_w2a16_cuda is True
    assert p_1050_auto.moe_disk_experts is False and p_1050_auto.codec_backend == "same"
    assert p_1050_auto.wddm_reserve_mib == WINDOWS_WDDM_4GB_V4_RESERVE_MIB
    assert p_1050_auto.context_length == 1536 and p_1050_auto.recommended_batch_size == 1
    assert abs(p_1050_auto.estimated_peak_vram_mib - 3248.0) <= 1.0, p_1050_auto.estimated_peak_vram_mib
    assert p_1050_auto.estimated_peak_vram_mib <= 3379.0, p_1050_auto.estimated_peak_vram_mib
    assert p_1050_auto.extra_env.get("GGML_CUDA_GRAPHS_PRE_AMPERE") == "1"
    opts_1050 = p_1050_auto.audiocpp_session_options
    assert opts_1050["fish_drama3.codec_encoder_backend"] == "lazy"
    assert opts_1050["fish_drama3.codec_convt_quant"] == "q4_0"
    assert opts_1050["fish_drama3.chunked_codec"] == "true"
    assert opts_1050["fish_drama3.codec_batch_frames"] == "2"
    assert opts_1050["fish_drama3.codec_async_decode"] == "false"
    assert opts_1050["fish_drama3.release_prefill_before_codec"] == "true"
    assert opts_1050["fish_drama3.kv_cache_type"] == "q4_0"
    assert opts_1050["fish_drama3.gdn_state_type"] == "f32"
    assert opts_1050["fish_drama3.context_length"] == "1536"
    assert opts_1050["fish_drama3.max_batch_size"] == "1"
    # V4 exe precedence: v4/bin -> v4/bin_multi -> v4/build/bin
    v4_exe_name = "audiocpp_server.exe" if normalize_os_name() == "windows" else "audiocpp_server"
    if (V4_DIR / "bin" / v4_exe_name).is_file():
        assert p_1050_auto.server_exe_source == "v4_bin"
    elif (V4_DIR / "bin_multi" / v4_exe_name).is_file():
        assert p_1050_auto.server_exe_source == "v4_bin_multi"
    elif (V4_DIR / "build" / "bin" / v4_exe_name).is_file():
        assert p_1050_auto.server_exe_source == "v4_build_bin"
    # Sibling L2-Balanced points to L2-Balanced_s300_k6.gguf and fits 40/40 GPU-DAC on 1050 Ti
    p_l2 = auto_plan(
        model="l2-balanced", simulate_vram_mib=4096, simulate_free_mib=3450,
        simulate_os="windows", simulate_backend="cuda", simulate_sm="6.1",
    )
    assert p_l2.model_path and p_l2.model_path.endswith("L2-Balanced_s300_k6.gguf"), p_l2.model_path
    assert p_l2.moe_disk_experts is False and p_l2.codec_backend == "same"
    assert p_l2.estimated_peak_vram_mib <= 3379.0, p_l2.estimated_peak_vram_mib
    # Sibling L2c-CpuDac fits 40/40 resident on 1050 Ti via CPU DAC (~3,300 MiB)
    p_l2c = auto_plan(
        model="v4_l2c_cpudac", simulate_vram_mib=4096, simulate_free_mib=3450,
        simulate_os="windows", simulate_backend="cuda", simulate_sm="6.1",
    )
    assert p_l2c.moe_disk_experts is False and p_l2c.codec_backend == "cpu"
    assert p_l2c.estimated_peak_vram_mib <= 3379.0, p_l2c.estimated_peak_vram_mib
    # Sibling L4-MixSub2 fits 40/40 resident + GPU DAC on 1050 Ti (~3,246 MiB)
    p_l4 = auto_plan(
        model="v4_l4_mixsub2", simulate_vram_mib=4096, simulate_free_mib=3450,
        simulate_os="windows", simulate_backend="cuda", simulate_sm="6.1",
    )
    assert p_l4.model_path and p_l4.model_path.endswith("L4-MixSub2_s300_k6.gguf"), p_l4.model_path
    assert p_l4.moe_disk_experts is False and p_l4.codec_backend == "same"
    assert p_l4.estimated_peak_vram_mib <= 3379.0, p_l4.estimated_peak_vram_mib
    # V4 on >=6 GB (6 GB & RTX 3070 Ti 8 GB sm_86): q8_0 KV + q8_0 ConvT + f32 GDN; 8 GB B=4 while Pro stays B=2
    p_v4_6g = auto_plan(
        model="anygpu", simulate_vram_mib=6144, simulate_free_mib=5500,
        simulate_os="windows", simulate_backend="cuda", simulate_sm="7.5",
    )
    assert p_v4_6g.audiocpp_session_options["fish_drama3.kv_cache_type"] == "q8_0"
    assert p_v4_6g.audiocpp_session_options["fish_drama3.codec_convt_quant"] == "q8_0"
    assert p_v4_6g.audiocpp_session_options["fish_drama3.gdn_state_type"] == "f32"
    p_v4_3070 = auto_plan(
        model="anygpu", simulate_vram_mib=8192, simulate_free_mib=7070,
        simulate_os="windows", simulate_backend="cuda", simulate_sm="8.6",
    )
    assert p_v4_3070.recommended_batch_size == 4 and p_v4_3070.wddm_reserve_mib == 900
    assert p_v4_3070.extra_env == {} and p_v4_3070.codec_batch_frames == 4
    assert p_v4_3070.audiocpp_session_options["fish_drama3.kv_cache_type"] == "q8_0"
    assert p_v4_3070.audiocpp_session_options["fish_drama3.codec_convt_quant"] == "q8_0"
    assert p_v4_3070.audiocpp_session_options["fish_drama3.gdn_state_type"] == "f32"
    p_pro_3070 = auto_plan(
        model="pro", simulate_vram_mib=8192, simulate_free_mib=7070,
        simulate_os="windows", simulate_backend="cuda", simulate_sm="8.6",
    )
    assert p_pro_3070.recommended_batch_size == 2
    _ok("gtx1050ti_4gb_anygpu_full_resident")

    # 2. Empirical RTX 3070 Ti (8 GB Windows WDDM) invariants (live free_mib already excludes desktop!)
    p_c6b = auto_plan(
        model="c6b_v2", simulate_vram_mib=8192, simulate_free_mib=7070,
        simulate_os="windows", simulate_backend="cuda", simulate_sm="8.6",
    )
    assert p_c6b.moe_disk_experts is False, f"c6b_v2 MUST be 40/40 GPU-resident at 7070 free: {p_c6b}"
    assert p_c6b.codec_backend == "same"
    assert p_c6b.sm_arch == "sm_86"
    assert p_c6b.wddm_reserve_mib == 900
    assert p_c6b.recommended_batch_size >= 2, f"Expected rec_batch>=2 at 7070 free, got {p_c6b.recommended_batch_size}"
    # Also stays 40/40 resident at 6670 free, and gracefully pages at 6400 free
    p_c6b_lo = auto_plan(
        model="c6b_v2", simulate_vram_mib=8192, simulate_free_mib=6670,
        simulate_os="windows", simulate_backend="cuda", simulate_sm="8.6",
    )
    assert p_c6b_lo.moe_disk_experts is False and p_c6b_lo.recommended_batch_size == 1
    p_c6b_pg = auto_plan(
        model="c6b_v2", simulate_vram_mib=8192, simulate_free_mib=6400,
        simulate_os="windows", simulate_backend="cuda", simulate_sm="8.6",
    )
    assert p_c6b_pg.moe_disk_experts is True and p_c6b_pg.moe_expert_cache_size <= 46
    _ok("rtx3070ti_c6bv2_full_resident")

    # FullAlive on 8 GB Windows MUST keep reserve>=1000 and pick safe cache (~47..60, NEVER 72!)
    p_fa_7070 = auto_plan(
        model="fullalive", simulate_vram_mib=8192, simulate_free_mib=7070,
        simulate_os="windows", simulate_backend="cuda", simulate_sm="8.6",
    )
    p_fa = auto_plan(
        model="fullalive", simulate_vram_mib=8192, simulate_free_mib=7495,
        simulate_os="windows", simulate_backend="cuda", simulate_sm="8.6",
    )
    for pf in (p_fa_7070, p_fa):
        assert pf.moe_disk_experts is True and pf.moe_pin_experts is True
        assert pf.codec_backend == "same"
        assert pf.wddm_reserve_mib == 1000
        assert 45 <= pf.moe_expert_cache_size <= 60, f"Expected safe cache 45..60, got {pf.moe_expert_cache_size}"
        assert pf.estimated_free_after_load_mib >= 1000.0, pf.estimated_free_after_load_mib
    _ok("rtx3070ti_fullalive_wddm_stall_guard")

    # Orbiq OQ2_M on 8 GB Windows -> Tier H, budget=5800 even at 7070 free, UVA ON, dac-chunk 0 (auto)
    p_oq = auto_plan(
        model="orbiq_oq2m", simulate_vram_mib=8192, simulate_free_mib=7070,
        simulate_os="windows", simulate_backend="cuda", simulate_sm="8.6",
    )
    assert p_oq.orbiq_tier == "h" and p_oq.orbiq_vram_budget_mb == 5800
    assert p_oq.orbiq_dac_chunk == 0
    assert p_oq.orbiq_uva_zero_copy is True and "--uva-zero-copy" in p_oq.orbiq_cli_flags
    _ok("rtx3070ti_orbiq_tier_h_budget_5800")

    # 3. 16 GB & 24 GB & 48 GB scaling (FullAlive full resident on 16+ GB, batch size ramps up!)
    p_fa16 = auto_plan(model="fullalive", simulate_vram_mib=16384, simulate_os="windows", simulate_backend="cuda")
    assert p_fa16.moe_disk_experts is False and p_fa16.codec_backend == "same"
    p_c6b24 = auto_plan(model="c6b_v2", simulate_vram_mib=24576, simulate_os="linux", simulate_backend="cuda")
    assert p_c6b24.context_length == 4096 and p_c6b24.recommended_batch_size == 8
    p_c6b12 = auto_plan(model="c6b_v2", simulate_vram_mib=12288, simulate_os="linux", simulate_backend="cuda")
    assert p_c6b12.recommended_batch_size >= 4
    p_c6b4 = auto_plan(model="c6b_v2", simulate_vram_mib=4096, simulate_os="windows", simulate_backend="cuda")
    assert p_c6b4.backend == "cpu" and p_c6b4.warnings
    p_c6b6 = auto_plan(model="c6b_v2", simulate_vram_mib=6144, simulate_os="windows", simulate_backend="cuda")
    assert p_c6b6.moe_disk_experts is True and 8 <= p_c6b6.moe_expert_cache_size <= 46
    assert p_c6b6.estimated_free_after_load_mib >= 1000.0
    p_c6b6_tight = auto_plan(model="c6b_v2", simulate_vram_mib=6144, simulate_free_mib=5200, simulate_os="windows", simulate_backend="cuda")
    assert p_c6b6_tight.codec_backend == "cpu" and p_c6b6_tight.moe_expert_cache_size <= 46
    _ok("tier_scaling_4_6_12_16_24GB")

    # 4. Non-NVIDIA backends: Vulkan, ROCm, Metal (macOS), CPU-only + valid audio.cpp perf_mode enum
    for os_n, be, vram in [
        ("linux", "rocm", 16384),
        ("windows", "vulkan", 12288),
        ("darwin", "metal", 24576),
        ("linux", "cpu", 0),
    ]:
        p = auto_plan(model="c6b_v2", simulate_vram_mib=vram, simulate_os=os_n, simulate_backend=be)
        assert p.backend == be, (os_n, be, p.backend)
        assert p.perf_mode == "off", f"Invalid non-CUDA perf_mode={p.perf_mode!r} (valid: off|cuda_perf)"
        assert p.audiocpp_session_options["fish_drama3.perf_mode"] == "off"
        assert p.supports_w2a16_cuda is False
        assert p.to_dict()["backend"] == be
    # Low-VRAM CPU fallback on Windows MUST also emit valid perf_mode="off" (never "balanced"!)
    assert p_c6b4.perf_mode == "off" and p_c6b4.audiocpp_session_options["fish_drama3.perf_mode"] == "off"
    assert p_c6b.perf_mode == "cuda_perf"
    # Reclaim VRAM helper check (prevents self-VRAM blind spot on dry-run model switches)
    p_rec = auto_plan(
        model="c6b_v2", simulate_vram_mib=8192, simulate_free_mib=700,
        simulate_os="windows", simulate_backend="cuda", reclaim_vram_mib=6370,
    )
    assert p_rec.backend == "cuda" and p_rec.moe_disk_experts is False
    # Orbiq warns gracefully on non-CUDA
    p_oq_mac = auto_plan(model="orbiq_oq2m", simulate_vram_mib=24576, simulate_os="darwin", simulate_backend="metal")
    assert len(p_oq_mac.warnings) >= 1
    _ok("non_nvidia_rocm_vulkan_metal_cpu_and_perf_mode")

    # 5. Parser unit tests (nvidia-smi UMD & classic, audiocpp --list-devices --json, rocm-smi, macOS)
    assert parse_nvidia_smi_header_cuda("| NVIDIA-SMI 621.40  KMD Version: 621.40  CUDA UMD Version: 13.5 |") == "13.5"
    assert parse_nvidia_smi_header_cuda("| NVIDIA-SMI 560.70  Driver Version: 560.70  CUDA Version: 12.6 |") == "12.6"
    nv_devs = parse_nvidia_smi_csv("0, NVIDIA GeForce RTX 3070 Ti, 8192, 7321, 697, 8.6, 621.40, 3, 16", "13.5")
    assert len(nv_devs) == 1 and nv_devs[0].sm_arch == "sm_86" and nv_devs[0].pcie_gen == 3
    ac_devs = parse_audiocpp_list_devices_json(
        'log line before json\n{"devices":[{"index":0,"backend":"vulkan","description":"AMD Radeon RX 7800 XT","total_memory_mb":16384,"free_memory_mb":15200}]}'
    )
    assert len(ac_devs) == 1 and ac_devs[0].backend == "vulkan" and ac_devs[0].vram_free_mib == 15200
    rc_devs = parse_rocm_smi_json(json.dumps({
        "card0": {
            "Card series": "AMD Radeon RX 7900 XTX",
            "VRAM Total Memory (B)": str(24 * 1024**3),
            "VRAM Total Used Memory (B)": str(512 * 1024**2),
        }
    }))
    assert len(rc_devs) == 1 and rc_devs[0].backend == "rocm" and rc_devs[0].vram_total_mib == 24576
    mac_devs = parse_macos_system_profiler_json(
        json.dumps({"SPDisplaysDataType": [{"sppci_model": "Apple M3 Max", "spdisplays_vendor": "sppci_vendor_Apple"}]}),
        ram_total_mib=36864,
        ram_avail_mib=24576,
    )
    assert len(mac_devs) == 1 and mac_devs[0].backend == "metal" and mac_devs[0].unified_memory is True
    _ok("device_probe_parsers")

    # 6. Pre-encoded KV scaling & auto model selection
    assert abs(kv_mib_for_context(1536) - 130.41) < 0.05
    assert kv_mib_for_context(4096) > kv_mib_for_context(2048) > kv_mib_for_context(1024)
    assert auto_plan(model="auto", simulate_vram_mib=24576, simulate_os="linux", simulate_backend="cuda").model_key == "fullalive"
    assert auto_plan(model="auto", simulate_vram_mib=8192, simulate_os="windows", simulate_backend="cuda").model_key in ("c6b_v2", "c6b_v2_w2a16")
    _ok("kv_scaling_and_auto_model")

    # 7. Live host read-only probe (NEVER launches GPU compute!)
    live_hw = probe_hardware(allow_server_probe=False)
    live_plan = build_gpu_plan(live_hw, model="c6b_v2")
    live_fa = build_gpu_plan(live_hw, model="fullalive")
    assert live_plan.simulated is False
    assert live_hw.ram_total_mib > 0
    if live_fa.moe_disk_experts:
        assert live_fa.moe_expert_cache_size <= 234
    # Verify JSON round-trip
    js = json.dumps(live_plan.to_dict(), ensure_ascii=False)
    assert json.loads(js)["model_key"] == "c6b_v2"
    print(f"  [live] {format_plan_human(live_plan).splitlines()[0]}")
    print(f"  [live] {format_plan_human(live_plan).splitlines()[2]}")
    print(f"  [live] fullalive -> disk={live_fa.moe_disk_experts} cache={live_fa.moe_expert_cache_size}/{live_fa.min_experts_per_layer}")
    _ok("live_host_readonly_probe")

    print(f"[auto_gpu] ALL {passed}/{passed} SELF-TESTS PASSED!")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Auto-GPU Hardware Prober & Self-Adapting Planner (Drama-3 Thai V3)")
    ap.add_argument(
        "--model",
        default="auto",
        help="auto | anygpu (c6b_v4_anygpu / L4c) | v4_l2_balanced | v4_l2c_cpudac | v4_l4_mixsub2 | pro (c6b_v2_k6_w2a16) | turbo (c6b_v2) | max (fullalive) | c6b_v2_k6 | c6b_v2_w2a16 | orbiq_oq2m",
    )
    ap.add_argument("--model-path", default=None, help="Optional explicit .gguf or Orbiq model dir path")
    ap.add_argument("--gpu-index", type=int, default=None, help="Select specific GPU ordinal")
    ap.add_argument("--context-length", type=int, default=None, help="Override context length (1024..4096)")
    ap.add_argument("--wddm-reserve-mib", type=int, default=None, help="Override free-VRAM reserve (Windows default: 900 resident / 1000 paged / 950 orbiq)")
    ap.add_argument("--threads", type=int, default=None, help="Override CPU thread count")
    ap.add_argument("--reference-cache-dir", default=None, help="Optional persistent reference cache dir")
    ap.add_argument("--prefill-cache-dir", default=None, help="Optional persistent prefill KV cache dir")
    ap.add_argument("--no-server-probe", action="store_true", help="Skip audiocpp_server --list-devices fallback")
    ap.add_argument("--simulate-vram-mib", type=int, default=None, help="Simulate GPU total VRAM in MiB")
    ap.add_argument("--simulate-free-mib", type=int, default=None, help="Simulate GPU free VRAM in MiB")
    ap.add_argument("--simulate-os", choices=("windows", "linux", "darwin"), default=None, help="Simulate host OS")
    ap.add_argument("--simulate-backend", choices=("cuda", "vulkan", "rocm", "metal", "cpu"), default=None, help="Simulate backend")
    ap.add_argument("--simulate-sm", default=None, help="Simulate CUDA compute cap e.g. 8.6 or 7.5")
    ap.add_argument("--simulate-ram-mib", type=int, default=32768, help="Simulate system RAM in MiB")
    ap.add_argument("--json", action="store_true", help="Print plan as compact JSON")
    ap.add_argument("--self-test", action="store_true", help="Run 100%% CPU-only unit self-test suite")
    return ap


def main(argv: list[str] | None = None) -> int:
    configure_stdio()
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.self_test:
        return run_self_test()
    plan = auto_plan(
        model=args.model,
        model_path=args.model_path,
        gpu_index=args.gpu_index,
        context_length=args.context_length,
        wddm_reserve_mib=args.wddm_reserve_mib,
        threads=args.threads,
        reference_cache_dir=args.reference_cache_dir,
        prefill_cache_dir=args.prefill_cache_dir,
        simulate_vram_mib=args.simulate_vram_mib,
        simulate_free_mib=args.simulate_free_mib,
        simulate_os=args.simulate_os,
        simulate_backend=args.simulate_backend,
        simulate_sm=args.simulate_sm,
        simulate_ram_mib=args.simulate_ram_mib,
        allow_server_probe=not args.no_server_probe,
    )
    if args.json:
        print(json.dumps(plan.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(format_plan_human(plan))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
