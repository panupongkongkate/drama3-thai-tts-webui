# NOTICE — Fish Audio Drama 3 Thai 8 GB (`V3` `Q2_LF` `W2A16`)

**Built with Fish Audio**

This directory contains quantized and expert-pruned derivative model artifacts of **Fish Audio Drama 3** (`drama-3-backbone-8bit-F32-routers-experts-Q4_K_S.gguf`), governed by the **Fish Audio Community License Agreement v1.0** (`FACL v1.0`, Last Updated October 13, 2026) — included verbatim in [`LICENSE`](./LICENSE).

---

## Model Artifacts

| File | Size | Routing (`top_k`) | Kept Experts | Expert Quant (`L01..L39`) | `L00` | Audio Tower | Vocab | Pred Peak VRAM (`+GPU DAC`) |
|---|---:|---:|---:|---|---|---|---:|---:|
| `C6b-v2-gpudac_open_q2lf_tq6k.gguf` | `6.099 GiB` (`6,548,588,256 B`) | `8` (default) | `2,934 / 10,240` | `Q2_LF` (`GGML_TYPE_Q2_LF = 45`, `2.50 bpw`) | `Q4_K` (`256`) | `Q6_K` | `20,672` (`4,097` head) | `5.953 GiB` |
| `C6b-v2-gpudac_k6_open_q2lf_tq6k.gguf` | `6.099 GiB` (`6,548,588,256 B`) | `6` (fast 1-byte `text_config` patch) | `2,934 / 10,240` | `Q2_LF` (`GGML_TYPE_Q2_LF = 45`, `2.50 bpw`) | `Q4_K` (`256`) | `Q6_K` | `20,672` (`4,097` head) | `5.953 GiB` |

> **Runtime requirement:** `GGML_TYPE_Q2_LF = 45` requires our Apache-2.0 patched `0xShug0/audio.cpp` `v0.9.7` runtime (`patches/0002-tier3-w2a16-cuda-gemv.patch` + optional `0001-tier2-microbatch.patch` & `0003-tier3-async-moe-prefetch-cudagraph.patch`). Existing `IQ2_XS` / `Q4_K` / `Q6_K` GGUF models remain 100% backward compatible.

---

## Quantization Format Summary — `Q2_LF` (`opt1`: `G4_H8_1x1_14_R350_80`)

- **GGML Type ID:** `GGML_TYPE_Q2_LF = 45` (`GGML_TYPE_COUNT = 46`).
- **Superblock:** `80 bytes / 256 weights = 2.5000 bpw`, exact **16-byte aligned (`5 × uint4`)**, **`0 bytes` lookup table**.
- **Encoding (unrotated to preserve channel saliency):**
  - 2-bit symmetric non-uniform levels: `{-3.5, -1.0, +1.0, +3.5}` (pair-aligned bitplanes for pure-ALU `LOP3.B32 + IMAD` IEEE-754 `half2` unpack).
  - Coarse 1-bit scale per `g=8` group: `{1.0, 1.375}`.
  - Fine 1-bit scale per `g=4` group: `fp16 {d0, d1}` (`0 ≤ d0 ≤ d1 ≤ 65504`).
- **Open-calibration MSE Gate vs `IQ2_XS` (`2.3125 bpw`, 4.2 KiB LUT):**
  - `hMSE`: `0.07473 → 0.05741` (**`-23.2%`**)
  - `SwiGLU` error: `0.28637 → 0.19675` (**`-31.3%`**)
  - Cosine similarity: `0.96490 → 0.97088`
  - Size delta on `C6b-v2`: `+188.3 MiB` (`+0.1875 bpw`)
- **Refit policy:** `112` float refit tensors applied (`mlp_gate` + `shared_{gate,up,down}_proj`); `36` pre-quantized `iq2_xs` `experts_down_proj_qbytes` skipped (`--refit-down-mode skip`) to avoid double-quantization loss (`Q4_K_S → IQ2_XS → Q2_LF`).
- **Documented 12 GB+ / max-accuracy runner-up (`opt2`):** `G4_2B_QUAD_R350_Q512` (`164 B / 512 = 2.5625 bpw`, `hMSE = 0.05137`, beats 8 KiB-LUT `IQ2_S`; see `../w2a16_mse_report.json` & `../tier3_q2_lf_spec.md`).

---

## Calibration Data Provenance (100% Public-Safe / Open-License)

- Calibrated **strictly** on `600` open-license Tier-A speech clips (`open_profile/imatrix.npz`).
- **ZERO** proprietary, commercial, closed-source, or ElevenLabs synthetic audio was used in profiling, expert pruning, `imatrix` weighting, refit, or evaluation of these distributed weights.

---

## Third-Party Software Attribution (Apache-2.0)

- **Base Model:** Fish Audio Drama 3 — **Fish Audio Community License Agreement v1.0** (`Built with Fish Audio`; see [`LICENSE`](./LICENSE)).
- **Inference Engine:** `0xShug0/audio.cpp` (`v0.9.7`, commit `b913f2e4`) and vendored `ggml` — Apache-2.0 / MIT.
- **Architectural References:**
  - `OrbiqLabs/orbiq-engine` (`v0.1.1`, commit `3c41685`) — Apache-2.0 (zero-spill streaming `uint4` and CUDA-graph concepts; see `../cuda_w2a16/THIRD_PARTY_NOTICES.md`).
  - `IST-DASLab/marlin` — Apache-2.0 (bit-manipulation `half2` unpack concepts).
- **Custom `Q2_LF` CUDA/C11 code, patches (`0001..0003`), and exporter (`export_w2a16_gguf.py`):** Apache-2.0 (original model weights remain subject to `FACL v1.0`).
