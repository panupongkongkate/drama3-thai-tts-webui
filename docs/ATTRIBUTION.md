# Open Thai Calibration Corpus — Attribution & License Audit (Drama-3 V2)

- **Updated (UTC):** `2026-12-07T15:20:00Z` *(includes 36 `drama3_self_synth` clips added in Step 3b)*
- **Policy:** Strict Tier-A zero-copyleft, zero-NC, zero-gated, zero-ElevenLabs (`CC0-1.0`, `MIT`, `Apache-2.0`, `CC-BY-3.0`, `CC-BY-4.0`, plus `FACL v1.0 §IV(b)` Drama-3 self-synth on fresh CC0 scripts)
- **Audit status:** `PASSED` (`600` total clips · `73.70 min` · `398` distinct base speakers; `564` base + stitches + `36` self-synth)
- **YODAS2 `--strict-no-gemini`:** `ON (original_ref == text only)`

## Included Sources

| Source Key | Repository / Origin | License | Clips | Duration (min) | Distinct Speakers |
|---|---|---|---:|---:|---:|
| `common_voice_22_th` | [`fsicoli/common_voice_22_0`](https://huggingface.co/datasets/fsicoli/common_voice_22_0) | `CC0-1.0` | 160 | 14.83 | 118 |
| `fleurs_th_th` | [`google/fleurs`](https://huggingface.co/datasets/google/fleurs) | `CC-BY-4.0` | 104 | 16.73 | 104 |
| `yodas2_sidon_th_tts` | [`Chalermdej/yodas2_sidon_th_tts`](https://huggingface.co/datasets/Chalermdej/yodas2_sidon_th_tts) | `CC-BY-3.0` | 150 | 9.73 | 116 |
| `typhoon_thai_dialect_isan` | [`typhoon-ai/thai-dialect-isan-dataset`](https://huggingface.co/datasets/typhoon-ai/thai-dialect-isan-dataset) | `Apache-2.0` | 60 | 7.81 | 60 |
| `synthetic_stitch` | In-corpus 2–3 speaker stitches (`0.25 s` gap, Tier-A only) | `Tier-A composite` | 90 | 18.28 | 178 |
| `drama3_self_synth` | `fishaudio/drama-3` V2 (via `OrbiqProject/drama-3-OMOE`) on fresh CC0 Thai dramatic scripts | `FACL-1.0-self-synth` (`§IV(b)`) | 36 | 6.32 | 4 *(reused Tier-A CV22/YODAS2 refs)* |
| **Total** | **Zero ElevenLabs · Zero copyleft · Zero NC** | **Tier-A + FACL §IV(b)** | **600** | **73.70** | **398 distinct base** |

## Required Citations & Notices

- **`fsicoli/common_voice_22_0` (`CC0-1.0`):** Mozilla Common Voice Corpus 22.0 (Thai, CC0-1.0 public domain; unauthenticated mirror fsicoli/common_voice_22_0).
- **`google/fleurs` (`CC-BY-4.0`):** Conneau et al. (2022), FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech, IEEE SLT (CC-BY-4.0).
- **`Chalermdej/yodas2_sidon_th_tts` (`CC-BY-3.0`):** Li et al. (2023) YODAS (IEEE ASRU); Nakata et al. (2025) Sidon (arXiv:2509.17052); filtered Thai TTS subset Chalermdej/yodas2_sidon_th_tts (CC-BY-3.0).
  - *Provenance note:* Audio restored by Sidon (`sarulab-speech/yodas2_sidon`, `CC-BY-3.0`). Filtered with `--strict-no-gemini=on`.
- **`typhoon-ai/thai-dialect-isan-dataset` (`Apache-2.0`):** SCB 10X Typhoon Team, Thai Dialect Isan Speech Corpus (typhoon-ai/thai-dialect-isan-dataset, Apache-2.0).
- **Synthetic Multi-Speaker Stitches:** Created locally by concatenating 2–3 distinct Tier-A single-speaker clips with a `0.25 s` silence gap and `<|speaker:N|>` formatting. Each clip inherits the exact union of its constituent Tier-A licenses (see `manifest.json`).
- **Drama-3 V2 Self-Synthesis (`FACL v1.0 §IV(b)`):** 36 stratified dramatic Thai clips (`6.32 min`, covering emotion/prosody tags, Pali-Sanskrit terms, Thai homographs, numbers/units, and urgent climax pacing) synthesized locally using `fishaudio/drama-3` V2 (`OrbiqProject/drama-3-OMOE`, `OQ2_M`) on freshly authored original `CC0-1.0` scripts (`self_synth_scripts.json`, zero n-gram overlap with private project scripts), conditioned exclusively on 4 Tier-A reference WAVs from `fsicoli/common_voice_22_0` (`CC0-1.0`, 2 speakers) and `Chalermdej/yodas2_sidon_th_tts` (`CC-BY-3.0`, 2 speakers). Permitted under Fish Audio Community License v1.0 §IV(b) carve-out (*"excluding the Models or Derivative Works"* — optimizing a Derivative Work of Fish Audio Drama 3 itself). **Zero ElevenLabs audio used.**

## Explicitly Excluded Datasets (Zero Copyleft / Zero NC / Zero ElevenLabs)

- **Project ElevenLabs WAVs** — Excluded from public open calibration (`private/internal eval only`).
- **`ekapolc/gowajee_corpus (v0.9.3)`** (`MIT`, `MANUAL_GDRIVE_ONLY`): Clean MIT license (17.2h, 188 speakers, 16 kHz smart-home commands), but hosted on Google Drive (~1.5 GB) rather than direct unauthenticated curl/HF. Also HF ekapolc/gowajee_corpus returned 401.
- **`mozilla-foundation/common_voice_17_0 & 16_1`** (`CC0-1.0`, `REPLACED_BY_FSICOLI_CV22`): common_voice_16_1 returned 401; common_voice_17_0 has empty license metadata after Mozilla's Data Collective migration. Use unauthenticated fsicoli/common_voice_22_0 (CC0-1.0) instead.
- **`hotdogs/thai-speech-20k`** (`tagged cc-by-4.0 BUT derived from gigaspeech2`, `EXCLUDED_PROVENANCE`): Card tags explicitly include 'gigaspeech2' (restricted/NC upstream license). Do NOT mix into public Tier-A calibration!
- **`SEACrowd/thai_elderly_speech / Porjai / THAI-SER / LOTUSDIS`** (`CC-BY-SA-4.0`, `EXCLUDED_COPYLEFT`): ShareAlike copyleft conflicts with strict zero-copyleft A3 policy.
- **`GigaSpeech2 / Emilia / TSync / CCOST`** (`NC / restricted`, `EXCLUDED_NC`): Non-commercial or restricted terms.
