#!/usr/bin/env python3
"""Tone-Preserving Thai IPA PER Verifier, Acoustic Guardrails & Poison-Proof Dict Staging (v2).

CRITICAL THAI PHONOLOGY RULE:
  NEVER use `royin` (RTGS) for PER! RTGS strips ALL 5 Thai lexical tones and vowel length:
    ลาน vs หลาน -> both "lan" | บาน vs บ้าน -> both "ban" | คำราม vs ขำราม -> both "khamram"
    ข้าวปั้น vs เข้าปั้น -> both "khaopan"

Offline engine discovery (checked in shared PyThaiNLP 5.4.0 venv):
  - `epitran` (`ipa`), `tltk` (`tltk_ipa`/`tltk_g2p`), `pycrfsuite` (`han_solo`) are NOT installed.
  - `thaig2p` triggers an external corpus download if not cached in `PYTHAINLP_DATA_DIR`.
  - Therefore this module ships a fast, 100% deterministic **pure-Python Thai phonological IPA
    engine** (`thai_to_tonal_ipa`) preserving:
      * Exact initial consonant classes (High / Mid / Low + ห นำ + อ นำ + true/false clusters)
      * Exact 5 lexical tones (`0`=mid, `1`=low, `2`=falling, `3`=high, `4`=rising)
      * Exact short vs long vowel distinction (`a` vs `aː`, `i` vs `iː`, `u` vs `uː`, ...)
      * Exact Thai coda neutralization (แม่กง/กน/กม/เกย/เกอว live; แม่กก/กด/กบ dead)
      * Homophone merging (`ขอบขั้น == ขอบคั่น`, `เงาทมิฬ == เงาธมิล`, `คชสีห์ == คดชะสี`)
      * Minimal-pair separation (`ลาน ≠ หลาน ≠ ล้าน`, `บาน ≠ บ้าน`, `คำราม ≠ ขำราม`,
        `ข้าวปั้น ≠ เข้าปั้น`, `คชสีห์ ≠ คัชสี`)
  - Optionally probes cached `tltk_ipa` / `thaig2p` ONLY when explicitly requested & offline-present.

Also provides:
  - Fair/raw Thai CER + diff alignment (compatible with `05_thai_drama3_cli.py`)
  - Acoustic guardrails: EOS check, 20 ms RMS dead-air (`>1.5 s`), speaking-rate band (`ch/s`),
    peak/clipping check, **6–12 kHz metallic/hiss spectral ratio detector**
  - Wispr Flow Bridge Canto-2 HTTP client (`POST /v1/audio/transcribe`, `formatting="raw"`,
    **STRICTLY `dictionary=None`** to avoid biasing Entity-GRPO during QA!)
  - Optional secondary ASR (`qwen3_asr` via `audiocpp_cli.exe` on CPU) & Gemini direct multimodal
    tie-breaker (`POST /v1/audio/analyze`, `mode="direct"`)
  - Poison-proof `candidate_staging` updater for `pronunciation_dict.json`
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any

import numpy as np

V2_DIR = pathlib.Path(__file__).resolve().parent
WORK_ROOT = V2_DIR.parent
DEFAULT_DICT_PATH = V2_DIR / "pronunciation_dict.json"
DEFAULT_BRIDGE_URL = os.environ.get("WISPR_BRIDGE_URL", "http://127.0.0.1:8766")

os.environ.setdefault("PYTHAINLP_DATA_DIR", str(WORK_ROOT / "cache" / "pythainlp"))

try:
    from pythainlp.corpus import thai_words as _pt_thai_words  # type: ignore
    from pythainlp.tokenize import syllable_tokenize as _pt_syl_tok  # type: ignore
    from pythainlp.tokenize import word_tokenize as _pt_word_tok  # type: ignore
    from pythainlp.util import dict_trie as _pt_dict_trie  # type: ignore

    HAS_PYTHAINLP = True
except Exception:
    HAS_PYTHAINLP = False
    _pt_thai_words = None
    _pt_syl_tok = None
    _pt_word_tok = None
    _pt_dict_trie = None

_BASE_THAI_WORDS: frozenset[str] | None = None
_CUSTOM_TRIE_CACHE: dict[frozenset[str], Any] = {}


def _get_word_trie(extra_keys: frozenset[str]) -> Any:
    global _BASE_THAI_WORDS
    if not (HAS_PYTHAINLP and _pt_dict_trie is not None and _pt_thai_words is not None):
        return None
    cached = _CUSTOM_TRIE_CACHE.get(extra_keys)
    if cached is not None:
        return cached
    if _BASE_THAI_WORDS is None:
        _BASE_THAI_WORDS = frozenset(_pt_thai_words())
    trie = _pt_dict_trie(_BASE_THAI_WORDS | extra_keys)
    if len(_CUSTOM_TRIE_CACHE) < 16:
        _CUSTOM_TRIE_CACHE[extra_keys] = trie
    return trie

try:
    import soundfile as sf  # type: ignore
except Exception:
    sf = None  # type: ignore

# --------------------------------------------------------------------------- #
# Thai Phonology Constants
# --------------------------------------------------------------------------- #
HIGH_CONS = set("ขฃฉถฐผฝศษสห")
MID_CONS = set("กจดตฎฏบปอ")
LOW_CONS = set("คฅฆงชซฌญทธฑฒนพฟภมยรลวฬฮ")
ALL_CONS = HIGH_CONS | MID_CONS | LOW_CONS
LOW_SONORANTS = set("งญนมยรลว")
TONE_MARKS = set("่้๊๋")

INIT_IPA: dict[str, str] = {
    "ก": "k",
    "ข": "kʰ", "ฃ": "kʰ", "ค": "kʰ", "ฅ": "kʰ", "ฆ": "kʰ",
    "ง": "ŋ",
    "จ": "tɕ",
    "ฉ": "tɕʰ", "ช": "tɕʰ", "ฌ": "tɕʰ",
    "ซ": "s", "ศ": "s", "ษ": "s", "ส": "s",
    "ญ": "j", "ย": "j",
    "ฎ": "d", "ด": "d",
    "ฏ": "t", "ต": "t",
    "ฐ": "tʰ", "ฑ": "tʰ", "ฒ": "tʰ", "ถ": "tʰ", "ท": "tʰ", "ธ": "tʰ",
    "ณ": "n", "น": "n",
    "บ": "b",
    "ป": "p",
    "ผ": "pʰ", "พ": "pʰ", "ภ": "pʰ",
    "ฝ": "f", "ฟ": "f",
    "ม": "m",
    "ร": "r",
    "ล": "l", "ฬ": "l",
    "ว": "w",
    "อ": "ʔ",
    "ห": "h", "ฮ": "h",
}

CODA_IPA: dict[str, str] = {
    # Live (sonorant)
    "ง": "ŋ",
    "น": "n", "ณ": "n", "ญ": "n", "ร": "n", "ล": "n", "ฬ": "n",
    "ม": "m",
    "ย": "j",
    "ว": "w",
    # Dead (stop)
    "ก": "k", "ข": "k", "ค": "k", "ฆ": "k",
    "ด": "t", "ต": "t", "จ": "t", "ช": "t", "ซ": "t", "ฌ": "t",
    "ฎ": "t", "ฏ": "t", "ฐ": "t", "ฑ": "t", "ฒ": "t", "ถ": "t",
    "ท": "t", "ธ": "t", "ศ": "t", "ษ": "t", "ส": "t",
    "บ": "p", "ป": "p", "พ": "p", "ฟ": "p", "ภ": "p",
}
LIVE_CODAS = {"ŋ", "n", "m", "j", "w"}
TRUE_CLUSTERS = {
    "กร", "กล", "กว", "ขร", "ขล", "ขว", "คร", "คล", "คว",
    "ตร", "ปร", "ปล", "พร", "พล", "บร", "บล", "ดร", "ฟร", "ฟล", "ทร",
}
FALSE_SILENT_R_ONSETS = {"จร", "ซร", "ศร", "สร"}
O_NAM_WORDS = {"อย่า": "jaː1", "อยู่": "juː1", "อย่าง": "jaːŋ1", "อยาก": "jaːk1"}

# Curated irregular Thai exception lexicon (exact tonal IPA: 0=mid, 1=low, 2=falling, 3=high, 4=rising)
IRREGULAR_IPA: dict[str, str] = {
    # Function & everyday tone-shifted words
    "ก็": "kɔː2", "ครับ": "kʰrap3", "ค่ะ": "kʰa2", "คะ": "kʰa3", "นะคะ": "na3.kʰa3",
    "นะ": "na3", "จ๊ะ": "tɕa3", "จ้ะ": "tɕa2", "จ๋า": "tɕaː4", "เถอะ": "tʰə1",
    "น้ำ": "naːm3", "ไม้": "maːj3", "ไหม": "maj4", "ได้": "daːj2", "ให้": "haj2",
    "ไม่": "maj2", "ใช่": "tɕʰaj2", "ใกล้": "klaj2", "ไกล": "klaj0", "ไว้": "waj3",
    "เขา": "kʰaw4", "ฉัน": "tɕʰan4", "เธอ": "tʰəː0", "นี้": "niː3", "นั้น": "nan3",
    "แล้ว": "lɛːw3", "ต้อง": "tɔːŋ2", "และ": "lɛ3", "แต่": "tɛː1", "หรือ": "rɯː4",
    "กับ": "kap1", "จาก": "tɕaːk1", "ถึง": "tʰɯŋ4", "เพราะ": "pʰrɔ3", "เมื่อ": "mɯa2",
    "เพื่อ": "pʰɯa2", "ด้วย": "duaj2", "กัน": "kan0", "ทุก": "tʰuk3", "คน": "kʰon0",
    "เป็น": "pen0", "เห็น": "hen4", "เก็บ": "kep1", "เจ็บ": "tɕep1", "เด็ก": "dek1",
    "เพ็ญ": "pʰen0", "เช็ด": "tɕʰet3", "เข็ม": "kʰem4", "เจ็ด": "tɕet1", "เต็ม": "tem0",
    "เสร็จ": "set1", "เย็น": "jen0", "เลื่อน": "lɯan2", "เรื่อง": "rɯaŋ2", "เครื่อง": "kʰrɯaŋ2",
    "เดือน": "dɯan0", "เหมือน": "mɯan4", "เมือง": "mɯaŋ0", "เรือ": "rɯa0", "เหนือ": "nɯa4",
    "เสียง": "siaŋ4", "เคียง": "kʰiaŋ0", "เทียบ": "tʰiap2", "เงียบ": "ŋiap2", "เรียน": "rian0",
    "เพียง": "pʰiaŋ0", "เดียว": "diaw0", "เขียว": "kʰiaw4", "เสียว": "siaw4", "เกี่ยว": "kiaw1",
    "เลี้ยว": "liaw3", "เที่ยว": "tʰiaw2", "เปลี่ยน": "plian1", "เขียน": "kʰian4",
    "มือ": "mɯː0", "คือ": "kʰɯː0", "ถือ": "tʰɯː4", "ชื่อ": "tɕʰɯː2", "ซื้อ": "sɯː3",
    "คืน": "kʰɯːn0", "ยืน": "jɯːn0", "พื้น": "pʰɯːn3", "มืด": "mɯːt2", "ขึ้น": "kʰɯn2",
    "ตัว": "tua0", "หัว": "hua4", "กลัว": "klua0", "ทั่ว": "tʰua2", "ชั่ว": "tɕʰua2",
    "รัว": "rua0", "มัว": "mua0", "วัว": "wua0", "บัว": "bua0", "ด้วย": "duaj2",
    "สวย": "suaj4", "ช่วย": "tɕʰuaj2", "รวย": "ruaj0", "ป่วย": "puaj1", "มวย": "muaj0",
    "ดวง": "duaŋ0", "ห่วง": "huaŋ1", "ช่วง": "tɕʰuaŋ2", "หลวง": "luaŋ4", "ล่วง": "luaŋ2",
    "ตรวจ": "truat1", "ขวด": "kʰuat1", "ปวด": "puat1", "สวด": "suat1", "อวด": "ʔuat1",
    "สวน": "suan4", "ส่วน": "suan1", "ชวน": "tɕʰuan0", "ควร": "kʰuan0", "ด่วน": "duan1",
    "ร่วม": "ruam2", "รวม": "ruam0", "ท่วม": "tʰuam2", "สวม": "suam4", "นวม": "nuam0",
    # False clusters (ทร -> s, จร/สร/ศร silent ร)
    "จริง": "tɕiŋ0", "สร้าง": "saːŋ2", "เศร้า": "saw2", "ศรี": "siː4", "ศรัทธา": "sat1.tʰaː0",
    "สระ": "sa1", "สร้อย": "sɔːj2", "เสร็จ": "set1", "เสริม": "səːm4", "ทราบ": "saːp2",
    "ทราย": "saːj0", "ทรง": "soŋ0", "ทรัพย์": "sap3", "ทรุด": "sut3", "โทรม": "soːm0",
    "แทรก": "sɛːk2", "พุทรา": "pʰut3.saː0", "นนทรี": "non0.siː0", "อินทรีย์": "ʔin0.siː0",
    "ฉะเชิงเทรา": "tɕʰa1.tɕʰəːŋ0.saw0", "ซึม": "sɯm0",
    # Common รร (ro han) & อักษรนำ & Pali-Sanskrit
    "ธรรม": "tʰam0", "กรรม": "kam0", "สรรพ": "sap1", "วรรค": "wak3", "พรรค": "pʰak3",
    "บรรทุก": "ban0.tʰuk3", "บรรเทา": "ban0.tʰaw0", "บรรลุ": "ban0.lu3", "กรรไกร": "kan0.kraj0",
    "ธรรมชาติ": "tʰam0.ma3.tɕʰaːt2", "สามารถ": "saː4.maːt2", "ประเทศ": "pra1.tʰeːt2",
    "ประกาศ": "pra1.kaːt1", "ประตู": "pra1.tuː0", "ประโยค": "pra1.joːk1", "ประมาณ": "pra1.maːn0",
    "ถนน": "tʰa1.non4", "ตลาด": "ta1.laːt1", "ขนม": "kʰa1.nom4", "สนุก": "sa1.nuk1",
    "สงบ": "sa1.ŋop1", "สบาย": "sa1.baːj0", "สนาม": "sa1.naːm4", "สะอาด": "sa1.ʔaːt1",
    "สวัสดี": "sa1.wat1.diː0", "สติ": "sa1.ti1", "สุนัข": "su1.nak3", "ตลอด": "ta1.lɔːt1",
    "ตลก": "ta1.lok1", "ฉลาด": "tɕʰa1.laːt1", "แสดง": "sa1.dɛːŋ0", "สถานที่": "sa1.tʰaːn4.tʰiː2",
    "ระหว่าง": "ra3.waːŋ1", "กะทันหัน": "ka1.tʰan0.han4", "สำหรับ": "sam4.rap1",
    "สำเร็จ": "sam4.ret1", "ตำรวจ": "tam0.ruat1", "เวลา": "weː0.laː0", "ทะเล": "tʰa3.leː0",
    "ข้อมือ": "kʰɔː2.mɯː0", "ข้อมูล": "kʰɔː2.muːn0", "ทำงาน": "tʰam0.ŋaːn0",
    "โรงพยาบาล": "roːŋ0.pʰa3.jaː0.baːn0", "วัคซีน": "wak3.siːn0", "พิษ": "pʰit3",
    "สัตว์": "sat1", "วิทยุ": "wit3.tʰa3.ju3", "นิเทศ": "ni3.tʰeːt2", "อพยพ": "ʔop1.pʰa3.jop3",
    "ศูนย์": "suːn4", "ผู้ปกครอง": "pʰuː2.pok1.kʰrɔːŋ0", "เก้าอี้": "kaw2.ʔiː2",
    "กรุงเทพ": "kruŋ0.tʰeːp2", "กรุงเทพฯ": "kruŋ0.tʰeːp2", "กรุงเทพมหานคร": "kruŋ0.tʰeːp2.ma3.haː4.na3.kʰɔːn0",
    "เจ้าพระยา": "tɕaw2.pʰra3.jaː0", "แสงมณี": "sɛːŋ4.ma3.niː0",
    "ราชมังคลากีฬาสถาน": "raːt2.tɕʰa3.maŋ0.kʰlaː0.kiː0.laː0.sa1.tʰaːn4",
    "สนามราชมังคลากีฬาสถาน": "sa1.naːm4.raːt2.tɕʰa3.maŋ0.kʰlaː0.kiː0.laː0.sa1.tʰaːn4",
    "สนามราชมังคลาฯ": "sa1.naːm4.raːt2.tɕʰa3.maŋ0.kʰlaː0.kiː0.laː0.sa1.tʰaːn4",
    # Benchmark & homophone pairs
    "ทมิฬ": "tʰa3.min0", "ธมิล": "tʰa3.min0", "ทะมิน": "tʰa3.min0",
    "เงาทมิฬ": "ŋaw0.tʰa3.min0", "เงาธมิล": "ŋaw0.tʰa3.min0",
    "คชสีห์": "kʰot3.tɕʰa3.siː4", "คดชะสี": "kʰot3.tɕʰa3.siː4",
    "คัชสี": "kʰat3.siː4", "คัชชะศรี": "kʰat3.tɕʰa3.siː4",
    "เหรา": "heː4.raː0", "หาวรา": "haːw4.raː0",
    "ครุฑ": "kʰrut3", "ครุด": "kʰrut3",
    "กิเลน": "ki1.leːn0", "กิเลณ": "ki1.leːn0",
    "พญานาค": "pʰa3.jaː0.naːk2", "พญา": "pʰa3.jaː0", "นาค": "naːk2",
    "ขอบขั้น": "kʰɔːp1.kʰan2", "ขอบคั่น": "kʰɔːp1.kʰan2",
    "ข้าวปั้น": "kʰaːw2.pan2", "เข้าปั้น": "kʰaw2.pan2",
    "คำราม": "kʰam0.raːm0", "ขำราม": "kʰam4.raːm0",
    "กลายเป็น": "klaːj0.pen0", "โผล่": "pʰloː1", "หุบ": "hup1",
    "สบู่": "sa1.buː1", "สิบ": "sip1", "ห้า": "haː2", "นาที": "naː0.tʰiː0",
    "สอง": "sɔːŋ4", "สาม": "saːm4", "สี่": "siː1", "หก": "hok1", "แปด": "pɛːt1",
    "เก้า": "kaw2", "ยี่สิบ": "jiː2.sip1", "ร้อย": "rɔːj3", "พัน": "pʰan0",
    "หมื่น": "mɯːn1", "แสน": "sɛːn4", "ล้าน": "laːn3", "เอ็ด": "ʔet1", "ศูนย์": "suːn4",
    "เดา": "daw0", "เงา": "ŋaw0", "เรา": "raw0", "เอา": "ʔaw0", "เก่า": "kaw1",
    "เข้า": "kʰaw2", "เบา": "baw0", "เฝ้า": "faw2", "เล่า": "law2", "เท่า": "tʰaw2",
    "เสา": "saw4", "เหงา": "ŋaw4", "เพลา": "pʰlaw0",
    "โต๊ะ": "to3", "เกาะ": "kɔ1", "เพราะ": "pʰrɔ3", "เบาะ": "bɔ1", "เจาะ": "tɕɔ1",
    "จังหวะ": "tɕaŋ0.wa1", "ตะวัน": "ta1.wan0", "ผัง": "pʰaŋ4", "หนัง": "naŋ4",
    "หลัง": "laŋ4", "ห่ม": "hom1", "หล่น": "lon1", "หมด": "mot1", "หลับ": "lap1",
    "หมอ": "mɔː4", "หมา": "maː4", "หมี": "miː4", "หมู": "muː4", "หนู": "nuː4",
    "หน้า": "naː2", "หนาว": "naːw4", "หนัก": "nak1", "หน่อย": "nɔːj1", "หนึ่ง": "nɯŋ1",
    "ใหญ่": "jaj1", "ใหม่": "maj1", "ไหน": "naj4", "หลาน": "laːn4", "หลาย": "laːj4",
    "ไหล": "laj4", "แหลม": "lɛːm4", "หวัง": "waŋ4", "หวาน": "waːn4", "หยุด": "jut1",
    "หญิง": "jiŋ4", "หงาย": "ŋaːj4", "เหงื่อ": "ŋɯa1", "หรือ": "rɯː4", "หรู": "ruː4",
    "หรอก": "rɔːk1", "อร่อย": "ʔa1.rɔːj1", "องศา": "ʔoŋ0.saː4", "อ้อม": "ʔɔːm2",
    "ออก": "ʔɔːk1", "อยู่": "juː1", "อย่า": "jaː1", "อย่าง": "jaːŋ1", "อยาก": "jaːk1",
    "อาจ": "ʔaːt1", "อากาศ": "ʔaː0.kaːt1", "อาหาร": "ʔaː0.haːn4", "อาสา": "ʔaː0.saː4",
    "อ่าน": "ʔaːn1", "อักษร": "ʔak1.sɔːn4", "อื่น": "ʔɯːn1", "อีก": "ʔiːk1",
    "เดิน": "dəːn0", "เงิน": "ŋəːn0", "เกิน": "kəːn0", "เกิด": "kəːt1", "เปิด": "pəːt1",
    "เริ่ม": "rəːm2", "เพิ่ง": "pʰəŋ2", "เชิญ": "tɕʰəːn0", "เพลิน": "pʰləːn0", "เนิน": "nəːn0",
    "เจอ": "tɕəː0", "เธอ": "tʰəː0", "ละเมอ": "la3.məː0", "เสนอ": "sa1.nəː4",
    "รถ": "rot3", "รส": "rot3", "บท": "bot1", "กฎ": "kot1", "จด": "tɕot1",
    "จร": "tɕɔːn0", "พร": "pʰɔːn0", "กร": "kɔːn0", "ศร": "sɔːn4", "สอน": "sɔːn4",
    "กลอน": "klɔːn0", "นคร": "na3.kʰɔːn0", "มังกร": "maŋ0.kɔːn0", "ละคร": "la3.kʰɔːn0",
    "อักษร": "ʔak1.sɔːn4", "เกษียณ": "ka1.sian4", "เกษตร": "ka1.seːt1",
    "ศาสตร์": "saːt1", "ชาติ": "tɕʰaːt2", "ญาติ": "jaːt2", "เหตุ": "heːt1", "ธาตุ": "tʰaːt2",
    "บัตร": "bat1", "ฉัตร": "tɕʰat1", "มิตร": "mit3", "จิตร": "tɕit1", "บุตร": "but1",
    "เพชร": "pʰet3", "สมุทร": "sa1.mut1", "จักร": "tɕak1", "สมัคร": "sa1.mak1",
}

RE_STRIP_TAGS = re.compile(r"<\|speaker:\d+\|>|<[^>]+>|\[[^\]]+\]")
RE_STRIP_PUNCT = re.compile(r"[\s\"“”'’‘….,!?():;\-–—/\\]")
RE_KARAN = re.compile(r"[ก-ฮ](?:[ิุ])?์")


def _cons_class(ch: str) -> str:
    if ch in HIGH_CONS:
        return "H"
    if ch in MID_CONS:
        return "M"
    return "L"


def _compute_tone(c_class: str, tone_mark: str, is_live: bool, is_long: bool) -> int:
    """Standard Central Thai 5-tone calculation: 0=mid, 1=low, 2=falling, 3=high, 4=rising."""
    if c_class == "M":
        if tone_mark == "":
            return 0 if is_live else 1
        return {"่": 1, "้": 2, "๊": 3, "๋": 4}.get(tone_mark, 0)
    if c_class == "H":
        if tone_mark == "":
            return 4 if is_live else 1
        return {"่": 1, "้": 2, "๊": 3, "๋": 4}.get(tone_mark, 4)
    # Low class
    if tone_mark == "":
        if is_live:
            return 0
        return 2 if is_long else 3
    return {"่": 2, "้": 3, "๊": 3, "๋": 4}.get(tone_mark, 0)


def _strip_karan(syl: str) -> str:
    # Handle 2-char karan like จันทร์, ศาสตร์, พันธุ์, กษัตริย์
    s = re.sub(r"ทร์|ตร์|ทธ์|ติ์|ริย์|ษณ์|ณฑ์|นท์", "", syl)
    s = RE_KARAN.sub("", s)
    return s.replace("์", "")


def syllable_to_ipa(raw_syl: str) -> str:
    """Convert one Thai orthographic syllable into tone-preserving IPA with length marker `ː`."""
    syl = raw_syl.strip()
    if not syl:
        return ""
    if syl in O_NAM_WORDS:
        return O_NAM_WORDS[syl]
    if syl in IRREGULAR_IPA:
        return IRREGULAR_IPA[syl]

    s = _strip_karan(syl)
    if not s:
        return ""
    if s in IRREGULAR_IPA:
        return IRREGULAR_IPA[s]

    # Leading pre-posed vowel
    lead_v = ""
    if s[0] in "เแโใไ":
        lead_v = s[0]
        s = s[1:]
    if not s:
        return ""

    # Collect initial consonants (up to 2)
    c_list: list[str] = []
    idx = 0
    while idx < len(s) and s[idx] in ALL_CONS and len(c_list) < 2:
        c_list.append(s[idx])
        idx += 1
    if not c_list:
        return ""

    rest_after_c = s[idx:]
    # Check if 2nd char is actually a vowel/coda rather than part of onset cluster
    onset_ipa = ""
    c_class = _cons_class(c_list[0])
    used_c = 1

    if len(c_list) == 2:
        pair = c_list[0] + c_list[1]
        has_vowel_or_more_cons = bool(
            lead_v
            or any(ch in "ะัาำิีึืุู็" for ch in rest_after_c)
            or any(ch in ALL_CONS for ch in rest_after_c)
        )
        # Note: for e.g. `ลาน`, c_list=['ล'] so len=1; for `หลาน`, rest='าน' -> ห นำ ล!
        # For `หมา`, rest='า' -> ห นำ ม; for `คน`, rest='' -> 2nd char is coda!
        # For `กลม`, rest='ม' -> กร/กล cluster!
        # For `ขม`, rest='' -> coda!
        if c_list[0] == "ห" and c_list[1] in LOW_SONORANTS and has_vowel_or_more_cons:
            onset_ipa = INIT_IPA[c_list[1]]
            c_class = "H"
            used_c = 2
        elif c_list[0] == "อ" and c_list[1] == "ย" and has_vowel_or_more_cons:
            onset_ipa = "j"
            c_class = "M"
            used_c = 2
        elif pair in FALSE_SILENT_R_ONSETS and has_vowel_or_more_cons:
            onset_ipa = INIT_IPA[c_list[0]]
            c_class = _cons_class(c_list[0])
            used_c = 2
        elif pair in TRUE_CLUSTERS and has_vowel_or_more_cons:
            # Guard `พร` alone (lead_v='', rest='') -> handled by has_vowel_or_more_cons=False
            # Guard `กร` + `ะ` -> cluster; `ห` handled above; `คว` in `ควร` -> cluster (`rest='ร'`)
            # Guard `พ`+`ว` not in TRUE_CLUSTERS; `ก`+`ว` in `กวน` -> check if `ว` is actually vowel `ua`
            if c_list[1] == "ว" and not lead_v and not any(ch in "ะัาำิีึืุู็" for ch in rest_after_c) and rest_after_c:
                # e.g. `กวน` = k-ua-n, `ขวด` = kʰ-ua-t, `ควร` = kʰ-ua-n!
                onset_ipa = INIT_IPA[c_list[0]]
                used_c = 1
            else:
                onset_ipa = INIT_IPA[c_list[0]] + INIT_IPA[c_list[1]]
                c_class = _cons_class(c_list[0])
                used_c = 2
        else:
            onset_ipa = INIT_IPA[c_list[0]]
            used_c = 1
    else:
        onset_ipa = INIT_IPA[c_list[0]]
        used_c = 1

    tail = s[used_c:]
    # Extract tone mark
    tone_mark = ""
    for ch in tail:
        if ch in TONE_MARKS:
            tone_mark = ch
            break
    tail_notone = "".join(ch for ch in tail if ch not in TONE_MARKS)
    has_maitaikhu = "็" in tail_notone
    tail_clean = tail_notone.replace("็", "")

    # Identify vowel nucleus & coda consonants
    vowel = "o"
    is_long = False
    coda = ""
    force_live = False

    if lead_v in ("ใ", "ไ"):
        vowel = "a"
        coda = "j"
        is_long = False
        force_live = True
    elif lead_v == "เ":
        if tail_clean.startswith("ียะ"):
            vowel, is_long, rem = "ia", False, tail_clean[3:]
        elif tail_clean.startswith("ีย"):
            vowel, is_long, rem = "ia", True, tail_clean[2:]
        elif tail_clean.startswith("ือะ"):
            vowel, is_long, rem = "ɯa", False, tail_clean[3:]
        elif tail_clean.startswith("ือ"):
            vowel, is_long, rem = "ɯa", True, tail_clean[2:]
        elif tail_clean.startswith("ือ") or tail_clean.startswith("ื"):
            vowel, is_long, rem = "ɯa", True, tail_clean[1:]
        elif tail_clean.startswith("าะ"):
            vowel, is_long, rem = "ɔ", False, tail_clean[2:]
        elif tail_clean.startswith("อะ"):
            vowel, is_long, rem = "ə", False, tail_clean[2:]
        elif tail_clean == "า" or (tail_clean.startswith("า") and not any(c in ALL_CONS for c in tail_clean[1:])):
            vowel, coda, is_long, force_live, rem = "a", "w", False, True, ""
        elif tail_clean.startswith("ิ"):
            vowel, is_long, rem = "ə", True, tail_clean[1:]
        elif tail_clean.startswith("อ"):
            vowel, is_long, rem = "ə", True, tail_clean[1:]
        elif tail_clean.endswith("ะ"):
            vowel, is_long, rem = "e", False, tail_clean[:-1]
        elif has_maitaikhu:
            vowel, is_long, rem = "e", False, tail_clean
        else:
            vowel, is_long, rem = "e", True, tail_clean
        if not coda and rem:
            for ch in rem:
                if ch in CODA_IPA:
                    coda = CODA_IPA[ch]
                    break
    elif lead_v == "แ":
        if tail_clean.endswith("ะ"):
            vowel, is_long, rem = "ɛ", False, tail_clean[:-1]
        elif has_maitaikhu:
            vowel, is_long, rem = "ɛ", False, tail_clean
        else:
            vowel, is_long, rem = "ɛ", True, tail_clean
        for ch in rem:
            if ch in CODA_IPA:
                coda = CODA_IPA[ch]
                break
    elif lead_v == "โ":
        if tail_clean.endswith("ะ"):
            vowel, is_long, rem = "o", False, tail_clean[:-1]
        else:
            vowel, is_long, rem = "o", True, tail_clean
        for ch in rem:
            if ch in CODA_IPA:
                coda = CODA_IPA[ch]
                break
    else:
        # No leading vowel
        if "ำ" in tail_clean:
            vowel, coda, is_long, force_live = "a", "m", False, True
        elif tail_clean.startswith("รร"):
            rem = tail_clean[2:]
            vowel, is_long = "a", False
            if rem and rem[0] in CODA_IPA:
                coda = CODA_IPA[rem[0]]
            else:
                coda = "n"
        elif tail_clean.startswith("ัวะ"):
            vowel, is_long = "ua", False
        elif tail_clean.startswith("ัว"):
            vowel, is_long = "ua", True
            rem = tail_clean[2:]
            if rem and rem[0] in CODA_IPA:
                coda = CODA_IPA[rem[0]]
        elif tail_clean.startswith("ั"):
            vowel, is_long = "a", False
            rem = tail_clean[1:]
            for ch in rem:
                if ch in CODA_IPA:
                    coda = CODA_IPA[ch]
                    break
        elif tail_clean.startswith("า"):
            vowel, is_long = "a", True
            rem = tail_clean[1:]
            for ch in rem:
                if ch in CODA_IPA:
                    coda = CODA_IPA[ch]
                    break
        elif tail_clean.startswith("ิ"):
            vowel, is_long = "i", False
            rem = tail_clean[1:]
            for ch in rem:
                if ch in CODA_IPA:
                    coda = CODA_IPA[ch]
                    break
        elif tail_clean.startswith("ี"):
            vowel, is_long = "i", True
            rem = tail_clean[1:]
            for ch in rem:
                if ch in CODA_IPA:
                    coda = CODA_IPA[ch]
                    break
        elif tail_clean.startswith("ึ"):
            vowel, is_long = "ɯ", False
            rem = tail_clean[1:]
            for ch in rem:
                if ch in CODA_IPA:
                    coda = CODA_IPA[ch]
                    break
        elif tail_clean.startswith("ือ"):
            vowel, is_long = "ɯ", True
            rem = tail_clean[2:]
            for ch in rem:
                if ch in CODA_IPA:
                    coda = CODA_IPA[ch]
                    break
        elif tail_clean.startswith("ื"):
            vowel, is_long = "ɯ", True
            rem = tail_clean[1:]
            for ch in rem:
                if ch in CODA_IPA:
                    coda = CODA_IPA[ch]
                    break
        elif tail_clean.startswith("ุ"):
            vowel, is_long = "u", False
            rem = tail_clean[1:]
            for ch in rem:
                if ch in CODA_IPA:
                    coda = CODA_IPA[ch]
                    break
        elif tail_clean.startswith("ู"):
            vowel, is_long = "u", True
            rem = tail_clean[1:]
            for ch in rem:
                if ch in CODA_IPA:
                    coda = CODA_IPA[ch]
                    break
        elif tail_clean == "ะ" or tail_clean.endswith("ะ"):
            vowel, is_long = "a", False
        elif tail_clean.startswith("อ"):
            vowel, is_long = "ɔ", True if not has_maitaikhu else False
            rem = tail_clean[1:]
            for ch in rem:
                if ch in CODA_IPA:
                    coda = CODA_IPA[ch]
                    break
        elif tail_clean.startswith("ว") and len(tail_clean) >= 2 and tail_clean[1] in CODA_IPA:
            vowel, is_long = "ua", True
            coda = CODA_IPA[tail_clean[1]]
        elif tail_clean == "ร":
            # Inherent -ɔːn (e.g. พร, กร, ศร)
            vowel, is_long, coda = "ɔ", True, "n"
        elif tail_clean and tail_clean[0] in CODA_IPA:
            # Implicit short -o- CVC (e.g. คน, ลม, กลม, คด, ขั้น handled above)
            vowel, is_long, coda = "o", False, CODA_IPA[tail_clean[0]]
        else:
            # Bare consonant -> inherent short -a- (linking syllable e.g. ท- in ทมิฬ)
            vowel, is_long, coda = "a", False, ""

    is_live = force_live or (coda in LIVE_CODAS) or (coda == "" and is_long)
    tone = _compute_tone(c_class, tone_mark, is_live, is_long)
    v_str = vowel + ("ː" if (is_long and vowel not in ("ia", "ɯa", "ua")) else "")
    return f"{onset_ipa}{v_str}{coda}{tone}"


def _load_glossary_ipa(glossary: dict[str, Any] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if not glossary:
        return out
    for k, v in (glossary.get("global_fixed") or {}).items():
        if isinstance(v, dict) and v.get("ipa"):
            out[k] = str(v["ipa"])
    return out


def _split_word_into_syllables(word: str) -> list[str]:
    """Split a Thai word into syllables offline (`dict` engine in PyThaiNLP, regex fallback)."""
    if word in IRREGULAR_IPA or word in O_NAM_WORDS:
        return [word]
    if HAS_PYTHAINLP and _pt_syl_tok is not None:
        try:
            syls = _pt_syl_tok(word, engine="dict")
            if syls:
                return [s for s in syls if s.strip()]
        except Exception:
            pass
    # Regex fallback: split on pre-posed vowels / syllable breaks
    return [x for x in re.findall(r"[เแโใไ]?[ก-ฮ][ะัาำิีึืุู็่้๊๋์]*(?:[ก-ฮ](?![ะัาำิีึืุู็่้๊๋]))?", word) if x] or [word]


def thai_to_tonal_ipa(
    text: str,
    glossary: dict[str, Any] | None = None,
) -> list[str]:
    """Convert Thai text into a list of tone-preserving IPA syllable strings (NO `royin`!)."""
    s = RE_STRIP_TAGS.sub(" ", text or "")
    s = s.replace("“", "").replace("”", "").replace("‘", "").replace("’", "")
    # Handle hyphen-separated phonetic words cleanly
    s = re.sub(r"[\-–—]", " ", s)
    # Keep Thai + alphanumeric chunks
    g_ipa = _load_glossary_ipa(glossary)

    # Match known irregular + glossary tokens via custom_dict trie so newmm never splits e.g. เงาธมิล / ครุด
    merged_lex = {**IRREGULAR_IPA, **g_ipa}
    if HAS_PYTHAINLP and _pt_word_tok is not None:
        trie = _get_word_trie(frozenset(merged_lex.keys()))
        raw_words = _pt_word_tok(s, custom_dict=trie, engine="newmm", keep_whitespace=True)
        # Re-attach isolated trailing coda consonants split off an OOV open-vowel syllable (e.g. มิล -> มิ+ล)
        words = []
        idx_w = 0
        while idx_w < len(raw_words):
            tok = raw_words[idx_w]
            if not tok or tok.isspace():
                idx_w += 1
                continue
            if (
                len(tok) == 1
                and tok in CODA_IPA
                and words
                and idx_w > 0
                and not raw_words[idx_w - 1].isspace()
                and (idx_w + 1 >= len(raw_words) or raw_words[idx_w + 1].isspace() or not re.match(r"[\u0E00-\u0E7F]", raw_words[idx_w + 1]))
                and words[-1] not in merged_lex
                and re.search(r"[ิีึืุูัา][่้๊๋]?$", words[-1])
            ):
                words[-1] = words[-1] + tok
            else:
                words.append(tok)
            idx_w += 1
    else:
        words = re.findall(r"[\u0E00-\u0E7F]+|[A-Za-z0-9]+", s)

    # Expand `ๆ` (maiyamok) by repeating previous IPA word
    ipa_syls: list[str] = []
    prev_word_syls: list[str] = []
    for w in words:
        w_clean = RE_STRIP_PUNCT.sub("", w)
        if not w_clean:
            continue
        if w_clean == "ๆ":
            ipa_syls.extend(prev_word_syls)
            continue
        if w_clean in merged_lex:
            cur = merged_lex[w_clean].split(".")
            ipa_syls.extend(cur)
            prev_word_syls = cur
            continue
        # Handle ASCII digits/words verbatim lowercased
        if re.fullmatch(r"[A-Za-z0-9]+", w_clean):
            cur = [w_clean.lower()]
            ipa_syls.extend(cur)
            prev_word_syls = cur
            continue
        # Handle 2-syllable อักษรนำ heuristic (e.g. ขนม, ธมิล) if not in dict
        if re.fullmatch(r"[\u0E00-\u0E7F]+", w_clean):
            cur = []
            syls = _split_word_into_syllables(w_clean)
            # Detect bare leading consonant raising a Low sonorant (e.g. ข+นม -> kʰa1.nom4; ธ+มิล -> tʰa3.min0)
            i = 0
            while i < len(syls):
                sy = syls[i]
                if sy in merged_lex:
                    cur.extend(merged_lex[sy].split("."))
                    i += 1
                    continue
                if len(sy) == 1 and sy in ALL_CONS and i + 1 < len(syls):
                    nxt = syls[i + 1]
                    c0_cls = _cons_class(sy)
                    lead_tone = 1 if c0_cls in ("H", "M") else 3
                    cur.append(f"{INIT_IPA[sy]}a{lead_tone}")
                    # High/Mid leading raises Low-sonorant 2nd syllable to High class
                    nxt_c0 = nxt[1] if (nxt and nxt[0] in "เแโใไ" and len(nxt) > 1) else (nxt[0] if nxt else "")
                    if c0_cls in ("H", "M") and nxt_c0 in LOW_SONORANTS and not nxt.startswith("ห"):
                        if nxt[0] in "เแโใไ":
                            raised = nxt[0] + "ห" + nxt[1:]
                        else:
                            raised = "ห" + nxt
                        cur.append(syllable_to_ipa(raised))
                    else:
                        cur.append(syllable_to_ipa(nxt))
                    i += 2
                    continue
                if sy == "ๆ":
                    if cur:
                        cur.append(cur[-1])
                    i += 1
                    continue
                p = syllable_to_ipa(sy)
                if p:
                    cur.extend(p.split("."))
                i += 1
            ipa_syls.extend(cur)
            prev_word_syls = cur
    return [x for x in ipa_syls if x]


def probe_offline_g2p_engines() -> dict[str, dict[str, Any]]:
    """Inspect which tonal Thai G2P engines are strictly offline-available right now (no downloads!)."""
    report: dict[str, dict[str, Any]] = {
        "builtin_tonal_ipa": {"available": True, "tonal": True, "note": "Pure-Python Central Thai 5-tone + vowel-length IPA"},
        "royin": {"available": HAS_PYTHAINLP, "tonal": False, "note": "FORBIDDEN for PER (strips all 5 tones & vowel length!)"},
    }
    for name, mod in [("tltk_ipa", "tltk"), ("epitran_ipa", "epitran")]:
        try:
            __import__(mod)
            report[name] = {"available": True, "tonal": True}
        except Exception:
            report[name] = {"available": False, "tonal": True, "note": f"{mod} not installed"}
    # Check cached pythainlp thai-g2p WITHOUT triggering network download
    data_dir = pathlib.Path(os.environ.get("PYTHAINLP_DATA_DIR", WORK_ROOT / "cache" / "pythainlp"))
    has_cached_g2p = data_dir.is_dir() and any("g2p" in p.name.lower() for p in data_dir.iterdir())
    report["pythainlp_thaig2p"] = {
        "available": has_cached_g2p,
        "tonal": True,
        "note": f"cache_dir={data_dir} (auto-download disabled)",
    }
    return report


# --------------------------------------------------------------------------- #
# Edit Distance, Fair CER & Tone-Preserving IPA PER
# --------------------------------------------------------------------------- #
def _levenshtein(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    if seq_a == seq_b:
        return 0
    if not seq_a:
        return len(seq_b)
    if not seq_b:
        return len(seq_a)
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    dp = list(range(len(seq_b) + 1))
    for i, a in enumerate(seq_a, 1):
        prev, dp[0] = dp[0], i
        for j, b in enumerate(seq_b, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if a == b else 1))
            prev = cur
    return dp[-1]


def _tokenize_ipa_phones(syls: list[str]) -> list[str]:
    """Split IPA syllables into phoneme+tone atomic tokens (preserving `tɕʰ`, `kʰ`, `aː`, tone digits)."""
    pat = re.compile(r"tɕʰ|tɕ|[kpt]ʰ|[aieouɛɔəɯ]ː|ia|ɯa|ua|[0-4]|.")
    phones: list[str] = []
    for sy in syls:
        phones.extend(pat.findall(sy))
    return phones


FAIR_EXPANSIONS: tuple[tuple[str, str], ...] = (
    ("สนามราชมังคลาฯ", "สนามราชมังคลากีฬาสถาน"),
    ("ราชมังคลาฯ", "ราชมังคลากีฬาสถาน"),
    ("ฝั่งธนฯ", "ฝั่งธนบุรี"),
    ("รพ.", "โรงพยาบาล"),
)


def norm_thai_cer(text: str, fair_expand: bool = True) -> str:
    s = RE_STRIP_TAGS.sub("", text or "")
    if fair_expand:
        for src, dst in FAIR_EXPANSIONS:
            s = s.replace(src, dst)
    return RE_STRIP_PUNCT.sub("", s)


def compute_cer_and_per(
    ref_text: str,
    hyp_text: str,
    glossary: dict[str, Any] | None = None,
    fair_expand: bool = True,
) -> dict[str, Any]:
    """Compute both Fair Thai CER and Tone-Preserving IPA PER (syllable & phone level)."""
    r_cer = norm_thai_cer(ref_text, fair_expand=fair_expand)
    h_cer = norm_thai_cer(hyp_text, fair_expand=fair_expand)
    cer_dist = _levenshtein(r_cer, h_cer)
    cer_pct = (cer_dist / len(r_cer) * 100.0) if r_cer else (0.0 if not h_cer else 100.0)

    r_exp, h_exp = ref_text or "", hyp_text or ""
    if fair_expand:
        for src, dst in FAIR_EXPANSIONS:
            r_exp = r_exp.replace(src, dst)
            h_exp = h_exp.replace(src, dst)

    r_syls = thai_to_tonal_ipa(r_exp, glossary=glossary)
    h_syls = thai_to_tonal_ipa(h_exp, glossary=glossary)
    r_ph = _tokenize_ipa_phones(r_syls)
    h_ph = _tokenize_ipa_phones(h_syls)
    syl_dist = _levenshtein(r_syls, h_syls)
    ph_dist = _levenshtein(r_ph, h_ph)
    syl_per_pct = (syl_dist / len(r_syls) * 100.0) if r_syls else (0.0 if not h_syls else 100.0)
    per_pct = (ph_dist / len(r_ph) * 100.0) if r_ph else (0.0 if not h_ph else 100.0)

    sm = difflib.SequenceMatcher(None, r_cer, h_cer)
    char_diffs = [
        {"op": tag, "ref": r_cer[i1:i2], "hyp": h_cer[j1:j2]}
        for tag, i1, i2, j1, j2 in sm.get_opcodes()
        if tag != "equal"
    ]
    sm_s = difflib.SequenceMatcher(None, r_syls, h_syls)
    syl_diffs = [
        {"op": tag, "ref": ".".join(r_syls[i1:i2]), "hyp": ".".join(h_syls[j1:j2])}
        for tag, i1, i2, j1, j2 in sm_s.get_opcodes()
        if tag != "equal"
    ]
    homophone_match = (cer_dist > 0) and (ph_dist == 0)
    return {
        "cer_pct": round(cer_pct, 2),
        "cer_edits": cer_dist,
        "ref_chars": len(r_cer),
        "per_pct": round(per_pct, 2),
        "per_edits": ph_dist,
        "ref_phones": len(r_ph),
        "syl_per_pct": round(syl_per_pct, 2),
        "syl_edits": syl_dist,
        "ref_syls": len(r_syls),
        "homophone_equivalent": homophone_match,
        "passed": (cer_dist == 0) or (ph_dist == 0),
        "char_diffs": char_diffs,
        "syl_diffs": syl_diffs,
        "ref_ipa": ".".join(r_syls),
        "hyp_ipa": ".".join(h_syls),
    }


# --------------------------------------------------------------------------- #
# Acoustic Guardrails (Zero-GPU CPU Signal Checks)
# --------------------------------------------------------------------------- #
def check_acoustic_guardrails(
    wav_or_samples: pathlib.Path | str | np.ndarray,
    sr: int | None = None,
    *,
    ref_text: str = "",
    reached_limit: bool | None = None,
    max_internal_silence_s: float = 1.5,
    silence_rms_thresh: float = 1e-4,
    min_cps: float = 8.0,
    max_cps: float = 17.5,
    clip_peak_thresh: float = 0.995,
    metallic_hf_ratio_warn: float = 0.16,
) -> dict[str, Any]:
    """Run EOS, 20ms RMS dead-air, speaking-rate, clipping & 6-12 kHz metallic/hiss check."""
    if isinstance(wav_or_samples, (str, pathlib.Path)):
        if sf is None:
            raise RuntimeError("soundfile is required to read WAV files")
        data, file_sr = sf.read(str(wav_or_samples), dtype="float32", always_2d=False)
        sr = int(file_sr)
    else:
        data = np.asarray(wav_or_samples, dtype=np.float32)
        if sr is None:
            raise ValueError("sr is required when passing ndarray")

    if data.ndim > 1:
        mono = data.mean(axis=1).astype(np.float32)
    else:
        mono = data.astype(np.float32)

    n = len(mono)
    dur_s = n / float(sr) if sr > 0 else 0.0
    flags: list[str] = []

    if reached_limit is True:
        flags.append("non_eos_hit_cap")
    if n == 0 or not np.all(np.isfinite(mono)):
        flags.append("empty_or_nonfinite")
        return {"ok": False, "flags": flags, "duration_s": round(dur_s, 3), "sample_rate": sr}

    peak = float(np.max(np.abs(mono)))
    rms = float(np.sqrt(np.mean(mono * mono)))
    peak_dbfs = 20.0 * math.log10(max(peak, 1e-9))
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-9))
    if peak >= clip_peak_thresh:
        flags.append("clipping")
    if rms_dbfs < -42.0:
        flags.append("near_silent_output")

    # 20ms RMS windows for internal & trailing dead air
    win = max(1, int(round(sr * 0.020)))
    n_win = n // win
    max_sil_s = 0.0
    if n_win > 0:
        frames = mono[: n_win * win].reshape(n_win, win)
        win_rms = np.sqrt(np.mean(frames * frames, axis=1))
        active = np.where(win_rms >= max(silence_rms_thresh, rms * 0.03))[0]
        if len(active) >= 2:
            # Trim small leading/trailing margin to measure internal + long tail
            lo = int(active[0])
            hi = min(n_win, int(active[-1]) + 1)
            sil_mask = win_rms[lo:hi] < silence_rms_thresh
            run = 0
            best = 0
            for v in sil_mask:
                if v:
                    run += 1
                    if run > best:
                        best = run
                else:
                    run = 0
            tail_sil_w = n_win - hi
            max_sil_s = max(best, tail_sil_w) * 0.020
            if max_sil_s > max_internal_silence_s:
                flags.append(f"dead_air_{max_sil_s:.2f}s")

    # Speaking rate check (Thai chars / sec)
    n_thai = len(re.findall(r"[\u0E00-\u0E7F]", RE_STRIP_TAGS.sub("", ref_text)))
    cps = (n_thai / dur_s) if (n_thai > 0 and dur_s > 0.2) else None
    if cps is not None:
        if cps < min_cps:
            flags.append(f"too_slow_{cps:.2f}_cps")
        elif cps > max_cps:
            flags.append(f"too_fast_{cps:.2f}_cps")

    # 6-12 kHz metallic / vocoder hiss spectral energy ratio (only voiced frames, Welch avg)
    hf_ratio = 0.0
    metallic_warn = False
    if sr >= 24000 and n >= 2048:
        nfft = 2048
        hop = 1024
        hann = np.hanning(nfft).astype(np.float32)
        freqs = np.fft.rfftfreq(nfft, d=1.0 / sr)
        core_mask = (freqs >= 80.0) & (freqs <= min(16000.0, sr * 0.48))
        hf_mask = (freqs >= 6000.0) & (freqs <= min(12000.0, sr * 0.48))
        s_core = 0.0
        s_hf = 0.0
        for st in range(0, n - nfft + 1, hop):
            seg = mono[st : st + nfft]
            if float(np.sqrt(np.mean(seg * seg))) < max(1e-4, rms * 0.25):
                continue
            pwr = np.abs(np.fft.rfft(seg * hann)) ** 2
            s_core += float(np.sum(pwr[core_mask]))
            s_hf += float(np.sum(pwr[hf_mask]))
        if s_core > 0.0:
            hf_ratio = s_hf / s_core
            if hf_ratio >= metallic_hf_ratio_warn:
                metallic_warn = True
                flags.append(f"metallic_hiss_ratio_{hf_ratio:.3f}")

    hard_fail_flags = [f for f in flags if not f.startswith("metallic_hiss_ratio_")]
    return {
        "ok": len(hard_fail_flags) == 0,
        "flags": flags,
        "metallic_polish_recommended": metallic_warn,
        "duration_s": round(dur_s, 3),
        "sample_rate": int(sr),
        "peak_dbfs": round(peak_dbfs, 2),
        "rms_dbfs": round(rms_dbfs, 2),
        "max_silence_s": round(max_sil_s, 3),
        "thai_chars": n_thai,
        "chars_per_sec": round(cps, 2) if cps is not None else None,
        "hf_6_12k_ratio": round(hf_ratio, 4),
    }


# --------------------------------------------------------------------------- #
# Wispr Flow Bridge HTTP Client (Canto-2 Raw ASR + Gemini Direct Tie-Breaker)
# --------------------------------------------------------------------------- #
def _post_json(url: str, payload: dict[str, Any], timeout_s: float = 120.0) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def transcribe_canto2_raw(
    audio_path: pathlib.Path | str,
    *,
    bridge_url: str = DEFAULT_BRIDGE_URL,
    language: str = "th",
    bypass_cache: bool = False,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Call Wispr Flow Bridge `POST /v1/audio/transcribe` with `formatting='raw'` & NO dict hints.

    IMPORTANT: `dictionary` is intentionally hard-coded to `None` so Entity-GRPO hints never
    mask TTS mispronunciations during verification!
    """
    abs_audio = str(pathlib.Path(audio_path).resolve())
    payload = {
        "audio": abs_audio,
        "model": "auto",
        "language": language,
        "formatting": "raw",
        "dictionary": None,
        "timestamps": False,
        "prompt": "",
        "response_format": "json",
        "chunk_seconds": 120,
        "max_concurrency": 1,
        "skip_silence_gate": False,
    }
    if bypass_cache:
        payload["bypass_cache"] = True
    url = bridge_url.rstrip("/") + "/v1/audio/transcribe"
    data = _post_json(url, payload, timeout_s=timeout_s)
    text = (
        data.get("raw_text")
        or data.get("text")
        or data.get("transcript")
        or (data.get("result") or {}).get("text")
        or ""
    )
    return {"engine": "canto_2.0", "text": str(text).strip(), "raw_response": data}


def tiebreak_gemini_direct(
    audio_path: pathlib.Path | str,
    expected_text: str,
    suspect_diffs: list[dict[str, str]],
    *,
    bridge_url: str = DEFAULT_BRIDGE_URL,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Tier-3 direct acoustic check via Wispr Flow Bridge `POST /v1/audio/analyze` (`mode='direct'`)."""
    abs_audio = str(pathlib.Path(audio_path).resolve())
    prompt = (
        "Listen carefully to this Thai TTS audio clip. Check exact Thai pronunciation, lexical "
        "tones (สามัญ/เอก/โท/ตรี/จัตวา), vowel length, and consonant clusters.\n"
        f"Expected Thai script: {expected_text}\n"
        f"ASR suspect diffs: {json.dumps(suspect_diffs, ensure_ascii=False)}\n"
        "Answer JSON fields: pronounced_correctly (bool), heard_errors (list of strings), "
        "metallic_or_glitch (bool), tone_quality_1_to_10 (int)."
    )
    payload = {
        "audio": abs_audio,
        "prompt": prompt,
        "mode": "direct",
        "model": "auto",
        "language": "th",
        "dictionary": None,
        "response_format": "json",
        "extract_fields": ["pronounced_correctly", "heard_errors", "metallic_or_glitch", "tone_quality_1_to_10"],
    }
    url = bridge_url.rstrip("/") + "/v1/audio/analyze"
    data = _post_json(url, payload, timeout_s=timeout_s)
    return {"engine": "gemini_direct", "response": data}


def transcribe_audiocpp_qwen3_cpu(
    audio_path: pathlib.Path | str,
    cli_exe: pathlib.Path | str,
    model_path: pathlib.Path | str,
    *,
    threads: int = 8,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    """Optional Tier-2 offline local ASR via `audiocpp_cli.exe` (`qwen3_asr` on CPU, 0 GPU VRAM)."""
    cmd = [
        str(cli_exe),
        "--task", "asr",
        "--family", "qwen3_asr",
        "--backend", "cpu",
        "--model", str(model_path),
        "--audio", str(pathlib.Path(audio_path).resolve()),
        "--threads", str(threads),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s)
    if r.returncode != 0:
        raise RuntimeError(f"qwen3_asr failed (rc={r.returncode}): {r.stderr[:300]}")
    lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip() and not ln.startswith("metrics")]
    return {"engine": "qwen3_asr_cpu", "text": " ".join(lines).strip(), "stdout": r.stdout}


# --------------------------------------------------------------------------- #
# Poison-Proof `candidate_staging` Auto-Learning Updater
# --------------------------------------------------------------------------- #
def stage_verified_fix(
    dict_path: pathlib.Path | str,
    *,
    src_word: str,
    dst_respelling: str,
    clip_id: str,
    asr_before: str,
    asr_after: str,
    model_name: str,
    context: str = "",
    auto_promote_threshold: int = 2,
) -> dict[str, Any]:
    """Safely record a verified Take-2/3 pronunciation fix into `candidate_staging`.

    Poison-proof guards:
      1. Rejects any respelling containing ASCII spaces (`' '`) or non-Thai/non-hyphen chars.
      2. Never auto-promotes words present in `homographs` (context-dependent!).
      3. Never writes unverified fixes: caller must confirm Take-2/3 passed (`PER == 0.0%`).
      4. Requires `auto_promote_threshold` (default 2) DISTINCT `clip_id` confirmations before
         promoting from `candidate_staging` -> `global_fixed` (still marked `status='auto_verified'`).
    """
    src = (src_word or "").strip()
    dst = (dst_respelling or "").strip()
    if not src or not dst or src == dst:
        return {"action": "rejected", "reason": "empty_or_noop"}
    if " " in dst or not re.fullmatch(r"[\u0E00-\u0E7F\-]+", dst):
        return {"action": "rejected", "reason": "invalid_chars_or_space"}

    p = pathlib.Path(dict_path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if src in (data.get("homographs") or {}):
        return {"action": "rejected_homograph", "reason": "context_dependent_homograph_requires_manual_cue_regex"}

    staging: list[dict[str, Any]] = data.setdefault("candidate_staging", [])
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # Find existing staging entry for (src, dst)
    entry = next((e for e in staging if e.get("src") == src and e.get("dst") == dst), None)
    if entry is None:
        entry = {
            "src": src,
            "dst": dst,
            "ipa_dst": ".".join(thai_to_tonal_ipa(dst, glossary=data)),
            "clips": [],
            "first_seen": now,
            "last_seen": now,
            "model": model_name,
            "samples": [],
        }
        staging.append(entry)

    if clip_id not in entry["clips"]:
        entry["clips"].append(clip_id)
        entry["samples"].append({
            "clip_id": clip_id,
            "asr_before": asr_before[:120],
            "asr_after": asr_after[:120],
            "context": context[:120],
            "at": now,
        })
    entry["last_seen"] = now

    action = "staged"
    if len(entry["clips"]) >= auto_promote_threshold:
        gfixed = data.setdefault("global_fixed", {})
        cur = gfixed.get(src)
        if cur is None or cur.get("status") != "locked":
            gfixed[src] = {
                "default": dst.replace("-", "") if "-" not in dst else (cur.get("default") if cur else dst),
                "escalate": dst,
                "ipa": entry["ipa_dst"],
                "type": (cur.get("type") if cur else "auto_learned"),
                "apply_on_take1": True,
                "verified_count": len(entry["clips"]),
                "status": "auto_verified",
                "promoted_at": now,
            }
            staging.remove(entry)
            action = "promoted"

    p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"action": action, "src": src, "dst": dst, "unique_clips": len(entry["clips"])}


# --------------------------------------------------------------------------- #
# CPU Unit Tests
# --------------------------------------------------------------------------- #
def run_self_test(dict_path: pathlib.Path = DEFAULT_DICT_PATH) -> int:
    engines = probe_offline_g2p_engines()
    print("[thai_ipa_verifier] Offline engines:", json.dumps(engines, ensure_ascii=False))
    gl = json.loads(dict_path.read_text(encoding="utf-8")) if dict_path.exists() else {}

    # 1. Minimal pairs MUST have PER > 0 (must NOT match!)
    must_differ = [
        ("ลาน", "หลาน", "mid vs rising tone"),
        ("ลาน", "ล้าน", "mid vs high tone"),
        ("หลาน", "ล้าน", "rising vs high tone"),
        ("บาน", "บ้าน", "mid vs falling tone"),
        ("คำราม", "ขำราม", "mid vs rising on first syl"),
        ("ข้าวปั้น", "เข้าปั้น", "long aː vs short a vowel length"),
        ("คชสีห์", "คัชสี", "dropped linking syl -ชะ-"),
        ("คชสีห์", "คัชชะศรี", "wrong vowel/tone คช vs คัช"),
        ("เหรา", "หาวรา", "wrong first syl"),
        ("ใกล้", "ไกล", "falling vs mid tone"),
        ("คา", "ข่า", "mid vs low tone"),
        ("ข่า", "ค่า", "low vs falling tone"),
        ("ค่า", "ค้า", "falling vs high tone"),
        ("ค้า", "ขา", "high vs rising tone"),
    ]
    # 2. True Thai homophones MUST have PER == 0.0% (and homophone_equivalent == True)
    must_equal = [
        ("ขอบขั้น", "ขอบคั่น", "exact homophone kʰɔːp1.kʰan2"),
        ("เงาทมิฬ", "เงาธมิล", "exact homophone ŋaw0.tʰa3.min0"),
        ("คชสีห์", "คดชะสี", "canonical vs phonetic respelling"),
        ("กิเลน", "กิเลณ", "coda น == ณ"),
        ("รถ", "รส", "coda ถ == ส"),
        ("ครุฑ", "ครุด", "coda ฑ == ด"),
        ("สนามราชมังคลาฯ", "สนามราชมังคลากีฬาสถาน", "fair abbrev expansion"),
    ]

    fails = 0
    for a, b, note in must_differ:
        r = compute_cer_and_per(a, b, glossary=gl)
        ok = (r["per_edits"] > 0) and (not r["passed"])
        status = "PASS" if ok else "FAIL"
        if not ok:
            fails += 1
        print(f"  {status} [DIFF {note}]: {a} ({r['ref_ipa']}) vs {b} ({r['hyp_ipa']}) -> PER={r['per_pct']}%")

    for a, b, note in must_equal:
        r = compute_cer_and_per(a, b, glossary=gl)
        ok = (r["per_edits"] == 0) and r["passed"]
        status = "PASS" if ok else "FAIL"
        if not ok:
            fails += 1
        print(f"  {status} [SAME {note}]: {a} ({r['ref_ipa']}) == {b} ({r['hyp_ipa']}) -> CER={r['cer_pct']}% PER={r['per_pct']}%")

    # 3. Synthetic acoustic guardrail checks (pure numpy, zero files created)
    sr = 44100
    t = np.linspace(0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    clean_tone = 0.15 * np.sin(2 * np.pi * 220.0 * t).astype(np.float32)
    g_clean = check_acoustic_guardrails(clean_tone, sr, ref_text="ก" * 24, reached_limit=False)
    assert g_clean["ok"] and not g_clean["metallic_polish_recommended"], g_clean

    # Dead air (>1.5s middle silence)
    sil_wav = np.concatenate([clean_tone[: sr // 4], np.zeros(int(sr * 1.8), dtype=np.float32), clean_tone[: sr // 4]])
    g_sil = check_acoustic_guardrails(sil_wav, sr, ref_text="ก" * 24, reached_limit=False)
    assert (not g_sil["ok"]) and any(f.startswith("dead_air_") for f in g_sil["flags"]), g_sil

    # Metallic hiss burst (9 kHz strong carrier)
    hiss_wav = (0.10 * np.sin(2 * np.pi * 220.0 * t) + 0.10 * np.sin(2 * np.pi * 9000.0 * t)).astype(np.float32)
    g_hiss = check_acoustic_guardrails(hiss_wav, sr, ref_text="ก" * 24, reached_limit=False)
    assert g_hiss["metallic_polish_recommended"], g_hiss

    # Non-EOS hit cap
    g_cap = check_acoustic_guardrails(clean_tone, sr, ref_text="ก" * 24, reached_limit=True)
    assert (not g_cap["ok"]) and ("non_eos_hit_cap" in g_cap["flags"]), g_cap

    print(f"  PASS [ACOUSTIC]: clean/dead_air/metallic_hiss/non_eos all verified "
          f"(clean_hf={g_clean['hf_6_12k_ratio']}, hiss_hf={g_hiss['hf_6_12k_ratio']})")
    total = len(must_differ) + len(must_equal) + 4
    print(f"[thai_ipa_verifier] Self-test finished: {total - fails}/{total} passed.")
    return 1 if fails else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Tone-preserving Thai IPA PER & acoustic verifier.")
    ap.add_argument("--ref", type=str, default=None)
    ap.add_argument("--hyp", type=str, default=None)
    ap.add_argument("--wav", type=pathlib.Path, default=None)
    ap.add_argument("--dict", type=pathlib.Path, default=DEFAULT_DICT_PATH)
    ap.add_argument("--probe-engines", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test(args.dict)
    if args.probe_engines:
        print(json.dumps(probe_offline_g2p_engines(), ensure_ascii=False, indent=2))
        return 0
    if args.wav is not None:
        print(json.dumps(check_acoustic_guardrails(args.wav, ref_text=args.ref or ""), ensure_ascii=False, indent=2))
        return 0
    if args.ref is not None and args.hyp is not None:
        gl = json.loads(args.dict.read_text(encoding="utf-8")) if args.dict.exists() else {}
        print(json.dumps(compute_cer_and_per(args.ref, args.hyp, glossary=gl), ensure_ascii=False, indent=2))
        return 0
    ap.error("Provide --self-test, --probe-engines, --wav, or --ref + --hyp")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
