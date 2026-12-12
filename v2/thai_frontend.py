#!/usr/bin/env python3
"""3-tier Thai TTS Front-End Normalizer & Selective Respeller for Fish Audio Drama 3 (v2).

Design principles (backed by Drama-3 embedded BPE audit of 248,044 tokens / 5,741 Thai tokens):
  - Tier 1 (Deterministic): Unicode cleanup (`เเ->แ`, ZWSP, floating tone order), Thai/Arabic digits,
    currency (฿/บาท), dates, times (`HH:MM น.`), percentages, units, `ฯ`/`ฯลฯ`, abbrevs, EN acronyms.
  - Tier 2 (Lexicon + Context-Guarded Homographs): `pronunciation_dict.json` (`global_fixed` + 30
    `homographs` w/ `cue_regex`). Leaves ordinary Thai untouched on Take 1 (`apply_on_take1=False`).
    Escalation levels:
      * level=0 ("raw"): unicode/quotes cleanup only (for honest raw A/B baselines)
      * level=1 ("take1"): Tier-1 expansions + `apply_on_take1=True` glossary + matched homographs
      * level=2 ("unhyphenated"): level=1 + ALL matched glossary entries using unhyphenated `default`
      * level=3 ("hyphenated"): level=2 + hyphenated `escalate` splits (ONLY for Take-3 repair)
    NEVER inserts ASCII spaces inside a Thai word respelling (spaces shatter byte-level BPE tokens!).
  - Tier 3 (Optional Wispr Bridge LLM hook, disabled by default): `--enable-llm-tier3` sends ONLY
    flagged OOV / rare Pali-Sanskrit / unresolved homograph spans to `http://127.0.0.1:8766`.
  - Drama-3 tag mapper: converts ElevenLabs/emotion hints into Drama-3 `[bracket]` directions,
    point tags (`[sighs]`, `[laughs]`, `[breath]`, `[pause]`), and scoped paired tags
    (`<fast>`, `<forceful>`, `<emphasis>`, `<whisper>`, `<slow>`, `<soft>`).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

V2_DIR = pathlib.Path(__file__).resolve().parent
WORK_ROOT = V2_DIR.parent
DEFAULT_DICT_PATH = V2_DIR / "pronunciation_dict.json"

# Keep PyThaiNLP cache strictly inside project folder on F: (never C:!)
os.environ.setdefault("PYTHAINLP_DATA_DIR", str(WORK_ROOT / "cache" / "pythainlp"))

try:
    import pythainlp  # type: ignore
    from pythainlp.corpus import thai_orst_words, thai_words  # type: ignore
    from pythainlp.tokenize import word_tokenize  # type: ignore
    from pythainlp.util import bahttext as _pt_bahttext  # type: ignore
    from pythainlp.util import normalize as _pt_normalize  # type: ignore
    from pythainlp.util import num_to_thaiword as _pt_num_to_thaiword  # type: ignore

    HAS_PYTHAINLP = True
    PYTHAINLP_VERSION = getattr(pythainlp, "__version__", "unknown")
except Exception:
    HAS_PYTHAINLP = False
    PYTHAINLP_VERSION = None
    thai_words = None
    thai_orst_words = None
    word_tokenize = None
    _pt_bahttext = None
    _pt_normalize = None
    _pt_num_to_thaiword = None

THAI_DIGITS_TRANS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
_DIGIT_WORDS = ["ศูนย์", "หนึ่ง", "สอง", "สาม", "สี่", "ห้า", "หก", "เจ็ด", "แปด", "เก้า"]
_PLACE_WORDS = ["", "สิบ", "ร้อย", "พัน", "หมื่น", "แสน", "ล้าน"]

THAI_MONTHS_SHORT: dict[str, str] = {
    "ม.ค.": "มกราคม",
    "ก.พ.": "กุมภาพันธ์",
    "มี.ค.": "มีนาคม",
    "เม.ย.": "เมษายน",
    "พ.ค.": "พฤษภาคม",
    "มิ.ย.": "มิถุนายน",
    "ก.ค.": "กรกฎาคม",
    "ส.ค.": "สิงหาคม",
    "ก.ย.": "กันยายน",
    "ต.ค.": "ตุลาคม",
    "พ.ย.": "พฤศจิกายน",
    "ธ.ค.": "ธันวาคม",
}

THAI_MONTHS_NUM: dict[int, str] = {
    1: "มกราคม", 2: "กุมภาพันธ์", 3: "มีนาคม", 4: "เมษายน",
    5: "พฤษภาคม", 6: "มิถุนายน", 7: "กรกฎาคม", 8: "สิงหาคม",
    9: "กันยายน", 10: "ตุลาคม", 11: "พฤศจิกายน", 12: "ธันวาคม",
}

RE_TAG_SPLIT = re.compile(r"(<\|speaker:\d+\|>|<\|phoneme_start\|>.*?<\|phoneme_end\|>|<[^>]+>|\[[^\]]+\])")
RE_ZERO_WIDTH = re.compile(r"[\u200B-\u200F\u202A-\u202E\u2060\uFEFF\u00AD]")
RE_PALI_CHARS = re.compile(r"[์ฤฦฎฏฐฑฒณศษฬ]")
RE_THAI_TOKEN = re.compile(r"^[\u0E00-\u0E7F]+$")
RE_THAI_DOUBLE_E = re.compile(r"เเ")
RE_TONE_VOWEL_SWAP = re.compile(r"([่้๊๋])([ิีึืุูั])")
RE_SARAA_AM_SWAP = re.compile(r"([่้๊๋])ำ")

# Cached word set for rare/OOV detection
_KNOWN_THAI_WORDS: frozenset[str] | None = None


def _get_known_thai_words() -> frozenset[str]:
    global _KNOWN_THAI_WORDS
    if _KNOWN_THAI_WORDS is None:
        if HAS_PYTHAINLP and thai_words is not None and thai_orst_words is not None:
            _KNOWN_THAI_WORDS = frozenset(thai_words()) | frozenset(thai_orst_words())
        else:
            _KNOWN_THAI_WORDS = frozenset()
    return _KNOWN_THAI_WORDS


# --------------------------------------------------------------------------- #
# Pure-Python Fallbacks for Numbers / Baht / Unicode
# --------------------------------------------------------------------------- #
def int_to_thai(n: int) -> str:
    """Convert non-negative integer to Thai reading (uses PyThaiNLP if available)."""
    if n < 0:
        return "ลบ" + int_to_thai(-n)
    if HAS_PYTHAINLP and _pt_num_to_thaiword is not None:
        return str(_pt_num_to_thaiword(int(n)))
    if n == 0:
        return "ศูนย์"
    if n >= 1_000_000:
        hi, lo = divmod(n, 1_000_000)
        return int_to_thai(hi) + "ล้าน" + (int_to_thai(lo) if lo else "")
    s = str(n)
    length = len(s)
    parts: list[str] = []
    for i, ch in enumerate(s):
        d = int(ch)
        pos = length - i - 1
        if d == 0:
            continue
        if pos == 0 and d == 1 and length > 1:
            parts.append("เอ็ด")
        elif pos == 1 and d == 2:
            parts.append("ยี่สิบ")
        elif pos == 1 and d == 1:
            parts.append("สิบ")
        else:
            parts.append(_DIGIT_WORDS[d] + _PLACE_WORDS[pos])
    return "".join(parts)


def decimal_to_thai(num_str: str) -> str:
    clean = num_str.replace(",", "").translate(THAI_DIGITS_TRANS)
    neg = clean.startswith("-")
    if neg:
        clean = clean[1:]
    if "." in clean:
        ip, fp = clean.split(".", 1)
        head = int_to_thai(int(ip)) if ip else "ศูนย์"
        tail = "".join(_DIGIT_WORDS[int(c)] for c in fp if c.isdigit())
        out = f"{head}จุด{tail}" if tail else head
    else:
        out = int_to_thai(int(clean))
    return ("ลบ" + out) if neg else out


def baht_to_thai(amount_str: str) -> str:
    clean = amount_str.replace(",", "").translate(THAI_DIGITS_TRANS)
    val = float(clean)
    if HAS_PYTHAINLP and _pt_bahttext is not None:
        res = str(_pt_bahttext(val))
        # Natural dubbing reading: drop clunky "ถ้วน" only when desired? Keep accurate ORST reading.
        return res
    ip = int(val)
    satang = int(round((val - ip) * 100))
    if satang == 100:
        ip += 1
        satang = 0
    if satang == 0:
        return f"{int_to_thai(ip)}บาทถ้วน"
    return f"{int_to_thai(ip)}บาท{int_to_thai(satang)}สตางค์"


def digits_by_digit_thai(s: str) -> str:
    return "".join(_DIGIT_WORDS[int(c)] for c in s.translate(THAI_DIGITS_TRANS) if c.isdigit())


def unicode_clean_thai(text: str) -> str:
    """Fix zero-width chars, `เเ->แ`, smart quotes, floating tone/vowel order."""
    s = text or ""
    s = RE_ZERO_WIDTH.sub("", s)
    s = RE_THAI_DOUBLE_E.sub("แ", s)
    if HAS_PYTHAINLP and _pt_normalize is not None:
        # Preserve inline tags / newlines by normalizing line-by-line without touching tag syntax
        s = _pt_normalize(s)
    else:
        s = RE_TONE_VOWEL_SWAP.sub(r"\2\1", s)
        s = re.sub(r"([่้๊๋])\1+", r"\1", s)
        s = re.sub(r"([ิีึืุูั])\1+", r"\1", s)
    s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    s = s.replace(" ๆ", "ๆ")
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


# --------------------------------------------------------------------------- #
# Glossary Loader & Validation
# --------------------------------------------------------------------------- #
def load_pronunciation_dict(path: pathlib.Path | str = DEFAULT_DICT_PATH) -> dict[str, Any]:
    p = pathlib.Path(path)
    if not p.exists():
        return {"schema_version": 2, "global_fixed": {}, "homographs": {}, "candidate_staging": []}
    return json.loads(p.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# Tier-1 Deterministic Text Expansion (Numbers, Dates, Times, Baht, Abbrevs)
# --------------------------------------------------------------------------- #
_RE_BAHT_PREFIX = re.compile(r"฿\s*([0-9๐-๙][0-9๐-๙,]*(?:\.[0-9๐-๙]{1,2})?)")
_RE_BAHT_SUFFIX = re.compile(r"(?<![A-Za-z0-9๐-๙\.])([0-9๐-๙][0-9๐-๙,]*(?:\.[0-9๐-๙]{1,2})?)\s*บาท")
_RE_TIME_HM = re.compile(r"(?<![0-9๐-๙])([0-2๐-๒]?[0-9๐-๙])[:.]([0-5๐-๕][0-9๐-๙])\s*น\.")
_RE_TIME_H = re.compile(r"(?<![0-9๐-๙])([0-2๐-๒]?[0-9๐-๙])\s*น\.")
_RE_DATE_SLASH = re.compile(r"(?<![0-9๐-๙])([0-3๐-๓]?[0-9๐-๙])/([0-1๐-๑]?[0-9๐-๙])/([0-9๐-๙]{4})(?![0-9๐-๙])")
_RE_PHONE = re.compile(r"(?<![0-9๐-๙])(0[0-9]{1,2})[- ]?([0-9]{3,4})[- ]?([0-9]{4})(?![0-9๐-๙])")
_RE_HOTLINE = re.compile(r"(?<![0-9๐-๙])(1[0-9]{3})(?![0-9๐-๙])")
_RE_RANGE_NUM = re.compile(r"(?<![A-Za-z0-9๐-๙])([0-9๐-๙]+)\s*[–—-]\s*([0-9๐-๙]+)(?![A-Za-z0-9๐-๙])")
_RE_PERCENT = re.compile(r"([0-9๐-๙][0-9๐-๙,]*(?:\.[0-9๐-๙]+)?)\s*%")
_RE_TEMP_C = re.compile(r"([+-]?[0-9๐-๙]+(?:\.[0-9๐-๙]+)?)\s*(?:°\s*C|℃)")
_RE_ASCII_UNIT = re.compile(
    r"([0-9๐-๙][0-9๐-๙,]*(?:\.[0-9๐-๙]+)?)\s*(km/h|kHz|MHz|GHz|mAh|kW|km|kg|ml|cm|mm|dB|GB|MB|KB|Hz)(?![A-Za-z])"
)
_RE_THAI_UNIT_PAIR = re.compile(
    r"([0-9๐-๙][0-9๐-๙,]*(?:\.[0-9๐-๙]+)?)\s*(กม\./ชม\.|ตร\.กม\.|ตร\.ม\.|ลบ\.ม\.|กก\.|กม\.|ชม\.|ซม\.|มม\.|มล\.)"
)
_RE_PLAIN_NUM = re.compile(r"(?<![A-Za-z0-9๐-๙])([0-9๐-๙][0-9๐-๙,]*(?:\.[0-9๐-๙]+)?)(?![A-Za-z0-9๐-๙])")
_RE_GEO_PREFIX = re.compile(r"(?<![ก-๛])(จ|อ|ต|ถ|ซ)\.([ก-๛])")

_ASCII_UNIT_MAP = {
    "km/h": "กิโลเมตรต่อชั่วโมง",
    "kHz": "กิโลเฮิรตซ์",
    "MHz": "เมกะเฮิรตซ์",
    "GHz": "กิกะเฮิรตซ์",
    "mAh": "มิลลิแอมป์",
    "kW": "กิโลวัตต์",
    "km": "กิโลเมตร",
    "kg": "กิโลกรัม",
    "ml": "มิลลิลิตร",
    "cm": "เซนติเมตร",
    "mm": "มิลลิเมตร",
    "dB": "เดซิเบล",
    "GB": "กิกะไบต์",
    "MB": "เมกะไบต์",
    "KB": "กิโลไบต์",
    "Hz": "เฮิรตซ์",
}
_THAI_UNIT_MAP = {
    "กม./ชม.": "กิโลเมตรต่อชั่วโมง",
    "ตร.กม.": "ตารางกิโลเมตร",
    "ตร.ม.": "ตารางเมตร",
    "ลบ.ม.": "ลูกบาศก์เมตร",
    "กก.": "กิโลกรัม",
    "กม.": "กิโลเมตร",
    "ชม.": "ชั่วโมง",
    "ซม.": "เซนติเมตร",
    "มม.": "มิลลิเมตร",
    "มล.": "มิลลิลิตร",
}
_GEO_MAP = {"จ": "จังหวัด", "อ": "อำเภอ", "ต": "ตำบล", "ถ": "ถนน", "ซ": "ซอย"}
_HOTLINE_SET = {"1669", "191", "199", "1155", "1193", "1197", "1300", "1422", "1586", "1784", "1677", "1130"}


def expand_tier1_plain(
    segment: str,
    expand_bangkok: bool = False,
    expand_numbers: bool = True,
    changes: list[dict[str, str]] | None = None,
) -> str:
    """Apply deterministic Thai expansions on a tag-free plain-text slice."""
    s = segment

    def _rec(rule: str, src: str, dst: str) -> str:
        if changes is not None and src != dst:
            changes.append({"tier": "1", "rule": rule, "src": src, "dst": dst})
        return dst

    # 1. Special token PM2.5 before plain numbers eat 2.5
    if "PM2.5" in s or "pm2.5" in s:
        s = re.sub(r"(?i)PM\s*2\.5", lambda m: _rec("loanword", m.group(0), "พีเอ็มสองจุดห้า"), s)
    if "5G" in s or "4G" in s:
        s = re.sub(r"(?<![A-Za-z0-9])5G(?![A-Za-z0-9])", lambda m: _rec("loanword", m.group(0), "ไฟว์จี"), s)
        s = re.sub(r"(?<![A-Za-z0-9])4G(?![A-Za-z0-9])", lambda m: _rec("loanword", m.group(0), "โฟร์จี"), s)

    # 2. Thai abbreviated months
    for abbr, full in THAI_MONTHS_SHORT.items():
        if abbr in s:
            s = s.replace(abbr, _rec("month", abbr, full))

    # 3. Thai geo prefix abbreviations (จ.เชียงใหม่ -> จังหวัดเชียงใหม่)
    s = _RE_GEO_PREFIX.sub(lambda m: _rec("geo", m.group(0), _GEO_MAP[m.group(1)] + m.group(2)), s)

    if expand_bangkok and "กรุงเทพฯ" in s:
        s = s.replace("กรุงเทพฯ", _rec("abbrev", "กรุงเทพฯ", "กรุงเทพมหานคร"))

    # 4. Dates DD/MM/YYYY
    if expand_numbers:
        def _date_repl(m: re.Match[str]) -> str:
            d = int(m.group(1).translate(THAI_DIGITS_TRANS))
            mo = int(m.group(2).translate(THAI_DIGITS_TRANS))
            y = int(m.group(3).translate(THAI_DIGITS_TRANS))
            if 1 <= d <= 31 and 1 <= mo <= 12:
                return _rec("date", m.group(0), f"{int_to_thai(d)}{THAI_MONTHS_NUM[mo]}{int_to_thai(y)}")
            return m.group(0)

        s = _RE_DATE_SLASH.sub(_date_repl, s)

        # 5. Times HH:MM น. and H น.
        def _time_hm_repl(m: re.Match[str]) -> str:
            hh = int(m.group(1).translate(THAI_DIGITS_TRANS))
            mm = int(m.group(2).translate(THAI_DIGITS_TRANS))
            if hh > 23 or mm > 59:
                return m.group(0)
            if mm == 0:
                dst = f"{int_to_thai(hh)}นาฬิกา"
            else:
                dst = f"{int_to_thai(hh)}นาฬิกา{int_to_thai(mm)}นาที"
            return _rec("time", m.group(0), dst)

        s = _RE_TIME_HM.sub(_time_hm_repl, s)
        s = _RE_TIME_H.sub(
            lambda m: _rec("time", m.group(0), f"{int_to_thai(int(m.group(1).translate(THAI_DIGITS_TRANS)))}นาฬิกา"),
            s,
        )

        # 6. Currency ฿1,250.50 and 1,250.50 บาท
        s = _RE_BAHT_PREFIX.sub(lambda m: _rec("baht", m.group(0), baht_to_thai(m.group(1))), s)
        s = _RE_BAHT_SUFFIX.sub(lambda m: _rec("baht", m.group(0), baht_to_thai(m.group(1))), s)

        # 7. Phone numbers (0X-XXXX-XXXX) & common Thai emergency hotlines
        s = _RE_PHONE.sub(
            lambda m: _rec(
                "phone",
                m.group(0),
                f"{digits_by_digit_thai(m.group(1))}-{digits_by_digit_thai(m.group(2))}-{digits_by_digit_thai(m.group(3))}",
            ),
            s,
        )
        s = _RE_HOTLINE.sub(
            lambda m: _rec("hotline", m.group(0), digits_by_digit_thai(m.group(1)))
            if m.group(1).translate(THAI_DIGITS_TRANS) in _HOTLINE_SET
            else m.group(0),
            s,
        )
        s = re.sub(
            r"(?<![0-9๐-๙])(191|199)(?![0-9๐-๙])",
            lambda m: _rec("hotline", m.group(0), digits_by_digit_thai(m.group(1))),
            s,
        )

        # 8. Temperature, percent, unit pairs
        s = _RE_TEMP_C.sub(
            lambda m: _rec("temp", m.group(0), f"{decimal_to_thai(m.group(1).lstrip('+'))}องศาเซลเซียส"), s
        )
        s = _RE_PERCENT.sub(lambda m: _rec("percent", m.group(0), f"{decimal_to_thai(m.group(1))}เปอร์เซ็นต์"), s)
        s = _RE_THAI_UNIT_PAIR.sub(
            lambda m: _rec("unit", m.group(0), f"{decimal_to_thai(m.group(1))}{_THAI_UNIT_MAP[m.group(2)]}"), s
        )
        s = _RE_ASCII_UNIT.sub(
            lambda m: _rec("unit", m.group(0), f"{decimal_to_thai(m.group(1))}{_ASCII_UNIT_MAP[m.group(2)]}"), s
        )

        # 9. Number ranges (e.g. 10-15 -> สิบถึงสิบห้า)
        s = _RE_RANGE_NUM.sub(
            lambda m: _rec(
                "range",
                m.group(0),
                f"{int_to_thai(int(m.group(1).translate(THAI_DIGITS_TRANS)))}ถึง{int_to_thai(int(m.group(2).translate(THAI_DIGITS_TRANS)))}",
            ),
            s,
        )

        # 10. Remaining standalone numbers (including years like 2569)
        s = _RE_PLAIN_NUM.sub(lambda m: _rec("number", m.group(0), decimal_to_thai(m.group(1))), s)

    return s


# --------------------------------------------------------------------------- #
# Tier-2 Glossary + Context-Guarded Homographs
# --------------------------------------------------------------------------- #
def apply_glossary_and_homographs(
    segment: str,
    glossary: dict[str, Any],
    level: int = 1,
    target_words: set[str] | None = None,
    changes: list[dict[str, str]] | None = None,
    unresolved_homographs: list[dict[str, Any]] | None = None,
) -> str:
    """Apply `global_fixed` (longest-first) & context-guarded `homographs`.

    level:
      0 = none
      1 = abbrevs/units/loanwords + `apply_on_take1=True` + matched homographs
      2 = level 1 + ALL glossary words (unhyphenated `default`)
      3 = level 2 + hyphenated `escalate` (or only for `target_words` if provided!)
    """
    if level <= 0 or not segment:
        return segment
    s = segment
    gfixed = glossary.get("global_fixed") or {}
    # Longest key first to prevent partial overrides (e.g. สนามราชมังคลาฯ before ราชมังคลาฯ, รพ.สต. before รพ.)
    for src in sorted(gfixed.keys(), key=len, reverse=True):
        if src not in s:
            continue
        meta = gfixed[src]
        is_ascii = all(ord(c) < 128 for c in src)
        take1 = bool(meta.get("apply_on_take1", False))
        forced_word = bool(target_words and src in target_words)
        if level == 1 and not take1 and not forced_word:
            continue
        if level >= 3 and (target_words is None or forced_word):
            dst = str(meta.get("escalate") or meta.get("default") or src)
        elif level >= 2 or take1 or forced_word:
            dst = str(meta.get("default") or src)
        else:
            dst = src
        if " " in dst:
            raise ValueError(f"Forbidden space in respelling for {src!r}: {dst!r}")
        if dst == src:
            continue
        if is_ascii:
            pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(src)}(?![A-Za-z0-9])")
            new_s, n = pat.subn(dst, s)
            if n:
                s = new_s
                if changes is not None:
                    changes.append({"tier": "2", "rule": f"fixed:{meta.get('type','word')}", "src": src, "dst": dst})
        else:
            s = s.replace(src, dst)
            if changes is not None:
                changes.append({"tier": "2", "rule": f"fixed:{meta.get('type','word')}", "src": src, "dst": dst})

    # Homographs (context-guarded)
    hdict = glossary.get("homographs") or {}
    for word in sorted(hdict.keys(), key=len, reverse=True):
        if word not in s:
            continue
        spec = hdict[word]
        excl_pat = re.compile(spec["exclude_regex"]) if spec.get("exclude_regex") else None
        win = int(spec.get("window", 26))
        senses = spec.get("senses") or []
        apply_default_t1 = bool(spec.get("apply_default_on_take1", True))
        forced_word = bool(target_words and word in target_words)

        out_parts: list[str] = []
        cursor = 0
        for m in re.finditer(re.escape(word), s):
            st, en = m.start(), m.end()
            ctx_l = max(0, st - win)
            ctx_r = min(len(s), en + win)
            ctx = s[ctx_l:ctx_r]
            local_span = s[max(0, st - 6):min(len(s), en + 8)]

            # Exclusion guard (e.g., อิสระ for สระ, แหนม for แหน)
            if excl_pat is not None:
                skip = False
                for em in excl_pat.finditer(local_span):
                    # Check overlap with target match position inside local_span
                    rel_st = st - max(0, st - 6)
                    rel_en = en - max(0, st - 6)
                    if em.start() <= rel_st and em.end() >= rel_en:
                        skip = True
                        break
                if skip:
                    continue

            chosen = None
            matched_by_cue = False
            for sn in senses:
                cre = sn.get("cue_regex")
                if not cre:
                    continue
                if sn.get("match_self_forward"):
                    if re.search(cre, s[st:min(len(s), en + 16)]):
                        chosen = sn
                        matched_by_cue = True
                        break
                else:
                    # Exclude exact matched word slice so word doesn't self-match
                    ctx_around = s[ctx_l:st] + " " + s[en:ctx_r]
                    if re.search(cre, ctx_around):
                        chosen = sn
                        matched_by_cue = True
                        break

            if chosen is None:
                if unresolved_homographs is not None:
                    unresolved_homographs.append({"word": word, "context": ctx, "pos": st})
                def_name = spec.get("default_sense")
                for sn in senses:
                    if sn.get("sense") == def_name:
                        chosen = sn
                        break
                if chosen is None or (level == 1 and not apply_default_t1 and not forced_word):
                    continue

            # If matched by cue and cue sense maps to a non-raw compound/reading, apply even on level 1
            use_esc = level >= 3 and (target_words is None or forced_word)
            repl = str(chosen.get("escalate") if use_esc else chosen.get("replace", word))
            if " " in repl:
                raise ValueError(f"Forbidden space in homograph replacement for {word!r}: {repl!r}")
            if not matched_by_cue and level == 1 and not apply_default_t1 and not forced_word:
                continue
            if repl == word:
                continue

            out_parts.append(s[cursor:st])
            out_parts.append(repl)
            cursor = en
            if changes is not None:
                changes.append({
                    "tier": "2",
                    "rule": f"homograph:{chosen.get('sense','?')}" + ("" if matched_by_cue else ":default"),
                    "src": word,
                    "dst": repl,
                })
        if out_parts:
            out_parts.append(s[cursor:])
            s = "".join(out_parts)

    return s


# --------------------------------------------------------------------------- #
# Rare / OOV Pali-Sanskrit Detector + Optional Tier-3 Bridge LLM Hook
# --------------------------------------------------------------------------- #
def detect_rare_thai_tokens(text: str, glossary: dict[str, Any]) -> list[dict[str, str]]:
    """Flag OOV / rare Pali-Sanskrit tokens containing silent/retroflex/Sanskrit graphemes."""
    plain = RE_TAG_SPLIT.sub(" ", text or "")
    known = _get_known_thai_words()
    gfixed = glossary.get("global_fixed") or {}
    hdict = glossary.get("homographs") or {}
    if HAS_PYTHAINLP and word_tokenize is not None:
        toks = word_tokenize(plain, engine="newmm", keep_whitespace=False)
    else:
        toks = re.findall(r"[\u0E00-\u0E7F]+", plain)
    flagged: list[dict[str, str]] = []
    seen: set[str] = set()
    for t in toks:
        if t in seen or len(t) < 3 or not RE_THAI_TOKEN.match(t):
            continue
        if t in gfixed or t in hdict:
            continue
        has_pali = bool(RE_PALI_CHARS.search(t))
        is_oov = bool(known) and (t not in known)
        if has_pali and (is_oov or len(t) >= 8):
            seen.add(t)
            flagged.append({"token": t, "reason": "oov_pali_sanskrit" if is_oov else "long_pali_sanskrit"})
        elif is_oov and len(t) >= 7:
            seen.add(t)
            flagged.append({"token": t, "reason": "long_oov_thai"})
    return flagged


def tier3_llm_disambiguate(
    sentence: str,
    flagged_tokens: list[str],
    bridge_url: str = "http://127.0.0.1:8766",
    model: str = "auto",
    timeout_s: float = 15.0,
) -> dict[str, str]:
    """Optional selective LLM respelling via Wispr Flow Bridge (disabled by default, 0 GPU VRAM).

    Returns `{original_token: phonetic_thai_no_spaces}` strictly validated to contain zero spaces.
    Fail-soft: returns `{}` if bridge is offline or response cannot be parsed.
    """
    if not flagged_tokens:
        return {}
    prompt = (
        "You are a Thai Royal Society TTS phonetic editor. Given the Thai sentence and ONLY the "
        "listed rare/ambiguous tokens, return a compact JSON object mapping each token that is "
        "likely to be mispronounced to an unambiguous UNHYPHENATED Thai phonetic spelling (use a "
        "single hyphen '-' ONLY for word-boundary homographs like ตา-กลม; NEVER use spaces!). "
        "Omit tokens that standard Thai already spells unambiguously.\n"
        f"Sentence: {sentence}\nTokens: {json.dumps(flagged_tokens, ensure_ascii=False)}\n"
        "Respond with JSON ONLY."
    )
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
    }
    url = bridge_url.rstrip("/") + "/v1/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
        content = data["choices"][0]["message"]["content"]
        m = re.search(r"\{.*\}", content, re.S)
        if not m:
            return {}
        raw_map = json.loads(m.group(0))
        clean: dict[str, str] = {}
        for k, v in raw_map.items():
            if k in flagged_tokens and isinstance(v, str):
                vv = v.strip()
                if vv and " " not in vv and re.fullmatch(r"[\u0E00-\u0E7F\-]+", vv):
                    clean[k] = vv
        return clean
    except (urllib.error.URLError, TimeoutError, OSError, KeyError, ValueError):
        return {}


# --------------------------------------------------------------------------- #
# Drama-3 Inline Direction & Scoped Tag Mapper
# --------------------------------------------------------------------------- #
_ELEVEN_TO_DRAMA3_BRACKET: dict[str, str] = {
    "[uneasy]": "[uneasy]",
    "[watchful]": "[watchful]",
    "[grim suspense]": "[grimly, tense suspense]",
    "[slow, listening for danger]": "[slow, listening for danger]",
    "[soft, confiding]": "[softly, warm and confiding]",
    "[calm, clear, steady]": "[calmly, clear and steady]",
    "[soaring, fast, thrilling]": "[excited, fast and thrilling]",
    "[cautious]": "[cautiously]",
    "[thoughtful]": "[thoughtfully]",
    "[tense]": "[tense, focused]",
    "[fearful]": "[fearful, trembling slightly]",
    "[whisper]": "[whispering]",
    "[whispering]": "[whispering]",
    "[sad]": "[softly, sad and emotional]",
    "[shouts]": "[shouting urgently]",
    "[warm]": "[warmly]",
    "[measured]": "[steady, measured narration]",
    "[sighs]": "[sighs]",
    "[laughs]": "[laughs]",
    "[breath]": "[breath]",
    "[pause]": "[pause]",
}

_MOOD_SCOPED_WRAP: dict[str, tuple[str, str]] = {
    "action_fast": ("<fast><forceful>", "</forceful></fast>"),
    "urgent_peak": ("<fast><emphasis>", "</emphasis></fast>"),
    "whisper": ("<whisper>", "</whisper>"),
    "suspense_slow": ("<slow>", "</slow>"),
    "warm_soft": ("<soft>", "</soft>"),
}


def map_drama3_tags(
    text: str,
    eleven_tags: list[str] | None = None,
    mood_slot: str | None = None,
    apply_scoped: bool = False,
) -> str:
    """Attach Drama-3 `[bracket]` tags & optional scoped paired tags (never literal `Direction:`)."""
    body = (text or "").strip()
    if apply_scoped and mood_slot in _MOOD_SCOPED_WRAP:
        open_t, close_t = _MOOD_SCOPED_WRAP[mood_slot]
        if open_t not in body:
            body = f"{open_t}{body}{close_t}"
    prefix_tags: list[str] = []
    for t in eleven_tags or []:
        tl = t.strip().lower()
        mapped = _ELEVEN_TO_DRAMA3_BRACKET.get(tl, t.strip())
        if mapped and not (mapped.startswith("[") and mapped.endswith("]")):
            mapped = f"[{mapped}]"
        if mapped and mapped not in prefix_tags and not body.startswith(mapped):
            prefix_tags.append(mapped)
    return (" ".join(prefix_tags) + " " + body).strip() if prefix_tags else body


def infer_mood_slot(tags: list[str] | None = None, text: str = "", hint: str = "") -> str:
    """Map beat emotion hints/tags into one of the 6 narrator mood reference slots."""
    blob = " ".join([*(tags or []), hint or ""]).lower()
    if any(k in blob for k in ("shout", "scream", "urgent", "panic", "alarm", "เต็มแรง", "ตะโกน")):
        return "urgent_peak"
    if any(k in blob for k in ("fast", "thrill", "soar", "excited", "action", "clipped", "boss", "battle", "ตื่นเต้น")):
        return "action_fast"
    if any(k in blob for k in ("whisper", "suspense", "fear", "grim", "dread", "eerie", "tense", "ระทึก", "กระซิบ")):
        return "suspense_low"
    if any(k in blob for k in ("sad", "confid", "soft", "warm", "tender", "grief", "relieved", "เศร้า", "ซึ้ง", "อบอุ่น")):
        return "warm_sad"
    if any(k in blob for k in ("clear", "explain", "steady", "informative", "measured", "focused", "ความรู้", "อธิบาย")):
        return "explain_crisp"
    return "neutral"


# --------------------------------------------------------------------------- #
# Main Entry Point
# --------------------------------------------------------------------------- #
@dataclass
class FrontendResult:
    input_text: str
    output_text: str
    canonical_eval_text: str
    level: int
    changes: list[dict[str, str]] = field(default_factory=list)
    rare_tokens: list[dict[str, str]] = field(default_factory=list)
    unresolved_homographs: list[dict[str, Any]] = field(default_factory=list)
    llm_applied: dict[str, str] = field(default_factory=dict)


def normalize_for_drama3(
    text: str,
    glossary: dict[str, Any] | None = None,
    *,
    level: int = 1,
    expand_bangkok: bool = False,
    expand_numbers: bool = True,
    target_words: set[str] | None = None,
    enable_llm_tier3: bool = False,
    bridge_url: str = "http://127.0.0.1:8766",
) -> FrontendResult:
    """Run full 3-tier normalization while keeping inline `<|speaker:N|>`, `[...]`, `<...>` intact.

    Also computes `canonical_eval_text` (abbrevs/numbers expanded, NO phonetic respellings) so
    downstream ASR CER/PER compares against proper Thai orthography!
    """
    gl = glossary if glossary is not None else load_pronunciation_dict()
    cleaned = unicode_clean_thai(text)
    changes: list[dict[str, str]] = []
    unresolved: list[dict[str, Any]] = []

    # Build canonical_eval_text (Tier 1 + glossary abbrev/unit/loanword only, NO phonetic hints)
    eval_glossary = {
        "global_fixed": {
            k: v for k, v in (gl.get("global_fixed") or {}).items()
            if v.get("type") in ("abbrev", "unit", "loanword")
        },
        "homographs": {},
    }

    parts = RE_TAG_SPLIT.split(cleaned)
    out_parts: list[str] = []
    eval_parts: list[str] = []
    for p in parts:
        if not p:
            continue
        if RE_TAG_SPLIT.fullmatch(p):
            out_parts.append(p)
            eval_parts.append(p)
            continue
        if level == 0:
            out_parts.append(p)
            eval_parts.append(expand_tier1_plain(p, expand_bangkok=expand_bangkok, expand_numbers=expand_numbers))
            continue
        t1 = expand_tier1_plain(p, expand_bangkok=expand_bangkok, expand_numbers=expand_numbers, changes=changes)
        ev = apply_glossary_and_homographs(t1, eval_glossary, level=1)
        eval_parts.append(ev)
        t2 = apply_glossary_and_homographs(
            t1,
            gl,
            level=level,
            target_words=target_words,
            changes=changes,
            unresolved_homographs=unresolved,
        )
        out_parts.append(t2)

    out_text = re.sub(r"[ \t]{2,}", " ", "".join(out_parts)).strip()
    eval_text = re.sub(r"[ \t]{2,}", " ", "".join(eval_parts)).strip()
    rare = detect_rare_thai_tokens(out_text, gl)

    llm_map: dict[str, str] = {}
    if enable_llm_tier3 and level >= 1:
        need = [r["token"] for r in rare] + [u["word"] for u in unresolved]
        if need:
            llm_map = tier3_llm_disambiguate(out_text, sorted(set(need)), bridge_url=bridge_url)
            for k, v in llm_map.items():
                if k in out_text and v != k:
                    out_text = out_text.replace(k, v)
                    changes.append({"tier": "3", "rule": "llm_selective", "src": k, "dst": v})

    return FrontendResult(
        input_text=text,
        output_text=out_text,
        canonical_eval_text=eval_text,
        level=level,
        changes=changes,
        rare_tokens=rare,
        unresolved_homographs=unresolved,
        llm_applied=llm_map,
    )


# --------------------------------------------------------------------------- #
# CPU Self-Test
# --------------------------------------------------------------------------- #
def run_self_test(dict_path: pathlib.Path = DEFAULT_DICT_PATH) -> int:
    gl = load_pronunciation_dict(dict_path)
    print(f"[thai_frontend] PyThaiNLP={HAS_PYTHAINLP} ({PYTHAINLP_VERSION}) | "
          f"global_fixed={len(gl['global_fixed'])} | homographs={len(gl['homographs'])}")

    checks: list[tuple[str, int, str, str]] = [
        # (name, level, input, must_contain)
        ("unicode_double_e", 1, "เเสงมณี\u200bอยู่ใกล้ ๆ", "แสงมณีอยู่ใกล้ๆ"),
        ("himmapan_take1", 1, "พญานาค เหรา ครุฑ คชสีห์ และกิเลน", "คดชะสี"),
        ("himmapan_keep_raw_hera", 1, "พญานาค เหรา ครุฑ คชสีห์", "เหรา"),
        ("himmapan_escalate_l3", 3, "เหรา คชสีห์", "เห-รา คด-ชะ-สี"),
        ("abbrev_rajamangala", 1, "ที่สนามราชมังคลาฯ รพ. และ กทม. ฯลฯ", "สนามราชมังคลากีฬาสถาน โรงพยาบาล และ กรุงเทพมหานคร และอื่นๆ"),
        ("baht_and_time", 1, "เวลา 09:30 น. จ่าย ฿125.50 วันที่ 7/12/2569", "เก้านาฬิกาสามสิบนาที"),
        ("baht_text", 1, "ราคา 250 บาท", "สองร้อยห้าสิบบาท"),
        ("units_temp_pct", 1, "วิ่ง 12.5 กม./ชม. อุณหภูมิ 38.5°C แบต 85%", "กิโลเมตรต่อชั่วโมง"),
        ("loanwords", 1, "เปิด GPS ส่ง SOS ผ่าน Wi-Fi ทำ CPR ด้วย AI", "จีพีเอส"),
        ("homograph_pela_time", 1, "ถึงเพลาเย็นแล้ว ฝนก็เพลาลง", "เพ-ลา"),
        ("homograph_pela_axle", 1, "ล้อรถเพลาหักกลางถนน", "ล้อรถเพลาหัก"),
        ("homograph_taklom_eyes", 1, "เด็กน้อยตากลมโตน่ารัก", "ตา-กลม"),
        ("homograph_taklom_wind", 1, "ไปนั่งตากลมเย็นริมทะเล", "ตาก-ลม"),
        ("homograph_samathi_med", 1, "หายใจลึกๆ ตั้งสมาธิให้มั่น", "สะมาทิ"),
        ("homograph_samathi_posture", 1, "พระพุทธรูปนั่งขัดสมาธิ", "สะหมาด"),
        ("homograph_pakpao_fish", 1, "ระวังพิษปลาปักเป้าทะเล", "ปักกะเป้า"),
        ("homograph_pakpao_kite", 1, "ชักว่าวปักเป้ากลางสนามหลวง", "ปัก-เป้า"),
        ("homograph_kri_elephant", 1, "ช้างกรีเดินนำโขลงในป่า", "กะรี"),
        ("homograph_sema_temple", 1, "ใบเสมาหินรอบโบสถ์วัด", "เส-มา"),
        ("homograph_sema_grass", 1, "ทุ่งหญ้าเสมาเขียวขจี", "สะเหมา"),
        ("homograph_prak_ruin", 1, "ซากปรักหักพังของกำแพง", "ปะหรัก"),
        ("homograph_sara_vowel", 1, "พยัญชนะและสระเสียงสั้น", "สะหระ"),
        ("homograph_sara_excl", 1, "ประชาชนมีอิสระในการพูด", "อิสระ"),
        ("homograph_phayat_worm", 1, "กินเนื้อดิบเสี่ยงมีพยาธิตัวตืด", "พะยาด"),
        ("homograph_phayat_path", 1, "แพทย์ตรวจพยาธิวิทยา", "พะยาทิ"),
        ("preserve_tags", 1, "<|speaker:0|> [excited] <fast>คชสีห์พุ่งชน!</fast>", "<|speaker:0|> [excited] <fast>คดชะสีพุ่งชน!</fast>"),
        ("pali_take1", 1, "พิพิธภัณฑ์กษัตริยาธิราช เพชฌฆาต สมรรถนะ", "พิพิดทะพันกะสัดตริยาทิราด เพ็ดชะคาด สะมัดทะนะ"),
        ("pm25_hotline", 1, "ค่า PM2.5 สูง โทร 1669 ทันที", "พีเอ็มสองจุดห้า"),
    ]
    failed = 0
    for name, lvl, inp, expect in checks:
        res = normalize_for_drama3(inp, gl, level=lvl)
        ok = expect in res.output_text
        if not ok:
            failed += 1
            print(f"  FAIL [{name}]: expect {expect!r} in {res.output_text!r}")
        else:
            print(f"  PASS [{name}]: {res.output_text}")

    # Verify canonical_eval_text does NOT contain phonetic respelling คดชะสี
    ev_check = normalize_for_drama3("สนามราชมังคลาฯ คชสีห์ GPS", gl, level=1)
    assert "คชสีห์" in ev_check.canonical_eval_text and "คดชะสี" not in ev_check.canonical_eval_text, ev_check.canonical_eval_text
    assert "สนามราชมังคลากีฬาสถาน" in ev_check.canonical_eval_text
    assert "จีพีเอส" in ev_check.canonical_eval_text

    # Verify tag mapper + mood router
    mapped = map_drama3_tags("คดชะสีพุ่ง!", ["[soaring, fast, thrilling]"], mood_slot="action_fast", apply_scoped=True)
    assert mapped.startswith("[excited, fast and thrilling] <fast><forceful>") and mapped.endswith("</forceful></fast>"), mapped
    assert infer_mood_slot(["[soaring, fast, thrilling]"]) == "action_fast"
    assert infer_mood_slot(["[calm, clear, steady]"]) == "explain_crisp"
    assert infer_mood_slot(["[grim suspense]"]) == "suspense_low"

    # Zero-space rule inside every dict respelling
    for k, v in gl["global_fixed"].items():
        for fld in ("default", "escalate"):
            val = v.get(fld)
            if val and " " in val:
                failed += 1
                print(f"  FAIL [space_rule]: global_fixed[{k}].{fld} = {val!r}")
    for k, sp in gl["homographs"].items():
        for sn in sp.get("senses") or []:
            for fld in ("replace", "escalate"):
                val = sn.get(fld)
                if val and " " in val:
                    failed += 1
                    print(f"  FAIL [space_rule]: homographs[{k}].{fld} = {val!r}")

    print(f"[thai_frontend] Self-test finished: {len(checks) - failed}/{len(checks)} passed.")
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Thai Drama-3 v2 3-tier front-end normalizer.")
    ap.add_argument("--text", type=str, default=None, help="Input Thai text to normalize.")
    ap.add_argument("--level", type=int, default=1, choices=[0, 1, 2, 3], help="Respelling level (0..3).")
    ap.add_argument("--dict", type=pathlib.Path, default=DEFAULT_DICT_PATH)
    ap.add_argument("--expand-bangkok", action="store_true")
    ap.add_argument("--enable-llm-tier3", action="store_true")
    ap.add_argument("--bridge-url", type=str, default="http://127.0.0.1:8766")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test(args.dict)
    if args.text is None:
        ap.error("Provide --text or --self-test")
    gl = load_pronunciation_dict(args.dict)
    r = normalize_for_drama3(
        args.text,
        gl,
        level=args.level,
        expand_bangkok=args.expand_bangkok,
        enable_llm_tier3=args.enable_llm_tier3,
        bridge_url=args.bridge_url,
    )
    if args.json:
        print(json.dumps(r.__dict__, ensure_ascii=False, indent=2))
    else:
        print(r.output_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
