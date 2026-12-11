# -*- coding: utf-8 -*-
"""
Robust JSON retriever for EWS alerts (Arabic-friendly, schema autodetect + text-based place fallback).
- Normalizes Arabic (strip tashkeel, unify letters, lowercase)
- City/region aliases + fuzzy matching
- Ranking = text similarity + recency + severity boost
- Fallback ladder: city+region → city → region → kingdom
- NEW:
  * Deep flattens nested dicts (location/place/area/admin/attributes/properties/data/info[0]…)
  * Regex-based key finder for EN + AR variants
  * Falls back to extracting city/region names from the alert text itself
"""
# shim so legacy imports 'import retrieval_json' keep working
from scripts.retrieval_json import *

from __future__ import annotations
import json, re
from datetime import datetime, timezone
from typing import List, Dict, Tuple, Optional, Iterable, Any
from dateutil import parser as dtparse
from rapidfuzz import fuzz

# ---------- Arabic normalization ----------
ARABIC_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652]")

def ar_norm(s: Optional[str]) -> str:
    if not s: return ""
    s = ARABIC_DIACRITICS.sub("", s)
    s = (s.replace("أ","ا").replace("إ","ا").replace("آ","ا")
           .replace("ى","ي").replace("ة","ه"))
    s = re.sub(r"\s+", " ", s.strip()).lower()
    return s

# ---------- Saudi cities & regions (for text-based fallback) ----------
SA_CITIES_AR = [
    "مكة", "الرياض", "جدة", "الدمام", "الطائف", "المدينة المنورة",
    "ينبع", "الخبر", "الجبيل", "بيشة", "تبوك", "حائل", "نجران",
    "أبها", "خميس مشيط", "جيزان", "عرعر", "الباحة", "سكاكا", "بريدة", "القصيم"
]
SA_REGIONS_AR = [
    "مكة المكرمة","الرياض","المنطقة الشرقية","المدينة المنورة","عسير",
    "جازان","تبوك","حائل","نجران","القصيم","الجوف","الباحة","الحدود الشمالية"
]

# ---------- Aliases for matching (keep simple & safe) ----------
ALIASES: Dict[str, List[str]] = {
    "مكه": ["مكة","مكّه","mecca","makkah"],
    "الرياض": ["riyadh","ar riyad","al riyadh"],
    "جده": ["جدة","jeddah"],
    "الدمام": ["dammam"],
    "الطائف": ["taif","الطايف"],
    "المدينة": ["المدينة المنورة","madinah","al madinah"],
    "مكه المكرمه": ["منطقة مكة","makkah region","mecca region"],
    "الشرقيه": ["المنطقة الشرقية","eastern province"],
}

def all_alias_norms(term: str) -> List[str]:
    base = ar_norm(term)
    out = {base}
    for k, vals in ALIASES.items():
        pivot = ar_norm(k)
        if base == pivot or base in map(ar_norm, vals):
            out.add(pivot)
            out.update(ar_norm(v) for v in vals)
    return list(out)

def matches_place(value: str, wanted: Optional[str]) -> bool:
    if not wanted: return True
    v = ar_norm(value)
    want = ar_norm(wanted)
    if v == want: return True
    for cand in all_alias_norms(wanted):
        if v == cand: return True
    return fuzz.ratio(v, want) >= 90

# ---------- Time & scoring ----------
def parse_time(ts: str) -> datetime:
    try:
        return dtparse.parse(ts)
    except Exception:
        return datetime.now(timezone.utc)

def severity_weight(meta: dict) -> float:
    sev = (meta or {}).get("severity", "").lower()
    if sev in {"extreme","severe","very high","high"}: return 1.2
    if sev in {"moderate","medium"}: return 1.1
    return 1.0

def decay_by_age(dt: datetime) -> float:
    if not dt.tzinfo: dt = dt.replace(tzinfo=timezone.utc)
    age_hours = (datetime.now(timezone.utc) - dt).total_seconds() / 3600.0
    half_life = 72.0
    return 0.5 ** (age_hours / half_life)

def text_similarity(q: str, doc: str) -> float:
    from rapidfuzz import fuzz
    r1 = fuzz.partial_ratio(q, doc)
    r2 = fuzz.token_set_ratio(q, doc)
    r3 = fuzz.WRatio(q, doc)
    return (r1 + r2 + r3) / 3.0 / 100.0

def rank_score(q: str, item: dict) -> float:
    doc = " ".join([item.get("content",""), item.get("city",""), item.get("region","")])
    sim = text_similarity(ar_norm(q), ar_norm(doc))
    rec = decay_by_age(parse_time(item.get("created_at","")))
    sev = severity_weight(item.get("metadata", {}))
    return sim * 0.7 + rec * 0.2 + (sev - 1.0) * 0.1

# ---------- Deep flatten ----------
NESTED_HOTSPOTS = {"properties","attributes","data","location","place","area","admin","meta","info","details"}

def _flatten(d: Any, parent: str = "", out: Optional[dict] = None, depth: int = 0, max_depth: int = 3) -> dict:
    if out is None: out = {}
    if depth > max_depth: 
        return out
    if isinstance(d, dict):
        for k, v in d.items():
            key = f"{parent}_{k}" if parent else str(k)
            if isinstance(v, (dict, list)) and (k in NESTED_HOTSPOTS or depth < max_depth):
                _flatten(v, key, out, depth+1, max_depth)
            else:
                out[key] = v
    elif isinstance(d, list):
        if d and isinstance(d[0], dict):
            _flatten(d[0], f"{parent}_0", out, depth+1, max_depth)
        else:
            out[parent] = d
    else:
        out[parent] = d
    return out

# ---------- Key patterns (EN + AR) ----------
CITY_PATTERNS = [
    r"(?:^|_)(city|cityname|city_name|cityar|city_ar|governorate|municipality|locality|town|village|center)(?:_|$)",
    r"(?:^|_)(مدينه|مدينة|محافظه|محافظة|بلديه|بلدية|مركز)(?:_|$)",
]
REGION_PATTERNS = [
    r"(?:^|_)(region|regionname|region_name|province|state|administrative[_]?region|area|area_desc|areaName)(?:_|$)",
    r"(?:^|_)(منطقه|المنطقه|المنطقة|اقليم|اماره|إمارة)(?:_|$)",
]
CONTENT_PATTERNS = [
    r"(?:^|_)(content|title|headline|description|message|text|summary|note|body|details)(?:_|$)",
    r"(?:^|_)(وصف|عنوان|نص|تحذير|ملخص)(?:_|$)",
]
TIME_PATTERNS = [
    r"(?:^|_)(created|created_at|createdat|issued|sent|effective|onset|timestamp|date|time|published|publishdate|updated|updated_at)(?:_|$)",
    r"(?:^|_)(تاريخ|وقت|نشر|اصدار|إصدار|تحديث)(?:_|$)",
]
META_PATTERNS = [
    r"(?:^|_)(metadata|meta|extra|properties|attributes|attrs)(?:_|$)"
]

def _find_first_by_patterns(flat: dict, patterns: List[str]) -> Optional[str]:
    # Prefer Arabic-looking fields first, then English, keep non-empty strings
    keys = list(flat.keys())
    for pass_regex in (True,):  # single pass
        for k in keys:
            v = flat.get(k)
            if v in (None, ""): 
                continue
            key_norm = ar_norm(k)
            for pat in patterns:
                if re.search(pat, key_norm, flags=re.IGNORECASE):
                    # stringify non-strings safely
                    if isinstance(v, str):
                        return v
                    try:
                        return json.dumps(v, ensure_ascii=False)
                    except Exception:
                        return str(v)
    return None

def _guess_place_from_text(text: str) -> Tuple[str, str]:
    t = ar_norm(text or "")
    city = ""
    region = ""
    for c in SA_CITIES_AR:
        if ar_norm(c) in t:
            city = c
            break
    for r in SA_REGIONS_AR:
        if ar_norm(r) in t:
            region = r
            break
    return city, region

def _coerce_record(raw: dict) -> dict:
    # CAP: bring info[0] fields up if present
    if isinstance(raw.get("info"), list) and raw["info"]:
        i0 = raw["info"][0]
        if isinstance(i0, dict):
            merged = dict(raw); merged.update({k: v for k, v in i0.items() if k not in merged})
            raw = merged

    flat = _flatten(raw, max_depth=4)

    # id: try common identifiers; fallback to hash
    rid = None
    for k in ("id","identifier","uuid","guid","alert_id","_id"):
        if k in flat and flat[k] not in (None, ""):
            rid = str(flat[k]); break
    if not rid:
        rid = f"auto-{abs(hash(json.dumps(flat, ensure_ascii=False))) & 0xffffffff:08x}"

    content = _find_first_by_patterns(flat, CONTENT_PATTERNS) or ""
    tstamp  = _find_first_by_patterns(flat, TIME_PATTERNS) or datetime.now(timezone.utc).isoformat()
    meta    = {}
    # try to pull a meta-ish object
    for k in list(flat.keys()):
        if any(re.search(p, ar_norm(k), flags=re.IGNORECASE) for p in META_PATTERNS):
            if isinstance(flat[k], str):
                try:
                    meta = json.loads(flat[k])
                except Exception:
                    meta = {"raw": flat[k]}
            elif isinstance(flat[k], dict):
                meta = flat[k]
            break

    # City/Region from keys
    city   = _find_first_by_patterns(flat, CITY_PATTERNS) or ""
    region = _find_first_by_patterns(flat, REGION_PATTERNS) or ""

    # If missing, guess from content text
    if not city or not region:
        gc, gr = _guess_place_from_text(content)
        if not city:   city   = gc
        if not region: region = gr

    return {
        "id": rid,
        "city": city or "",
        "region": region or "",
        "content": content or "",
        "created_at": tstamp,
        "metadata": meta if isinstance(meta, dict) else {},
    }

def _iter_records(data: Any) -> Iterable[dict]:
    if isinstance(data, list):
        for x in data:
            if isinstance(x, dict):
                yield x
        return
    if isinstance(data, dict):
        # GeoJSON FeatureCollection
        if isinstance(data.get("features"), list):
            for f in data["features"]:
                if isinstance(f, dict):
                    props = f.get("properties", f)
                    if isinstance(props, dict):
                        yield props
            return
        # Common arrays
        for key in ("alerts","items","data","results","rows","records"):
            if isinstance(data.get(key), list):
                for x in data[key]:
                    if isinstance(x, dict):
                        yield x
                return
        # Dict of lists of dicts
        yielded = False
        for v in data.values():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                for x in v: yield x
                yielded = True
        if yielded:
            return
        # Single record dict
        yield data

def _load_and_coerce(json_path: str) -> List[dict]:
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    out: List[dict] = []
    for rec in _iter_records(raw):
        try:
            out.append(_coerce_record(rec))
        except Exception:
            continue
    return out

# ---------- Search with fallback ladder ----------
def search_json_alerts(
    json_path: str,
    query: str,
    city: Optional[str] = None,
    region: Optional[str] = None,
    k: int = 5,
) -> Tuple[List[dict], str]:
    data = _load_and_coerce(json_path)
    if not data:
        return [], "No records parsed (check JSON)."

    # Normalize once
    for it in data:
        it["_city_n"] = ar_norm(it.get("city", ""))
        it["_region_n"] = ar_norm(it.get("region", ""))
        it["_created_dt"] = parse_time(it.get("created_at", ""))

    layers = []
    if city and region:
        layers.append(("city+region",
            lambda it: matches_place(it.get("city",""), city)
                    and matches_place(it.get("region",""), region)))
    if city:
        layers.append(("city",   lambda it: matches_place(it.get("city",""), city)))
    if region:
        layers.append(("region", lambda it: matches_place(it.get("region",""), region)))
    layers.append(("kingdom", lambda it: True))

    qn = ar_norm(query)
    for label, pred in layers:
        cand = [it for it in data if pred(it)]
        if not cand:
            continue
        filtered = []
        for it in cand:
            s = text_similarity(qn, ar_norm(" ".join([it.get("content",""),
                                                      it.get("city",""),
                                                      it.get("region","")])))
            if s >= 0.05:
                filtered.append(it)
        if not filtered:
            continue
        ranked = sorted(filtered, key=lambda it: rank_score(query, it), reverse=True)
        return ranked[:k], f"Layer used: {label} (parsed {len(data)} records)"

    return [], f"No results after parsing {len(data)} records."

def format_result(it: dict) -> str:
    return f"[{it.get('id')}] {it.get('city')}/{it.get('region')} — {it.get('content')} ({it.get('created_at')})"
