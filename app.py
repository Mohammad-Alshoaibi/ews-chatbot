# app.py — EWS chatbot (city-first + strict locality + strong de-dup, LIVE+DB, AI)
import os, re, sqlite3, json, requests
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Set, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import streamlit as st

DB_PATH   = os.environ.get("EWS_DB", "alerts.db")
AR_TZ     = ZoneInfo("Asia/Riyadh")
LIVE_URL  = "https://meteo.ncm.gov.sa/public/ews/latest.json"

USE_LIVE_DEFAULT = True
USE_EMBEDDINGS   = True     # optional
USE_LLM_SUMMARY  = True     # optional

# -------- UI header (emoji + no caption) --------
st.set_page_config(page_title="روبوت تنبيهات الطقس", page_icon="⚠️", layout="centered")
st.title("⚠️ روبوت تنبيهات الطقس")

# --------- timezone label ----------
def tz_label() -> str:
    off = datetime.now(AR_TZ).utcoffset() or timedelta(0)
    total_min = int(off.total_seconds() // 60)
    sign = '+' if total_min >= 0 else '-'
    total_min = abs(total_min)
    hh = total_min // 60
    mm = total_min % 60
    return f"UTC{sign}{hh:02d}:{mm:02d}"

# ---------------- DB utils ----------------
def get_con():
    con = sqlite3.connect(DB_PATH, isolation_level=None)
    con.row_factory = sqlite3.Row
    return con

def fetchall(con, sql, params=()):
    return [dict(r) for r in con.execute(sql, params).fetchall()]

# ------------- Arabic normalize ----------
AR_DIAC = "".join([
    "\u0610","\u0611","\u0612","\u0613","\u0614","\u0615","\u0616","\u0617","\u0618","\u0619","\u061A",
    "\u064B","\u064C","\u064D","\u064E","\u064F","\u0650","\u0651","\u0652","\u0653","\u0654","\u0655",
    "\u0656","\u0657","\u0658","\u0670","\u06D6","\u06D7","\u06D8","\u06D9","\u06DA","\u06DB","\u06DC",
    "\u06DF","\u06E0","\u06E1","\u06E2","\u06E3","\u06E4","\u06E7","\u06E8","\u06EA","\u06EB","\u06EC","\u06ED",
])
DIAC_RE = re.compile(f"[{re.escape(AR_DIAC)}]")
NON_AR  = re.compile(r"[^0-9A-Za-z\u0600-\u06FF\s]")

def normalize_ar(s: str) -> str:
    if not isinstance(s, str): return ""
    s = s.strip().lower().replace("\u0640","")
    s = DIAC_RE.sub("", s)
    s = (s.replace("أ","ا").replace("إ","ا").replace("آ","ا")
           .replace("ؤ","و").replace("ئ","ي").replace("ة","ه").replace("ى","ي"))
    s = NON_AR.sub(" ", s)
    return re.sub(r"\s+"," ", s).strip()

# ------------- English aliases -----------
EN_ALIASES: Dict[str, Tuple[str,str]] = {
    "makkah region": ("منطقة مكة المكرمة","region"),
    "mecca region":  ("منطقة مكة المكرمة","region"),
    "madinah region":("منطقة المدينة المنورة","region"),
    "riyadh region": ("منطقة الرياض","region"),
    "eastern province":("المنطقة الشرقية","region"),
    "eastern region":("المنطقة الشرقية","region"),
    "mecca city": ("مكة","city"), "makkah city": ("مكة","city"), "mecca":("مكة","city"),
    "jeddah": ("جدة","city"), "jiddah":("جدة","city"),
    "taif": ("الطائف","city"), "yanbu":("ينبع","city"),
}
def english_hits(q_ascii: str) -> List[Tuple[str,str,str]]:
    hits=[]
    for key,(label,level) in EN_ALIASES.items():
        if key in q_ascii:
            hits.append((level, normalize_ar(label), label))
    return hits

# --------------- Dates -------------------
DATE_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
def day_bounds(dt: datetime) -> Tuple[datetime, datetime]:
    dt = dt.astimezone(AR_TZ)
    return (dt.replace(hour=0, minute=0, second=0, microsecond=0),
            dt.replace(hour=23, minute=59, second=59, microsecond=0))

def parse_dates_from_text(q: str) -> Optional[Tuple[datetime, datetime]]:
    if not q: return None
    qn = normalize_ar(q)
    if re.search(r"\b(today|اليوم)\b", (q or "").lower() + " " + qn):
        return None
    m = DATE_RE.findall(q)
    if m:
        if len(m) == 1:
            y,mn,d = map(int, m[0]); return day_bounds(datetime(y,mn,d, tzinfo=AR_TZ))
        y1,m1,d1 = map(int, m[0]); y2,m2,d2 = map(int, m[1])
        s = datetime(y1,m1,d1, tzinfo=AR_TZ); e = datetime(y2,m2,d2, tzinfo=AR_TZ)
        if e < s: s,e = e,s
        s,_ = day_bounds(s); _,e = day_bounds(e)
        return s,e
    if "امس" in qn or "البارحه" in qn:
        return day_bounds(datetime.now(AR_TZ) - timedelta(days=1))
    return None

# ------- Build locality indices (DB) -----
@st.cache_data(show_spinner=False)
def build_place_indices() -> Dict[str, Dict[str,str]]:
    con = get_con()
    out = {"region":{}, "city":{}, "loc":{}}
    for r in fetchall(con, "SELECT DISTINCT region, region_n FROM alerts WHERE region_n<>''"):
        out["region"][r["region_n"]] = r["region"]
    for r in fetchall(con, "SELECT DISTINCT city, city_n FROM alerts WHERE city_n<>''"):
        out["city"][r["city_n"]] = r["city"]
    for r in fetchall(con, "SELECT DISTINCT region, region_n FROM alerts_history WHERE region_n<>''"):
        out["region"].setdefault(r["region_n"], r["region"])
    for r in fetchall(con, "SELECT DISTINCT city, city_n FROM alerts_history WHERE city_n<>''"):
        out["city"].setdefault(r["city_n"], r["city"])
    try:
        for r in fetchall(con, "SELECT DISTINCT loc_n, loc_raw FROM alert_locations WHERE loc_n<>''"):
            out["loc"][r["loc_n"]] = r["loc_raw"] or r["loc_n"]
    except sqlite3.OperationalError:
        pass
    con.close()
    return out

PLACES = build_place_indices()
REGION_KEYS = list(PLACES["region"].keys())
CITY_KEYS   = list(PLACES["city"].keys())
LOC_KEYS    = list(PLACES["loc"].keys())

# ------------- LIVE helpers -------------
def _ar_aliases(s: str) -> List[str]:
    if not s: return []
    base = s.strip()
    variants = {base, base.replace("ة","ه")}
    if base.startswith("ال"): variants.add(base[2:])
    return sorted({normalize_ar(x) for x in variants if normalize_ar(x)})

def _en_alias_variants(s: str) -> List[str]:
    if not s: return []
    base = s.strip().lower().replace("-", " ").replace("'", "")
    mapping = {"mecca":"makkah","medina":"al madinah","jeddah":"jiddah","jizan":"jazan","ta'if":"taif"}
    base = mapping.get(base, base)
    out = {base}
    if base.startswith("al "): out.add(base[3:])
    return sorted(out)

def extract_all_locations_from_raw(raw: Dict[str,Any]) -> List[Tuple[str,str,str]]:
    out=[]
    reg_ar = raw.get("regionAR") or raw.get("RegionAR") or raw.get("regionAr")
    reg_en = raw.get("regionEn") or raw.get("RegionEn")
    for a in _ar_aliases(reg_ar or ""): out.append(("region", reg_ar or "", a))
    for e in _en_alias_variants(reg_en or ""): out.append(("region", reg_en or "", e))
    for g in (raw.get("governorates") or []):
        g_ar = g.get("nameAr") or g.get("governorateAr") or g.get("name_ar")
        g_en = g.get("nameEn") or g.get("governorateEn") or g.get("name_en")
        for a in _ar_aliases(g_ar or ""): out.append(("city", g_ar or "", a))
        for e in _en_alias_variants(g_en or ""): out.append(("city", g_en or "", e))
        for m in (g.get("municipalities") or []):
            m_ar = m.get("nameAr") or m.get("name_ar")
            m_en = m.get("nameEn") or m.get("name_en")
            for a in _ar_aliases(m_ar or ""): out.append(("loc", m_ar or "", a))
            for e in _en_alias_variants(m_en or ""): out.append(("loc", m_en or "", e))
    def _split_multi(s: str) -> List[str]:
        if not isinstance(s,str): return []
        for sep in ["،", ",", "/", "|", ";", "•", " - "]: s = s.replace(sep, "¶")
        return [x.strip() for x in s.split("¶") if x.strip()]
    for s in _split_multi(raw.get("otherLocationsAr","")):
        for a in _ar_aliases(s): out.append(("loc", s, a))
    for s in _split_multi(raw.get("otherLocationsEn","")):
        for e in _en_alias_variants(s): out.append(("loc", s, e))
    seen, dedup = set(), []
    for level, raw_name, key in out:
        if key and (level, key) not in seen:
            seen.add((level, key))
            dedup.append((level, raw_name, key))
    return dedup

def to_minute(dt_str: str) -> str:
    if not dt_str: return ""
    s = dt_str.strip().replace("T"," ").replace("Z","")
    for f in ["%Y-%m-%d %H:%M:%S","%Y-%m-%d %H:%M","%d/%m/%Y %H:%M","%m/%d/%Y %H:%M","%d/%m/%Y %I:%M %p","%m/%d/%Y %I:%M %p"]:
        try: return datetime.strptime(s,f).strftime("%Y-%m-%d %H:%M")
        except Exception: pass
    try: return datetime.fromisoformat(s).strftime("%Y-%m-%d %H:%M")
    except Exception: return ""

def hazards_from_raw(raw: Dict[str,Any]) -> str:
    return "، ".join([h.get("descriptionAr","").strip()
                      for h in raw.get("alertHazards",[]) if isinstance(h,dict) and h.get("descriptionAr")])

def live_fetch() -> List[Dict[str,Any]]:
    try:
        r = requests.get(LIVE_URL, timeout=20)
        r.raise_for_status()
        js = r.json()
        st.session_state["live_error_note"] = ""
    except Exception as e:
        st.session_state["live_error_note"] = f"لا يمكن الوصول إلى المصدر المباشر الآن: {e}. سيتم الاعتماد على قاعدة البيانات مؤقتًا."
        return []
    rows = js if isinstance(js, list) else js.get("alerts") or js.get("data") or []
    out=[]
    for a in rows:
        alert_id = str(a.get("id") or a.get("alertId") or a.get("title") or "")
        region = (a.get("regionAR") or "").strip()
        city = ""
        if a.get("governorates"):
            g0 = a["governorates"][0]
            city = (g0.get("nameAr") or g0.get("governorateAr") or "").strip()
        locs  = extract_all_locations_from_raw(a)
        loc_ns = [key for (_lvl, _raw, key) in locs]
        out.append({
            "source":"LIVE",
            "alert_id": alert_id,
            "alert_type_ar": (a.get("alertTypeAr") or "").strip(),
            "status_ar":     (a.get("alertStatusAr") or "").strip(),
            "region": region, "city": city,
            "region_n": normalize_ar(region), "city_n": normalize_ar(city),
            "from_dt": to_minute(a.get("fromDate") or a.get("from") or ""),
            "to_dt":   to_minute(a.get("toDate")   or a.get("to")   or ""),
            "hazards_text": hazards_from_raw(a),
            "body":"", "loc_ns": list(sorted(set(loc_ns))),
        })
    return out

def only_current(rows: List[Dict[str,Any]]) -> List[Dict[str,Any]]:
    now_str = datetime.now(AR_TZ).strftime("%Y-%m-%d %H:%M")
    return [r for r in rows if (r.get("to_dt") or "9999-12-31 00:00") >= now_str]

# ------------- Place detection -----------
def extract_place(q: str) -> Tuple[Optional[str], Optional[str], str]:
    q = q or ""
    q_ascii = re.sub(r"[^a-z0-9\s]", " ", q.lower()); q_ascii = re.sub(r"\s+"," ", q_ascii).strip()
    qn = normalize_ar(q)

    en = english_hits(q_ascii)
    if en:
        for level in ["loc","city","region"]:
            cands = [(k,label) for (lvl,k,label) in en if lvl == level]
            if cands:
                cands.sort(key=lambda x: len(x[0]), reverse=True)
                k,label = cands[0]
                return k, label, level

    def longest_hit(keys: List[str]) -> Optional[str]:
        hits = [(k, len(k)) for k in keys if k and k in qn]
        if not hits: return None
        hits.sort(key=lambda x: x[1], reverse=True)
        return hits[0][0]

    lk = longest_hit(LOC_KEYS)
    if lk: return lk, PLACES["loc"].get(lk, lk), "loc"
    ck = longest_hit(CITY_KEYS)
    if ck: return ck, PLACES["city"].get(ck, ck), "city"
    rk = longest_hit(REGION_KEYS)
    if rk: return rk, PLACES["region"].get(rk, rk), "region"

    # LIVE backstop
    live_map: Dict[str, Tuple[str,str]] = {}
    if st.session_state.get("use_live", USE_LIVE_DEFAULT):
        for r in live_fetch():
            if r.get("region"): live_map[normalize_ar(r["region"])] = (r["region"], "region")
            if r.get("city"):   live_map[normalize_ar(r["city"])]   = (r["city"], "city")
            for key in r.get("loc_ns", []) or []: live_map[key] = (key, "loc")
        live_hits = [(k, len(k)) for k in live_map.keys() if k in qn]
        if live_hits:
            live_hits.sort(key=lambda x: x[1], reverse=True)
            k = live_hits[0][0]
            label, level = live_map[k]
            return k, label, level

    return None, None, "none"

# -------- Retrieval / filtering ----------
SEV_ORDER = {"الإنذار الأحمر":3,"الإنذار البرتقالي":2,"الإنذار الأصفر":1}

def order_alerts(rows: List[Dict[str,Any]]) -> List[Dict[str,Any]]:
    return sorted(rows, key=lambda r:(-SEV_ORDER.get((r.get("alert_type_ar") or "").strip(),0),
                                      r.get("from_dt") or "", r.get("to_dt") or ""))

def attach_db_loc_ns(rows: List[Dict[str,Any]]):
    pks = [r.get("alert_pk") for r in rows if r.get("alert_pk") is not None]
    if not pks: return
    con = get_con()
    try:
        qmarks = ",".join(["?"]*len(pks))
        locs = fetchall(con, f"SELECT alert_pk, loc_n FROM alert_locations WHERE alert_pk IN ({qmarks})", tuple(pks))
        bypk: Dict[int,Set[str]] = {}
        for v in locs:
            bypk.setdefault(v["alert_pk"], set()).add(v["loc_n"])
        for r in rows:
            r["loc_ns"] = list(sorted(bypk.get(r.get("alert_pk"), set())))
    finally:
        con.close()

def strict_match(rows: List[Dict[str,Any]], key: Optional[str], level: str) -> List[Dict[str,Any]]:
    if not key or level not in {"region","city","loc"}: return rows
    out=[]
    for r in rows:
        rn = normalize_ar(r.get("region_n") or r.get("region") or "")
        cn = normalize_ar(r.get("city_n")   or r.get("city")   or "")
        loc_ns = set(r.get("loc_ns") or [])
        if level == "region":
            if rn == key: out.append(r)
        else:
            if cn == key or key in loc_ns: out.append(r)
    return out

def one_per_city(rows: List[Dict[str,Any]]) -> List[Dict[str,Any]]:
    def sev(r): return SEV_ORDER.get((r.get("alert_type_ar") or "").strip(),0)
    keyer = lambda r: normalize_ar(r.get("city") or r.get("city_n") or "") or normalize_ar(r.get("region") or "")
    best: Dict[str, Dict[str,Any]] = {}
    for r in rows:
        k = keyer(r)
        cur = best.get(k)
        if (cur is None) or (sev(r), r.get("from_dt","")) > (sev(cur), cur.get("from_dt","")):
            best[k] = r
    return order_alerts(list(best.values()))

def dedup_alerts(rows: List[Dict[str,Any]]) -> List[Dict[str,Any]]:
    out: List[Dict[str,Any]] = []
    seen_ids: Set[str] = set()
    for r in rows:
        aid = (r.get("alert_id") or "").strip()
        if aid:
            if aid in seen_ids: continue
            seen_ids.add(aid)
        out.append(r)
    pick: Dict[Tuple[str,str,str,str,str,str,str], Dict[str,Any]] = {}
    def sev(r): return SEV_ORDER.get((r.get("alert_type_ar") or "").strip(),0)
    for r in out:
        sig = (
            normalize_ar(r.get("region") or ""),
            normalize_ar(r.get("city") or ""),
            normalize_ar(r.get("alert_type_ar") or ""),
            normalize_ar(r.get("status_ar") or ""),
            r.get("from_dt") or "",
            r.get("to_dt") or "",
            normalize_ar(r.get("hazards_text") or ""),
        )
        cur = pick.get(sig)
        if cur is None:
            pick[sig] = r
        else:
            better = False
            if sev(r) > sev(cur): better = True
            elif (r.get("source") == "LIVE" and cur.get("source") != "LIVE"): better = True
            elif (r.get("from_dt","") > cur.get("from_dt","")): better = True
            if better: pick[sig] = r
    return list(pick.values())

def get_current_alerts_db(place_key: Optional[str], level: str) -> List[Dict[str,Any]]:
    con = get_con()
    now_str = datetime.now(AR_TZ).strftime("%Y-%m-%d %H:%M")
    if place_key:
        sql = """
        SELECT 'DB' as source, a.pk as alert_pk, a.alert_id, a.alert_type_ar, a.status_ar,
               a.region, a.city, a.region_n, a.city_n, a.from_dt, a.to_dt, a.hazards_text, a.body
        FROM alerts a
        LEFT JOIN alert_locations l ON l.alert_pk = a.pk
        WHERE (
            CASE
              WHEN ?='region' THEN a.region_n = ?
              ELSE (a.city_n = ? OR l.loc_n = ?)
            END
        )
          AND COALESCE(a.to_dt,'9999-12-31 00:00') >= ?
        GROUP BY a.alert_id
        ORDER BY a.from_dt DESC
        """
        rows = fetchall(con, sql, (level, place_key, place_key, place_key, now_str))
    else:
        sql = """
        SELECT 'DB' as source, a.pk as alert_pk, a.alert_id, a.alert_type_ar, a.status_ar,
               a.region, a.city, a.region_n, a.city_n, a.from_dt, a.to_dt, a.hazards_text, a.body
        FROM alerts a
        WHERE COALESCE(a.to_dt,'9999-12-31 00:00') >= ?
        ORDER BY a.from_dt DESC
        """
        rows = fetchall(con, sql, (now_str,))
    con.close()
    attach_db_loc_ns(rows)
    return order_alerts(rows if level=="region" else strict_match(rows, place_key, level))

def get_historical_alerts_db(place_key: Optional[str], level: str, start: datetime, end: datetime) -> List[Dict[str,Any]]:
    s = start.strftime("%Y-%m-%d %H:%M"); e = end.strftime("%Y-%m-%d %H:%M")
    con = get_con()
    base = """
      (
        COALESCE(h.from_dt,'0000-01-01 00:00') <= ?
        AND COALESCE(h.to_dt,'9999-12-31 00:00') >= ?
      ) OR (
        COALESCE(h.seen_at, h.snapshot_time, h.created_at) BETWEEN ? AND ?
      )
    """
    if place_key:
        sql = f"""
        SELECT 'DB' as source, COALESCE(h.alert_pk, a.pk) as alert_pk, h.alert_id,
               h.alert_type_ar, h.status_ar, h.region, h.city, h.region_n, h.city_n,
               h.from_dt, h.to_dt, h.hazards_text, h.body,
               COALESCE(h.seen_at, h.snapshot_time, h.created_at) AS seen_at,
               h.snapshot_time, h.created_at
        FROM alerts_history h
        LEFT JOIN alerts a ON a.alert_id = h.alert_id
        WHERE (
            CASE
              WHEN ?='region' THEN h.region_n = ?
              ELSE (h.city_n = ? OR EXISTS (
                    SELECT 1 FROM alert_locations l
                    JOIN alerts a2 ON a2.pk = l.alert_pk AND a2.alert_id = h.alert_id
                    WHERE l.loc_n = ?
              ))
            END
        ) AND ( {base} )
        ORDER BY seen_at DESC, h.from_dt DESC
        """
        rows = fetchall(con, sql, (level, place_key, place_key, place_key, e, s, s, e))
    else:
        sql = f"""
        SELECT 'DB' as source, COALESCE(h.alert_pk, a.pk) as alert_pk, h.alert_id,
               h.alert_type_ar, h.status_ar, h.region, h.city, h.region_n, h.city_n,
               h.from_dt, h.to_dt, h.hazards_text, h.body,
               COALESCE(h.seen_at, h.snapshot_time, h.created_at) AS seen_at,
               h.snapshot_time, h.created_at
        FROM alerts_history h
        LEFT JOIN alerts a ON a.alert_id = h.alert_id
        WHERE ( {base} )
        ORDER BY seen_at DESC, h.from_dt DESC
        """
        rows = fetchall(con, sql, (e, s, s, e))
    con.close()
    attach_db_loc_ns(rows)
    return order_alerts(rows if level=="region" else strict_match(rows, place_key, level))

# ---------------- AI (optional) --------------
if USE_EMBEDDINGS:
    try:
        from sentence_transformers import SentenceTransformer
        @st.cache_resource(show_spinner=False)
        def get_embed_model():
            return SentenceTransformer("intfloat/multilingual-e5-small")
    except Exception:
        USE_EMBEDDINGS = False

def hybrid_rank(query: str, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not rows: return rows
    sims: Optional[List[float]] = None
    if USE_EMBEDDINGS:
        try:
            model = get_embed_model()
            texts = [f"passage: {' '.join([r.get('region',''), r.get('city',''), r.get('hazards_text',''), r.get('body','')])}" for r in rows]
            qv = model.encode([f"query: {query}"], normalize_embeddings=True, show_progress_bar=False)[0]
            M  = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            sims = (qv @ M.T).astype(float).tolist()
        except Exception:
            sims=None
    def sev(r): return {"الإنذار الأحمر":3,"الإنذار البرتقالي":2,"الإنذار الأصفر":1}.get((r.get("alert_type_ar") or "").strip(),0)
    idx = list(range(len(rows)))
    idx.sort(key=lambda i: (1.0*sev(rows[i]) + 0.8*((sims[i]) if sims else 0.0) + 0.2), reverse=True)
    return [rows[i] for i in idx]

if USE_LLM_SUMMARY:
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        @st.cache_resource(show_spinner=False)
        def get_llm():
            name="Qwen/Qwen2.5-0.5B-Instruct"
            tok = AutoTokenizer.from_pretrained(name)
            mdl = AutoModelForCausalLM.from_pretrained(name, device_map="auto", torch_dtype="auto")
            return tok, mdl
        def llm_summarize(place_label: str, rows: List[Dict[str,Any]], user_q: str) -> str:
            try:
                tok, mdl = get_llm()
                facts=[]
                for r in rows[:8]:
                    hz = r.get("hazards_text","")
                    facts.append(
                        f"- المستوى: {r.get('alert_type_ar','')} | الحالة: {r.get('status_ar','')}"
                        f" | المدة: {r.get('from_dt','—')} → {r.get('to_dt','—')}"
                        + (f" | المخاطر: {hz}" if hz else "")
                        + (f" | المصدر: {r.get('source','')}" if r.get('source') else "")
                    )
                prompt = (
                    "أجب بالعربية الفصحى بجمل قصيرة واضحة اعتمادًا فقط على الحقائق.\n"
                    f"الموقع: {place_label or 'غير محدد'}\nالحقائق:\n" + "\n".join(facts) +
                    f"\n\nسؤال المستخدم: {user_q}\nالمطلوب: لخص الحالة، عدد التنبيهات، أبرز المخاطر، ونصيحة قصيرة."
                )
                if hasattr(tok,"apply_chat_template"):
                    ids = tok.apply_chat_template(
                        [{"role":"system","content":"التزم بالحقائق."},{"role":"user","content":prompt}],
                        add_generation_prompt=True, return_tensors="pt"
                    ).to(mdl.device)
                else:
                    ids = tok(prompt, return_tensors="pt").to(mdl.device)
                out = mdl.generate(ids, max_new_tokens=220, temperature=0.3, top_p=0.9, pad_token_id=tok.eos_token_id)
                text = tok.decode(out[0], skip_special_tokens=True)
                return text.split(prompt)[-1].strip() if prompt in text else text.strip()
            except Exception:
                return ""
    except Exception:
        USE_LLM_SUMMARY = False

# --------------- Rendering & Chat ---------------
def render_one(r: Dict[str,Any]) -> str:
    hz = "، ".join([x.strip() for x in (r.get("hazards_text","") or "").split("،") if x.strip()])
    place = " / ".join([x for x in [r.get("region",""), r.get("city","")] if x])
    dur = f"{r.get('from_dt','—')} → {r.get('to_dt','—')} ({tz_label()})"
    src = r.get("source","")
    t = r.get("alert_type_ar") or "تنبيه"
    s = r.get("status_ar") or ""
    badge = f"<span style='font-size:11px;padding:2px 6px;border:1px solid #ddd;border-radius:10px'>{src}</span>" if src else ""
    return (
        f"<div style='border:1px solid #eee;border-radius:12px;padding:10px;margin:6px 0;'>{badge} "
        f"<b>{t}</b> — {s}<br>"
        f"📍 {place}<br>⏱️ {dur}<br>"
        + (f"⚠️ {hz}<br>" if hz else "")
        + "</div>"
    )

def render_list(rows: List[Dict[str,Any]]) -> str:
    return "\n".join(render_one(r) for r in rows)

def template_summary(place_label: str, best: Dict[str,Any], n: int) -> str:
    parts=[]
    if n is not None: parts.append(f"عدد التنبيهات: {n}.")
    if best.get("alert_type_ar"): parts.append(f"أعلى مستوى: {best['alert_type_ar']}.")
    if best.get("from_dt") or best.get("to_dt"):
        parts.append(f"المدة: {best.get('from_dt','—')} إلى {best.get('to_dt','—')} ({tz_label()}).")
    hz = [x.strip() for x in (best.get("hazards_text") or "").split("،") if x.strip()]
    if hz: parts.append("أبرز المخاطر: " + "، ".join(hz) + ".")
    if place_label: parts.append(f"الموقع: {place_label}.")
    parts.append("نصيحة: تابع تحديثات الجهات الرسمية وابتعد عن مواقع الخطر.")
    return " ".join(parts)

def make_current(place_key: Optional[str], level: str, use_live_flag: bool) -> List[Dict[str,Any]]:
    live_rows = only_current(live_fetch()) if use_live_flag else []
    if st.session_state.get("live_error_note"): st.info(st.session_state["live_error_note"])
    live_rows = strict_match(live_rows, place_key, level) if place_key else live_rows
    db_rows = get_current_alerts_db(place_key, level)
    seen = {r["alert_id"]: r for r in live_rows if r.get("alert_id")}
    for r in db_rows:
        aid = r.get("alert_id")
        if not aid or aid not in seen: seen[aid or f"db-{id(r)}"] = r
    return order_alerts(list(seen.values()))

def answer(user_q: str) -> str:
    key, label, level = extract_place(user_q)
    rng = parse_dates_from_text(user_q)
    use_live_flag = st.session_state.get("use_live", USE_LIVE_DEFAULT)

    if rng is None:
        rows = make_current(key, level, use_live_flag)
        rows = dedup_alerts(rows)
        rows = hybrid_rank(user_q, rows)
        rows = one_per_city(rows) if level == "region" else order_alerts(rows)
        if not rows and key:
            s,e = day_bounds(datetime.now(AR_TZ))
            rows = get_historical_alerts_db(key, level, s, e)
            rows = dedup_alerts(rows)
            rows = order_alerts(rows)
        if not rows:
            msg = f"لا توجد تنبيهات حالية{(' في ' + (label or '')) if key else ''}."
            if not key: msg += " ملاحظة: لم أتعرف على اسم المكان في سؤالك."
            return msg
        summ = ""
        if USE_LLM_SUMMARY: summ = llm_summarize(label or "", rows, user_q) or ""
        if not summ: summ = template_summary(label or "", rows[0], len(rows))
        return f"{summ}\n\n{render_list(rows)}"

    start, end = rng
    rows = get_historical_alerts_db(key, level, start, end)
    rows = dedup_alerts(rows)
    rows = order_alerts(rows)
    if not rows and key:
        rows = get_historical_alerts_db(key, level, start - timedelta(days=1), end + timedelta(days=1))
        rows = dedup_alerts(rows)
        rows = order_alerts(rows)
    start_s = start.strftime("%Y-%m-%d"); end_s = end.strftime("%Y-%m-%d")
    if not rows:
        msg = f"لا توجد تنبيهات مسجلة للفترة {start_s} → {end_s}"
        if label: msg += f" في {label}"
        if not key: msg += " (لم أتعرف على اسم المكان في سؤالك)."
        return msg + "."
    summ = ""
    if USE_LLM_SUMMARY: summ = llm_summarize(label or "", rows, user_q) or ""
    if not summ: summ = template_summary(label or "", rows[0], len(rows))
    return f"{summ}\n\n{render_list(rows)}"

# ---------------- UI ----------------
with st.sidebar:
    st.subheader("الإعدادات")
    st.write("DB:", os.environ.get("EWS_DB", "(default ./alerts.db)"))
    st.write(f"🕒 التوقيت: Asia/Riyadh ({tz_label()})")
    st.toggle("استخدام المصدر المباشر (LIVE)", value=USE_LIVE_DEFAULT, key="use_live")
    if st.button("🔄 تفريغ الكاش وتحديث"):
        st.cache_data.clear()
        st.rerun()
    st.subheader("🔎 فحص المطابقة")
    qtest = st.text_input("جرّب:", "")
    if qtest:
        k, lbl, lvl = extract_place(qtest)
        st.write(f"level: {lvl} | key: {k} | label: {lbl}")

st.caption("أمثلة:")
c1,c2,c3,c4 = st.columns(4)
if c1.button("ماهي التنبيهات اليوم في جدة؟", use_container_width=True):
    st.session_state.msg = "ماهي التنبيهات اليوم في جدة؟"
if c2.button("alerts in badr today", use_container_width=True):
    st.session_state.msg = "alerts in badr today"
if c3.button("اعطني تنبيهات بدر بتاريخ 2025-10-06", use_container_width=True):
    st.session_state.msg = "اعطني تنبيهات بدر بتاريخ 2025-10-06"
if c4.button("ماهي التنبيهات في منطقة مكة المكرمة؟", use_container_width=True):
    st.session_state.msg = "ماهي التنبيهات في منطقة مكة المكرمة؟"

user_q = st.chat_input("اكتب سؤالك هنا… / Ask in Arabic or English…")
if user_q: st.session_state.msg = user_q
if "msg" in st.session_state:
    q = st.session_state.msg
    st.chat_message("user").write(q)
    try:
        st.chat_message("assistant").markdown(answer(q), unsafe_allow_html=True)
    except Exception as e:
        st.chat_message("assistant").markdown(f"حدث خطأ أثناء الاستعلام: {e}", unsafe_allow_html=True)
