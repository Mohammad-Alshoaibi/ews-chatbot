# sync_alerts.py
# Pulls NCM EWS JSON and writes to SQLite:
#   - alerts          (current/latest state; one row per alert_id)
#   - alerts_history  (append-only snapshots for historical queries)
#
# Run once:
#   python sync_alerts.py --db alerts.db
# Keep syncing every 5 minutes:
#   python sync_alerts.py --db alerts.db --loop 300
# Stamp a specific snapshot time (e.g., "today at 09:05"):
#   python sync_alerts.py --db alerts.db --snapshot "2025-10-08 09:05"

import argparse, hashlib, json, re, sqlite3, time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

DEFAULT_SOURCE = "https://meteo.ncm.gov.sa/public/ews/latest.json"

def requests_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(
        total=5, backoff_factor=0.8,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "HEAD"]
    )
    s.mount("http://", HTTPAdapter(max_retries=retry))
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s

def now_iso_min() -> str:
    return datetime.utcnow().strftime("%Y-%m-%d %H:%M")

def to_yyyy_mm_dd_hh_mm(dt_str: str) -> str:
    if not dt_str: return ""
    s = str(dt_str).strip().replace("T", " ").replace("Z", "")
    fmts = [
        "%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %I:%M %p", "%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M",
        "%d/%m/%Y %I:%M:%S %p", "%d/%m/%Y %I:%M %p", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M",
        "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M",
    ]
    for f in fmts:
        try:
            return datetime.strptime(s, f).strftime("%Y-%m-%d %H:%M")
        except Exception:
            pass
    try:
        return datetime.fromisoformat(s).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return ""

SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS alerts (
  pk            INTEGER PRIMARY KEY AUTOINCREMENT,
  alert_id      TEXT UNIQUE,
  title         TEXT,
  alert_type_ar TEXT,
  status_ar     TEXT,
  region        TEXT,
  city          TEXT,
  from_dt       TEXT,
  to_dt         TEXT,
  hazards_text  TEXT,
  body          TEXT,
  raw_json      TEXT,
  region_n      TEXT,
  city_n        TEXT,
  created_at    TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS alert_locations (
  alert_pk  INTEGER NOT NULL,
  loc_raw   TEXT NOT NULL,
  loc_n     TEXT NOT NULL,
  scope     TEXT NOT NULL,
  UNIQUE(alert_pk, loc_n, scope)
);

CREATE TABLE IF NOT EXISTS alerts_history (
  pk             INTEGER PRIMARY KEY AUTOINCREMENT,
  alert_id       TEXT NOT NULL,
  snapshot_time  TEXT NOT NULL,
  alert_type_ar  TEXT,
  status_ar      TEXT,
  region         TEXT,
  city           TEXT,
  from_dt        TEXT,
  to_dt          TEXT,
  hazards_text   TEXT,
  body           TEXT,
  region_n       TEXT,
  city_n         TEXT,
  raw_json       TEXT,
  alert_pk       INTEGER,
  seen_at        TEXT,
  created_at     TEXT DEFAULT (datetime('now')),
  signature      TEXT,
  UNIQUE(alert_id, signature)
);

CREATE INDEX IF NOT EXISTS ix_alerts_from      ON alerts(from_dt);
CREATE INDEX IF NOT EXISTS ix_alerts_region_n  ON alerts(region_n);
CREATE INDEX IF NOT EXISTS ix_alerts_city_n    ON alerts(city_n);
CREATE INDEX IF NOT EXISTS ix_hist_alert_id     ON alerts_history(alert_id);
CREATE INDEX IF NOT EXISTS ix_hist_snapshot     ON alerts_history(snapshot_time);
CREATE INDEX IF NOT EXISTS ix_hist_region_n     ON alerts_history(region_n);
CREATE INDEX IF NOT EXISTS ix_hist_city_n       ON alerts_history(city_n);
"""

def ensure_schema(con: sqlite3.Connection):
    con.executescript(SCHEMA)
    try:
        con.execute("CREATE UNIQUE INDEX IF NOT EXISTS ux_alerts_alert_id ON alerts(alert_id)")
    except sqlite3.OperationalError:
        pass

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

def load_json_any(path_or_url: str):
    p = urlparse(path_or_url)
    if p.scheme in ("http","https"):
        s = requests_session()
        r = s.get(path_or_url, timeout=30)
        r.raise_for_status()
        return r.json()
    with open(path_or_url, "r", encoding="utf-8") as f:
        return json.load(f)

def extract_rows(js: Any) -> List[Dict[str,Any]]:
    if isinstance(js, list): return [r for r in js if isinstance(r, dict)]
    if isinstance(js, dict):
        for k in ["alerts","data","items","records","results","rows"]:
            if isinstance(js.get(k), list): return [r for r in js[k] if isinstance(r, dict)]
        if isinstance(js.get("features"), list): return [f.get("properties", f) for f in js["features"]]
        return [js]
    return []

def _ar_aliases(name_ar: str) -> List[str]:
    if not name_ar: return []
    base = name_ar.strip()
    variants = {base, base.replace("ة","ه")}
    if base.startswith("ال"): variants |= { base[2:] }
    return sorted({normalize_ar(x) for x in variants if normalize_ar(x)})

def _en_aliases(name_en: str) -> List[str]:
    if not name_en: return []
    base = name_en.strip().lower().replace("-", " ").replace("'", "")
    mapping = {"mecca":"makkah","medina":"al madinah","jeddah":"jiddah","jizan":"jazan","ta'if":"taif"}
    base = mapping.get(base, base)
    out = {base}
    if base.startswith("al "): out.add(base[3:])
    return sorted(out)

def extract_all_locations_from_raw(raw: Dict[str,Any]) -> List[Tuple[str,str,str]]:
    out = []
    reg_ar = raw.get("regionAR") or raw.get("RegionAR") or raw.get("regionAr")
    reg_en = raw.get("regionEn") or raw.get("RegionEn")
    for a in _ar_aliases(reg_ar or ""): out.append(("region", reg_ar or "", a))
    for e in _en_aliases(reg_en or ""): out.append(("region", reg_en or "", e))
    for g in (raw.get("governorates") or []):
        g_ar = g.get("nameAr") or g.get("governorateAr") or g.get("name_ar")
        g_en = g.get("nameEn") or g.get("governorateEn") or g.get("name_en")
        for a in _ar_aliases(g_ar or ""): out.append(("governorate", g_ar or "", a))
        for e in _en_aliases(g_en or ""): out.append(("governorate", g_en or "", e))
        for m in (g.get("municipalities") or []):
            m_ar = m.get("nameAr") or m.get("name_ar")
            m_en = m.get("nameEn") or m.get("name_en")
            for a in _ar_aliases(m_ar or ""): out.append(("municipality", m_ar or "", a))
            for e in _en_aliases(m_en or ""): out.append(("municipality", m_en or "", e))
    def _split_multi(s: str) -> List[str]:
        if not isinstance(s,str): return []
        for sep in ["،", ",", "/", "|", ";", "•", " - "]:
            s = s.replace(sep, "¶")
        return [x.strip() for x in s.split("¶") if x.strip()]
    for s in _split_multi(raw.get("otherLocationsAr","")):
        for a in _ar_aliases(s): out.append(("other", s, a))
    for s in _split_multi(raw.get("otherLocationsEn","")):
        for e in _en_aliases(s): out.append(("other", s, e))
    seen, dedup = set(), []
    for scope, raw_name, key in out:
        if key and (scope, key) not in seen:
            seen.add((scope, key))
            dedup.append((scope, raw_name, key))
    return dedup

def row_signature(alert_id: str, t_ar: str, s_ar: str, hz: str, fr: str, to: str) -> str:
    base = f"{alert_id}|{t_ar}|{s_ar}|{hz}|{fr}|{to}"
    return hashlib.sha1(base.encode("utf-8")).hexdigest()

def upsert(con: sqlite3.Connection, raw: Dict[str,Any], snapshot_override: Optional[str] = None) -> int:
    hazards = "، ".join([h.get("descriptionAr","").strip()
                         for h in raw.get("alertHazards",[]) if isinstance(h,dict) and h.get("descriptionAr")])
    alert_id = str(raw.get("id") or raw.get("alertId") or raw.get("title") or "")
    t_ar     = (raw.get("alertTypeAr") or "").strip()
    s_ar     = (raw.get("alertStatusAr") or "").strip()
    region   = (raw.get("regionAR") or "").strip()
    from_dt  = to_yyyy_mm_dd_hh_mm(raw.get("fromDate") or raw.get("from") or "")
    to_dt    = to_yyyy_mm_dd_hh_mm(raw.get("toDate") or raw.get("to") or "")
    body     = ""
    city     = ""
    if (raw.get("governorates") or []):
        g0 = raw["governorates"][0]
        city = (g0.get("nameAr") or g0.get("governorateAr") or "").strip()
    region_n = normalize_ar(region)
    city_n   = normalize_ar(city)
    raw_json = json.dumps(raw, ensure_ascii=False)
    snapshot = snapshot_override or now_iso_min()
    con.execute("""
    INSERT INTO alerts (alert_id, title, alert_type_ar, status_ar, region, city,
                        from_dt, to_dt, hazards_text, body, raw_json, region_n, city_n)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(alert_id) DO UPDATE SET
      title=excluded.title, alert_type_ar=excluded.alert_type_ar, status_ar=excluded.status_ar,
      region=excluded.region, city=excluded.city,
      from_dt=excluded.from_dt, to_dt=excluded.to_dt,
      hazards_text=excluded.hazards_text, body=excluded.body,
      raw_json=excluded.raw_json, region_n=excluded.region_n, city_n=excluded.city_n
    """, (alert_id, str(raw.get("title") or ""), t_ar, s_ar, region, city,
          from_dt, to_dt, hazards, body, raw_json, region_n, city_n))
    row_pk = con.execute("SELECT pk FROM alerts WHERE alert_id=?", (alert_id,)).fetchone()
    pk = row_pk[0] if row_pk else None
    if pk is not None:
        for scope, raw_name, key in extract_all_locations_from_raw(raw):
            try:
                con.execute("""
                  INSERT OR IGNORE INTO alert_locations (alert_pk, loc_raw, loc_n, scope)
                  VALUES (?, ?, ?, ?)
                """, (pk, raw_name or "", key, scope))
            except Exception:
                pass
    sig = row_signature(alert_id, t_ar, s_ar, hazards, from_dt, to_dt)
    con.execute("""
    INSERT OR IGNORE INTO alerts_history
      (alert_id, snapshot_time, alert_type_ar, status_ar, region, city,
       from_dt, to_dt, hazards_text, body, region_n, city_n, raw_json,
       alert_pk, seen_at, signature)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (alert_id, snapshot, t_ar, s_ar, region, city,
          from_dt, to_dt, hazards, body, region_n, city_n, raw_json,
          pk, snapshot, sig))
    return 1 if con.execute("SELECT changes()").fetchone()[0] else 0

def run_once(db_path: str, source: str = DEFAULT_SOURCE, snapshot_override: Optional[str] = None) -> int:
    js = load_json_any(source)
    rows = extract_rows(js)
    con = sqlite3.connect(db_path, isolation_level=None)
    try:
        ensure_schema(con)
        added = 0
        for r in rows:
            try:
                added += upsert(con, r, snapshot_override=snapshot_override)
            except Exception as e:
                print("upsert error:", e)
        return added
    finally:
        con.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="alerts.db")
    ap.add_argument("--loop", type=int, default=0, help="seconds; 0 = run once")
    ap.add_argument("--source", default=DEFAULT_SOURCE, help="URL or local JSON path")
    ap.add_argument("--snapshot", default=None, help="override snapshot_time e.g. '2025-10-08 09:05'")
    args = ap.parse_args()

    if args.loop <= 0:
        n = run_once(args.db, source=args.source, snapshot_override=args.snapshot)
        print(f"synced {n} rows")
        return

    while True:
        n = run_once(args.db, source=args.source, snapshot_override=args.snapshot)
        ts = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S")
        print(f"{ts} - synced {n} rows", flush=True)
        time.sleep(args.loop)

if __name__ == "__main__":
    main()
