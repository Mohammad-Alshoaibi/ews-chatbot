import sqlite3

db = "alerts.db"
con = sqlite3.connect(db)
cur = con.cursor()

# Basic counts
print("alerts rows        :", cur.execute("SELECT COUNT(*) FROM alerts").fetchone()[0])
print("alerts_history rows:", cur.execute("SELECT COUNT(*) FROM alerts_history").fetchone()[0])

# See the columns present in alerts_history (since schemas can differ)
cols = [r[1] for r in cur.execute("PRAGMA table_info(alerts_history)")]

print("\nalerts_history columns:")
for c in cols:
    print(" -", c)

# Pick the best available timestamp column to sort by
time_col = next((c for c in ["seen_at", "snapshot_time", "created_at", "updated_at"] if c in cols), None)
order_by = f"ORDER BY {time_col} DESC" if time_col else "ORDER BY rowid DESC"
extra_col = f", {time_col}" if time_col else ""

print("\nlatest 10 history rows:")
q = f"""SELECT alert_id, alert_type_ar, status_ar, region, city, from_dt, to_dt{extra_col}
        FROM alerts_history {order_by} LIMIT 10"""
for row in cur.execute(q):
    print(row)

cur.close()
con.close()
