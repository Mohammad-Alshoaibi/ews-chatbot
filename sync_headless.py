# sync_headless.py
# Headless job: fetch JSON -> upsert current alerts -> append history snapshot

import argparse, time
from datetime import datetime

from db_common import db_init, sync_once, DB_PATH, LIVE_JSON_URL

def main():
    p = argparse.ArgumentParser(description="Headless EWS snapshotter")
    p.add_argument("--db", default=DB_PATH, help="SQLite file path")
    p.add_argument("--url", default=LIVE_JSON_URL, help="JSON feed URL")
    p.add_argument("--loop", type=int, default=0, help="Seconds to loop (0 = run once and exit)")
    p.add_argument("--quiet", action="store_true", help="Silence logs")
    args = p.parse_args()

    db_init(args.db)

    def run_once():
        added = sync_once(db_path=args.db, url=args.url)
        if not args.quiet:
            print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] snapshot rows added: {added}")

    if args.loop > 0:
        while True:
            run_once()
            time.sleep(args.loop)
    else:
        run_once()

if __name__ == "__main__":
    main()
