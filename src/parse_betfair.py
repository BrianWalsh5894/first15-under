"""
Read Betfair historic data (free Basic plan) and pull out the Under 2.5
price at kick-off and at 15:00 for every Over/Under 2.5 market.

Input:  data/raw/betfair/*.tar  - the files exactly as downloaded, NOT
        extracted. Each holds one .bz2 file per market, each a stream of
        JSON lines: market definition changes plus last traded prices (ltp),
        sampled about once a minute.
Output: data/clean/betfair_ou25.csv - one row per market:
        event, country, kick-off (the moment the market turned in-play),
        Under price at kick-off, Under price at 15:00, and a few checks.

Prices:
  kick-off = the market's start time as Betfair resets it when play begins
  ltp_ko  = last traded Under price before the market turned in-play
  ltp_15  = last traded Under price at or before kick-off + 15:00
  Basic data has no back/lay spread or volume, so the analysis adds costs.

Run from inside src/:
    python parse_betfair.py
"""

import os
import io
import bz2
import sys
import json
import glob
import tarfile
from datetime import datetime, timezone
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config"))
import config  # noqa: E402

RAW = os.path.join("..", "data", "raw", "betfair")
OUT_CSV = os.path.join("..", "data", "clean", "betfair_ou25.csv")
COUNTRIES = {"GB", "ES", "IT", "DE", "FR"}       # top 5 leagues live in these
EXIT_MS = config.EARLY_WINDOW_MIN * 60 * 1000


def iso(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _ms(text):
    try:
        return int(datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp() * 1000)
    except (AttributeError, ValueError):
        return None


def parse_market(lines):
    """Return one row for an OVER_UNDER_25 market in our countries, else None."""
    under_id = None
    meta = {}
    ko_ms = None
    ltp_ko = ltp_15 = None
    ticks_after = 0
    last_ltp = None
    last_ltp_ms = None
    closed_ms = None
    for raw in lines:
        d = json.loads(raw)
        pt = d["pt"]
        for mc in d.get("mc", []):
            md = mc.get("marketDefinition")
            if md:
                if md.get("marketType") != "OVER_UNDER_25":
                    return None
                if md.get("countryCode") not in COUNTRIES:
                    return None
                if not meta:
                    meta = {"market_id": mc["id"], "event_id": md.get("eventId"),
                            "event_name": md.get("eventName"), "country": md.get("countryCode"),
                            "scheduled_utc": md.get("marketTime", "")[:19].replace("T", " ")}
                for r in md.get("runners", []):
                    if r.get("name", "").startswith("Under"):
                        under_id = r["id"]
                if md.get("inPlay") and ko_ms is None:
                    # Betfair resets marketTime to the actual kick-off when it goes
                    # in-play; the sample (pt) arrives up to a minute later.
                    ko_ms = _ms(md.get("marketTime")) or pt
                    ltp_ko = last_ltp                      # last price before in-play
                if md.get("status") == "CLOSED" and closed_ms is None:
                    closed_ms = pt
            for rc in mc.get("rc", []):
                if rc.get("id") == under_id and "ltp" in rc:
                    if ko_ms is not None and pt > ko_ms + EXIT_MS and ltp_15 is None:
                        ltp_15 = last_ltp                    # price standing at 15:00
                    last_ltp, last_ltp_ms = rc["ltp"], pt
                    if ko_ms is not None:
                        ticks_after += 1
    if not meta or ko_ms is None:
        return None
    if ltp_15 is None and last_ltp_ms is not None and last_ltp_ms <= ko_ms + EXIT_MS:
        # no trade after 15:00 (e.g. market closed/settled early) - use last price
        ltp_15 = last_ltp
    return {**meta,
            "kickoff_utc": iso(ko_ms),
            "ltp_ko": ltp_ko,
            "ltp_15": ltp_15,
            "ticks_in_play": ticks_after,
            "closed_utc": iso(closed_ms) if closed_ms else None}


def main():
    tars = sorted(glob.glob(os.path.join(RAW, "*.tar")))
    if not tars:
        raise SystemExit(f"No .tar files in {os.path.abspath(RAW)}")
    rows, scanned = [], 0
    for path in tars:
        print(f"Reading {os.path.basename(path)} ...")
        with tarfile.open(path) as tar:
            for m in tar:
                if not m.isfile() or not m.name.endswith(".bz2"):
                    continue
                scanned += 1
                with bz2.open(io.BytesIO(tar.extractfile(m).read()), "rt", encoding="utf-8") as fh:
                    row = parse_market(fh)
                if row:
                    row["source_file"] = os.path.basename(path)
                    rows.append(row)
                if scanned % 2000 == 0:
                    print(f"  {scanned} markets scanned, {len(rows)} kept")
    df = pd.DataFrame(rows).drop_duplicates("market_id").sort_values("kickoff_utc")
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"\n{scanned} markets scanned, {len(df)} Over/Under 2.5 markets kept "
          f"({', '.join(sorted(COUNTRIES))}) -> {OUT_CSV}")
    print(f"  missing kick-off price: {df['ltp_ko'].isna().sum()}, "
          f"missing 15:00 price: {df['ltp_15'].isna().sum()}")
    print(df.groupby("country").size().to_string())


if __name__ == "__main__":
    main()
