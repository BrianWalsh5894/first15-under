"""
Download the time of every goal from ESPN and build one row per match.

ESPN's public scoreboard data (the JSON behind espn.com, no key needed)
lists every goal in a match with its clock time in SECONDS, plus own-goal
and penalty flags. That gives us what football-data.co.uk doesn't have:
WHEN the goals were scored. Coverage checked back to 2017/18.

What it does:
  1. For each league and season, reads ESPN's calendar of match days.
  2. Downloads each match day's scoreboard (one request per league per day)
     and saves it untouched to data/raw/espn/<league>/<YYYYMMDD>.json
     (gitignored). Already-saved days are skipped, so you can stop (Ctrl+C)
     and re-run any time and it carries on where it left off. Days that
     had unfinished matches are downloaded again next time.
  3. Writes data/clean/goal_times.csv, one row per finished match:
     league, season, kickoff, teams, final score, every goal time,
     first goal time, goals before 15:00, and a check that the goals found
     add up to the final score.

Speed: about 110 match days per league per season, one request each with a
pause - roughly 1.5 hours for all five leagues 2017/18 onwards. Start small.

Run from inside src/:
    python download_goal_times.py --league "Premier League" --seasons 2025 --limit 3   (quick test)
    python download_goal_times.py --league "Premier League"                            (one league)
    python download_goal_times.py                                                      (everything)
    python download_goal_times.py --offline      (rebuild goal_times.csv from saved files, no download)

Seasons are given by start year: 2025 = 2025/26.
"""

import os
import sys
import glob
import json
import time
import argparse
from datetime import date, datetime, timezone
import requests
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config"))
import config  # noqa: E402

ESPN = "https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard"
HEADERS = {"User-Agent": "Mozilla/5.0 (first15-under student project)"}
RAW_DIR = os.path.join("..", "data", "raw", "espn")
OUT_CSV = os.path.join("..", "data", "clean", "goal_times.csv")
FIRST_SEASON = 2017


class EspnError(RuntimeError):
    pass


def season_label(year):
    return f"{year}/{str(year + 1)[-2:]}"


def _get_json(s, url, params, tries=3):
    last = ""
    for attempt in range(1, tries + 1):
        try:
            r = s.get(url, params=params, headers=HEADERS, timeout=30)
            if r.ok:
                try:
                    return r.json()
                except ValueError:
                    pass
            last = f"HTTP {r.status_code}, starts: {' '.join(r.text[:200].split())!r}"
        except requests.RequestException as e:
            last = f"{type(e).__name__}: {e}"
        print(f"  attempt {attempt}/{tries} failed - {last}")
        if attempt < tries:
            time.sleep(10 * attempt)
    raise EspnError(f"{url} {params} -> {last}")


def season_days(s, slug, year):
    """Match days (YYYYMMDD) in ESPN's calendar for a season, up to today."""
    data = _get_json(s, ESPN.format(slug=slug), {"dates": f"{year}0901"})
    cal = data["leagues"][0].get("calendar", [])
    today = date.today().strftime("%Y%m%d")
    days = sorted({c[:10].replace("-", "") for c in cal if isinstance(c, str)})
    return [d for d in days if d < today]


def _all_finished(path):
    with open(path, encoding="utf-8") as f:
        events = json.load(f).get("events", [])
    return all(e["status"]["type"].get("completed") for e in events
               if e["status"]["type"].get("state") != "postponed"
               and "POSTPONED" not in e["status"]["type"].get("name", ""))


def download(leagues, years, limit, pause):
    s = requests.Session()
    done = 0
    for league, slug in leagues.items():
        out_dir = os.path.join(RAW_DIR, slug)
        os.makedirs(out_dir, exist_ok=True)
        for year in years:
            days = season_days(s, slug, year)
            time.sleep(pause)
            todo = [d for d in days
                    if not os.path.exists(os.path.join(out_dir, f"{d}.json"))
                    or not _all_finished(os.path.join(out_dir, f"{d}.json"))]
            print(f"{league} {season_label(year)}: {len(days)} match days, {len(todo)} to download")
            for d in todo:
                if limit and done >= limit:
                    print(f"--limit {limit} reached")
                    return
                data = _get_json(s, ESPN.format(slug=slug), {"dates": d})
                tmp = os.path.join(out_dir, f"{d}.json.part")
                with open(tmp, "w", encoding="utf-8") as f:
                    json.dump(data, f)
                os.replace(tmp, os.path.join(out_dir, f"{d}.json"))
                done += 1
                time.sleep(pause)


def season_of(kickoff_utc):
    """European season start year: August onwards = new season.
    (July cut-off put the June/July 2020 Covid restart games in the wrong season.)"""
    return kickoff_utc.year if kickoff_utc.month >= 8 else kickoff_utc.year - 1


def _fix_dupes(secs, score, gap=15):
    """ESPN sometimes logs the same goal twice a second or two apart. Only
    merge near-identical times when a team has MORE goals logged than it
    scored - stoppage-time goals all share clock 2700/5400, so two genuine
    90+' goals look identical."""
    secs = sorted(secs)
    if len(secs) <= score:
        return secs
    out = []
    for x in secs:
        if not out or x - out[-1] > gap:
            out.append(x)
    return out


def parse_event(e, league):
    comp = e["competitions"][0]
    st = comp["status"]["type"]
    if not st.get("completed"):
        return None
    teams = {c["homeAway"]: c for c in comp["competitors"]}
    home, away = teams["home"], teams["away"]
    home_id, away_id = home["team"]["id"], away["team"]["id"]
    goals = {"h": [], "a": []}
    own_goals = 0
    for d in comp.get("details", []):
        if not d.get("scoringPlay") or d.get("shootout"):
            continue
        secs = int(float(d["clock"]["value"]))
        tid = d.get("team", {}).get("id")
        side = "h" if tid == home_id else "a" if tid == away_id else None
        if side is None:
            continue
        own_goals += int(bool(d.get("ownGoal")))
        goals[side].append(secs)
    kickoff = datetime.fromisoformat(e["date"].replace("Z", "+00:00")).astimezone(timezone.utc)
    return {
        "espn_id": int(e["id"]),
        "league": league,
        "season": season_label(int(e.get("season", {}).get("year") or season_of(kickoff))),
        "kickoff_utc": kickoff.strftime("%Y-%m-%d %H:%M"),
        "home_team": home["team"]["displayName"],
        "away_team": away["team"]["displayName"],
        "home_goals": int(home["score"]),
        "away_goals": int(away["score"]),
        "goal_secs_home": _fix_dupes(goals["h"], int(home["score"])),
        "goal_secs_away": _fix_dupes(goals["a"], int(away["score"])),
        "own_goals": own_goals,
        "aet": int(comp["status"].get("period", 2) > 2),
    }


def build_table(leagues, years):
    w = config.EARLY_WINDOW_MIN * 60
    rows, seen = [], set()
    for league, slug in leagues.items():
        for path in sorted(glob.glob(os.path.join(RAW_DIR, slug, "*.json"))):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            for e in data.get("events", []):
                if e["id"] in seen:
                    continue
                r = parse_event(e, league)
                if r is None or int(r["season"][:4]) not in years:
                    continue
                seen.add(e["id"])
                rows.append(r)
    if not rows:
        print("\nNo finished matches in the saved files yet.")
        return None
    df = pd.DataFrame(rows).sort_values("kickoff_utc").reset_index(drop=True)
    allg = [sorted(h + a) for h, a in zip(df["goal_secs_home"], df["goal_secs_away"])]
    df["first_goal_secs"] = pd.array([g[0] if g else None for g in allg], dtype="Int64")
    df["goals_before_15"] = [sum(1 for x in g if x < w) for g in allg]
    df["goal_before_15"] = (df["goals_before_15"] > 0).astype(int)
    df["total_goals"] = df["home_goals"] + df["away_goals"]
    df["total_matches_score"] = [int(len(g) == t) for g, t in zip(allg, df["total_goals"])]
    df["sides_match_score"] = [int(len(h) == hg and len(a) == ag) for h, a, hg, ag in
                               zip(df["goal_secs_home"], df["goal_secs_away"],
                                   df["home_goals"], df["away_goals"])]
    for c in ("goal_secs_home", "goal_secs_away"):
        df[c] = df[c].apply(lambda x: " ".join(map(str, x)))
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nWrote {len(df)} finished matches to {OUT_CSV}")
    return df


def report(df):
    print("\nScore check (goals found vs final score):")
    print(f"  total goals agree:      {df['total_matches_score'].mean():.1%} of matches")
    print(f"  home/away split agrees: {df['sides_match_score'].mean():.1%} "
          f"(own goals in data: {df['own_goals'].sum()})")
    bad = df[df["total_matches_score"] == 0]
    if len(bad):
        print("  first mismatches:")
        print(bad[["espn_id", "kickoff_utc", "home_team", "away_team", "home_goals",
                   "away_goals", "goal_secs_home", "goal_secs_away"]].head(5).to_string(index=False))
    ok = df[df["total_matches_score"] == 1]
    print("\nGoal before 15:00 (score-checked matches only):")
    summary = (ok.groupby(["league", "season"])
                 .agg(matches=("espn_id", "size"),
                      pct_goal_before_15=("goal_before_15", "mean"),
                      avg_goals=("total_goals", "mean")))
    summary["pct_goal_before_15"] = (summary["pct_goal_before_15"] * 100).round(1)
    summary["avg_goals"] = summary["avg_goals"].round(2)
    print(summary.to_string())
    print(f"\nOverall: {ok['goal_before_15'].mean():.1%} of {len(ok)} matches had a goal before 15:00")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--league", choices=list(config.LEAGUES), help="just one league")
    p.add_argument("--seasons", type=int, nargs="+", help="start years, e.g. 2024 2025")
    p.add_argument("--limit", type=int, default=0, help="download at most this many match days")
    p.add_argument("--pause", type=float, default=1.0, help="seconds between requests")
    p.add_argument("--offline", action="store_true", help="no download, rebuild from saved files")
    args = p.parse_args()

    leagues = {args.league: config.LEAGUES[args.league]} if args.league else config.LEAGUES
    this_season = season_of(datetime.now(timezone.utc))
    years = args.seasons or list(range(FIRST_SEASON, this_season + 1))
    if not args.offline:
        try:
            download(leagues, years, args.limit, args.pause)
        except KeyboardInterrupt:
            print("\nStopped. Everything downloaded so far is saved - re-run to carry on.")
        except EspnError as e:
            print(f"\nDownload stopped: {e}\nEverything saved so far is kept - re-run later.")
    df = build_table(leagues, set(years))
    if df is not None:
        report(df)


if __name__ == "__main__":
    main()
