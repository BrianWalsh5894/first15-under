"""
Rate upcoming top-5-league games by their chance of a goal before 15:00.

Model (the best one from analyse_early_signal.py - "model A"):
    league + each team's average total goals in their previous 38 games
    -> logistic regression -> P(goal before 15:00)
Early-goal history of the teams adds nothing (tested), so it isn't used.

Modes (run from inside src/):
    python rate_fixtures.py --evaluate
        Honest check on the held-back TEST seasons: fit on train+validation
        only, then show predicted vs actual early-goal rate by band.
        Run this once - it is the model's report card.

    python rate_fixtures.py               (default: next 7 days)
    python rate_fixtures.py --days 3
        Fit on every finished match, fetch upcoming fixtures from ESPN,
        print them from LOWEST chance of an early goal, save
        reports/ratings_<date>.csv, add them to the paper-trading log
        data/live/paper_log.csv and rebuild reports/first15_tracker.xlsx.
        After the games, check_results.py scores them.

Before rating, update the goal data so recent form is current:
    python download_goal_times.py --seasons 2026
"""

import os
import sys
import time
import argparse
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config"))
import config  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tracker_xlsx import write_workbook  # noqa: E402

GT_CSV = os.path.join("..", "data", "clean", "goal_times.csv")
LOG_CSV = os.path.join("..", "data", "live", "paper_log.csv")
REPORT_DIR = os.path.join("..", "reports")
ESPN = "https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard"
HEADERS = {"User-Agent": "Mozilla/5.0 (first15-under student project)"}
WINDOW = 38
MIN_PRIOR = 10
LEAGUE_ORDER = list(config.LEAGUES)
FEATURES = [f"lg_{lg}" for lg in LEAGUE_ORDER[1:]] + ["gpm_h", "gpm_a"]


# ---------- data and features ----------

def load_history():
    df = pd.read_csv(GT_CSV)
    df = df[df["total_matches_score"] == 1].copy()
    df["kickoff"] = pd.to_datetime(df["kickoff_utc"])
    return df.sort_values("kickoff").reset_index(drop=True)


def team_games(df):
    """One row per team per finished match, in time order."""
    cols = ["espn_id", "kickoff", "total_goals"]
    home = df[cols + ["home_team"]].rename(columns={"home_team": "team"})
    away = df[cols + ["away_team"]].rename(columns={"away_team": "team"})
    return pd.concat([home, away]).sort_values(["team", "kickoff"]).reset_index(drop=True)


def add_league_dummies(df):
    for lg in LEAGUE_ORDER[1:]:
        df[f"lg_{lg}"] = (df["league"] == lg).astype(float)
    return df


def historical_features(df):
    """Each finished match + both teams' goals-per-match from EARLIER games only."""
    tg = team_games(df)
    tg["gpm"] = (tg.groupby("team")["total_goals"]
                   .transform(lambda s: s.shift(1).rolling(WINDOW, min_periods=MIN_PRIOR).mean()))
    f = tg[["espn_id", "team", "gpm"]]
    out = (df.merge(f.rename(columns={"team": "home_team", "gpm": "gpm_h"}), on=["espn_id", "home_team"])
             .merge(f.rename(columns={"team": "away_team", "gpm": "gpm_a"}), on=["espn_id", "away_team"]))
    return add_league_dummies(out.dropna(subset=["gpm_h", "gpm_a"]))


def current_form(df):
    """Each team's goals-per-match over its latest WINDOW games (for upcoming fixtures)."""
    tg = team_games(df)
    last = tg.groupby("team").tail(WINDOW)
    form = last.groupby("team").agg(gpm=("total_goals", "mean"), n=("total_goals", "size"))
    return form[form["n"] >= MIN_PRIOR]


def fit(data):
    return LogisticRegression(C=1.0, max_iter=1000).fit(data[FEATURES], data["goal_before_15"])


# ---------- evaluate on held-back test seasons ----------

def evaluate():
    data = historical_features(load_history())
    fit_on = data[data["season"].isin(config.TRAIN_SEASONS + config.VALIDATION_SEASONS)]
    test = data[data["season"].isin(config.TEST_SEASONS)].copy()
    model = fit(fit_on)
    test["p"] = model.predict_proba(test[FEATURES])[:, 1]
    print(f"Fitted on {len(fit_on)} matches ({fit_on['season'].min()} to {fit_on['season'].max()}), "
          f"tested on {len(test)} unseen matches ({', '.join(config.TEST_SEASONS)})")
    print(f"Early goal in {test['goal_before_15'].mean():.1%} of test matches; "
          f"model predictions range {test['p'].min():.1%} to {test['p'].max():.1%}\n")
    test["band"] = pd.qcut(test["p"], 10, labels=False, duplicates="drop") + 1
    tab = test.groupby("band").agg(matches=("p", "size"), predicted=("p", "mean"),
                                   actual=("goal_before_15", "mean"))
    tab["predicted"] = (tab["predicted"] * 100).round(1)
    tab["actual"] = (tab["actual"] * 100).round(1)
    tab.index = [f"{b}{' (lowest)' if b == 1 else ' (highest)' if b == tab.index.max() else ''}"
                 for b in tab.index]
    print(tab.to_string())
    low = test[test["band"] == 1]
    se = np.sqrt(low["goal_before_15"].mean() * (1 - low["goal_before_15"].mean()) / len(low))
    print(f"\nLowest 10%: early goal in {low['goal_before_15'].mean():.1%} "
          f"(+/- {1.96 * se:.1%}) vs {test['goal_before_15'].mean():.1%} for all games.")
    print("Catch: the market also knows these are low-scoring games and prices their")
    print("Under 2.5 shorter, which lowers the break-even rate for exactly these games.")
    print("A low rating is only worth betting if the game comes in below ITS OWN break-even")
    print("- that is what the paper log has to show before any real money.")


# ---------- rate upcoming fixtures ----------

def fetch_fixtures(days):
    s = requests.Session()
    today = datetime.now(timezone.utc).date()
    rows = []
    for league, slug in config.LEAGUES.items():
        for d in range(days + 1):
            day = (today + timedelta(days=d)).strftime("%Y%m%d")
            r = s.get(ESPN.format(slug=slug), params={"dates": day}, headers=HEADERS, timeout=30)
            r.raise_for_status()
            for e in r.json().get("events", []):
                comp = e["competitions"][0]
                if comp["status"]["type"].get("state") != "pre":
                    continue
                teams = {c["homeAway"]: c["team"]["displayName"] for c in comp["competitors"]}
                rows.append({"espn_id": int(e["id"]), "league": league,
                             "kickoff_utc": e["date"].replace("T", " ").replace("Z", "")[:16],
                             "home_team": teams["home"], "away_team": teams["away"]})
            time.sleep(0.5)
    return pd.DataFrame(rows).drop_duplicates("espn_id")


def rate(days):
    hist = load_history()
    model = fit(historical_features(hist))
    form = current_form(hist)
    fx = fetch_fixtures(days)
    if fx.empty:
        print(f"No upcoming top-5 fixtures in the next {days} days.")
        return
    fx = fx.join(form["gpm"].rename("gpm_h"), on="home_team").join(form["gpm"].rename("gpm_a"), on="away_team")
    unknown = fx[fx["gpm_h"].isna() | fx["gpm_a"].isna()]
    fx = add_league_dummies(fx.dropna(subset=["gpm_h", "gpm_a"]).copy())
    fx["p_early_goal"] = model.predict_proba(fx[FEATURES])[:, 1].round(3)
    fx = fx.sort_values("p_early_goal").reset_index(drop=True)

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    print(f"Ratings at {now} UTC - fitted on {len(hist)} matches up to {hist['kickoff_utc'].max()[:10]}")
    print("Lowest chance of a goal before 15:00 first. Paper-trade only.\n")
    show = fx[["kickoff_utc", "league", "home_team", "away_team", "gpm_h", "gpm_a", "p_early_goal"]].copy()
    show["gpm_h"], show["gpm_a"] = show["gpm_h"].round(2), show["gpm_a"].round(2)
    show["p_early_goal"] = (show["p_early_goal"] * 100).round(1).astype(str) + "%"
    print(show.to_string(index=False))
    if len(unknown):
        print(f"\nNot rated (team has under {MIN_PRIOR} games in our data, e.g. newly promoted): "
              + "; ".join(f"{r.home_team} v {r.away_team}" for r in unknown.itertuples()))

    os.makedirs(REPORT_DIR, exist_ok=True)
    out = os.path.join(REPORT_DIR, f"ratings_{now[:10]}.csv")
    fx.drop(columns=[c for c in fx.columns if c.startswith("lg_")]).to_csv(out, index=False)
    log = fx[["espn_id", "league", "kickoff_utc", "home_team", "away_team", "gpm_h", "gpm_a",
              "p_early_goal"]].round({"gpm_h": 2, "gpm_a": 2}).assign(rated_at_utc=now)
    os.makedirs(os.path.dirname(LOG_CSV), exist_ok=True)
    if os.path.exists(LOG_CSV):
        old = pd.read_csv(LOG_CSV)
        log = pd.concat([old, log[~log["espn_id"].isin(old["espn_id"])]])   # first rating of a game counts
    log.to_csv(LOG_CSV, index=False)
    print(f"\nSaved {out}; paper log now holds {len(log)} rated games ({LOG_CSV})")
    write_workbook(log, pd.read_csv(GT_CSV))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--evaluate", action="store_true", help="report card on the held-back test seasons")
    p.add_argument("--days", type=int, default=7, help="how many days ahead to rate")
    args = p.parse_args()
    evaluate() if args.evaluate else rate(args.days)


if __name__ == "__main__":
    main()
