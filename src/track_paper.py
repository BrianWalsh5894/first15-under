"""
Score the paper-trading log made by rate_fixtures.py.

For every rated game that has finished (according to goal_times.csv), shows
predicted vs actual early-goal rate, overall and for the lowest-rated games.

Optional - the real test: if you watch the Betfair Under 2.5 price for a
rated game, type two numbers into data/live/paper_log.csv for that row:
    back_ko  = Under 2.5 back price you could have taken at kick-off
    lay_15   = Under 2.5 lay price at 15:00
and this script works out the paper profit/loss of the 15-minute trade
(green up at 15:00, commission from config). Over2.5 rule applies:
no real money until this is positive over 200+ trades.

Run from inside src/ (update results first):
    python download_goal_times.py --seasons 2026
    python track_paper.py
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config"))
import config  # noqa: E402

LOG_CSV = os.path.join("..", "data", "live", "paper_log.csv")
GT_CSV = os.path.join("..", "data", "clean", "goal_times.csv")
LOW_CUTOFF = 0.28      # "lowest-rated" games for the summary


def main():
    if not os.path.exists(LOG_CSV):
        raise SystemExit("No paper log yet - run rate_fixtures.py first.")
    log = pd.read_csv(LOG_CSV)
    for c in ("back_ko", "lay_15"):
        if c not in log.columns:
            log[c] = np.nan
    log.to_csv(LOG_CSV, index=False)            # adds the two empty columns for you to fill in

    gt = pd.read_csv(GT_CSV)
    gt = gt[gt["total_matches_score"] == 1][["espn_id", "home_goals", "away_goals",
                                              "first_goal_secs", "goal_before_15"]]
    df = log.merge(gt, on="espn_id", how="inner")
    print(f"Paper log: {len(log)} rated games, {len(df)} finished and scored")
    if df.empty:
        print("Nothing finished yet - update goal data and re-run after the games.")
        return

    def line(sub, label):
        se = np.sqrt(sub["goal_before_15"].mean() * (1 - sub["goal_before_15"].mean()) / len(sub))
        print(f"  {label:<26}{len(sub):>5} games   predicted {sub['p_early_goal'].mean():6.1%}"
              f"   actual {sub['goal_before_15'].mean():6.1%} (+/- {1.96 * se:.1%})")

    print("\nEarly goal (before 15:00):")
    line(df, "all rated games")
    low = df[df["p_early_goal"] <= LOW_CUTOFF]
    if len(low):
        line(low, f"rated {LOW_CUTOFF:.0%} or lower")

    priced = df.dropna(subset=["back_ko", "lay_15"]).copy()
    if len(priced):
        raw = priced["back_ko"] / priced["lay_15"] - 1
        priced["pnl"] = np.where(raw > 0, raw * (1 - config.COMMISSION_RATE), raw)
        print(f"\n15-minute trade on {len(priced)} games with prices entered "
              f"(per 1 unit staked, after {config.COMMISSION_RATE:.0%} commission):")
        print(f"  total {priced['pnl'].sum():+.2f} units, average {priced['pnl'].mean() * 100:+.1f}% per trade, "
              f"won {(priced['pnl'] > 0).mean():.0%}")
        if len(priced) < 200:
            print(f"  {200 - len(priced)} more trades before this means anything (over2.5 rule: 200+).")
    else:
        print("\nNo prices entered yet - fill in back_ko and lay_15 in the paper log to track profit.")

    out = df[["kickoff_utc", "league", "home_team", "away_team", "p_early_goal",
              "home_goals", "away_goals", "first_goal_secs", "goal_before_15", "back_ko", "lay_15"]]
    print("\nLatest scored games:")
    print(out.sort_values("kickoff_utc").tail(10).to_string(index=False))


if __name__ == "__main__":
    main()
