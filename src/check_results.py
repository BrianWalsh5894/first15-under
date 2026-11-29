"""
After the games: which rated games had a goal before 15:00, how many won,
and is p_early_goal accurate?

"Won" = no goal before 15:00 (the 15-minute Under trade greens up in profit).

Run from inside src/ - update the results first:
    python download_goal_times.py --seasons 2026
    python check_results.py

Prints the summary and rebuilds reports/first15_tracker.xlsx
(Summary / Ratings / Results sheets). Close the workbook in Excel first.
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tracker_xlsx import results_table, write_workbook  # noqa: E402

LOG_CSV = os.path.join("..", "data", "live", "paper_log.csv")
GT_CSV = os.path.join("..", "data", "clean", "goal_times.csv")
BANDS = [("Lowest rated (< 28%)", 0, 0.28), ("Middle (28-32%)", 0.28, 0.32),
         ("Highest rated (32%+)", 0.32, 1.01)]


def main():
    if not os.path.exists(LOG_CSV):
        raise SystemExit("No rated games yet - run rate_fixtures.py first.")
    log = pd.read_csv(LOG_CSV)
    gt = pd.read_csv(GT_CSV)
    res = results_table(log, gt)
    print(f"{len(log)} rated games, {len(res)} finished\n")
    if res.empty:
        print("Nothing finished yet - update goal data after the games and re-run.")
        write_workbook(log, gt)
        return

    early = (res["early_goal"] == "Yes")
    won = (res["won"] == "Yes")
    n = len(res)
    se = np.sqrt(early.mean() * (1 - early.mean()) / n)
    print(f"Won {won.sum()} of {n} ({won.mean():.1%})  - model predicted {1 - res['p_early_goal'].mean():.1%}")
    print(f"Early goal: actual {early.mean():.1%} (+/- {1.96 * se:.1%}), "
          f"predicted {res['p_early_goal'].mean():.1%}\n")

    print(f"{'band':<24}{'games':>6}{'predicted':>11}{'actual':>8}{'won':>6}")
    for name, lo, hi in BANDS:
        b = res[(res["p_early_goal"] >= lo) & (res["p_early_goal"] < hi)]
        if len(b):
            print(f"{name:<24}{len(b):>6}{b['p_early_goal'].mean():>11.1%}"
                  f"{(b['early_goal'] == 'Yes').mean():>8.1%}{(b['won'] == 'Yes').sum():>6}")
    if n < 200:
        print(f"\nOnly {n} games so far - under ~200, gaps of several % are still luck.")

    print("\nLatest finished games:")
    print(res.tail(15).assign(p_early_goal=(res["p_early_goal"] * 100).round(1).astype(str) + "%")
             .to_string(index=False))
    print()
    write_workbook(log, gt)


if __name__ == "__main__":
    main()
