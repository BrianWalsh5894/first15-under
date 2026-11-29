"""
Does Betfair misprice the first 15 minutes?

The trade: back Under 2.5 at kick-off, lay it at 15:00 to green up, whatever
the score. Equal profit either way of (back price / lay price - 1) per unit
staked. If the market prices the first 15 minutes fairly, this averages zero
before costs: the small wins in goalless starts are exactly paid for by the
big losses after early goals. We test whether that holds.

Inputs (both made by our other scripts):
    data/clean/betfair_ou25.csv  - Under 2.5 prices at kick-off and 15:00
    data/clean/goal_times.csv    - ESPN goal times (to label each match)
Output:
    data/clean/trades_15.csv     - one row per matched match
    reports/market_decay.txt

Costs: Basic data only has last traded prices, so we also show the result
backing ONE TICK WORSE than that price at kick-off and laying ONE TICK WORSE
at 15:00, then commission on winnings (config.COMMISSION_RATE).

Run from inside src/:
    python analyse_market_decay.py
"""

import os
import re
import sys
import unicodedata
from difflib import SequenceMatcher
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config"))
import config  # noqa: E402

BF_CSV = os.path.join("..", "data", "clean", "betfair_ou25.csv")
GT_CSV = os.path.join("..", "data", "clean", "goal_times.csv")
OUT_CSV = os.path.join("..", "data", "clean", "trades_15.csv")
REPORT = os.path.join("..", "reports", "market_decay.txt")
COUNTRY = {"Premier League": "GB", "La Liga": "ES", "Serie A": "IT",
           "Bundesliga": "DE", "Ligue 1": "FR"}
MAX_GAP_H = 3          # Betfair start vs ESPN kick-off must be within this
MIN_NAME_SCORE = 0.55
SEED = 424410
STOP = {"fc", "cf", "ac", "as", "sc", "afc", "ssc", "us", "rc", "cd", "ud", "sd", "rcd",
        "vfl", "vfb", "tsg", "sv", "fsv", "bsc", "1", "1899", "04", "05", "de", "club",
        "calcio", "olympique", "stade", "real", "hotspur", "united", "city"}
# ESPN English name -> Betfair spelling (add more if unmatched examples show up)
ALIASES = {"cologne": "koln", "monchengladbach": "mgladbach", "munich": "munchen",
           "athletic club": "athletic bilbao", "internazionale": "inter",
           "paris saint germain": "paris st g", "saint etienne": "st etienne"}
LINES = []


def say(text=""):
    print(text)
    LINES.append(text)


# ---------- matching Betfair markets to ESPN matches ----------

def norm(name):
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    for k, v in ALIASES.items():
        s = s.replace(k, v)
    words = [w for w in s.split() if w not in STOP]
    return " ".join(words) or s.strip()


def sim(a, b):
    a, b = norm(a), norm(b)
    if a in b or b in a:
        return 1.0
    return SequenceMatcher(None, a, b).ratio()


def match_markets(bf, gt):
    bf = bf.copy()
    parts = bf["event_name"].str.split(" v ", n=1, expand=True)
    bf["bf_home"], bf["bf_away"] = parts[0], parts[1]
    bf = bf.dropna(subset=["bf_away"])
    bf["start"] = pd.to_datetime(bf["kickoff_utc"])   # actual start; scheduled can be a placeholder
    rows = []
    for g in gt.itertuples():
        cand = bf[(bf["country"] == COUNTRY[g.league])
                  & ((bf["start"] - g.kickoff).abs() <= pd.Timedelta(hours=MAX_GAP_H))]
        best, best_score = None, 0.0
        for c in cand.itertuples():
            score = (sim(g.home_team, c.bf_home) + sim(g.away_team, c.bf_away)) / 2
            if score > best_score:
                best, best_score = c, score
        if best is not None and best_score >= MIN_NAME_SCORE:
            rows.append({"espn_id": g.espn_id, "market_id": best.market_id,
                         "event_name": best.event_name, "name_score": round(best_score, 2)})
    m = pd.DataFrame(rows)
    # a market may only be used once - keep its best-scoring ESPN match
    m = m.sort_values("name_score", ascending=False).drop_duplicates("market_id")
    return m


# ---------- Betfair price ladder (for the one-tick cost) ----------

LADDER = [(2, 0.01), (3, 0.02), (4, 0.05), (6, 0.1), (10, 0.2), (20, 0.5),
          (30, 1), (50, 2), (100, 5), (1000, 10)]


def tick(price):
    for upper, step in LADDER:
        if price < upper:
            return step
    return 10


def one_tick(price, direction):
    """direction -1 = one tick lower (worse back), +1 = one tick higher (worse lay)."""
    if direction < 0:
        return round(max(1.01, price - tick(price - 1e-9)), 2)
    return round(price + tick(price), 2)


# ---------- analysis ----------

def summarise(df, col, label):
    x = df[col].to_numpy()
    rng = np.random.default_rng(SEED)
    boots = [rng.choice(x, len(x)).mean() for _ in range(4000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    say(f"{label:<34}{x.mean() * 100:>+7.2f}%   95% range {lo * 100:+.2f}% to {hi * 100:+.2f}%")


def main():
    bf = pd.read_csv(BF_CSV, dtype={"market_id": str, "event_id": str})
    gt = pd.read_csv(GT_CSV)
    gt = gt[gt["total_matches_score"] == 1].copy()
    gt["kickoff"] = pd.to_datetime(gt["kickoff_utc"])
    bf["start"] = pd.to_datetime(bf["kickoff_utc"])
    lo, hi = bf["start"].min() - pd.Timedelta(hours=6), bf["start"].max() + pd.Timedelta(hours=6)
    gt = gt[(gt["kickoff"] >= lo) & (gt["kickoff"] <= hi)]

    links = match_markets(bf, gt)
    say(f"ESPN matches in the Betfair date range: {len(gt)}")
    say(f"Matched to a Betfair Over/Under 2.5 market: {len(links)} "
        f"({len(links) / max(len(gt), 1):.0%})")
    missing = gt[~gt["espn_id"].isin(links["espn_id"])]
    if len(missing):
        say("  unmatched examples: " + "; ".join(
            f"{r.home_team} v {r.away_team} ({r.league})" for r in missing.head(5).itertuples()))
    weak = links[links["name_score"] < 0.8]
    if len(weak):
        say(f"  weaker name matches (check these): " + "; ".join(
            f"{r.event_name} [{r.name_score}]" for r in weak.head(8).itertuples()))

    df = (links.merge(gt, on="espn_id")
               .merge(bf.drop(columns=["event_name"]), on="market_id"))
    df = df.dropna(subset=["ltp_ko", "ltp_15"])
    say(f"With both prices: {len(df)} matches")

    # sanity: do prices agree with the ESPN goal times?
    jump = df["ltp_15"] / df["ltp_ko"]
    goal = df["goal_before_15"] == 1
    say("\nCheck - price move vs ESPN goal times:")
    say(f"  early goal  -> Under price rose by 25%+:  {(jump[goal] > 1.25).mean():.0%} of {goal.sum()}")
    say(f"  goalless    -> Under price fell:          {(jump[~goal] < 1).mean():.0%} of {(~goal).sum()}")

    # the trade, per unit staked
    c = config.COMMISSION_RATE
    df["gross"] = df["ltp_ko"] / df["ltp_15"] - 1
    df["back_1t"] = df["ltp_ko"].apply(lambda p: one_tick(p, -1))
    df["lay_1t"] = df["ltp_15"].apply(lambda p: one_tick(p, +1))
    raw = df["back_1t"] / df["lay_1t"] - 1
    df["net"] = np.where(raw > 0, raw * (1 - c), raw)

    say("\n" + "=" * 70)
    say("THE TRADE: back Under 2.5 at kick-off, green up at 15:00")
    say("=" * 70)
    say(f"Matches: {len(df)}   early goal in {goal.mean():.1%}   "
        f"avg Under price at kick-off {df['ltp_ko'].mean():.2f}")
    win, loss = df.loc[~goal, "gross"].mean(), -df.loc[goal, "gross"].mean()
    say(f"Average result, goalless start:  {win * 100:+.1f}%")
    say(f"Average result, early goal:      {-loss * 100:+.1f}%")
    breakeven = win / (win + loss)
    say(f"Break-even early-goal rate:      {breakeven:.1%}   (actual {goal.mean():.1%})")
    say("")
    summarise(df, "gross", "Average per trade, at traded prices")
    summarise(df, "net", "After 1 tick each way + commission")
    say("  If the gross range includes 0, the market priced it fairly.")

    say("\nBy Under price at kick-off (small groups - indication only):")
    df["band"] = pd.cut(df["ltp_ko"], [1, 1.8, 2.1, 2.5, 100],
                        labels=["< 1.80", "1.80-2.10", "2.10-2.50", "2.50+"])
    by = df.groupby("band", observed=True).agg(matches=("gross", "size"),
                                               early_goal=("goal_before_15", "mean"),
                                               gross=("gross", "mean"), net=("net", "mean"))
    for col in ("early_goal", "gross", "net"):
        by[col] = (by[col] * 100).round(1)
    say(by.to_string())
    say("\nBy league:")
    byl = df.groupby("league").agg(matches=("gross", "size"),
                                   early_goal=("goal_before_15", "mean"),
                                   gross=("gross", "mean"), net=("net", "mean"))
    for col in ("early_goal", "gross", "net"):
        byl[col] = (byl[col] * 100).round(1)
    say(byl.to_string())

    sd = df["gross"].std()
    say(f"\nPrecision: one match's result varies by about {sd * 100:.0f}%, so with "
        f"{len(df)} matches the average is only known to about +/-{1.96 * sd / np.sqrt(len(df)) * 100:.1f}%.")
    say(f"To pin it to +/-1% would need about {int((1.96 * sd / 0.01) ** 2):,} matches.")

    keep = ["espn_id", "market_id", "league", "season", "kickoff_utc_x", "home_team", "away_team",
            "event_name", "name_score", "first_goal_secs", "goal_before_15",
            "ltp_ko", "ltp_15", "gross", "back_1t", "lay_1t", "net"]
    df[[k for k in keep if k in df.columns]].to_csv(OUT_CSV, index=False)
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(LINES) + "\n")
    print(f"\nSaved {OUT_CSV} and {REPORT}")


if __name__ == "__main__":
    main()
