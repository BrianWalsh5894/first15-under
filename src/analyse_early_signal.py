"""
Make-or-break test: is there ANY predictable signal in early goals beyond
what the overall goal rate already tells you?

The market already prices total goals. Our edge only exists if some teams'
games have early goals more (or less) often than their overall goal rate
implies - and if that holds up from one season to the next.

Uses data/clean/goal_times.csv (from download_goal_times.py).
Only TRAIN + VALIDATION seasons are used. Test seasons are not touched.

Test 1 - Persistence. For each team-season, three numbers:
    goals per match           (benchmark - should clearly persist)
    early-goal rate           (% of their matches with a goal before 15:00)
    early EXCESS              (early-goal rate minus what their matches'
                               total goals would predict)
  Correlate each with the same team's next season. Early excess is the one
  that matters: near-zero correlation = no signal = stop.

Test 2 - Prediction. Predict "goal before 15:00" for each match from the
  two teams' previous 38 games only (no peeking ahead). Fit on train
  seasons, score on the validation season:
    A: league + each team's goals per match           (what the market knows)
    B: A + each team's early excess                    (our idea)
  If B doesn't beat A on unseen data, the idea has no edge.

Run from inside src/:
    python analyse_early_signal.py
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, brier_score_loss

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "config"))
import config  # noqa: E402

IN_CSV = os.path.join("..", "data", "clean", "goal_times.csv")
REPORT = os.path.join("..", "reports", "early_signal.txt")
WINDOW = 38            # previous matches used for each team's form
MIN_PRIOR = 10         # need at least this many previous matches
MIN_SEASON = 20        # team-seasons with fewer matches are left out of Test 1
SEED = 424410
LINES = []


def say(text=""):
    print(text)
    LINES.append(text)


def load():
    df = pd.read_csv(IN_CSV)
    df = df[df["total_matches_score"] == 1].copy()
    df["kickoff"] = pd.to_datetime(df["kickoff_utc"])
    df = df.sort_values("kickoff").reset_index(drop=True)
    used = set(config.TRAIN_SEASONS + config.VALIDATION_SEASONS)
    df = df[df["season"].isin(used)].reset_index(drop=True)
    df["k"] = df["total_goals"].clip(upper=6)
    return df


def expected_table(df):
    """P(goal before 15:00 | league, total goals) from TRAIN seasons only."""
    tr = df[df["season"].isin(config.TRAIN_SEASONS)]
    return tr.groupby(["league", "k"])["goal_before_15"].mean()


def long_format(df, table):
    """One row per team per match."""
    df = df.copy()
    df["expected"] = [table.get((lg, k), np.nan) for lg, k in zip(df["league"], df["k"])]
    df["excess"] = df["goal_before_15"] - df["expected"]
    cols = ["espn_id", "league", "season", "kickoff", "goal_before_15", "total_goals",
            "expected", "excess"]
    home = df[cols + ["home_team"]].rename(columns={"home_team": "team"})
    away = df[cols + ["away_team"]].rename(columns={"away_team": "team"})
    return pd.concat([home, away]).sort_values(["team", "kickoff"]).reset_index(drop=True)


def bootstrap_r(x, y, n=2000):
    rng = np.random.default_rng(SEED)
    x, y = np.asarray(x), np.asarray(y)
    rs = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        rs.append(np.corrcoef(x[i], y[i])[0, 1])
    return np.percentile(rs, [2.5, 97.5])


def test_persistence(long):
    say("=" * 70)
    say("TEST 1 - Does it carry over to next season? (same team, same league)")
    say("=" * 70)
    ts = (long.groupby(["league", "team", "season"])
              .agg(n=("espn_id", "size"), gpm=("total_goals", "mean"),
                   early=("goal_before_15", "mean"), excess=("excess", "mean"))
              .reset_index())
    ts = ts[ts["n"] >= MIN_SEASON]
    order = {s: i for i, s in enumerate(sorted(ts["season"].unique()))}
    ts["si"] = ts["season"].map(order)
    nxt = ts.copy()
    nxt["si"] -= 1
    pairs = ts.merge(nxt, on=["league", "team", "si"], suffixes=("", "_next"))
    say(f"{len(pairs)} team-season pairs\n")
    say(f"{'measure':<30}{'r':>7}   95% range")
    for col, label in [("gpm", "goals per match (benchmark)"),
                       ("early", "early-goal rate"),
                       ("excess", "early EXCESS  <- the one")]:
        r = np.corrcoef(pairs[col], pairs[f"{col}_next"])[0, 1]
        lo, hi = bootstrap_r(pairs[col], pairs[f"{col}_next"])
        say(f"{label:<30}{r:>7.3f}   {lo:+.3f} to {hi:+.3f}")
    sd = ts["excess"].std()
    noise = np.sqrt((ts["early"] * (1 - ts["early"]) / ts["n"]).mean())
    say(f"\nSpread of team-season early excess: {sd:.3f}")
    say(f"Spread expected from pure luck:     {noise:.3f}")
    say("(if these are about equal, team differences are mostly luck)")


def rolling_features(df, long):
    """Each team's previous-WINDOW-match averages, using only earlier matches."""
    long = long.copy()
    g = long.groupby("team", group_keys=False)
    for col, name in [("total_goals", "gpm"), ("excess", "exc"), ("goal_before_15", "early")]:
        long[name] = g[col].apply(lambda s: s.shift(1).rolling(WINDOW, min_periods=MIN_PRIOR).mean())
    long["prior"] = g.cumcount()
    feats = long[["espn_id", "team", "gpm", "exc", "early", "prior"]]
    out = df.merge(feats.add_suffix("_h"), left_on=["espn_id", "home_team"],
                   right_on=["espn_id_h", "team_h"])
    out = out.merge(feats.add_suffix("_a"), left_on=["espn_id", "away_team"],
                    right_on=["espn_id_a", "team_a"])
    return out.dropna(subset=["gpm_h", "gpm_a", "exc_h", "exc_a"])


def test_prediction(df, long):
    say("\n" + "=" * 70)
    say("TEST 2 - Does it predict unseen matches? (validation season)")
    say("=" * 70)
    data = rolling_features(df, long)
    leagues = pd.get_dummies(data["league"], prefix="lg", drop_first=True).astype(float)
    data = pd.concat([data, leagues], axis=1)
    lg_cols = list(leagues.columns)
    tr = data[data["season"].isin(config.TRAIN_SEASONS)]
    va = data[data["season"].isin(config.VALIDATION_SEASONS)]
    y_tr, y_va = tr["goal_before_15"], va["goal_before_15"]
    say(f"train {len(tr)} matches, validation {len(va)} matches "
        f"(goal before 15:00 in {y_va.mean():.1%} of validation matches)\n")

    models = {
        "base rate only": None,
        "A  league + goals per match": lg_cols + ["gpm_h", "gpm_a"],
        "B  A + early excess": lg_cols + ["gpm_h", "gpm_a", "exc_h", "exc_a"],
    }
    preds = {}
    say(f"{'model':<30}{'log loss':>10}{'Brier':>9}")
    for name, cols in models.items():
        if cols is None:
            p = np.full(len(va), y_tr.mean())
        else:
            m = LogisticRegression(C=1.0, max_iter=1000).fit(tr[cols], y_tr)
            p = m.predict_proba(va[cols])[:, 1]
            if name.startswith("B"):
                coefs = dict(zip(cols, m.coef_[0]))
        preds[name] = p
        say(f"{name:<30}{log_loss(y_va, p):>10.4f}{brier_score_loss(y_va, p):>9.4f}")

    pa, pb = preds["A  league + goals per match"], preds["B  A + early excess"]
    ya = y_va.to_numpy()
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(2000):
        i = rng.integers(0, len(ya), len(ya))
        diffs.append(log_loss(ya[i], pa[i], labels=[0, 1]) - log_loss(ya[i], pb[i], labels=[0, 1]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    say(f"\nB better than A by {np.mean(diffs):+.4f} log loss (95% range {lo:+.4f} to {hi:+.4f})")
    say("  range includes 0 -> no reliable improvement")
    say(f"Early-excess coefficients in B: home {coefs['exc_h']:+.2f}, away {coefs['exc_a']:+.2f}")

    say("\nThe matches B rates LEAST likely to have an early goal (our betting pool):")
    v = va.assign(pa=pa, pb=pb)
    v["band"] = pd.qcut(v["pb"], 10, labels=False, duplicates="drop")
    tab = (v.groupby("band").agg(matches=("espn_id", "size"), model_B=("pb", "mean"),
                                 model_A=("pa", "mean"), actual=("goal_before_15", "mean")))
    for c in ("model_B", "model_A", "actual"):
        tab[c] = (tab[c] * 100).round(1)
    tab.index = [f"{i + 1}{' (lowest)' if i == 0 else ''}" for i in tab.index]
    say(tab.head(3).to_string())
    say("  Edge needs 'actual' to sit clearly below 'model_A' in the lowest bands.")


def main():
    df = load()
    say(f"{len(df)} score-checked matches, seasons {df['season'].min()} to {df['season'].max()} "
        f"(test seasons {', '.join(config.TEST_SEASONS)} held back)")
    table = expected_table(df)
    long = long_format(df, table)
    test_persistence(long)
    test_prediction(df, long)
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(LINES) + "\n")
    print(f"\nSaved to {REPORT}")


if __name__ == "__main__":
    main()
