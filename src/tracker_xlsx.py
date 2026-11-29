"""
Builds reports/first15_tracker.xlsx from the paper log + ESPN results.
Used by rate_fixtures.py and check_results.py - not run on its own.

Sheets:
  Ratings  - every rated game: kickoff_utc, league, home_team, away_team,
             gpm_h, gpm_a, p_early_goal
  Results  - rated games that have finished: score, first goal time,
             early goal (Yes/No), won (Yes/No)
  Summary  - live formulas over Results: games, wins, win rate vs what
             the model predicted, overall and by rating band

"Won" = no goal before 15:00, i.e. the 15-minute Under trade greens up
in profit.
"""

import os
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

XLSX = os.path.join("..", "reports", "first15_tracker.xlsx")
FONT = Font(name="Arial", size=10)
BOLD = Font(name="Arial", size=10, bold=True)
HEAD_FILL = PatternFill("solid", fgColor="DDE4EE")
BAND_INPUT = Font(name="Arial", size=10, color="0000FF")   # blue = editable band limits


def _fmt_secs(s):
    if pd.isna(s):
        return "-"
    s = int(s)
    return f"{s // 60}:{s % 60:02d}"


def _write_table(ws, df, formats, widths):
    for c, name in enumerate(df.columns, 1):
        cell = ws.cell(row=1, column=c, value=name)
        cell.font, cell.fill = BOLD, HEAD_FILL
    for r, row in enumerate(df.itertuples(index=False), 2):
        for c, v in enumerate(row, 1):
            cell = ws.cell(row=r, column=c, value=None if pd.isna(v) else v)
            cell.font = FONT
            if df.columns[c - 1] in formats:
                cell.number_format = formats[df.columns[c - 1]]
    for c, name in enumerate(df.columns, 1):
        ws.column_dimensions[get_column_letter(c)].width = widths.get(name, 14)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def results_table(log, gt):
    gt = gt[gt["total_matches_score"] == 1]
    df = log.merge(gt[["espn_id", "home_goals", "away_goals", "first_goal_secs", "goal_before_15"]],
                   on="espn_id", how="inner")
    df = df.sort_values("kickoff_utc")
    return pd.DataFrame({
        "kickoff_utc": df["kickoff_utc"],
        "league": df["league"],
        "home_team": df["home_team"],
        "away_team": df["away_team"],
        "p_early_goal": df["p_early_goal"],
        "score": df["home_goals"].astype(int).astype(str) + "-" + df["away_goals"].astype(int).astype(str),
        "first_goal": df["first_goal_secs"].apply(_fmt_secs),
        "early_goal": df["goal_before_15"].map({1: "Yes", 0: "No"}),
        "won": df["goal_before_15"].map({1: "No", 0: "Yes"}),
    })


def write_workbook(log, gt):
    wb = Workbook()
    widths = {"kickoff_utc": 17, "league": 15, "home_team": 26, "away_team": 26,
              "gpm_h": 8, "gpm_a": 8, "p_early_goal": 12, "score": 8,
              "first_goal": 10, "early_goal": 11, "won": 7}

    ws = wb.active
    ws.title = "Ratings"
    rat = log.sort_values(["kickoff_utc", "p_early_goal"]).reindex(
        columns=["kickoff_utc", "league", "home_team", "away_team", "gpm_h", "gpm_a", "p_early_goal"])
    _write_table(ws, rat, {"gpm_h": "0.00", "gpm_a": "0.00", "p_early_goal": "0.0%"}, widths)

    res = results_table(log, gt)
    ws = wb.create_sheet("Results")
    _write_table(ws, res, {"p_early_goal": "0.0%"}, widths)

    ws = wb.create_sheet("Summary")
    ws.column_dimensions["A"].width = 34
    for col in "BCDEFG":
        ws.column_dimensions[col].width = 13
    P, E, W = "Results!$E:$E", "Results!$H:$H", "Results!$I:$I"
    rows = [
        ("Games finished", f"=COUNTA(Results!$A:$A)-1", "0"),
        ("Won (no goal before 15:00)", f'=COUNTIF({W},"Yes")', "0"),
        ("Lost (goal before 15:00)", f'=COUNTIF({W},"No")', "0"),
        ("Win rate - actual", '=IF(B2=0,"-",B3/B2)', "0.0%"),
        ("Win rate - model predicted", f'=IF(B2=0,"-",1-AVERAGE({P}))', "0.0%"),
        ("Early-goal rate - actual", '=IF(B2=0,"-",B4/B2)', "0.0%"),
        ("Early-goal rate - model predicted", f'=IF(B2=0,"-",AVERAGE({P}))', "0.0%"),
    ]
    ws["A1"], ws["B1"] = "Overall", "Value"
    for r, (label, formula, fmt) in enumerate(rows, 2):
        ws.cell(row=r, column=1, value=label).font = FONT
        cell = ws.cell(row=r, column=2, value=formula)
        cell.font, cell.number_format = FONT, fmt

    top = len(rows) + 4
    heads = ["By rating band", "From", "To (under)", "Games", "Predicted early",
             "Actual early", "Won"]
    for c, h in enumerate(heads, 1):
        ws.cell(row=top, column=c, value=h)
    bands = [("Lowest rated", 0, 0.28), ("Middle", 0.28, 0.32), ("Highest rated", 0.32, 1)]
    for i, (name, lo, hi) in enumerate(bands, top + 1):
        ws.cell(row=i, column=1, value=name).font = FONT
        for col, v in ((2, lo), (3, hi)):
            cell = ws.cell(row=i, column=col, value=v)
            cell.font, cell.number_format = BAND_INPUT, "0%"
        rng = f'{P},">="&$B{i},{P},"<"&$C{i}'
        ws.cell(row=i, column=4, value=f"=COUNTIFS({rng})").number_format = "0"
        ws.cell(row=i, column=5, value=f'=IFERROR(AVERAGEIFS({P},{rng}),"-")').number_format = "0.0%"
        ws.cell(row=i, column=6, value=f'=IF($D{i}=0,"-",COUNTIFS({rng},{E},"Yes")/$D{i})').number_format = "0.0%"
        ws.cell(row=i, column=7, value=f'=COUNTIFS({rng},{W},"Yes")').number_format = "0"
        for c in range(4, 8):
            ws.cell(row=i, column=c).font = FONT

    notes = top + len(bands) + 2
    for k, text in enumerate([
        "Won = no goal before 15:00 (the 15-minute Under 2.5 trade greens up in profit).",
        "Accurate model: 'actual' close to 'predicted' in each band, and the lowest band clearly lowest.",
        "Band limits in blue can be changed. The workbook is rebuilt every time a script runs.",
        "Fewer than ~200 finished games: differences of several % are still just luck.",
    ]):
        ws.cell(row=notes + k, column=1, value=text).font = Font(name="Arial", size=9, italic=True)
    for r in (1, top):
        for c in range(1, 8):
            cell = ws.cell(row=r, column=c)
            if cell.value is not None:
                cell.font, cell.fill = BOLD, HEAD_FILL
    for row in ws.iter_rows(min_row=1, max_row=notes - 1, min_col=2, max_col=7):
        for cell in row:
            cell.alignment = Alignment(horizontal="right")
    wb.move_sheet("Summary", offset=-2)
    wb.active = 0

    os.makedirs(os.path.dirname(XLSX), exist_ok=True)
    try:
        wb.save(XLSX)
    except PermissionError:
        print(f"\nCould not save {XLSX} - close it in Excel and run again.")
        return None
    print(f"Saved {XLSX} ({len(rat)} rated, {len(res)} finished)")
    return res
