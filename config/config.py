# Project configuration - single source of truth for key values

# Strategy
EARLY_WINDOW_MIN = 15          # exit (green up) at this minute if still 0-0
COMMISSION_RATE = 0.02         # Betfair Exchange commission on net market winnings (same as over2.5)
MIN_EDGE = 0.03                # minimum edge before a trade is considered (to be tuned in R&D only)

# A goal "in the first 15 minutes" = ESPN clock < 15:00 (900 seconds).
# Raw goal times in seconds are always stored so this can change.

# Seasons (time-based split, decided up front - do not change after seeing test results)
TRAIN_SEASONS = ["2017/18", "2018/19", "2019/20", "2020/21", "2021/22", "2022/23"]
VALIDATION_SEASONS = ["2023/24"]
TEST_SEASONS = ["2024/25", "2025/26"]

# Competitions (agreed 28 Nov 2026): start with the top 5 leagues.
# Goal times from ESPN's public scoreboard data (Understat dropped - down since Nov 2026);
# prices at kick-off / 15' from Betfair historic data.
# Possible later phase:
LATER_COMPETITIONS = ["Championship", "Eredivisie", "Champions League", "Europa League"]

# our league name -> ESPN league slug
LEAGUES = {
    "Premier League": "eng.1",
    "La Liga": "esp.1",
    "Serie A": "ita.1",
    "Bundesliga": "ger.1",
    "Ligue 1": "fra.1",
}
