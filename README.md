# first15-under: early-goal trading model

Back **Under 2.5 goals** on the Betfair Exchange before kick-off and **green up at 15 minutes** if the game is still 0-0.

## The idea, and the catch
If the market is fair, this trade is worth nothing on its own. A goalless 15 minutes shortens the Under price (a small win about 70% of the time), and an early goal blows it out (a bigger loss about 30% of the time). These net to roughly zero, and commission takes the rest.

The edge has to come from **finding matches where an early goal is less likely than the market thinks**. The pre-match Under 2.5 price reflects the full-match goal expectation. The in-play price at 15' reflects how the market thinks goals are spread over 90 minutes. So the target is **back-loaded matches**: games whose goals come late compared with their overall goal rate.

## Competitions
Phase 1: Premier League, La Liga, Serie A, Bundesliga, Ligue 1.
Possible later: Championship, Eredivisie, Champions League, Europa League.

## Plan
1. **Goal times data**: ESPN's public scoreboard data (time of every goal, in seconds) for the top 5 leagues, 2017/18 onwards. `src/download_goal_times.py`
2. **Is there any signal?** Do team and league early-goal rates persist from one season to the next once total goal expectation is accounted for? If not, stop here.
3. **Prices**: Betfair historic data (free Basic tier, last traded price every minute) for the Under 2.5 price at kick-off and at 15'.
4. **Model**: P(no goal before 15') per match, compared with what the market's price move implies.
5. **Backtest**: walk-forward, 2% commission, slippage, and the price after a goal suspension (worse than the live price at the moment of the goal).
6. **Paper-trade** with the same rules as over2.5: no real money until it beats the market over 200+ trades.

## How we work
Same as over2.5: Claude writes and tests a script and copies it into `src/`. Brian runs it in the Anaconda Prompt (`conda activate over25`, `cd ...\first15-under\src`), pastes the output, and runs the git commands.

Raw and clean data are gitignored (kept private).
