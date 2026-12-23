# Can the model beat the betting market? Results so far

All numbers are walk-forward: each test season is predicted by models trained
only on earlier seasons, and every comparison is on the same games. Brier
differences are model minus market (negative = better than the market), with
paired bootstrap 95% intervals. Lines are the median over sportsbooks with the
bookmaker's margin removed (power method); prediction sites (numberfire,
teamrankings, accuscore) and ESPN's own consensus entry are excluded.

## The market

| Season | Opening line Brier | Closing line Brier | Close minus open |
|---|---|---|---|
| 2023-24 | 0.2029 | 0.1993 | −0.0037 (CI excludes 0) |
| 2024-25 | 0.2065 | 0.2012 | −0.0052 (CI excludes 0) |
| 2025-26 | 0.2017 | 0.1974 | −0.0043 (CI excludes 0) |

The close is better than the open in every season: news that arrives during
the day (injuries, rest) is worth about 0.004-0.005 Brier. Recalibrating the
close (favorite-longshot bias) gains nothing.

## Our models against the market

`scripts/market_eval.py`. "Stacked" = a head over two inputs, the line's
log-odds and an out-of-fold logistic model of the 25 game features.

| Pre-game availability (honest) | 2023-24 | 2024-25 | 2025-26 |
|---|---|---|---|
| EQUINE stack vs close | +0.0006 | +0.0000 | +0.0003 |
| Logistic stack vs close | +0.0001 | −0.0004 | −0.0001 |
| EQUINE stack vs open | +0.0012 | −0.0002 | +0.0005 |
| Logistic stack vs open | +0.0002 | −0.0005 | −0.0003 |

No interval excludes zero: **the stacked model matches the closing line and
does not beat either line.** The features' weight in the stack is about −0.08
next to the close and +0.09..+0.13 next to the open: they hold a little
information the opening line has not priced, not enough to show up as a
measurable gain.

With *hindsight* availability (who actually played) the logistic stack beat
the open in 2024-25 (−0.0012, CI excludes 0) and the features' weight next to
the open was +0.22..+0.28. That edge came from late scratches nobody knew at
prediction time, so the open-line model was not deployed.

## What changed EQUINE's numbers

- Given the 25 features and the line together, EQUINE's GP drowned the line
  (Brier 0.212 vs the close's 0.199 in 2023-24). Stacking fixed it.
- EquineGP LayerNorms its embedding before the random-feature GP; for a
  one- or two-dimensional input like a stacked log-odds that discards the
  magnitude. With it off and the mean-field factor at pi/8 (SNGP's value),
  the EQUINE stack went from not beating the (hindsight-era) open at all to
  beating it by 0.00065 (`scripts/stack_sweep.py`).

## Injury-report history

141,289 rows from 1,612 game days, 2018-19..2025-26 (Wayback Machine and
the NBA CDN). Players on a team's pre-game roster (in its previous 10 games)
listed Doubtful logged minutes 2.0% of the time, Questionable 52.6%,
Probable 90.9% (2019-20..2025-26).

Until 2026-10-29 the parser put most players in reports to 2022-23 under
the wrong team: those PDFs' text comes out top-down, newer ones bottom-up,
and it always read bottom-up, so each player took the team named on the
row below (LaVine and Caruso under Miami, Bulls at Heat). 23-26% of
2018-19..2022-23 rows had the right team, so about three in four reported
injuries in those training seasons never reached the availability and
impact features; 2023-24 on was right (98%). Fixed (each page's order is
read from where its column header sits; a test on a 2022 report) and
rebuilt from the cached PDFs: 97-99% right in every season, 2023-24..
2025-26 files unchanged. Same inputs otherwise, the fix moves the test
seasons' Brier by:

| | 2023-24 | 2024-25 | 2025-26 | pooled (95% interval) |
|---|---|---|---|---|
| EQUINE, no line | -0.0015 | -0.0013 | -0.0010 | -0.0013 (-0.0022, -0.0003) |
| Logistic | -0.0016 | -0.0011 | -0.0003 | -0.0010 (-0.0017, -0.0003) |
| EQUINE with the line | +0.0001 | -0.0001 | +0.0001 | +0.00005 (-0.00002, +0.00012) |

The stand-alone models gain; the published stack, which leans on the line,
does not move. Sections written before the fix keep their numbers: each
compared its models on the same inputs.

Since 2026-11-14 the history is no longer committed (the rows are the
league's data): each run rebuilds it (`src/nbapredicts/injury_history.py`)
from sportsdataverse's free parsed copy of every version of the report,
with the last four game days from the league's PDFs. The copy has every
version, so each day's last report by 6:30 PM ET is the true one rather
than the last the Wayback Machine happened to keep (the two picked the same
version on 76% of days). The same backtest, committed history vs rebuilt:
features-only EQUINE 0.20424 -> 0.20395 Brier pooled (better each season),
logistic 0.20487 -> 0.20465, the published stack unchanged.

Reports were also stamped 30 minutes early. Until 2025-12-21 the league
named each file for the hour (`05PM`) and posted it at half past: the PDF
prints "as of 05:30 PM" and the CDN's Last-Modified time is 5:30 PM ET
(checked 2019-2026). With the true times, a few afternoon games no longer
see a report posted after their tip-off; features-only EQUINE moves +0.0001
Brier (the small leak gone) and the stack is unchanged.

Before the official report's history (2012-13 to 2018-12-16), training
games count every player as available. `scripts/availability_2012_18.py`
filled them from archived ESPN and CBS injury pages (the latest copy before
tip-off, at most 36 hours old; 26,207 rows on 923 of 1,307 game days, ESPN's
Out / Day-To-Day as listed, CBS's wording translated). It did not help:

| Brier, 2012-18 archive added minus without | 2023-24 | 2024-25 | 2025-26 |
|---|---|---|---|
| Features-only EQUINE | +0.00002 | -0.00002 | +0.00040 |
| Logistic | -0.00016 | +0.00008 | -0.00010 |
| Published stack | +0.00005 | +0.00000 | +0.00005 |

Not deployed: a third of the days have no copy, and ESPN's catch-all
Day-To-Day is a weak signal next to the official report's statuses.

## Player impact (minutes-weighted plus-minus)

`scripts/impact_eval.py`. Game-level adjusted plus-minus ratings (ridge 5,
two-year half-life, refit monthly on earlier games only), projected minutes
and the injury report give each team's expected strength in points of
margin. Rating quality on the next month's games with actual minutes: margin
MAE 11.16, correlation 0.475, 68.2% winners.

| Brier | 2023-24 | 2024-25 | 2025-26 |
|---|---|---|---|
| Logistic, 25 features | 0.2096 | 0.2078 | 0.2048 |
| Logistic, + impact | 0.2082 | 0.2063 | 0.2040 |
| Stack + impact vs close | +0.0001 | −0.0003 | −0.0001 |
| Stack + impact vs open | −0.0003 | −0.0003 | −0.0001 |

The impact features improve the stand-alone model every season; next to
either line they add nothing measurable (feature weight next to the open
0.05-0.10). The opening line already prices roster strength. Since
2026-10-30 the ratings are the average of these and stint-level ratings
("Stint-level RAPM from play-by-play", below).

## Features-only EQUINE

`scripts/equine_features_sweep.py`. With the impact features, EquineGP's
defaults (LayerNorm on GP features, mean-field factor 25) gave Brier 0.2139;
without the LayerNorm and with pi/8, 0.2070 (logistic 0.2061). Those are now
the defaults.

## Final backtest (published, 2023-24..2025-26)

| Season | EQUINE with the line | Closing line | EQUINE, no line | Logistic | Elo |
|---|---|---|---|---|---|
| 2023-24 | 68.8% / 0.2002 | 68.9% / 0.1993 | 67.0% / 0.2058 | 66.2% / 0.2061 | 64.4% / 0.2182 |
| 2024-25 | 69.5% / 0.2012 | 69.3% / 0.2012 | 69.2% / 0.2040 | 68.6% / 0.2045 | 64.7% / 0.2185 |
| 2025-26 | 68.5% / 0.1978 | 68.5% / 0.1974 | 68.5% / 0.2029 | 67.8% / 0.2040 | 67.4% / 0.2110 |

(accuracy / Brier; rerun 2026-11-01 with the mirrored, spectral-norm
features-only model, below; on 2026-10-30, before it, EQUINE without the line
had 0.2070 / 0.2045 / 0.2040). By EQUINE's GP-variance tercile the no-line model picked 61.7%, 66.9% and 76.1%
correctly (most ordinary to rarest), calibration error 0.030, 0.024, 0.034. With the current settings, high variance marks
rare, mostly lopsided matchups, which are easier to call; with EquineGP's
defaults (LayerNorm, mean-field 25) the order had been reversed (75/65/60%).

## TimesFM's score as a winner pick

`scripts/timesfm_margin.py`. TimesFM forecasts each team's points from that
team's own series (plus home/away, the opponent's defensive rating and rest),
so the margin it implies is a separate opinion about the winner. One-step,
zero-shot forecasts for every game of 2018-19..2025-26; test seasons scored on
games with a closing line, everything fit on earlier seasons only.

| Season | TimesFM picks right | EQUINE (with the line) | Disagree | EQUINE right when they disagree |
|---|---|---|---|---|
| 2021-22 | 59.5% | 68.1% | 25% | 221 of 328 |
| 2022-23 | 58.3% | 65.8% | 36% | 285 of 471 |
| 2023-24 | 60.7% | 68.7% | 27% | 232 of 358 |
| 2024-25 | 64.4% | 69.6% | 22% | 183 of 297 |
| 2025-26 | 64.4% | 68.7% | 21% | 166 of 276 |

As a third input to the stack, the TimesFM margin gets a weight of about
-0.01 per point and changes the logistic stack's Brier by -0.0002..+0.0005
(only 2021-22's -0.0002 excludes zero); the EQUINE stack with it lands
-0.0005..+0.0013 from the published one, no interval excluding zero. Margin MAE: TimesFM
11.0-11.9 points, EQUINE's win probability read as points 10.0-11.1, closing
spread 9.8-11.0.

Keeping TimesFM's total and splitting it by EQUINE's pick (margin = about 6.3 x
the pick's log-odds, the market's own spread-to-odds slope) lowered the
team-points MAE every season: 9.74 to 9.43, 9.44 to 9.10, 9.78 to 9.46, 9.49
to 9.29, 9.79 to 9.56. That is what the page now shows, so its projected
score always agrees with the pick.

## Training on recent seasons only

`scripts/train_window.py`. The game features are team-level and live
predictions use ESPN's current rosters, so retired players never enter a
prediction; dropping them from history would break the plus-minus fit (every
player on the floor has to be in it) and, in a backtest, use knowledge of who
was still playing years later. The real question is whether old seasons teach
relationships that no longer hold. Brier of the published stack trained on the
last N seasons, minus training on everything since 2013-14:

| Window | 2023-24 | 2024-25 | 2025-26 |
|---|---|---|---|
| Last 8 seasons | -0.0003 | +0.0000 | +0.0002 |
| Last 5 seasons | -0.0000 | +0.0005 | +0.0005 |
| Last 3 seasons | +0.0009 (worse) | +0.0004 | +0.0014 (worse) |

No window helps; the last three seasons alone are worse in two of three
(intervals exclude zero). The feature model alone is mixed (last five seasons:
-0.0005, -0.0016, +0.0011). Training stays on every season.

## Injury reports published after tip-off

The history keeps each day's report from 6:30 PM ET, which comes after the
tip-off of about one game in ten (9.7% of 9,405 games on report days:
afternoon weekend and holiday games). Until 2026-10-28 those games' pre-game
availability read that report anyway; now a game only sees report rows
published before it starts (`features.pregame_rosters`), which on such days
usually leaves the previous day's report. Numbers in the sections above were
computed before this change; the final backtest above was rerun with it
(EQUINE with the line moved by at most 0.0001 Brier).

## 2026-27 games from before the page went live

The season began on Oct 20; the daily job's first slate was Oct 27.
`nbapredicts backfill` predicted the 52 games in between after the fact, each
day with both EQUINE models refit on the games before it, that day's injury
report as of 6:30 PM ET (only rows published before each tip-off), the
closing line, and zero-shot TimesFM. They are flagged `backfilled` in the
prediction log and marked on the page. Through Oct 27: 37 of 52 right
(the closing line also 37), plus 3 of 4 published before tip-off.

## NVIDIA Kumo-Forecast against TimesFM

`scripts/kumo_compare.py` and `scripts/kumo_infer.py`. Kumo-Forecast
(nvidia/Kumo-Forecast, Apache-2.0; formerly NV-Tesseract) is a MOMENT-1-large
encoder with a forecasting head trained on the Monash archive. It reads a
512-point window and takes no covariates known before the game. Scored on
2025-26, one step ahead, on the same rows as the published TimesFM backtest:
every team's points (2,636) and the 3,000-appearance player sample (seed 0).
Cross-channel checkpoint, direct mode, Apple GPU. Mean absolute error; the
last column is Kumo minus TimesFM alone with its bootstrap 95% interval.

| Forecast | TimesFM + XReg (page) | TimesFM alone | Recent average | Kumo | Kumo vs TimesFM alone |
|---|---|---|---|---|---|
| Team points | 9.79 | 10.37 | 10.35 | 10.73 | +0.35 (+0.22, +0.48) |
| Game total | 15.38 | 16.08 | 16.10 | 16.48 | +0.40 (+0.11, +0.70) |
| Player points | 4.56 | 4.57 | 4.58 | 4.66 | +0.10 (+0.04, +0.15) |
| Player rebounds | 1.87 | 1.87 | 1.91 | 1.93 | +0.06 (+0.03, +0.08) |
| Player assists | 1.33 | 1.34 | 1.37 | 1.39 | +0.05 (+0.03, +0.07) |
| Player threes | 0.87 | 0.87 | 0.90 | 0.91 | +0.04 (+0.03, +0.06) |

Kumo is worse than TimesFM on every row, with or without TimesFM's
covariates, and worse than the recent average too. Picking the side it gives
more points gets 56.1% of winners (TimesFM + XReg 64.4%). Player rows use
Kumo with each window z-scored by its own mean and spread; with the released
standardizer (one mean and spread, -5.67 and 8.69) player errors are far
larger (points 5.43), team errors identical. Half the player histories are
shorter than 256 games and padded (masked); restricted to the 1,512 with at
least 256, Kumo still trails TimesFM alone by 0.04-0.13. Its head was trained
to forecast 72 steps of smooth sensor and energy series from about 3 million
points, and per-game box-score counts are neither. TimesFM stays.

As an extra input next to TimesFM (`kumo_compare.py stack`): least squares
of the actual on TimesFM and Kumo, fit on 2025-26 games before Feb 1 and
scored on the rest, against the same fit on TimesFM alone. Kumo changed the
mean absolute error by +0.010 for team points (worse; interval +0.001 to
+0.021), -0.005 for player points, +0.004 rebounds, +0.002 assists (none
excluding zero) and -0.006 threes (-0.009 to -0.002). It reads the same
history TimesFM does, so it has little to add, and a forecast made further
ahead from that history has less; it is not wired in.

Two refinements, so the comparison is not of an untuned Kumo:

- Weights that follow each model's error (`kumo_compare.py adaptive`): each
  game day the combination is re-fit on the previous 600 team-game (300
  player-game) forecasts, either by least squares or by inverse squared
  recent error. Against TimesFM alone, team points: -0.012 (interval -0.07
  to +0.05) and +0.20 (worse); player stats: least squares +0.03 to +0.06
  (worse, the recent-window refit itself hurts), inverse error -0.005 to
  +0.013 (assists and threes worse, intervals excluding zero).
- Kumo retrained on NBA data (`kumo_finetune.py`): its MOMENT encoder stays
  frozen and its next-game output is retrained on the same windows as
  TimesFM's fine-tune (8,000 from team and player series in the three
  seasons before 2025-26, 15% held out, best epoch kept: held-out error 4.054
  to 4.035). On 2025-26 it improves on released Kumo but still trails:
  team points 10.51 (TimesFM alone 10.37, with covariates 9.79), player
  points 4.67 (4.57), rebounds 1.89 (1.87), assists 1.36 (1.34), threes 0.89
  (0.87); every gap to TimesFM alone excludes zero except rebounds (+0.018,
  -0.004 to +0.038). TimesFM's own fine-tuned head, on the same rows: 9.75,
  4.57, 1.85, 1.33, 0.87.

## NVIDIA Kumo Tabular, TabICLv2 and Kumo Relational against EQUINE

`scripts/kumo_tabular.py`. In-context learners from NVIDIA's
structured-data-models 0.2.1 (Kumo weights OpenMDW-1.1): they read labeled
games and predict new ones without training. Same pre-game inputs and test
games as EQUINE, each test season predicted from the four seasons before it
(the in-context cost grows with the square of the rows; EQUINE trained on
the last five seasons matched training on all of them, see above), eight
estimators, Apple GPU. Kumo Relational also reads one row per player on each
roster (pre-game form, plus-minus rating, projected minutes, chance of
playing) instead of the summed roster features. Brier:

| | 2023-24 | 2024-25 | 2025-26 |
|---|---|---|---|
| EQUINE, no line | 0.2097 | 0.2067 | 0.2054 |
| Kumo Tabular, no line | 0.2098 | 0.2060 | 0.2039 |
| TabICLv2, no line | 0.2090 | 0.2062 | 0.2040 |
| Kumo Relational, no line | 0.2166 | 0.2115 | 0.2080 |
| EQUINE with the line (published) | 0.2000 | 0.2013 | 0.1977 |
| Closing line | 0.1993 | 0.2012 | 0.1974 |
| Kumo Tabular with the line | 0.1996 | 0.2009 | 0.1976 |
| TabICLv2 with the line | 0.2000 | 0.2012 | 0.1988 |
| Kumo Relational with the line | 0.2093 | 0.2064 | 0.2054 |

Kumo Tabular and TabICLv2 match EQUINE: every difference from it is inside
its interval (Kumo Tabular minus EQUINE without the line +0.0001, -0.0008,
-0.0015; with it -0.0003, -0.0004, -0.0001). Kumo Relational is worse in all
six (intervals exclude zero in five): reading players itself does worse than
the hand-built availability and impact features.

As a third stack input next to the line and stage 1 (Kumo Tabular's
walk-forward predictions from 2016-17 on): weight 0.02-0.04, logistic-stack
Brier unchanged to 0.0001, EQUINE head with it +0.0002, -0.0002, +0.0013
against the published one (no interval excluding zero). Like every input so
far, it holds nothing the closing line has not priced. Not deployed.

## Liquid AI d1-2B (LFM3) against EQUINE

`scripts/lfm3_d1.py`, results in `lfm3_d1.json`. d1-2B is the decision model
of Liquid AI's LFM3 release (October 2026; LFM Open License v1.0, which
allows commercial use below $10M annual revenue): it reads a state and
answers yes/no questions in one forward pass with a probability Liquid AI
calibrated on its own data. Zero-shot, revision 10e7671, float16 on the M1's
GPU (1.1 s a game). Each game's state is the same 28 pre-game features EQUINE
reads, under descriptive names (`net_rating_last_30_games_home_minus_away`),
with no team names, dates or ids, since LFM3's pretraining text can include
these seasons' results; the question is whether the home team wins. "With
the line" adds the closing line's home win probability to the state.
"Recalibrated" refits the answer's log-odds (slope and intercept) on the
season before. Brier:

| | 2023-24 | 2024-25 | 2025-26 |
|---|---|---|---|
| EQUINE, no line | 0.2097 | 0.2067 | 0.2054 |
| d1-2B, no line | 0.2454 | 0.2395 | 0.2387 |
| d1-2B, no line, recalibrated | 0.2271 | 0.2199 | 0.2175 |
| EQUINE with the line (published) | 0.2000 | 0.2013 | 0.1977 |
| Closing line | 0.1993 | 0.2012 | 0.1974 |
| d1-2B with the line | 0.2210 | 0.2186 | 0.2181 |
| d1-2B with the line, recalibrated | 0.2115 | 0.2064 | 0.2048 |

Worse than EQUINE in all twelve season-and-setting comparisons, every interval excluding zero
(recalibrated, no line: +0.017, +0.013, +0.012). Its answers follow the
strength gap (correlation 0.76-0.80 with EQUINE, 0.73-0.74 with the Elo
difference) but lean to the away team (mean 0.42-0.43 for the home team,
which won 55%) and are overconfident (recalibration slope 0.44-0.68). Given the
line, it does not defer to it: worse than the line by 0.017-0.022 raw and
0.005-0.012 recalibrated. Its no-line answer as an input next to the line
(logistic, fit on the d1 seasons before): weight -0.04 to +0.01, Brier
change under 0.0001 in each season. With team names and dates added
(2023-24, no line) it is worse, not better (+0.009, interval excluding
zero), so it shows no recall of these results. Not deployed.

d1 is built to read text, so the closer fit is the "text model" candidate
below: injury notes and news, which `text_log` has recorded since
2026-10-28 and which need a season of logs before they can be tested.

## d1-2B reading the injury report's reasons

`scripts/injury_text.py`, results in `injury_text.json`. Does the report's
reason column ("Injury/Illness - Left Ankle; Sprain", "G League - Two-Way"),
read by d1-2B, say who plays better than the status alone? Rows: rostered
players listed Questionable, Doubtful or Probable on the last report before
tip-off, 2019-20 on (12,369; 1,738-1,983 per test season); label: logged
minutes. Each test season is predicted from the seasons before. d1 sees only
the status and the reason (2,727 distinct pairs). Brier on those players:

| | 2023-24 | 2024-25 | 2025-26 |
|---|---|---|---|
| Current constants (0.03 / 0.5 / 0.9) | 0.1908 | 0.1858 | 0.1805 |
| Each status's training rate | 0.1897 | 0.1859 | 0.1801 |
| d1-2B | 0.3176 | 0.3075 | 0.2978 |
| d1-2B recalibrated within each status | 0.1901 | 0.1859 | 0.1801 |
| Logistic: status, games missed in a row, back-to-back, projected minutes, form | 0.1751 | 0.1798 | 0.1704 |
| ... + reason (category, body part, detail) | 0.1769 | 0.1802 | 0.1701 |
| ... + reason + d1 | 0.1770 | 0.1802 | 0.1700 |

d1 does not read the statuses: its mean answer is 0.27 for Probable (91%
play), 0.29 for Questionable, 0.32 for Doubtful (2%). Recalibrated within
each status it ties the status rates (+0.0005, +0.0000, +0.0000), and next
to the parsed reason it moves Brier by at most 0.0002 (rare reasons
included). The reason column itself adds nothing (+0.0018, +0.0005,
-0.0003, no interval excluding zero). What does help is the player's own
recent pattern: the logistic without the reason beats the status rates by
0.0146, 0.0061 and 0.0097 (every interval excluding zero), mostly on
Questionable players (0.249 to 0.230-0.245). Neither d1 nor the reason is
used.

That logistic as EQUINE's chance of playing (`injury_text.py equine`,
`injury_pplay_equine.json`): each season's listed players get it fit on the
seasons before (Brier on them 0.1752, 0.1796, 0.1705 against the constants'
0.1908, 0.1858, 0.1805), the availability and impact features are rebuilt
with it, and EQUINE is refit, all else as published. Change in Brier:

| | 2023-24 | 2024-25 | 2025-26 | pooled (95% interval) |
|---|---|---|---|---|
| EQUINE, no line | -0.0001 | -0.0001 | -0.0002 | -0.0001 (-0.0003, +0.0000) |
| Logistic | -0.0000 | +0.0000 | -0.0001 | -0.0000 (-0.0002, +0.0001) |
| EQUINE with the line | -0.0000 | -0.0000 | +0.0000 | -0.0000 (-0.0000, +0.0000) |

Listed players average one or two a game, and being right more often
about whether they play moves the team's expected strength little (availability changes 0.4-0.8 on average); the line already prices
the report. Not deployed: it would mean running the model at every daily
run for a change inside the noise.

## Stint-level RAPM from play-by-play

`scripts/rapm.py`, results in `rapm_rating_quality.json` and
`rapm_equine.json`. The impact features rate players by game-level adjusted
plus-minus (`impact.monthly_ratings`: each player's minutes against the
final margin, ridge 5, two-year half-life, refit monthly on earlier games).
ESPN's play-by-play splits each game into stints, the stretches with the
same ten players on the floor.

- Data: play-by-play for 18,178 games, 2012-13 on (4 not served), fetched
  once from ESPN's summary endpoint (the box-score history's volume) and
  kept compact (115 MB).
- Stints: period 1 opens with the box score's starters; later periods with
  the players who act before entering (older feeds skip substitutions
  between periods), filled from the previous period's lineup;
  substitutions that name only the player leaving ("enters the game for
  X") take the first teammate to act off the floor. Every game is checked
  against its box score (each player's minutes within 0.6 on average and 3
  at most, points equal to the final, five a side): 96.6% pass (87.5% in
  2012-13, 92.4% in 2017-18, 96-99% otherwise), median error 0.25 minutes
  (box minutes are whole numbers), 532,181 stints. A game that fails keeps
  its whole-game row.
- Ratings: same units (margin per 48 minutes on the floor), decay and
  monthly refit as production; stints weighted by length. The same solver
  on whole-game rows reproduces production's ratings (correlation 1.000).
  Ridge chosen on 2016-17..2022-23 only.

Each game's margin from the ratings as of its month and the minutes
actually played:

| | 2016-17..2022-23: MAE / corr | 2023-24..2025-26: MAE / corr / winners | MAE vs production (95%) |
|---|---|---|---|
| Game-level, ridge 5 (production) | 10.471 / 0.377 | 11.169 / 0.462 / 67.8% | |
| Game-level, ridge 15 | 10.393 / 0.380 | 11.172 / 0.457 / 67.8% | +0.003 (-0.053, +0.059) |
| Stint-level, ridge 45 | 10.396 / 0.384 | 11.306 / 0.439 / 67.4% | +0.136 (+0.021, +0.250) |
| Stint, shrunk toward game-level (ridge 300) | 10.452 / 0.388 | 11.171 / 0.465 / 68.0% | +0.001 (-0.020, +0.026) |
| Average of game-level and stint | 10.346 / 0.394 | 11.123 / 0.464 / 67.9% | -0.046 (-0.103, +0.012) |

As EQUINE's impact input (features rebuilt, EQUINE refit, all else as
published), change in Brier against production's ratings:

| Ratings | EQUINE, no line: 2023-24 / 2024-25 / 2025-26 | pooled (95%) | EQUINE with the line, pooled |
|---|---|---|---|
| Average | -0.0011 / -0.0010 / -0.0005 | -0.0009 (-0.0014, -0.0004) | +0.0001 (-0.0001, +0.0002) |
| Stint only | -0.0021 / -0.0010 / -0.0006 | -0.0012 (-0.0024, -0.0001) | +0.0002 (-0.0001, +0.0004) |
| Stint, shrunk | -0.0005 / -0.0005 / -0.0002 | -0.0004 (-0.0006, -0.0001) | +0.0000 (-0.0000, +0.0001) |

The stints help the features-only model in every variant, even the one
that predicted margins worse with actual minutes; the published stack does
not move. The features-only model is what the page shows when no line is
posted yet (7 of the first 32 live picks of 2026-27).

Deployed 2026-10-30, the average: `nbapredicts.stints` reads each new
final game's play-by-play once (a second request to the summary endpoint,
whose cached copy drops the plays), checks it against the box score and
keeps the stints in `data/stints` (50 MB of CSV for 2012-13..2025-26,
about 3.5 MB a season; a failed download is retried for three days).
`impact.monthly_ratings` fits both ratings in every run (14 s) and
averages them. The package code rebuilds the experiment's 532,181 stints
exactly and its ratings to 3e-14, and the published backtest moved as the
experiment did (above).

## Representations for EQUINE's GP head

`scripts/representation.py`, results in `representation.json`
(2023-24..2025-26) and `representation_confirm.json` (2021-22 and 2022-23,
not used to choose). A logistic regression on the 28 features tied the
features-only EQUINE, so its MLP embedding found nothing nonlinear. Each arm
changes only how the GP head's input is learned, through one training loop
that gives the production `winner.fit` predictions exactly for the baseline
(newest 8% of games held out for early stopping, temperature and the novelty
scale; a mirrored copy never enters that 8%). Training is stochastic, so
every arm ran on three seeds (five for the finalist on the confirmation
seasons); the baseline's seed-to-seed spread, the noise floor, is 0.0002
Brier on the main seasons and 0.0010 on the confirmation seasons.
Uncertainty: Spearman correlation of each game's GP variance with its
distance to the nearest training game (what the novelty flag should track).

| Arm | Change in Brier, 2023-24..2025-26 (95%) | Variance vs distance |
|---|---|---|
| Current features-only EQUINE (Brier 0.2049) | | 0.48 |
| Mirror: each training game also from the away side, predictions averaged over both | -0.0004 (-0.0009, +0.0002) | 0.44 |
| Spectral-norm residual encoder (SNGP's recipe) | +0.0003 (-0.0002, +0.0008) | 0.53 |
| **Mirror + spectral norm** | **-0.0006 (-0.0012, +0.00002)** | **0.57** |
| Margin pretraining, fine-tuned / frozen | +0.0006 (+0.0003, +0.0009) / +0.0003 (-0.0005, +0.0010) | 0.31 / 0.48 |
| Whole-outcome pretraining (14 box-score targets), fine-tuned / frozen | +0.0006 (+0.0002, +0.0010) / +0.0014 (+0.0006, +0.0024) | 0.28 / 0.36 |
| JEPA over the features (mask feature groups), fine-tuned / frozen | +0.0008 (+0.0003, +0.0012) / +0.0225 | 0.21 / 0.15 |
| Lineup encoder (Deep Sets over each expected rotation) | +0.0004 (-0.0008, +0.0016) | 0.45 |
| Sequence encoder (GRU over each team's last 10 game lines), instead of / with the summaries | +0.0007 (-0.0006, +0.0019) / +0.0006 (+0.0001, +0.0010) | 0.60 / 0.39 |
| Temporal JEPA on those sequences, fine-tuned / frozen | +0.0009 (-0.0004, +0.0022) / +0.0017 (+0.0003, +0.0032) | 0.51 / 0.44 |
| Mix: mirror, spectral norm, lineup and sequence models averaged | -0.0005 (-0.0010, +0.00004) | |

Mirror combined with the lineup, sequence, margin or outcome arms gave
-0.0002 to -0.0003. Mirror + spectral norm was better on every seed
(-0.0007, -0.0003, -0.0007), but it was chosen from about 20 arms on these
seasons and its interval touches zero, so the confirmation seasons, run
after choosing, are the test. There it is -0.0017
(-0.0028, -0.0007), better on all five seeds (-0.0014 to -0.0022), with
variance-distance correlation 0.57 (current 0.44); mirror alone -0.0016
(-0.0025, -0.0006). Against the logistic: the current model ties it on the
main seasons and was worse on the confirmation seasons (+0.0013); mirror +
spectral norm is -0.0006 (-0.0013, +0.0001) and -0.0004 (-0.0014, +0.0007).
The mix of four is no better than mirror + spectral norm alone.

With the line (the stack head), every arm is within the seed floor: mirror +
spectral norm -0.00001 (-0.0003, +0.0003).

So with about 15,000 games, richer targets and learned or self-supervised
encoders do not beat the 28 summaries; what helps is how the head is trained:
the game's symmetry (which doubles the data) and an encoder that keeps
distances. The gain is larger with less training data (the older
confirmation seasons). It improves the features-only pick (the live
fallback) and the novelty flag, not the published pick.

Deployed 2026-11-01 for the features-only model (`WinnerConfig` defaults:
`mirror=True`, `encoder="snres"`; the stack keeps a plain MLP). `winner.fit`
mirrors the training games after holding out the newest 8%, and
`WinnerModel.predict` averages each game with its mirror. The encoder is
registered with EQUINE's architecture registry
(`nbapredicts.sn_residual_mlp`), so `save`/`load` rebuild it from its recipe;
reloaded predictions are identical. The production code reproduces the
experiment's finalist exactly (difference 0.0) and leaves the stack's
predictions unchanged; one training run on all games takes 18 s against 21 s
before. Every feature needs a mirror rule (`winner.mirror_rule`), and a test
fails for one without. On the page, the rare-matchup flag (novelty 0.9 or
more) now comes from this model: about 11% of games either way, but the two
models agree on only 40-45% of the flagged games.

## Before a game has a line: the teams' earlier lines

A game's own line is often posted only the day before, or the same day. Until then the
pick came from the features-only model. But the lines of the two teams' *earlier* games
already say how strong the market thinks they are. `nbapredicts.line_memory` turns them
into the line to expect: a time-weighted ridge regression of past closing log-odds on home
court and team strength (half-life 5 days), with the effect of who was out and who was
tired taken off the earlier lines and put back for the game at hand. Its settings were
chosen by how close it comes to the actual closing line on 2018-19..2022-23, without
reading a result; it explains about 90% of the closing log-odds' variance there. (An
offseason counts as 10 days, the edge of the values tried.)

`ExpectedLineWinner` is the stack's EQUINE head on that one input. It learns from a mix of
80% closing line and 20% result, since one result is mostly luck. A game gets this pick only
when the earlier lines of both teams weigh at least one game of today together. Below that,
as in the first week of a season, the features come closer to the closing line, and the
features-only model makes the pick (98 of the 3,962 games below, 31 of the 435).

On the injury report of game day, mean over three seeds, every row on the same games:

| Brier | 2023-24..2025-26 | minus features only (95% interval) | 2026-27 to Dec 21 | minus features only (95% interval) |
|---|---|---|---|---|
| Features only | 0.2042 | | 0.2211 | |
| **Earlier lines, EQUINE head (deployed)** | **0.2022** | **-0.0021 (-0.0036, -0.0005)** | **0.2143** | **-0.0068 (-0.0124, -0.0011)** |
| Earlier lines, no head | 0.2016 | -0.0026 (-0.0041, -0.0011) | 0.2138 | -0.0073 (-0.0129, -0.0020) |
| Opening line (2 games lack one) | 0.2037 | -0.0005 (-0.0027, +0.0017) | 0.2116 | -0.0095 (-0.0178, -0.0012) |
| Closing line | 0.1993 | -0.0049 (-0.0069, -0.0029) | 0.2089 | -0.0121 (-0.0193, -0.0049) |

By season the deployed pick changes the features-only Brier by -0.0027, -0.0012 and
-0.0024. With every line one day older the gain was -0.0019 (-0.0035, -0.0003), measured
before the first-week rule.

- **The head costs a little.** The expected line used directly as the chance is better than
  through the EQUINE head, by 0.0005 (0.0001 to 0.0009) here and by 0.0006 on the choosing
  seasons.
- **No edge.** Against the opening line the difference is -0.0015 (-0.0034, +0.0004) over
  the three seasons and +0.0027 (-0.0048, +0.0101) in 2026-27: chance. The model also reads a
  later injury report than the opening line did.
- **Next to the features.** On the choosing seasons, 2018-19..2022-23, the expected line did
  worse as a 29th input of the features-only model than with a head of its own, and stacking
  it with a feature model gained nothing.

How it was tested: the rules for accepting it were fixed first, about 17 arms were compared
on 2018-19..2022-23, and the winner was scored once on the seasons above (-0.0024). That run
trained on the mixed chances directly. The code here draws each game's label from its chance
every epoch, which needs only EQUINE's public interface, and fits the temperature to
results; scored on the same seasons afterwards it gave -0.0020. The first-week rule came
from review, with its threshold set on the choosing seasons without reading a result. Every
version passed the rules. Shuffling the lines among a day's games removes the gain
(Brier 0.245).

## Where this leaves "beating the market"

Matching the closing line is achieved; beating it, or the opening line, is
not, with every input tried so far. The remaining candidate is a text model
over news and injury notes (the injury reports' reasons added nothing, above).

Live, 2026-27 to Nov 13: the logged pick, made about an hour before tip-off,
scores 0.1793 Brier against the line's 0.1786 on 174 games (difference
+0.0006, 95% interval -0.0008 to +0.0021). Since 2026-11-14 the log also keeps
each game's first pick made with a line posted (`first_line_*`; earlier games
rebuilt from the log's git history by `scripts/first_lines.py`): on 122 games,
picked a median of 24 hours before tip-off, it ties the line posted then
(0.17106 vs 0.17105) and trails the closing line (0.1701). The line then moved
toward the pick in 62 of 115 games, within chance. The page shows these as the
record grows.
