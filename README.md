# nbaPredicts

Daily NBA predictions for the [NBA tab](https://martinez-hub.github.io/nba.html)
of martinez-hub.github.io:

- **Who wins**: EQUINE's Gaussian-process head (`EquineGP`) on a learned
  embedding gives a calibrated home-win probability and a measure of how
  unfamiliar the matchup is to the model. With a betting line it is stacked
  on the line; without one, a spectral-norm embedding trained on each game
  from both sides.
- **By how much, and who scores**: Google's TimesFM 2.5 forecasts each team's
  points and each rotation player's points, rebounds, assists and threes, with
  an in-context regression on home/away, opponent defense and rest (XReg).

A GitHub Actions job runs each morning and late afternoon (Eastern),
collects the night's box scores, retrains, forecasts the next three days of
games, commits the data and redeploys `site/` to GitHub Pages, where the
website reads `/nbaPredicts/data/latest.json`. GitHub's scheduler can run it
hours late, so a LaunchAgent on the owner's Mac (`scripts/launchd/`) also
starts it at 6:45 AM, 5:50 PM and 7:15 PM ET unless a run is queued or
running, or started since 10 minutes before the workflow's most recent cron
slot (10:23, 12:41, 21:37 or 23:11 UTC).

## EQUINE version

The package is built from the tip of the stack of open pull requests on
[mit-ll-responsible-ai/equine](https://github.com/mit-ll-responsible-ai/equine),
not from the last release. The open PRs form a linear stack on `main`;
`equine_stack.json` records the PRs and commit and `pyproject.toml` pins the
commit by SHA. The `equine-stack` workflow re-resolves the tip twice a day,
re-locks, runs the tests and pushes the new pin only if they pass. By hand:

```bash
GITHUB_TOKEN=$(gh auth token) uv run python scripts/equine_stack_tip.py --write
uv lock
```

The script refuses to pin if a branch in the stack is behind its base.

## TimesFM version

`google/timesfm-2.5-200m-pytorch`. TimesFM 3.0 is newer, but its weights are
licensed for non-commercial, non-production use, which excludes "direct or
indirect interactions with end users"; the 2.5 weights are Apache-2.0.

## Data

ESPN's public JSON API, every regular-season, play-in and playoff game since
2012-13 (stats.nba.com blocks cloud runners). Tables are one CSV per season
under `data/`, so a daily commit is a small text diff:

| Table | Rows |
|---|---|
| `data/games/` | one per game, final or scheduled |
| `data/team_box/` | one per team per final game |
| `data/player_box/` | one per player per final game, DNPs included |
| `data/stints/` | one per stint (a stretch with the same ten players on the floor) of each game whose play-by-play matches its box score |
| `data/stint_checks/` | one per final game whose play-by-play was read, and whether it matched |
| `data/predictions/` | the last prediction published before each tip-off |
| `data/player_predictions/` | the same for player stat lines |
| `data/odds/` | one per final game: books, opening/closing win probability and spread, model-site probability |

About 13% of the games from 2012-13 to 2017-18 have a final score but no box
score on ESPN; their team ratings use the score and the median pace of that
season's earlier games, and their player rows are skipped. The daily job reads
each new game's play-by-play once (`nbapredicts.stints`); the player impact
ratings are fit on the stints as well as on whole games.

## Leakage

Every feature for a game is computed from games that started before it:
rolling statistics are shifted one game, Elo is read before the game updates
it, and player values come from earlier appearances. The one exception is who
plays: for past games, the roster and that day's last official injury report
before tip-off (the box score only where no pre-game roster exists), and for
upcoming games, ESPN's rosters and injury report; all are known at tip-off. `tests/test_features.py` checks
that rewriting a game and everything after it leaves that game's features
unchanged.

## Running it

```bash
uv sync
uv run nbapredicts collect            # backfill 2012-13 to today (~20 min)
uv run nbapredicts daily              # collect, retrain, forecast, publish
uv run nbapredicts backtest           # walk-forward evaluation -> site/data/backtest.json
uv run nbapredicts backfill           # predict, after the fact, finished games the job missed
uv run pytest
```

The backup trigger:

```bash
install -m 755 scripts/launchd/nbapredicts-dispatch.sh ~/.local/bin/
install -m 644 scripts/launchd/com.martinez-hub.nbapredicts-dispatch.plist ~/Library/LaunchAgents/
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.martinez-hub.nbapredicts-dispatch.plist
tail ~/Library/Logs/nbapredicts-dispatch.log
```

The workflow commits data to `main` several times a day, so `git pull --rebase` before
pushing code changes.

On a Mac whose Documents folder syncs to iCloud, keep the environment out of
iCloud (it evicts files when the disk fills up, and imports then hang):
`mkdir .venv.nosync && ln -s .venv.nosync .venv` before `uv sync`. The ESPN
cache already lives in `cache.nosync/`.

Predictions are for fun, not betting advice.
