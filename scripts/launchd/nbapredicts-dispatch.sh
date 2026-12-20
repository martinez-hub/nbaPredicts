#!/bin/bash
# Backup trigger for the daily workflow, run by launchd on the owner's Mac.
#
# GitHub's scheduler can run the workflow hours late or not at all. At each
# launchd slot this starts a run unless one is queued, running, or was
# started since the window opened (GitHub's own slot then fired on time).
# Runs are idempotent, so a late scheduled run that follows does no harm.
#
#   nbapredicts-dispatch.sh [--dry-run]
#
# Installed to ~/.local/bin; see com.martinez-hub.nbapredicts-dispatch.plist.
set -euo pipefail

REPO=martinez-hub/nbaPredicts
GH=/opt/homebrew/bin/gh
# The main checkout's daily.yml; at run time its daily crons replace SLOTS.
DAILY_YML=/Volumes/ExtremeSSD/nbaPredicts/.github/workflows/daily.yml
# daily.yml's cron slots in minutes after 00:00 UTC, ascending: 10:23, 12:41,
# 21:37 and 23:11, for when DAILY_YML is missing or has no daily crons.
# tests/test_dispatch_window.py checks them against daily.yml.
SLOTS="623 761 1297 1391"
MARGIN=10 # minutes the window opens before a slot

stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }

# slots_in FILE: the `- cron: "M H * * *"` slots of a workflow file, in
# minutes after 00:00 UTC, ascending, one per line. 10# reads 07 as decimal.
slots_in() {
  sed -n 's/^ *- cron: "\([0-9][0-9]*\) \([0-9][0-9]*\) \* \* \*".*/\1 \2/p' "$1" |
    while read -r m h; do
      if [ $((10#$m)) -le 59 ] && [ $((10#$h)) -le 23 ]; then
        echo $((10#$h * 60 + 10#$m))
      fi
    done | sort -n
}

# load_slots FILE: set SLOTS from FILE's daily crons; SLOTS stays as it is
# when FILE cannot be read or has none.
load_slots() {
  local found=
  if [ -r "$1" ]; then
    found=$(slots_in "$1" | tr '\n' ' ') || found=
  fi
  if [ -n "$found" ]; then SLOTS=${found% }; fi
}

# window_start EPOCH: the epoch second the window opens for a check at EPOCH,
# MARGIN minutes before the latest slot at or before EPOCH (before the day's
# first slot, the previous day's last). The slots are UTC, so this holds in
# EST and EDT. Integer arithmetic only: POSIX time has 86400 seconds a day.
window_start() {
  local now=$1 midnight minute slot last s
  midnight=$((now - now % 86400))
  minute=$(((now - midnight) / 60))
  slot=
  for s in $SLOTS; do
    last=$s
    if [ "$s" -le "$minute" ]; then slot=$s; fi
  done
  if [ -z "$slot" ]; then slot=$((last - 1440)); fi
  echo $((midnight + (slot - MARGIN) * 60))
}

main() {
  local start since recent
  load_slots "$DAILY_YML"
  start=$(window_start "$(date +%s)")
  since=$(date -u -r "$start" +%Y-%m-%dT%H:%M:%SZ)
  recent=$("$GH" api "repos/$REPO/actions/workflows/daily.yml/runs?per_page=10" \
    --jq "[.workflow_runs[] | select(.status != \"completed\" or .created_at >= \"$since\")] | length")

  if [ "$recent" -gt 0 ]; then
    echo "$(stamp) skip: $recent daily run(s) queued, running or started since $since"
  elif [ "${1:-}" = "--dry-run" ]; then
    echo "$(stamp) would dispatch: no daily run since $since"
  else
    "$GH" workflow run daily -R "$REPO"
    echo "$(stamp) dispatched: no daily run since $since"
  fi
}

# Sourcing the script (the tests do) only defines the functions.
if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  main "$@"
fi
