#!/bin/bash
# Backup trigger for the daily workflow, run by launchd on the owner's Mac.
#
# GitHub's scheduler runs the workflow hours late or not at all (2026-10-28:
# the first scheduled runs came about six hours after their slots). At each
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
# daily.yml's cron slots in minutes after 00:00 UTC, ascending: 10:23, 12:41,
# 21:37 and 23:11. tests/test_dispatch_window.py checks them against daily.yml.
SLOTS="623 761 1297 1391"
MARGIN=10 # minutes the window opens before a slot

stamp() { date -u +%Y-%m-%dT%H:%M:%SZ; }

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
