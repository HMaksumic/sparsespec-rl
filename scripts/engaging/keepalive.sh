#!/usr/bin/env bash
# Keep the SSH ControlMaster to Engaging alive. Run LOCALLY (macOS), in its own terminal:
#
#   bash scripts/engaging/keepalive.sh            # Ctrl-C to stop
#
# Why the connection kept dying (2026-11-26): on battery this Mac idle-sleeps after ~1 min,
# and every sleep dropped the TCP connection under the master; a new one needs Duo.
#   1. `caffeinate -i` stops idle sleep while this runs. It can NOT stop sleep when the
#      lid is closed on battery; keep the lid open (or on power + external display).
#   2. Every INTERVAL s it runs `true` through the existing master, so NAT/VPN and the
#      login node never see the connection as idle.
#   3. If the master is gone it only checks the local socket (`ssh -O check`, no network)
#      and never tries a fresh login: that would need Duo, and repeated failed logins can
#      get the account locked. It notifies you and waits until you run `ssh engaging hostname`.
set -uo pipefail
HOST=${ENGAGING_HOST:-engaging}
INTERVAL=${INTERVAL:-60}
LOG=${LOG:-$HOME/.ssh/engaging-keepalive.log}

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
notify() { osascript -e "display notification \"$1\" with title \"Engaging SSH\"" >/dev/null 2>&1 || true; }

PIDFILE=$HOME/.ssh/engaging-keepalive.pid

[ "$(uname)" = Darwin ] || { echo "keepalive.sh is for the local Mac"; exit 2; }
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "keepalive.sh already running (pid $(cat "$PIDFILE"))"; exit 1
fi
echo $$ > "$PIDFILE"
trap 'rm -f "$PIDFILE"; log "stopped"; exit 0' INT TERM
trap 'rm -f "$PIDFILE"' EXIT

# Run a command through the existing master only. ProxyCommand=false: ssh tries the mux
# socket first and only uses ProxyCommand for a NEW connection, which then fails at once
# without touching the network, so this can never become a login attempt.
through_master() {
  ssh -o BatchMode=yes -o ProxyCommand=false "$HOST" true >/dev/null 2>&1 &
  local p=$! w
  ( sleep 30; kill "$p" 2>/dev/null ) & w=$!
  wait "$p"; local rc=$?
  kill "$w" 2>/dev/null; wait "$w" 2>/dev/null
  return "$rc"
}

caffeinate -i -w $$ &  # no idle sleep for as long as this script lives
log "keepalive for $HOST every ${INTERVAL}s (caffeinate pid $!; log $LOG)"

alive=unknown
while true; do
  if ssh -O check "$HOST" >/dev/null 2>&1; then  # local socket only: never prompts, no login attempt
    if through_master; then
      [ "$alive" = yes ] || log "connection up"
      alive=yes
    else
      log "master socket exists but the command through it failed (network blip?)"
      alive=flaky
    fi
  else
    if [ "$alive" != no ]; then
      log "MASTER GONE: run 'ssh $HOST hostname' and approve Duo. Not retrying a login."
      notify "Connection lost: run ssh $HOST hostname"
    fi
    alive=no
  fi
  sleep "$INTERVAL"
done
