#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
FLEET_CONF="${FLEET_CONF:-$ROOT_DIR/fleet.conf}"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to the Kimi-K3.1-Pro-CYBER-JANGT directory (contains tiktoken.model)}"
HTTP_LISTEN="${HTTP_LISTEN:-0.0.0.0:8000}"
IPC_PORT="${IPC_PORT:-9100}"
MAX_CTX="${MAX_CTX:-1048576}"

if [[ ! -f "$FLEET_CONF" ]]; then
  echo "Missing $FLEET_CONF (copy fleet.conf.example to fleet.conf)" >&2
  exit 1
fi

source "$FLEET_CONF"

for r in 0 1 2 3; do
  ssh_var="RANK${r}_SSH"
  wt_var="RANK${r}_WEIGHTS"
  host="${!ssh_var}"
  wt="${!wt_var}"
  ssh -o StrictHostKeyChecking=no "$host" "mkdir -p $BIN_DIR $LOG_DIR $SERVICE_DIR && killall -q -w k3front k3gb10_rank || true"
  scp -q -o StrictHostKeyChecking=no "$FLEET_CONF" "$host:$BIN_DIR/fleet.conf"
  ssh -f -o StrictHostKeyChecking=no "$host" "nohup $BIN_DIR/k3gb10_rank --serve --fleet $BIN_DIR/fleet.conf --rank $r --weights $wt --ipc-port $IPC_PORT --max-ctx $MAX_CTX > $LOG_DIR/rank${r}.out 2>&1 < /dev/null & echo \$! > $SERVICE_DIR/rank${r}.pid"
done

ssh -f -o StrictHostKeyChecking=no "$RANK0_SSH" "nohup $BIN_DIR/k3front --tokenizer-dir \"$MODEL_DIR\" --listen \"$HTTP_LISTEN\" --rank0 127.0.0.1:$IPC_PORT > $LOG_DIR/k3front.out 2>&1 < /dev/null & echo \$! > $SERVICE_DIR/k3front.pid"
echo "Started k3gb10 cluster; HTTP API on $RANK0_SSH ($HTTP_LISTEN)"
