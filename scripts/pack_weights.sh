#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
FLEET_CONF="${FLEET_CONF:-$ROOT_DIR/fleet.conf}"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to the Kimi-K3.1-Pro-CYBER-JANGT directory}"
NVFP4_MODE="${NVFP4_MODE:-1}"

if [[ ! -f "$FLEET_CONF" ]]; then
  echo "Missing $FLEET_CONF (copy fleet.conf.example to fleet.conf and edit hostnames/IPs)" >&2
  exit 1
fi

source "$FLEET_CONF"

PIDS=()
for r in 0 1 2 3; do
  ssh_var="RANK${r}_SSH"
  wt_var="RANK${r}_WEIGHTS"
  host="${!ssh_var}"
  wt="${!wt_var}"
  ssh -o StrictHostKeyChecking=no "$host" "mkdir -p $BIN_DIR \"\$(dirname $wt)\" && rm -f $BIN_DIR/k3w_pack $BIN_DIR/k3gb10_rank $BIN_DIR/k3front"
  scp -q -o StrictHostKeyChecking=no "$ROOT_DIR/bin/k3w_pack" "$ROOT_DIR/bin/k3gb10_rank" "$ROOT_DIR/bin/k3front" "$FLEET_CONF" "$host:$BIN_DIR/"
  ssh -o StrictHostKeyChecking=no "$host" "$BIN_DIR/k3w_pack --model \"$MODEL_DIR\" --rank $r --out $wt --nvfp4 $NVFP4_MODE" &
  PIDS+=("$!")
done

for p in "${PIDS[@]}"; do
  wait "$p"
done
