#!/usr/bin/env bash
# One scored run of the bench task: the instruction, model and effort of run ef572e63, on an ERP worktree at its commit.
set -euo pipefail
cd "$(dirname "$0")/.."
LABEL=${1:?label}
BASE=${2:-3d6e898}
EVAL=${ERP_EVAL:-/Users/gerardocastro/projects/erp-eval}
INSTRUCTION="Ordenes de servicio cuando se genera una orden de compra desde una orden de servicio, el precio de un producto que se agrega a la orden de compra debe ser el precio de costo NO el precio unitario"
PLAN=var/bench-$LABEL-plan.log
COMMITS=var/bench-$LABEL-commits.log
git -C "$EVAL" reset -q --hard "$BASE"
git -C "$EVAL" clean -fdq
export AGENT_ROOT=$EVAL ERP_ROOT=$EVAL
uv run agentic-os-harness "$INSTRUCTION" > "$PLAN" 2>&1 &
PID=$!
until grep -q 'plan ready: waiting for approval of trace' "$PLAN"; do
  kill -0 "$PID" 2>/dev/null || { echo "ended before a plan: $PLAN"; exit 1; }
  sleep 2
done
TRACE=$(grep -o 'waiting for approval of trace [0-9a-f]*' "$PLAN" | awk '{print $NF}')
echo ok > "var/approvals/$TRACE"
wait "$PID" || { echo "the build failed: $PLAN"; exit 1; }
uv run agentic-os-harness --resume "$TRACE" commits > "$COMMITS" 2>&1 || { echo "the commits failed: $COMMITS"; exit 1; }
uv run python scripts/score_run.py "$PLAN" "$COMMITS" --repo "$EVAL" --base "$BASE"
