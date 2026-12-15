#!/bin/zsh
# Runs three opencode agents in parallel on a Pommier orchard: one file each, one check command each.
# WARNING: opencode.json lets the agents edit files and run shell commands without asking.
# Run this in a copy of this folder that you can throw away. See ../README.md.
set -u
cd "$(dirname "$0")"
API=${POMMIER_API:-http://127.0.0.1:11435}
curl -s -m 3 "$API/health" >/dev/null || { echo "No Pommier API at $API: start the model first."; exit 1; }
[ -d node_modules ] || npm install

# The state of the API every two seconds (running, waiting, kept contexts), to see the three places fill.
( while kill -0 $$ 2>/dev/null; do echo "$(date +%H:%M:%S) $(curl -s -m 2 "$API/health")"; sleep 2; done ) > health.log 2>&1 &
watch=$!

task() {
  opencode run --auto --archived --format json -m pommier/qwen4 "Read SPEC.md, then REVISION-2.md, then REVISION-3.md, then REVISION-4.md, in the current directory. You are agent $1. Read your current file $2, then apply to it exactly what REVISION-4.md says for agent $1: edit $2, run your check command with the shell tool, read its output, and fix your file until the command passes. Then stop." > "agent-$1.json" 2> "agent-$1.err" &
}
start=$(date +%s)
task A src/trunk.ts; a=$!
task B src/foliage.ts; b=$!
task C src/main.ts; c=$!
( sleep 900; kill $a $b $c 2>/dev/null ) & guard=$!   # give up after fifteen minutes
wait $a; echo "agent A ended ($?)"
wait $b; echo "agent B ended ($?)"
wait $c; echo "agent C ended ($?)"
kill $guard $watch 2>/dev/null
echo "elapsed: $(( $(date +%s) - start )) s"
npm run check 2>&1 | tail -6

# Free the contexts the agents left on the devices.
curl -s -X DELETE "$API/v1/contexts"; echo
