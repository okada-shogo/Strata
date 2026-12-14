#!/bin/bash
# Serve Qwen4-35B-A3B (IQ3_XXS native pack) on the GTX 1080 through the Strata terminal OpenAI/Anthropic API.
# Usage: ./serve-1080.sh [port] [api-key]
# Endpoint: http://192.168.11.124:8083/v1   key: sk-gsq-1080   model: qwen3.8-flash-next
set -u
H=/home/shogo
PY=$H/venv-serve/bin/python
SRV=$H/strata-src/terminal/serve/server.py
CFG=$H/strata-iq3.json
TOK=$H/pack-iq3/tokenizer
PORT=${1:-8083}
KEY=${2:-sk-gsq-1080}
LOG=$H/serve-1080.log
# stop the old server by port owner (never by pattern)
if fuser -k ${PORT}/tcp 2>/dev/null; then sleep 2; fi
: > "$LOG"
cd $H
nohup $PY $SRV --engine strata --config "$CFG" --tokenizer "$TOK" --host 0.0.0.0 --port "$PORT" --api-key "$KEY" > "$LOG" 2>&1 &
for i in $(seq 1 90); do
  grep -q "^ready: " "$LOG" 2>/dev/null && break
  sleep 2
done
tail -4 "$LOG"
echo "--- endpoint: http://192.168.11.124:${PORT}/v1   key: ${KEY}   model: qwen3.8-flash-next"
