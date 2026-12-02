#!/bin/bash
# Usage: _run.sh <tag> <kv_cache_dtype> <mbt> <kv_bytes> <util> <seqlen> <backend>
set -euo pipefail
TAG="$1"; KVDTYPE="$2"; MBT="$3"; KVBYTES="$4"; UTIL="$5"; SEQLEN="$6"; BACKEND="$7"

cd ~/inference-research
source /tmp/env_setup.sh
# Runtime-only shim to repair the injected KV_PER_CHANNEL_PATCH UnboundLocalError.
export PROTOCOL_MBT_SHIM=1
export PYTHONPATH="$HOME/inference-research/runs/qwen7b_acc/protocol_mbt/_shimdir:$PYTHONPATH"

FREE_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
echo "[$(date -u +%T)] RUN $TAG: kv=$KVDTYPE mbt=$MBT kvbytes=$KVBYTES util=$UTIL seqlen=$SEQLEN backend=$BACKEND | GPU free=${FREE_MIB}MiB"
if [ "$FREE_MIB" -lt 6656 ]; then
  echo "ERROR: GPU free ${FREE_MIB}MiB < 6656MiB threshold, aborting $TAG" >&2
  exit 2
fi

OUT="runs/qwen7b_acc/protocol_mbt/${TAG}.json"
EXTRA=""
if [ "$BACKEND" != "NONE" ]; then
  EXTRA="$EXTRA --attention-backend $BACKEND"
fi

python scripts/accuracy.py \
  --model /home/dwyane/inference-research/models/Qwen2.5-7B-Instruct-AWQ \
  --dtype float16 \
  --kv-cache-dtype "$KVDTYPE" \
  --seqlens "$SEQLEN" \
  --n-windows 4 \
  --seed 0 \
  --gpu-memory-utilization "$UTIL" \
  --max-num-batched-tokens "$MBT" \
  --kv-cache-memory-bytes "$KVBYTES" \
  --enforce-eager \
  $EXTRA \
  --out "$OUT" 2>&1 | tee "runs/qwen7b_acc/protocol_mbt/${TAG}.log"
echo "[$(date -u +%T)] DONE $TAG -> $OUT"
