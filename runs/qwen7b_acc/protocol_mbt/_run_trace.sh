#!/bin/bash
# Traced diagnostic run (logs 2D/3D kernel-path decisions).
# Usage: _run_trace.sh <tag> <kv_cache_dtype> <mbt> <kv_bytes> <util> <seqlen>
set -euo pipefail
TAG="$1"; KVDTYPE="$2"; MBT="$3"; KVBYTES="$4"; UTIL="$5"; SEQLEN="$6"
cd ~/inference-research
source /tmp/env_setup.sh
export PROTOCOL_MBT_SHIM=1 PROTOCOL_MBT_TRACE=1
export PYTHONPATH="$HOME/inference-research/runs/qwen7b_acc/protocol_mbt/_shimdir:$PYTHONPATH"
export PROTOCOL_MBT_TRACE_FILE="$HOME/inference-research/runs/qwen7b_acc/protocol_mbt/kernel_path_${TAG}.jsonl"
rm -f "$PROTOCOL_MBT_TRACE_FILE"

FREE_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
echo "[$(date -u +%T)] TRACE RUN $TAG: kv=$KVDTYPE mbt=$MBT seqlen=$SEQLEN GPU free=${FREE_MIB}MiB"
if [ "$FREE_MIB" -lt 6656 ]; then echo "ERROR: low GPU mem" >&2; exit 2; fi

python scripts/accuracy.py \
  --model /home/dwyane/inference-research/models/Qwen2.5-7B-Instruct-AWQ \
  --dtype float16 --kv-cache-dtype "$KVDTYPE" --seqlens "$SEQLEN" \
  --n-windows 4 --seed 0 --gpu-memory-utilization "$UTIL" \
  --max-num-batched-tokens "$MBT" --kv-cache-memory-bytes "$KVBYTES" \
  --enforce-eager --attention-backend TRITON_ATTN \
  --out "runs/qwen7b_acc/protocol_mbt/${TAG}.json" 2>&1 \
  | tee "runs/qwen7b_acc/protocol_mbt/${TAG}.log"
echo "[$(date -u +%T)] DONE $TAG"
