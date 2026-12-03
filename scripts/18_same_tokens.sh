#!/usr/bin/env bash
# H7: the phase-1 switches must not change a single output token. For each arm (a name and the server's extra
# environment) this starts the headline server (W8A8 + FP8 KV, TP=2, the flags of 03_sweep_vllm.sh), sends the same
# greedy GSM8K prompts one at a time (scripts/18_same_tokens.py collect), saves the token ids and stops the server.
# Then every arm is compared with the first, token by token. The KV cache has one explicit size in every arm (KV):
# vLLM 0.34's automatic sizing at 0.85 leaves almost nothing for it on GPU0 with the desktop on (run h7-same-p1, first
# try). Memory an arm frees shows in vLLM's "... to fully utilize gpu memory" suggestion instead; server.txt keeps that
# line, the KV size and the plugin's lines.
#   B=$BULK/build; RUN_ID=h7-same-x bash scripts/18_same_tokens.sh \
#     "h6|VLLM_SM86_OPS=$B/libscaled_mm_sm86.so VLLM_SM86_XCHG=$B/libxchg_sm86-h6.so" \
#     "xchg|VLLM_SM86_OPS=$B/libscaled_mm_sm86.so VLLM_SM86_XCHG=$B/libxchg_sm86-h7f.so"      -> results/identity/<run>/
set -uo pipefail
HERE="$(dirname "$0")"
BULK="${BULK:-/media/earth/SSD2/llm-serving}"; VENV="$BULK/envs/serve-vllm"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$BULK/hf}"
PORT="${PORT:-8000}"; HOST=127.0.0.1; CPUSET="${CPUSET:-0-19}"
KV="${KV:---kv-cache-memory-bytes 1237508351 --gpu-memory-utilization 0.85}"   # the size profile h6b-5e145be used
MODEL="${MODEL:-nm-testing/Qwen3-8B-W8A8-INT8}"; EXTRA="${EXTRA:---kv-cache-dtype fp8}"
N="${N:-24}"; MAXTOK="${MAXTOK:-160}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d-%H%M%S)}"; OUT="results/identity/$RUN_ID"
[ $# -ge 2 ] || { echo "usage: $0 'name|ENV=.. ENV=..' 'name|...' ... (at least two arms)"; exit 2; }
mkdir -p "$OUT"
KVENV="$(bash "$HERE/03_sweep_vllm.sh" --kv-env "$EXTRA")"   # FP8 KV: FlashInfer's build environment
{ echo "run_id $RUN_ID"; echo "model $MODEL"; echo "extra $EXTRA"; echo "kv $KV"; echo "prompts $N max_tokens $MAXTOK"
  echo "cpuset $CPUSET"; for a in "$@"; do echo "arm $a"; done
  echo "idle_mib $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')"
  echo "started $(date -Is) commit $(git rev-parse --short HEAD 2>/dev/null)"; } > "$OUT/run.txt"
stop_server() { kill -INT -- -$1 2>/dev/null; for _ in $(seq 1 30); do kill -0 -- -$1 2>/dev/null || break; sleep 1; done
  kill -KILL -- -$1 2>/dev/null; wait $1 2>/dev/null; }
RC=0; FILES=()
for ARM in "$@"; do
  NAME="${ARM%%|*}"; ENVS="${ARM#*|}"; [ "$NAME" = "$ARM" ] && ENVS=""
  echo "=== $NAME ($ENVS)"
  CUDA_VISIBLE_DEVICES=0,1 setsid taskset -c "$CPUSET" env $KVENV VLLM_DISABLE_COMPILE_CACHE=1 $ENVS "$VENV/bin/vllm" serve "$MODEL" \
    --tensor-parallel-size 2 --max-model-len 4096 --max-num-seqs 64 --disable-prefix-caching --seed 1234 \
    --host $HOST --port $PORT $KV $EXTRA > "$OUT/$NAME.server.log" 2>&1 &
  SPID=$!
  for _ in $(seq 1 480); do curl -sf "http://$HOST:$PORT/health" >/dev/null && break; kill -0 $SPID 2>/dev/null || break; sleep 5; done
  if ! curl -sf "http://$HOST:$PORT/health" >/dev/null; then
    echo "  $NAME: server did not start"; tail -5 "$OUT/$NAME.server.log"; stop_server $SPID; RC=1; continue
  fi
  taskset -c "$CPUSET" "$VENV/bin/python" "$HERE/18_same_tokens.py" collect --port $PORT --model "$MODEL" --n $N \
    --max-tokens $MAXTOK --out "$OUT/$NAME.json" || RC=1
  stop_server $SPID
  grep -hE "GPU KV cache size|Model loading took|sm86 plugin|fully utilize" "$OUT/$NAME.server.log" | sed 's/^.*\] //' | sort | uniq -c > "$OUT/$NAME.server.txt"
  sed 's/^/  /' "$OUT/$NAME.server.txt"
  [ -f "$OUT/$NAME.json" ] && FILES+=("$OUT/$NAME.json")
  for _ in $(seq 1 30); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 1500 ] && break; sleep 2; done
done
[ ${#FILES[@]} -eq $# ] || { echo "only ${#FILES[@]} of $# arms produced answers"; exit 1; }
"$VENV/bin/python" "$HERE/18_same_tokens.py" compare "${FILES[@]}" --out "$OUT/compare.json" || RC=1
echo "done: $OUT"
exit $RC
