#!/usr/bin/env bash
# Profile a TP=2 vLLM server with vLLM's torch profiler (version-matched; the installed Nsight Systems 2023.3 predates
# CUDA 13), then break each rank's GPU time down with 11_trace_breakdown.py.
# Defaults = H3: 8B-AWQ with M3's server settings and KV size (run m3-581eb68), at 1 and 64 users.
# Any TP=2 config of 03_sweep_vllm.sh can be profiled by giving its model, extra flags and accepted KV size (H6):
#   MODEL=nm-testing/Qwen3-8B-W8A8-INT8 EXTRA="--kv-cache-dtype fp8" CS=64 \
#     KV="--kv-cache-memory-bytes 1320008908 --gpu-memory-utilization 0.85" bash scripts/10_profile_tp.sh
# Short runs: profiling adds overhead, only shares and per-step times are used.
#   bash scripts/10_profile_tp.sh            # -> results/profile/<run>/c1, c64 (+ breakdown.json)
set -uo pipefail
HERE="$(dirname "$0")"
BULK="${BULK:-/media/earth/SSD2/llm-serving}"; VENV="$BULK/envs/serve-vllm"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$BULK/hf}"
PORT="${PORT:-8000}"; HOST=127.0.0.1; CPUSET="${CPUSET:-0-19}"
MODEL="${MODEL:-Qwen/Qwen3-8B-AWQ}"; EXTRA="${EXTRA:-}"   # EXTRA: the config's extra server flags, as in 03's table
SERVER_ENV="${SERVER_ENV:-}"   # extra environment for the server only (e.g. the plugins/vllm_sm86 switches), as in 03
CS="${CS:-1 64}"; IN="${IN:-512}"; OUTLEN="${OUTLEN:-64}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d-%H%M%S)}"; OUT="results/profile/$RUN_ID"; mkdir -p "$OUT"
TRACE_TMP="$BULK/profile-tmp/$RUN_ID"; mkdir -p "$TRACE_TMP"
KV="${KV:---kv-cache-memory-bytes 3429174476 --gpu-memory-utilization 0.85}"   # M3's accepted TP=2 KV size
# No Python stacks (the default records one per op: the first c=64 attempt grew a worker to 27.6 GB RAM and was
# OOM-killed), and a fixed window of engine steps after a short delay so the trace size does not grow with load.
PROF="{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$TRACE_TMP\",\"torch_profiler_with_stack\":false,\"delay_iterations\":${DELAY:-30},\"max_iterations\":${STEPS:-120}}"
KVENV="$(bash "$HERE/03_sweep_vllm.sh" --kv-env "$EXTRA")"   # FP8 KV: FlashInfer's build environment, as in the sweep
{ echo "run_id $RUN_ID"; echo "model $MODEL"; echo "extra $EXTRA"; echo "kv $KV"; echo "in $IN out $OUTLEN users $CS"
  echo "server_env $SERVER_ENV"
  echo "profiler $PROF"; echo "cpuset $CPUSET"
  echo "idle_mib $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')"
  echo "started $(date -Is) commit $(git rev-parse --short HEAD 2>/dev/null)"; } > "$OUT/run.txt"
CUDA_VISIBLE_DEVICES=0,1 setsid taskset -c "$CPUSET" env $KVENV $SERVER_ENV "$VENV/bin/vllm" serve "$MODEL" --tensor-parallel-size 2 \
  --max-model-len 4096 --max-num-seqs 64 --disable-prefix-caching --host $HOST --port $PORT $KV $EXTRA \
  --profiler-config "$PROF" > "$OUT/server.log" 2>&1 &
SPID=$!
stop_server() { kill -INT -- -$SPID 2>/dev/null; for _ in $(seq 1 30); do kill -0 -- -$SPID 2>/dev/null || break; sleep 1; done
  kill -KILL -- -$SPID 2>/dev/null; wait $SPID 2>/dev/null; }
TRIES=180; [ -n "$KVENV" ] && TRIES=480   # a first FP8-KV start compiles FlashInfer kernels
for _ in $(seq 1 $TRIES); do curl -sf "http://$HOST:$PORT/health" >/dev/null && break; kill -0 $SPID 2>/dev/null || break; sleep 5; done
curl -sf "http://$HOST:$PORT/health" >/dev/null || { echo "server did not start"; tail -5 "$OUT/server.log"; stop_server; exit 1; }
bench() { taskset -c "$CPUSET" "$VENV/bin/vllm" bench serve --backend vllm --model "$MODEL" --host $HOST --port $PORT \
  --dataset-name random --random-range-ratio 0 --ignore-eos --temperature 0 --random-input-len $IN "$@"; }
bench --random-output-len 32 --num-prompts 64 --max-concurrency 64 > "$OUT/warmup.log" 2>&1
RC=0
for C in $CS; do
  N=$(( C == 1 ? 4 : 2 * C ))
  curl -sf -X POST "http://$HOST:$PORT/start_profile" >/dev/null || { echo "start_profile failed"; RC=1; break; }
  bench --random-output-len $OUTLEN --num-prompts $N --max-concurrency $C > "$OUT/c$C.bench.log" 2>&1
  curl -sf -X POST "http://$HOST:$PORT/stop_profile" >/dev/null
  bash "$HERE/03_sweep_vllm.sh" --check-bench-log "$OUT/c$C.bench.log" || { echo "c=$C: bench FAILED, see $OUT/c$C.bench.log"; RC=1; }
  sleep "${TRACE_WAIT:-20}"   # traces are written asynchronously after stop
  mkdir -p "$OUT/c$C"; find "$TRACE_TMP" -type f -exec mv -t "$OUT/c$C/" {} +   # everything written since the last stop
  echo "c=$C: $(ls "$OUT/c$C" | wc -l) trace files, $(grep -E '^Output token throughput' "$OUT/c$C.bench.log" | tr -s ' ')"
  STEPWISE=""; [ "$C" -gt 1 ] && STEPWISE="--by-step --top 14"   # batched runs alternate prefill and decode steps
  "$VENV/bin/python" "$HERE/11_trace_breakdown.py" "$OUT/c$C" --json "$OUT/c$C/breakdown.json" $STEPWISE || RC=1
done
stop_server
echo "done: $OUT"
exit $RC
