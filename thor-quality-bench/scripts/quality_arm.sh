#!/bin/bash
# quality_arm.sh B_on|B_off|A_on|A_off [suffix] : PLAN.md amendment 20 (ROADMAP 6F). 16 tasks x 3, no lead, 4 at a time.
# Resumable (2026-12-07 13:16): runs whose run.json exists are skipped; an incomplete run dir is moved to harness/runs/_partial.
# The optional suffix names this pass's watch/gate/queue files (e.g. hF_B_on_resume) so the first pass's logs are kept.
set -u
B=$HOME/bench-llm/thor-qwen; S=$B/scripts; H=$B/harness; R=$B/raw; ARM=$1; W=hF_${ARM}${2:+_$2}
G4=$HOME/models/qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf; SPEC='{"method":"mtp","num_speculative_tokens":3}'
log() { echo "$(date +%T) $*"; }
. $S/lib_gate.sh
AH=(--max-model-len 65536 --gpu-memory-utilization 0.75 --max-num-seqs 16 --enable-prefix-caching
    --language-model-only --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder
    --enable-prompt-tokens-details --enable-log-requests --max-log-len 200)
case $ARM in
  B_on)  $S/llama_server.sh start h_llama_q_on $G4 qwen4-35b-a3b -c 524288 -np 16 --kv-unified -fa on || exit 1
         be=llama; sl=$R/h_llama_q_on.server.log; extra="thinking on" ;;
  B_off) $S/llama_server.sh start h_llama_q_off $G4 qwen4-35b-a3b -c 524288 -np 16 --kv-unified -fa on --reasoning-budget 0 || exit 1
         be=llama; sl=$R/h_llama_q_off.server.log; extra="thinking OFF (--reasoning-budget 0)" ;;
  A_on)  $S/vllm_server.sh start h_vllm_q_on "${AH[@]}" --speculative-config "$SPEC" || exit 1
         be=vllm; sl=""; extra="thinking on" ;;
  A_off) $S/vllm_server.sh start h_vllm_q_off "${AH[@]}" --default-chat-template-kwargs '{"enable_thinking": false}' --speculative-config "$SPEC" || exit 1
         be=vllm; sl=""; extra="thinking OFF (chat-template default)" ;;
  *) echo "usage: $0 B_on|B_off|A_on|A_off"; exit 2 ;;
esac
if gate $be $W; then
  # fixed shuffled order of 16 tasks x 3 repeats
  python3 -I -c "
import random
tasks = ['t2', 't3'] + ['b%02d' % i for i in range(1, 10)] + ['f%02d' % i for i in range(1, 6)]
jobs = [(t, r) for t in tasks for r in (1, 2, 3)]
random.Random(20261207).shuffle(jobs)
print('\n'.join(f'{t} {r}' for t, r in jobs))" > $R/$W.queue
  cat > $R/$W.job.sh <<JOB
#!/bin/bash
t=\$1; r=\$2; tag=hF_${ARM}_\${t}_r\$r
[ -f $R/$W.STOPPED ] && { echo "skip \$tag (watchdog stop)"; exit 0; }
[ -f $H/runs/\$tag/run.json ] && { echo "skip \$tag (already done)"; exit 0; }
[ -d $H/runs/\$tag ] && { mkdir -p $H/runs/_partial; mv $H/runs/\$tag $H/runs/_partial/\$tag.\$(date +%s); echo "moved incomplete \$tag to runs/_partial"; }
curl -s -m 3 127.0.0.1:$( [ $be = vllm ] && echo 8000 || echo 8001 )/health > /dev/null || { echo "skip \$tag (server down)"; exit 0; }
python3 -I $H/run_task.py --backend $be --task \$t --tag \$tag --solo --label-extra "quality arm ${ARM}: ${extra} (amendment 20)" ${sl:+--server-log $sl} 2>&1 | grep -E '_u1: rc=|Traceback|Error'
echo "\$(date +%T) done \$tag"
JOB
  chmod +x $R/$W.job.sh
  $S/watch.sh $W -- bash -c "xargs -P 4 -L 1 $R/$W.job.sh < $R/$W.queue"
  log "exit quality $ARM $?"
else
  log "gate failed for $W"
fi
[ $be = vllm ] && $S/vllm_server.sh stop || $S/llama_server.sh stop
log "quality arm $ARM done"
