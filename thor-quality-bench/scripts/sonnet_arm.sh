#!/bin/bash
# sonnet_arm.sh: PLAN.md amendment 21, Claude Sonnet 5.5 baseline for ROADMAP 6F. 16 tasks x 3, 4 at a time, no GPU.
# Resumable: finished runs (run.json present) are skipped; incomplete run dirs move to harness/runs/_partial.
# Start detached: setsid nohup scripts/sonnet_arm.sh > raw/sonnet.console.log 2>&1 < /dev/null &
set -u
B=$HOME/bench-llm/thor-qwen; S=$B/scripts; H=$B/harness; R=$B/raw; W=sF_S_on
log() { echo "$(date +%T) $*"; }
. $S/lib_gate.sh
echo $$ > $R/sonnet_arm.pid; log "sonnet arm start (pid $$)"
if [ -f $H/runs/${W}_gate/answer.txt ] && grep -q 'GATE PASS' $R/sonnet.gate.txt 2>/dev/null; then
  log "gate passed earlier; not repeated"
elif GATE_WORKER=sonnet-worker gate sonnet $W | tee $R/sonnet.gate.txt | grep -q 'GATE PASS'; then
  cat $R/sonnet.gate.txt
else
  cat $R/sonnet.gate.txt; log "gate failed for $W"; exit 1
fi
python3 -I -c "
import random
tasks = ['t2', 't3'] + ['b%02d' % i for i in range(1, 10)] + ['f%02d' % i for i in range(1, 6)]
jobs = [(t, r) for t in tasks for r in (1, 2, 3)]
random.Random(20261207).shuffle(jobs)
print('\n'.join(f'{t} {r}' for t, r in jobs))" > $R/$W.queue
cat > $R/$W.job.sh <<JOB
#!/bin/bash
t=\$1; r=\$2; tag=${W}_\${t}_r\$r
[ -f $R/$W.STOPPED ] && { echo "skip \$tag (watchdog stop)"; exit 0; }
[ -f $R/QUALITY.STOP ] && { echo "skip \$tag (stop file)"; exit 0; }
[ -f $H/runs/\$tag/run.json ] && { echo "skip \$tag (already done)"; exit 0; }
[ -d $H/runs/\$tag ] && { mkdir -p $H/runs/_partial; mv $H/runs/\$tag $H/runs/_partial/\$tag.\$(date +%s); echo "moved incomplete \$tag to runs/_partial"; }
python3 -I $H/run_task.py --backend sonnet --task \$t --tag \$tag --solo --label-extra "quality arm S_on: Claude baseline (amendment 21)" 2>&1 | grep -E '_u1: rc=|Traceback|Error'
echo "\$(date +%T) done \$tag"
JOB
chmod +x $R/$W.job.sh
$S/watch.sh $W -- bash -c "xargs -P 4 -L 1 $R/$W.job.sh < $R/$W.queue"
log "exit sonnet arm $?"
log "sonnet arm done"
