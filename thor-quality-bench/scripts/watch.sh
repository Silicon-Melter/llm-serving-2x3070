#!/bin/bash
# watch.sh <tag> -- <command...>
# Runs <command> while logging tegrastats (1 s) and enforcing the stop rule from PLAN.md:
#   reflex < 12 fps in two consecutive 10 s log lines, MemAvailable < 8 GiB, or swap growth > 512 MiB
#   -> stop the benchmark servers (container qwen-vllm, process llama-server) and mark the run STOPPED.
# Writes raw/<tag>.tegra.log, raw/<tag>.reflex.log, raw/<tag>.watch.log
set -u
R=$HOME/bench-llm/thor-qwen/raw; TAG=$1; shift; [ "$1" = "--" ] && shift
TL=$R/$TAG.tegra.log; WL=$R/$TAG.watch.log; FL=$R/$TAG.reflex.log
T0=$(date -Is)
tegrastats --interval 1000 --logfile "$TL" & TPID=$!
swap0=$(awk '/SwapFree/{f=$2}/SwapTotal/{t=$2}END{print t-f}' /proc/meminfo)
(
  low=0
  while true; do
    sleep 10
    RL=$(docker logs --since 12s retina-edge-reflex-1 2>&1)
    fps=$(echo "$RL" | grep -oE '[0-9.]+ fps' | tail -1 | cut -d' ' -f1)
    upstream=$(echo "$RL" | grep -cE 'no frames from the relay|cannot open rtsp')
    avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    swap=$(awk '/SwapFree/{f=$2}/SwapTotal/{t=$2}END{print t-f}' /proc/meminfo)
    echo "$(date +%T) reflex_fps=${fps:-NA} upstream_warnings=$upstream mem_avail_gib=$avail swap_growth_kib=$((swap - swap0))" >> "$WL"
    # fps line missing: upstream relay outage (reflex says so) is logged, not stopped; silence otherwise counts as low
    if [ -z "$fps" ] && [ "$upstream" -gt 0 ]; then echo "$(date +%T) UPSTREAM_OUTAGE (relay; not caused by this run)" >> "$WL"; low=0
    elif [ -z "$fps" ] || awk "BEGIN{exit !($fps < 12)}"; then low=$((low+1)); else low=0; fi
    reason=""
    [ $low -ge 2 ] && reason="reflex below 12 fps or silent twice (no relay warning)"
    [ "$avail" -lt 8 ] && reason="MemAvailable ${avail} GiB < 8"
    [ $((swap - swap0)) -gt 524288 ] && reason="swap grew > 512 MiB"
    if [ -n "$reason" ]; then
      echo "$(date +%T) STOP: $reason" | tee -a "$WL"
      docker rm -f qwen-vllm >/dev/null 2>&1; pkill -x llama-server
      touch "$R/$TAG.STOPPED"; break
    fi
  done
) & WPID=$!
"$@"; RC=$?
kill $WPID 2>/dev/null; wait $WPID 2>/dev/null
kill $TPID 2>/dev/null; wait $TPID 2>/dev/null
docker logs --since "$T0" retina-edge-reflex-1 2>&1 | grep -E 'fps' > "$FL"
python3 -I - "$TL" "$FL" <<'EOF'
import re, sys, statistics as st
tl, fl = sys.argv[1], sys.argv[2]
g, c, s, temp = [], [], [], []
for line in open(tl):
    m = re.search(r"VDD_GPU (\d+)mW", line); g.append(int(m.group(1)) if m else 0)
    m = re.search(r"VDD_CPU_SOC_MSS (\d+)mW", line); c.append(int(m.group(1)) if m else 0)
    m = re.search(r"VIN_SYS_5V0 (\d+)mW", line); s.append(int(m.group(1)) if m else 0)
    m = re.search(r"tj@([\d.]+)C", line); temp.append(float(m.group(1)) if m else 0)
fps = [float(x) for x in re.findall(r"([\d.]+) fps", open(fl).read())]
f2r = [int(x) for x in re.findall(r"frame-to-result (\d+) ms", open(fl).read())]
if g:
    print(f"POWER mean GPU {st.mean(g)/1000:.1f} W (max {max(g)/1000:.1f}), CPU_SOC_MSS {st.mean(c)/1000:.1f} W, SYS_5V0 {st.mean(s)/1000:.1f} W, "
          f"sum {(st.mean(g)+st.mean(c)+st.mean(s))/1000:.1f} W; tj max {max(temp):.1f} C; {len(g)} samples")
if fps:
    print(f"REFLEX fps min {min(fps)} mean {st.mean(fps):.2f}; frame-to-result max {max(f2r) if f2r else 'NA'} ms; {len(fps)} lines")
EOF
[ -f "$R/$TAG.STOPPED" ] && echo "RUN STOPPED by watch rule" && exit 99
exit $RC
