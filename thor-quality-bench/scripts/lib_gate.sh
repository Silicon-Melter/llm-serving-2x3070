# lib_gate.sh: source me. gate <backend> <prefix>: the read-only plumbing check used before every arm.
gate() {
  local H=$HOME/bench-llm/thor-qwen/harness g=$HOME/bench-llm/thor-qwen/harness/runs/$2_gate port model
  rm -rf "$g"
  python3 -I -c "import sys; sys.path.insert(0, '$H'); import run_task as r; r.setup_user('$g', 't1', r.BACKENDS['$1'])"
  port=$(python3 -I -c "import sys; sys.path.insert(0, '$H'); import run_task as r; print(r.BACKENDS['$1']['port'])")
  model=$(python3 -I -c "import sys; sys.path.insert(0, '$H'); import run_task as r; print(r.BACKENDS['$1']['model'])")
  QWEN_RUN_DIR=$g QWEN_PORT=$port QWEN_MODEL=$model timeout 1200 $H/bin/${GATE_WORKER:-qwen-worker} \
    "Read-only question, do not change any files: which file in this repository defines the function first_true, and what does it return when no item matches?" > $g/answer.txt 2>&1
  python3 -I - "$g" <<'PY'
import json, sys
g = sys.argv[1]; ok = False; tools = 0; think = 0
for l in open(g + "/worker_01.jsonl"):
    e = json.loads(l).get("ev", {})
    if e.get("type") == "assistant":
        tools += sum(1 for c in e["message"]["content"] if c.get("type") == "tool_use")
        think += sum(len(c.get("thinking") or "") for c in e["message"]["content"] if c.get("type") == "thinking")
    if e.get("type") == "result":
        ok = (not e.get("is_error")) and "recipes" in (e.get("result") or "")
print(f"GATE {'PASS' if ok and tools else 'FAIL'}: answer_ok={ok} tool_calls={tools} thinking_chars={think}")
sys.exit(0 if ok and tools else 1)
PY
}
