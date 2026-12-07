#!/usr/bin/env python3
"""Coder benchmark driver: an Opus lead writes one frozen spec per task, each coder arm implements it in a fresh
copy of the library, hidden tests score it, and the lead may send up to MAX_ROUNDS corrections.

  run.py spec [--tasks id,id]                 write the specs (both brief styles) that every arm will reuse
  run.py run --arm NAME [--tasks id,id] [--reps N]

One JSON per (arm, task, repeat) under results/coderbench/runs/; a finished run is never repeated, so the driver
can be restarted after an interruption.
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_tasks as mt

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "coderbench"
WORK = Path(os.environ.get("CODERBENCH_WORK", "/media/earth/SSD2/llm-serving/coderbench"))
MAX_ROUNDS = 2
LEAD_MODEL = "opus"
LEAD_TOOLS = "Read,Grep,Glob"
CODER_TOOLS = "Read,Edit,Write,Grep,Glob,Bash"
CODER_ALLOWED = "Read,Edit,Write,Grep,Glob,Bash(python -m pytest:*)"

CORRECTION = """You are the lead of a small coding team. You gave a coder the spec below. Its attempt is in your
current directory (read it with Read, Grep, Glob; you cannot edit). The acceptance tests still fail.

=== SPEC YOU GAVE ===
{spec}

=== THE CODER'S DIFF ===
{diff}

=== ACCEPTANCE TEST OUTPUT (tail) ===
{out}

Write a short correction for the same coder: what is wrong, where (file and function), and what to change.
Keep the style of the original spec. Do not paste full solution code. Output the correction only."""


RAW = """ROLE: You are the coder for this task. Work only in the current directory (a Python library). Do not use git.
You may run only `python -m pytest ...`; no other shell commands.

TASK
{statement}

DONE WHEN: the behaviour is correct, including edge cases, and the library's existing tests still pass.
REPORT: files changed, the test command you ran and its last line of output."""


def parse_stream(text, root):
    """Summarise a `--output-format stream-json` transcript: final result, tool calls, tool errors, reads outside root."""
    res, calls, errors, outside = {}, 0, 0, []
    root = os.path.realpath(root)
    for line in text.splitlines():
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        msg = ev.get("message")
        content = msg.get("content") if isinstance(msg, dict) else None
        content = content if isinstance(content, list) else []
        if ev.get("type") == "assistant":
            for c in content:
                if isinstance(c, dict) and c.get("type") == "tool_use":
                    calls += 1
                    inp = c.get("input") or {}
                    p = inp.get("file_path") or inp.get("path")
                    if isinstance(p, str) and p.startswith("/") and not (os.path.realpath(p) + "/").startswith(root + "/"):
                        outside.append(p)
        elif ev.get("type") == "user":
            errors += sum(1 for c in content if isinstance(c, dict) and c.get("type") == "tool_result" and c.get("is_error"))
        elif ev.get("type") == "result":
            res = ev
    u = res.get("usage") or {}
    return {"ok": bool(res) and not res.get("is_error"), "result": res.get("result") or "",
            "turns": res.get("num_turns"), "api_ms": res.get("duration_api_ms"), "cost_usd": res.get("total_cost_usd"),
            "in_tokens": u.get("input_tokens"), "out_tokens": u.get("output_tokens"),
            "cache_read": u.get("cache_read_input_tokens"), "cache_write": u.get("cache_creation_input_tokens"),
            "tool_calls": calls, "tool_errors": errors, "outside_paths": outside}


def claude(prompt, cwd, model, tools, allowed, settings=None, log=None, timeout=2400):
    """One headless Claude Code session. User-level settings (hooks, plugins, MCP servers) are left out so every
    arm runs the same bare harness; login still comes from CLAUDE_CONFIG_DIR."""
    cmd = ["claude", "-p", "--model", model, "--output-format", "stream-json", "--verbose",
           "--tools", tools, "--allowedTools", allowed, "--strict-mcp-config", "--setting-sources", "project",
           "--no-session-persistence"]
    if settings:
        cmd += ["--settings", settings]
    t0 = time.time()
    try:
        p = subprocess.run(mt.capped(cmd, os.environ.get("CODERBENCH_SESSION_MEM", "8G")), input=prompt, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        text, err = p.stdout, p.stderr[-800:]
    except subprocess.TimeoutExpired as e:
        text = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = f"TIMEOUT after {timeout} s"
    r = parse_stream(text, cwd)
    r["wall_s"] = round(time.time() - t0, 1)
    if not r["ok"]:
        r["error"] = err
    if log:
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        Path(log).write_text(text)
    return r


def write_spec(task, style, src, out=OUT, work=WORK, call=claude):
    f = Path(out) / "specs" / f"{task['id']}.{style}.md"
    if f.exists():
        return f.read_text()
    if style == "raw":                 # no lead: the coder gets the task statement itself
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(RAW.format(statement=task["statement"]))
        return f.read_text()
    wt = mt.prepare(task, src, Path(work) / "wt" / "spec" / task["id"])
    prompt = (HERE / "briefs" / f"{style}.md").read_text().replace("{statement}", task["statement"])
    r = call(prompt, wt, LEAD_MODEL, LEAD_TOOLS, LEAD_TOOLS, log=Path(work) / "logs" / "spec" / f"{task['id']}.{style}.jsonl")
    if not r["ok"] or len(r["result"]) < 200:
        raise RuntimeError(f"lead failed on {task['id']} {style}: {r.get('error') or r['result'][:200]}")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.with_suffix(".json").write_text(json.dumps({k: v for k, v in r.items() if k != "result"}, indent=1))
    f.write_text(r["result"])
    return r["result"]


def _git(wt, *args):
    return subprocess.run(["git", "-C", str(wt), *args], capture_output=True, text=True).stdout


def run_one(arm_name, arm, task, rep, src, out=OUT, work=WORK, call=claude):
    """Returns the run record; does nothing if this (arm, task, repeat) already has one."""
    f = Path(out) / "runs" / arm_name / f"{task['id']}.r{rep}.json"
    if f.exists():
        return json.loads(f.read_text())
    spec = (Path(out) / "specs" / f"{task['id']}.{arm['style']}.md").read_text()
    wt = mt.prepare(task, src, Path(work) / "wt" / arm_name / f"{task['id']}.r{rep}")
    logs = Path(work) / "logs" / arm_name
    prompt, attempts, corrections, t0 = spec, [], [], time.time()
    for rnd in range(MAX_ROUNDS + 1):
        c = call(prompt, wt, arm["model"], CODER_TOOLS, CODER_ALLOWED, settings=arm.get("settings"),
                 log=logs / f"{task['id']}.r{rep}.a{rnd}.jsonl")
        s = mt.score(task, src, wt)
        c["report_tail"] = c.pop("result")[-600:]
        attempts.append({"coder": c, "hidden": s["hidden"], "full": s["full"], "passed": s["passed"]})
        if s["passed"] or rnd == MAX_ROUNDS:
            break
        _git(wt, "add", "-A", "-N")
        fb = call(CORRECTION.format(spec=spec, diff=_git(wt, "diff")[-20000:] or "(no changes)",
                                    out=(s["full_out"] if s["hidden"] else s["hidden_out"])[-5000:]),
                  wt, LEAD_MODEL, LEAD_TOOLS, LEAD_TOOLS, log=logs / f"{task['id']}.r{rep}.c{rnd}.jsonl")
        text = fb.pop("result")
        corrections.append(fb)
        if not fb["ok"]:
            break
        prompt = (spec + "\n\n---\nA previous attempt at this slice is already in the working directory. "
                  "The lead reviewed it and the acceptance tests still fail. Lead's correction:\n\n" + text)
    _git(wt, "add", "-A", "-N")
    diff = _git(wt, "diff")
    changed = [l for l in _git(wt, "diff", "--name-only").splitlines() if l]
    rec = {"arm": arm_name, "task": task["id"], "kind": task["kind"], "size": task["size"], "rep": rep,
           "passed_first": attempts[0]["passed"], "passed_final": attempts[-1]["passed"],
           "rounds": len(attempts) - 1, "total_wall_s": round(time.time() - t0, 1),
           "coder_wall_s": round(sum(a["coder"]["wall_s"] for a in attempts), 1),
           "lead_wall_s": round(sum(x["wall_s"] for x in corrections), 1),
           "files_changed": changed, "out_of_scope": [p for p in changed if p not in mt.allowed_files(task)],
           "diff_lines": sum(1 for l in diff.splitlines() if l[:1] in "+-" and l[:3] not in ("+++", "---")),
           "attempts": attempts, "corrections": corrections}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.with_suffix(".diff").write_text(diff)
    f.write_text(json.dumps(rec, indent=1))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["spec", "run"])
    ap.add_argument("--arm")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--taskfile", default=None, help="task list (default coderbench/tasks.json)")
    ap.add_argument("--styles", default="standard,tight")
    a = ap.parse_args()
    src = WORK / "src"
    tasks = [t for t in mt.load_tasks(a.taskfile) if not a.tasks or t["id"] in a.tasks.split(",")]
    arms = json.loads((HERE / "arms.json").read_text())
    if a.cmd == "spec":
        for t in tasks:
            for style in a.styles.split(","):
                print(t["id"], style, len(write_spec(t, style, src)), "chars", flush=True)
        return
    arm = arms[a.arm]
    for rep in range(1, a.reps + 1):
        for t in tasks:
            r = run_one(a.arm, arm, t, rep, src)
            print(f"{a.arm} {t['id']} r{rep}: first={'PASS' if r['passed_first'] else 'fail'} "
                  f"final={'PASS' if r['passed_final'] else 'fail'} rounds={r['rounds']} "
                  f"coder={r['coder_wall_s']} s total={r['total_wall_s']} s", flush=True)


if __name__ == "__main__":
    main()
