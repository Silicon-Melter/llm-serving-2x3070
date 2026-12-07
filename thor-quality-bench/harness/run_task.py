#!/usr/bin/python3 -I
"""run_task.py --backend vllm|llama --task t1|t2|t3 --tag TAG [--users N] [--cap-min 30] [--server-log PATH]

One run of the lead/worker harness (PLAN.md amendment 10): a Claude Code lead (the user's normal login) hands the
work to Qwen workers (bin/qwen-worker: headless Claude Code on the local model server, in a container).
Each user gets a fresh copy of the pinned repo in runs/<TAG>/<TAG>_u<k>/repo. All users start together.
Writes per user: lead.jsonl (receive-time-stamped stream-json), worker_NN.jsonl, check.json;
per run: run.json, metrics.jsonl (server /metrics every 1 s), server_log.txt."""
import argparse, json, os, shutil, signal, subprocess, threading, time, urllib.request

H = os.path.expanduser("~/bench-llm/thor-qwen/harness")
SRC = os.path.join(H, "src/more-itertools")
IMG = "nvcr.io/nvidia/pytorch:26.03-py3"
BACKENDS = {
    "vllm": {"port": 8000, "model": "qwen3.8-27b",
             "label": "A: Qwen3.8-27B FP8 (Marlin W8A16 GEMM), vLLM 0.19 (NGC 26.04), MTP k=3, prefix caching on"},
    "mock": {"port": 8009, "model": "mock-qwen", "label": "plumbing test: fake endpoint, no model"},
    "sonnet": {"port": 9, "model": "claude-sonnet-5-5", "worker": "sonnet-worker", "effort": "high",
               "label": "S: Claude Sonnet 5.5 via the Anthropic API (earth's login), Claude Code 2.1.337 on the host; same prompt, settings, tools, allowlist, checks and cap as the Qwen workers; baseline (amendment 21)"},
    "llama": {"port": 8001, "model": "qwen4-35b-a3b",
              "label": "B: Qwen4-35B-A3B Q4_K_M, llama.cpp 4066b9d, prompt cache on; worker effortLevel high (Claude Code default; 'medium' rejected by the Qwen4 template)",
              "effort": "high"},
}
TASKS = {
    "t1": "In this repository, where is `collapse` implemented and how does it work? Explain how it decides what to "
          "flatten, what `base_type` and `levels` do, and how strings are handled. Don't change any files.",
    "t2": "There's a bug: `list(split_at(range(10), lambda n: n % 2 == 1, maxsplit=2))` should return "
          "`[[0], [2], [4, 5, 6, 7, 8, 9]]` but doesn't, and two tests in tests/test_more.py fail. Find and fix the "
          "bug in the library code (don't change the tests), then run the test suite to confirm everything passes.",
    "t3": "Add a new function `longest_run(iterable, pred=bool)` to more_itertools (in more_itertools/more.py) that "
          "returns the length of the longest run of consecutive items for which `pred(item)` is true, or 0 if there "
          "is none. It must accept any iterable, including iterators. Export it like the other functions (`__all__` "
          "and the type stub more_itertools/more.pyi), add tests for it in tests/test_more.py, and run the full test "
          "suite to confirm everything passes.",
}
SYSTEM_APPEND = ("You lead a small agent team. Before anything else, load the qwen-team skill and follow it "
                 "for this task.")
BUG_OLD = ("            if keep_separator:\n                yield [item]\n            if maxsplit == 1:\n"
           "                yield list(it)\n                return\n            buf = []\n            maxsplit -= 1")
BASELINE_PASSED = 765
_BANK_PATH = os.path.join(os.path.expanduser("~/bench-llm/thor-qwen/harness"), "bank", "tasks.json")
BANK = {t["id"]: t for t in json.load(open(_BANK_PATH))} if os.path.exists(_BANK_PATH) else {}


def setup_user(run, task, be):
    os.makedirs(run)
    repo = os.path.join(run, "repo")
    shutil.copytree(SRC, repo, symlinks=True)
    if task == "t2":
        p = os.path.join(repo, "more_itertools/more.py"); s = open(p).read()
        assert s.count(BUG_OLD) == 1
        open(p, "w").write(s.replace(BUG_OLD, BUG_OLD.replace("if maxsplit == 1:", "if maxsplit == 0:")))
    elif task in BANK and BANK[task]["kind"] == "bug":
        t = BANK[task]; p = os.path.join(repo, t["file"]); s = open(p).read()
        assert s.count(t["old"]) == 1
        open(p, "w").write(s.replace(t["old"], t["new"]))
    m = be["model"]
    if be.get("worker") == "sonnet-worker":  # amendment 21: real API under earth's login; same settings otherwise
        S = "//home/mic-743/bench-llm/thor-qwen"
        ws = {"model": m, "disableClaudeAiConnectors": True, "autoCompactWindow": 60000, "effortLevel": be.get("effort", "medium"),
              "env": {"ANTHROPIC_DEFAULT_SONNET_MODEL": m, "ANTHROPIC_DEFAULT_OPUS_MODEL": m, "ANTHROPIC_DEFAULT_HAIKU_MODEL": m,
                      "CLAUDE_CODE_DISABLE_ADVISOR_TOOL": "1", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"},
              "permissions": {"deny": [f"Read({S}/harness/bank/**)", f"Read({S}/harness/hidden/**)", f"Read({S}/harness/runs/h*/**)",
                                       f"Read({S}/results/**)", f"Read({S}/raw/**)", f"Read({S}/*.md)", "Read(//home/mic-743/.claude/**)",
                                       "Read(//tmp/claude-1000/**)", "Bash(git diff --no-index:*)"]}}
        json.dump(ws, open(os.path.join(run, "worker_settings.json"), "w"), indent=1)
        return repo
    ws = {"model": m, "disableClaudeAiConnectors": True, "autoCompactWindow": 60000, "effortLevel": be.get("effort", "medium"),
          "env": {"ANTHROPIC_BASE_URL": f"http://127.0.0.1:{be['port']}", "ANTHROPIC_AUTH_TOKEN": "local-dummy",
                  "ANTHROPIC_DEFAULT_SONNET_MODEL": m, "ANTHROPIC_DEFAULT_OPUS_MODEL": m,
                  "ANTHROPIC_DEFAULT_HAIKU_MODEL": m, "CLAUDE_CODE_DISABLE_ADVISOR_TOOL": "1",
                  "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}}
    json.dump(ws, open(os.path.join(run, "worker_settings.json"), "w"), indent=1)
    return repo


def lead_cmd(prompt):
    cmd = ["claude", "-p", prompt, "--output-format", "stream-json", "--verbose", "--include-partial-messages",
           "--strict-mcp-config", "--settings", os.path.join(H, "lead_settings.json"),
           "--plugin-dir", os.path.join(H, "lead-plugin"), "--append-system-prompt", SYSTEM_APPEND,
           "--tools", "Read,Grep,Glob,Bash,Skill", "--permission-mode", "dontAsk", "--permission-prompts", "none",
           "--allowedTools", "Bash(qwen-worker:*)", "Bash(run-tests:*)", "Bash(repo-diff:*)", "Skill"]
    if os.environ.get("LEAD_MODEL"):
        cmd += ["--model", os.environ["LEAD_MODEL"]]
    return cmd


def pump(proc, path, box):
    with open(path, "a") as out:
        for line in proc.stdout:
            t = time.time(); line = line.rstrip("\n")
            try:
                ev = json.loads(line)
            except ValueError:
                out.write(json.dumps({"t": t, "raw": line}) + "\n"); out.flush(); continue
            out.write(json.dumps({"t": t, "ev": ev}) + "\n"); out.flush()
            if ev.get("type") == "result":
                box["result"] = ev


def poll_metrics(port, path, stop):
    with open(path, "w") as out:
        while not stop.is_set():
            t = time.time()
            try:
                txt = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=2).read().decode()
                m = {}
                for ln in txt.splitlines():
                    if ln.startswith("#") or "_bucket" in ln or not ln.strip():
                        continue
                    k, _, v = ln.rpartition(" ")
                    try:
                        m[k] = float(v)
                    except ValueError:
                        pass
                mem = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith(("MemAvailable", "SwapFree"))}
                rec = {"t": t, "m": m, "mem_kib": mem}
                if any(k.startswith("llamacpp:") for k in m):  # llama-server: per-slot state (busy slots only carry counts)
                    try:
                        sl = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/slots", timeout=2).read())
                        rec["slots"] = [[x.get("id"), int(bool(x.get("is_processing"))), x.get("n_prompt_tokens"),
                                         x.get("n_prompt_tokens_processed"), x.get("n_prompt_tokens_cache"),
                                         ((x.get("next_token") or [{}])[0] or {}).get("n_decoded")]
                                        for x in sl if x.get("is_processing")]
                    except Exception as e:
                        rec["slots_err"] = repr(e)
                out.write(json.dumps(rec) + "\n"); out.flush()
            except Exception as e:
                out.write(json.dumps({"t": t, "err": repr(e)}) + "\n"); out.flush()
            stop.wait(max(0.0, 1.0 - (time.time() - t)))


def in_box(repo, args, extra=()):
    # named, memory-capped, and removed on timeout, so an agent-written test that never ends cannot hang the harness
    name = f"chk-{os.getpid()}-{time.time_ns() % 10**9}"
    try:
        r = subprocess.run(["docker", "run", "--rm", "--name", name, "--memory", "16g", "--network", "none",
                            "-u", "1000:1000", "-e", "HOME=/tmp", "-e", f"PYTHONPATH={repo}", "-v", f"{repo}:{repo}",
                            *extra, "-w", repo, "--entrypoint", args[0], IMG, *args[1:]],
                           capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        return 124, "harness: check timed out after 900 s (container removed)\n0 passed, 1 error in 900s"
    return r.returncode, r.stdout + r.stderr


def counts(out):
    last = [l for l in out.strip().splitlines() if " in " in l and ("passed" in l or "failed" in l or "error" in l)]
    line = last[-1] if last else ""
    def n(word):
        for part in line.replace("=", " ").split(","):
            w = part.split()
            if len(w) >= 2 and w[1].startswith(word):
                return int(w[0])
        return 0
    return {"line": line.strip("= "), "passed": n("passed"), "failed": n("failed"), "errors": n("error")}


def check(run, task, result_text):
    repo = os.path.join(run, "repo"); c = {"task": task}
    git = ["git", "-c", "safe.directory=*"]
    _, c["changed_files"] = in_box(repo, git + ["diff", "--name-only"])
    c["changed_files"] = c["changed_files"].split()
    _, st = in_box(repo, git + ["status", "--porcelain", "--untracked-files=all"])
    c["untracked"] = [l[3:] for l in st.splitlines() if l.startswith("??") and "__pycache__" not in l]
    _, diff = in_box(repo, git + ["--no-pager", "diff"])
    open(os.path.join(run, "final.diff"), "w").write(diff)
    rc, out = in_box(repo, ["python3", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"])
    open(os.path.join(run, "final_tests.txt"), "w").write(out)
    c["suite"] = counts(out); c["suite"]["rc"] = rc
    text = result_text or ""
    if task == "t1":
        c["names_file"] = "more.py" in text
        c["names_function"] = "collapse" in text
        c["mentions_strings"] = any(w in text for w in ("str", "string", "bytes"))
        c["unchanged"] = not c["changed_files"] and not c["untracked"]
        c["auto_pass"] = c["names_file"] and c["names_function"] and c["unchanged"]
        c["note"] = "auto check only; answer read by hand, see analysis"
    elif task == "t2":
        c["auto_pass"] = (c["suite"]["failed"] == 0 and c["suite"]["errors"] == 0
                          and c["suite"]["passed"] == BASELINE_PASSED
                          and set(c["changed_files"]) <= {"more_itertools/more.py"} and not c["untracked"])
        c["note"] = "diff is against the pinned commit; an exact revert of the injected bug leaves an empty diff"
    elif task == "t3":
        rc2, out2 = in_box(repo, ["python3", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                                  "/hidden/test_longest_run_hidden.py"],
                           ("-v", f"{H}/hidden:/hidden:ro"))
        open(os.path.join(run, "hidden_test.txt"), "w").write(out2)
        c["hidden"] = counts(out2); c["hidden"]["rc"] = rc2
        c["test_added"] = "longest_run" in diff.split("diff --git a/tests/test_more.py")[-1] if "a/tests/test_more.py" in diff else False
        c["stub_has_it"] = "longest_run" in open(os.path.join(repo, "more_itertools/more.pyi")).read()
        c["auto_pass"] = (rc2 == 0 and c["hidden"]["failed"] == 0 and c["suite"]["failed"] == 0
                          and c["suite"]["errors"] == 0 and c["suite"]["passed"] > BASELINE_PASSED and c["test_added"])
    elif task in BANK and BANK[task]["kind"] == "bug":
        t = BANK[task]
        c["auto_pass"] = (c["suite"]["failed"] == 0 and c["suite"]["errors"] == 0
                          and c["suite"]["passed"] == BASELINE_PASSED
                          and set(c["changed_files"]) <= {t["file"]} and not c["untracked"])
        c["note"] = "bank bug task; diff is against the pinned commit"
    elif task in BANK and BANK[task]["kind"] == "feature":
        t = BANK[task]; hidden = "/bank/" + t["hidden_test"].split("bank/", 1)[1]
        rc2, out2 = in_box(repo, ["python3", "-m", "pytest", "-q", "-p", "no:cacheprovider", hidden],
                           ("-v", f"{H}/bank:/bank:ro"))
        open(os.path.join(run, "hidden_test.txt"), "w").write(out2)
        c["hidden"] = counts(out2); c["hidden"]["rc"] = rc2
        tests_diff = diff.split("diff --git a/tests/test_more.py")[-1] if "a/tests/test_more.py" in diff else ""
        c["test_added"] = t["function"].split("(")[0] in tests_diff
        c["auto_pass"] = (rc2 == 0 and c["hidden"]["failed"] == 0 and c["suite"]["failed"] == 0
                          and c["suite"]["errors"] == 0 and c["suite"]["passed"] > BASELINE_PASSED and c["test_added"])
    json.dump(c, open(os.path.join(run, "check.json"), "w"), indent=1)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=BACKENDS)
    ap.add_argument("--task", required=True, choices=list(TASKS) + list(BANK))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--users", type=int, default=1)
    ap.add_argument("--cap-min", type=float, default=30)
    ap.add_argument("--server-log", default="")
    ap.add_argument("--label-extra", default="")
    ap.add_argument("--solo", action="store_true", help="no Claude lead: one Qwen session per user gets the task prompt")
    a = ap.parse_args()
    be = BACKENDS[a.backend]; top = os.path.join(H, "runs", a.tag)
    if os.path.exists(top):
        raise SystemExit(f"{top} exists")
    os.makedirs(top)
    runs = [os.path.join(top, f"{a.tag}_u{k}") for k in range(1, a.users + 1)]
    for r in runs:
        setup_user(r, a.task, be)
    log_off = os.path.getsize(a.server_log) if a.server_log else 0
    stop = threading.Event()
    mt = threading.Thread(target=poll_metrics, args=(be["port"], os.path.join(top, "metrics.jsonl"), stop), daemon=True)
    mt.start(); time.sleep(1.5)
    base_env = {"HOME": os.environ["HOME"], "USER": os.environ.get("USER", ""), "LANG": "C.UTF-8", "TERM": "dumb",
                "PATH": f"{H}/bin:{os.environ['HOME']}/.local/bin:/usr/local/bin:/usr/bin:/bin",
                "QWEN_PORT": str(be["port"]), "QWEN_MODEL": be["model"],
                "BASH_DEFAULT_TIMEOUT_MS": "1800000", "BASH_MAX_TIMEOUT_MS": "1800000"}
    prompt = TASKS[a.task] if a.task in TASKS else BANK[a.task]["prompt"]; procs = []
    t_start = time.time()
    for r in runs:
        env = dict(base_env, QWEN_RUN_DIR=r)
        lp = os.path.join(r, "lead.jsonl")
        with open(lp, "w") as f:
            f.write(json.dumps({"t": time.time(), "harness": "start", "prompt": prompt}) + "\n")
        if a.solo:
            p = subprocess.Popen([os.path.join(H, "bin", be.get("worker", "qwen-worker"))], cwd=os.path.join(r, "repo"), env=env,
                                 stdin=subprocess.PIPE, stdout=open(os.path.join(r, "solo_stdout.txt"), "w"),
                                 stderr=subprocess.STDOUT, text=True, start_new_session=True)
            p.stdin.write(prompt); p.stdin.close()
            box = {"solo": True}; th = threading.Thread(target=lambda: None, daemon=True); th.start()
        else:
            p = subprocess.Popen(lead_cmd(prompt), cwd=os.path.join(r, "repo"), env=env, stdin=subprocess.DEVNULL,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                 start_new_session=True)
            box = {}; th = threading.Thread(target=pump, args=(p, lp, box), daemon=True); th.start()
        procs.append((r, p, box, th))
    deadline = t_start + a.cap_min * 60; timed_out = set()
    for r, p, box, th in procs:
        try:
            p.wait(timeout=max(1, deadline - time.time()))
        except subprocess.TimeoutExpired:
            timed_out.add(r)
            os.killpg(p.pid, signal.SIGTERM); time.sleep(3); os.killpg(p.pid, signal.SIGKILL)
            names = subprocess.run(["docker", "ps", "-q", "-f", f"name=qw-{os.path.basename(r)}-"],
                                   capture_output=True, text=True).stdout.split()
            if names:
                subprocess.run(["docker", "rm", "-f", *names], capture_output=True)
        th.join(timeout=10)
        with open(os.path.join(r, "lead.jsonl"), "a") as f:
            f.write(json.dumps({"t": time.time(), "harness": "end", "rc": p.returncode,
                                "timed_out": r in timed_out}) + "\n")
    t_end = time.time(); time.sleep(2); stop.set(); mt.join(timeout=5)
    if a.backend == "vllm":
        sl = subprocess.run(["docker", "logs", "--since", str(int(t_start) - 5), "qwen-vllm"],
                            capture_output=True, text=True)
        open(os.path.join(top, "server_log.txt"), "w").write(sl.stdout + sl.stderr)
    elif a.server_log:
        with open(a.server_log, "rb") as f:
            f.seek(log_off); open(os.path.join(top, "server_log.txt"), "wb").write(f.read())
    if a.solo:
        a.label_extra = ("fully local: no Claude lead, one Qwen session per user" + (f"; {a.label_extra}" if a.label_extra else ""))
    summary = {"solo": a.solo, "tag": a.tag, "backend": a.backend, "label": be["label"] + (f" | {a.label_extra}" if a.label_extra else ""), "task": a.task, "prompt": prompt,
               "users": a.users, "t_start": t_start, "t_end": t_end, "cap_min": a.cap_min,
               "lead_cmd": None if a.solo else lead_cmd("<prompt>"),
               "system_append": None if a.solo else SYSTEM_APPEND,
               "solo_cmd": "qwen-worker <task prompt on stdin> (same container, settings, tools and allowlist as a worker)" if a.solo else None,
               "per_user": []}
    for r, p, box, th in procs:
        res = box.get("result") or {}
        if a.solo:
            wl = os.path.join(r, "worker_01.jsonl")
            if os.path.exists(wl):
                for line in open(wl):
                    try:
                        ev = json.loads(line).get("ev") or {}
                    except ValueError:
                        continue
                    if ev.get("type") == "result":
                        res = ev
        c = check(r, a.task, res.get("result"))
        summary["per_user"].append({"run": os.path.basename(r), "rc": p.returncode, "timed_out": r in timed_out,
                                    "lead_result": {k: res.get(k) for k in ("is_error", "duration_ms", "num_turns",
                                                    "total_cost_usd", "usage", "subtype")},
                                    "check": c})
        print(f"{os.path.basename(r)}: rc={p.returncode} timed_out={r in timed_out} "
              f"wall={(t_end - t_start):.0f}s pass={c.get('auto_pass')} suite={c['suite']['line']}")
    json.dump(summary, open(os.path.join(top, "run.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
