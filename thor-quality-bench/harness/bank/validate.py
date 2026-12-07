#!/usr/bin/python3 -I
"""validate.py [ID ...]  -- validate bank tasks in the no-network test container, one container at a time.

Bug task:     fresh copy of the pinned repo -> apply old->new (exactly one occurrence) -> full suite (expect failures)
              -> restore the original file -> full suite (expect BASELINE_PASSED passed, 0 failed).
Feature task: fresh copy -> hidden test with no implementation (expect failure) -> append bank/ref/<id>.py to
              more.py and add the name to __all__ -> hidden test (expect pass) -> full suite (expect BASELINE_PASSED).
Tests run exactly like run_task.in_box(); the hidden test is mounted read-only at /hidden like run_task.check().
Results: bank/validation_results.json (merged across invocations), pytest outputs: bank/validation_logs/,
container wall times: bank/validation_containers.log.
Copies live under bank/work/<id>/ and are deleted by hand when validation is finished."""
import json, os, shutil, subprocess, sys, time

H = os.path.expanduser("~/bench-llm/thor-qwen/harness")
BANK = os.path.join(H, "bank")
SRC = os.path.join(H, "src/more-itertools")
WORK = os.path.join(BANK, "work")
IMG = "nvcr.io/nvidia/pytorch:26.03-py3"
BASELINE_PASSED = 765
TIMEOUT = 600


def in_box(repo, args, extra=(), name="bankval"):
    """Same command as run_task.in_box(), plus a container name so a timed-out run can be removed."""
    cmd = ["docker", "run", "--rm", "--name", name, "--network", "none", "-u", "1000:1000", "-e", "HOME=/tmp",
           "-e", f"PYTHONPATH={repo}", "-v", f"{repo}:{repo}", *extra, "-w", repo,
           "--entrypoint", args[0], IMG, *args[1:]]
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT)
        rc, out = r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)  # our own container only
        rc, out = -9, "TIMEOUT"
    dt = time.time() - t0
    with open(os.path.join(BANK, "validation_containers.log"), "a") as f:
        f.write(f"{name} rc={rc} start={t0:.1f} sec={dt:.1f}\n")
    return rc, out, dt


def counts(out):
    """Same parser as run_task.counts()."""
    last = [l for l in out.strip().splitlines() if " in " in l and ("passed" in l or "failed" in l or "error" in l)]
    line = last[-1] if last else ""

    def n(word):
        for part in line.replace("=", " ").split(","):
            w = part.split()
            if len(w) >= 2 and w[1].startswith(word):
                return int(w[0])
        return 0
    return {"line": line.strip("= "), "passed": n("passed"), "failed": n("failed"), "errors": n("error")}


def node_ids(out):
    return sorted({l.split(" ")[1] for l in out.splitlines() if l.startswith(("FAILED ", "ERROR "))})


def fresh_copy(tid):
    repo = os.path.join(WORK, tid)
    shutil.rmtree(repo, ignore_errors=True)
    shutil.copytree(SRC, repo, symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))
    return repo


def suite(repo, name):
    rc, out, dt = in_box(repo, ["python3", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"], name=name)
    c = counts(out); c.update(rc=rc, sec=round(dt, 1), failing=node_ids(out))
    return c, out


def hidden(repo, tid, name):
    rc, out, dt = in_box(repo, ["python3", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                                f"/hidden/test_{tid}_hidden.py"], ("-v", f"{BANK}/hidden:/hidden:ro"), name=name)
    c = counts(out); c.update(rc=rc, sec=round(dt, 1), failing=node_ids(out))
    return c, out


def add_reference(repo, tid, function):
    p = os.path.join(repo, "more_itertools/more.py")
    s = open(p).read()
    head = "__all__ = [\n"
    assert s.count(head) == 1
    s = s.replace(head, f"{head}    '{function}',\n")
    s = s.rstrip("\n") + "\n\n" + open(os.path.join(BANK, "ref", f"{tid}.py")).read()
    open(p, "w").write(s)


def validate(task):
    tid = task["id"]; r = {"id": tid, "kind": task["kind"], "function": task["function"]}
    repo = fresh_copy(tid)
    logdir = os.path.join(BANK, "validation_logs"); os.makedirs(logdir, exist_ok=True)
    if task["kind"] == "bug":
        p = os.path.join(repo, task["file"]); orig = open(p).read()
        r["old_count"] = orig.count(task["old"])
        assert r["old_count"] == 1, (tid, r["old_count"])
        open(p, "w").write(orig.replace(task["old"], task["new"]))
        r["bugged"], out = suite(repo, f"bankval-{tid}-bug")
        open(os.path.join(logdir, f"{tid}_bugged.txt"), "w").write(out)
        open(p, "w").write(orig)
        r["reverted"], out = suite(repo, f"bankval-{tid}-revert")
        open(os.path.join(logdir, f"{tid}_reverted.txt"), "w").write(out)
        b, v = r["bugged"], r["reverted"]
        r["ok"] = (b["errors"] == 0 and 1 <= b["failed"] <= 6 and b["passed"] + b["failed"] == BASELINE_PASSED
                   and v["passed"] == BASELINE_PASSED and v["failed"] == 0 and v["errors"] == 0)
    else:
        r["hidden_noimpl"], out = hidden(repo, tid, f"bankval-{tid}-noimpl")
        open(os.path.join(logdir, f"{tid}_hidden_noimpl.txt"), "w").write(out)
        add_reference(repo, tid, task["function"])
        r["hidden_ref"], out = hidden(repo, tid, f"bankval-{tid}-ref")
        open(os.path.join(logdir, f"{tid}_hidden_ref.txt"), "w").write(out)
        r["suite_ref"], out = suite(repo, f"bankval-{tid}-suite")
        open(os.path.join(logdir, f"{tid}_suite_ref.txt"), "w").write(out)
        a, h, s = r["hidden_noimpl"], r["hidden_ref"], r["suite_ref"]
        r["ok"] = (a["rc"] != 0 and a["failed"] + a["errors"] > 0
                   and h["rc"] == 0 and h["failed"] == 0 and h["errors"] == 0 and h["passed"] > 0
                   and s["passed"] == BASELINE_PASSED and s["failed"] == 0 and s["errors"] == 0)
    return r


def main():
    tasks = json.load(open(os.path.join(BANK, "tasks.json")))
    want = set(sys.argv[1:])
    rp = os.path.join(BANK, "validation_results.json")
    results = json.load(open(rp)) if os.path.exists(rp) else {}
    for t in tasks:
        if want and t["id"] not in want:
            continue
        r = validate(t)
        results[t["id"]] = r
        json.dump(results, open(rp, "w"), indent=1)
        brief = {k: (v["line"] if isinstance(v, dict) and "line" in v else v) for k, v in r.items()}
        print(json.dumps(brief), flush=True)


if __name__ == "__main__":
    main()
