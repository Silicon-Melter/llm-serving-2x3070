#!/usr/bin/env python3
"""Build one benchmark task in a fresh folder and score an attempt against its hidden tests.

A task is cut from a library checkout (SRC):
  feature: the function body is replaced by `raise NotImplementedError` (the docstring stays);
  bugfix : one exact string inside the function is replaced by a wrong one.
In both cases the function's test class is removed from the copy the coder sees.
Scoring runs the untouched tests of SRC against the coder's package.

  make_tasks.py selfcheck SRC [TASKS.json]   every task must fail on its base state and pass on SRC itself
"""
import ast, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_tasks(path=None):
    return json.loads(Path(path or HERE / "tasks.json").read_text())


def _node(source, name, kinds):
    for n in ast.parse(source).body:
        if isinstance(n, kinds) and n.name == name:
            return n
    raise KeyError(f"{name} not found")


def stub_function(source, name):
    """Keep the signature and docstring of `name`; the body becomes `raise NotImplementedError`."""
    n = _node(source, name, (ast.FunctionDef,))
    lines = source.splitlines(keepends=True)
    first = n.body[0]
    has_doc = isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant) \
        and isinstance(first.value.value, str)
    keep_to = first.end_lineno if has_doc else first.lineno - 1
    indent = " " * first.col_offset
    return "".join(lines[:keep_to]) + f"{indent}raise NotImplementedError\n" + "".join(lines[n.end_lineno:])


def inject_bug(source, name, old, new):
    """Replace `old` by `new` inside function `name`; `old` must occur exactly once there."""
    n = _node(source, name, (ast.FunctionDef,))
    lines = source.splitlines(keepends=True)
    body = "".join(lines[n.lineno - 1:n.end_lineno])
    if body.count(old) != 1:
        raise ValueError(f"{name}: expected exactly one occurrence of {old!r}, found {body.count(old)}")
    return "".join(lines[:n.lineno - 1]) + body.replace(old, new) + "".join(lines[n.end_lineno:])


def remove_class(source, name):
    n = _node(source, name, (ast.ClassDef,))
    lines = source.splitlines(keepends=True)
    start = min([n.lineno] + [d.lineno for d in n.decorator_list]) - 1
    return "".join(lines[:start]) + "".join(lines[n.end_lineno:])


def _git(dest, *args):
    subprocess.run(["git", "-C", str(dest), "-c", "user.name=bench", "-c", "user.email=bench@localhost", *args],
                   check=True, capture_output=True)


def prepare(task, src, dest):
    """Copy SRC to DEST, apply the task, and commit the result as the base state."""
    src, dest = Path(src), Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache"))
    f = dest / task["file"]
    code = f.read_text()
    if task["kind"] == "feature":
        code = stub_function(code, task["func"])
    elif task["kind"] == "bugfix":
        code = inject_bug(code, task["func"], task["bug"]["old"], task["bug"]["new"])
    else:
        raise ValueError(task["kind"])
    f.write_text(code)
    t = dest / task["test_file"]
    t.write_text(remove_class(t.read_text(), task["test_class"]))
    _git(dest, "init", "-q")
    _git(dest, "add", "-A")
    _git(dest, "commit", "-q", "-m", "base")
    return dest


def capped(cmd, mem=None):
    """Prefix cmd so the kernel kills it (and its children) above a memory cap instead of exhausting the machine:
    a wrong implementation can build an endless list. No-op where systemd-run is missing."""
    mem = mem or os.environ.get("CODERBENCH_MEM", "6G")
    if not shutil.which("systemd-run"):
        return list(cmd)
    return ["systemd-run", "--user", "--scope", "--quiet", "-p", f"MemoryMax={mem}", "-p", "MemorySwapMax=0", *cmd]


def _pytest(args, pkg_root, tests_from, timeout):
    """Run SRC's untouched tests against the package in pkg_root."""
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(Path(tests_from), Path(tmp) / "tests", ignore=shutil.ignore_patterns("__pycache__"))
        env = dict(os.environ, PYTHONPATH=str(pkg_root), PYTHONDONTWRITEBYTECODE="1")
        try:
            p = subprocess.run(capped([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=short", *args]),
                               cwd=tmp, env=env, capture_output=True, text=True, timeout=timeout)
            return p.returncode == 0, (p.stdout + p.stderr)[-6000:]
        except subprocess.TimeoutExpired:
            return False, f"TIMEOUT after {timeout} s"


def score(task, src, dest, timeout=300):
    """hidden = the task's own test class; full = every test of the library (no regressions)."""
    tests = Path(src) / Path(task["test_file"]).parent
    name = Path(task["test_file"]).name
    hidden, hout = _pytest([f"tests/{name}::{task['test_class']}"], dest, tests, timeout)
    full, fout = _pytest(["tests"], dest, tests, timeout)
    return {"hidden": hidden, "full": full, "passed": hidden and full,
            "hidden_out": hout, "full_out": fout[-1500:]}


def selfcheck(src, tasks):
    ok = True
    for t in tasks:
        with tempfile.TemporaryDirectory() as tmp:
            base = score(t, src, prepare(t, src, Path(tmp) / "wt"))
            shutil.copy(Path(src) / t["file"], Path(tmp) / "wt" / t["file"])
            ref = score(t, src, Path(tmp) / "wt")
        good = (not base["hidden"]) and ref["passed"]
        ok &= good
        print(f"{t['id']:22s} base hidden={'PASS' if base['hidden'] else 'fail'}  reference={'PASS' if ref['passed'] else 'fail'}  {'ok' if good else 'BAD TASK'}")
    return ok


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "selfcheck":
        sys.exit(0 if selfcheck(sys.argv[2], load_tasks(sys.argv[3] if len(sys.argv) > 3 else None)) else 1)
    sys.exit(__doc__)
