import subprocess
import shlex
import os
"""Unit tests for the coder benchmark harness (coderbench/): task building, scoring, the run loop and the report."""
import json, sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "coderbench"))
import make_tasks as mt
import report
import run

LIB = '''def double(x):
    """Return x times two."""
    y = x * 2
    return y


def add(a, b):
    return a + b
'''
TESTS = '''import unittest
from lib import double, add


class DoubleTests(unittest.TestCase):
    def test_it(self):
        self.assertEqual(double(3), 6)


class AddTests(unittest.TestCase):
    def test_it(self):
        self.assertEqual(add(1, 2), 3)
'''
FEATURE = {"id": "f", "kind": "feature", "size": "small", "file": "lib.py", "func": "double",
           "test_file": "tests/test_lib.py", "test_class": "DoubleTests", "statement": "implement double"}
BUG = {"id": "b", "kind": "bugfix", "size": "small", "file": "lib.py", "func": "add",
       "test_file": "tests/test_lib.py", "test_class": "AddTests", "bug": {"old": "a + b", "new": "a - b"},
       "statement": "add is wrong"}


@pytest.fixture
def src(tmp_path):
    s = tmp_path / "src"
    (s / "tests").mkdir(parents=True)
    (s / "lib.py").write_text(LIB)
    (s / "tests" / "__init__.py").write_text("")
    (s / "tests" / "test_lib.py").write_text(TESTS)
    return s


def test_stub_keeps_signature_and_docstring_only():
    out = mt.stub_function(LIB, "double")
    assert '"""Return x times two."""\n    raise NotImplementedError\n' in out
    assert "y = x * 2" not in out
    assert "def add(a, b):\n    return a + b" in out


def test_inject_bug_needs_exactly_one_match():
    assert "return a - b" in mt.inject_bug(LIB, "add", "a + b", "a - b")
    with pytest.raises(ValueError):
        mt.inject_bug(LIB, "add", "x * 2", "x * 3")      # that text is in another function


def test_prepare_hides_the_test_class_and_commits_a_base(src, tmp_path):
    wt = mt.prepare(FEATURE, src, tmp_path / "wt")
    seen = (wt / "tests" / "test_lib.py").read_text()
    assert "DoubleTests" not in seen and "AddTests" in seen
    assert "raise NotImplementedError" in (wt / "lib.py").read_text()
    assert run._git(wt, "status", "--porcelain") == ""
    assert "DoubleTests" in (src / "tests" / "test_lib.py").read_text()      # the source checkout is untouched


@pytest.mark.parametrize("task", [FEATURE, BUG])
def test_score_fails_on_base_and_passes_on_reference(task, src, tmp_path):
    wt = mt.prepare(task, src, tmp_path / "wt")
    base = mt.score(task, src, wt)
    assert base["hidden"] is False and base["passed"] is False
    (wt / "lib.py").write_text(LIB)
    assert mt.score(task, src, wt)["passed"] is True


def test_score_fails_when_the_fix_breaks_another_function(src, tmp_path):
    wt = mt.prepare(FEATURE, src, tmp_path / "wt")
    (wt / "lib.py").write_text(LIB.replace("return a + b", "return 0"))
    s = mt.score(FEATURE, src, wt)
    assert s["hidden"] is True and s["full"] is False and s["passed"] is False


def _fake(calls, fix_on):
    """A stand-in for run.claude: the coder repairs lib.py on its `fix_on`-th call; the lead returns a fixed text."""
    def call(prompt, cwd, model, tools, allowed, settings=None, log=None, timeout=0):
        calls.append((model, prompt))
        if model == "coder":
            n = sum(1 for m, _ in calls if m == "coder")
            (Path(cwd) / "lib.py").write_text(LIB if n >= fix_on else LIB.replace("y = x * 2", "y = x * 3"))
            (Path(cwd) / "notes.txt").write_text("x")
        return {"ok": True, "result": "CORRECTION-TEXT " * 20, "wall_s": 1.0, "turns": 1, "api_ms": 1000,
                "out_tokens": 10, "cost_usd": 0.5, "tool_errors": 0, "outside_paths": []}
    return call


def _spec(out):
    (out / "specs").mkdir(parents=True)
    (out / "specs" / "f.standard.md").write_text("SPEC-TEXT")


def test_run_one_passes_first_try_without_calling_the_lead(src, tmp_path):
    out, calls = tmp_path / "out", []
    _spec(out)
    r = run.run_one("arm", {"model": "coder", "style": "standard"}, FEATURE, 1, src, out, tmp_path / "work", _fake(calls, 1))
    assert (r["passed_first"], r["passed_final"], r["rounds"]) == (True, True, 0)
    assert [m for m, _ in calls] == ["coder"]
    assert r["out_of_scope"] == ["notes.txt"] and r["files_changed"] == ["lib.py", "notes.txt"]


def test_run_one_uses_a_correction_then_passes(src, tmp_path):
    out, calls = tmp_path / "out", []
    _spec(out)
    r = run.run_one("arm", {"model": "coder", "style": "standard"}, FEATURE, 1, src, out, tmp_path / "work", _fake(calls, 2))
    assert (r["passed_first"], r["passed_final"], r["rounds"]) == (False, True, 1)
    assert [m for m, _ in calls] == ["coder", run.LEAD_MODEL, "coder"]
    assert "y = x * 3" in calls[1][1] and "SPEC-TEXT" in calls[1][1]          # the lead sees the diff and the spec
    assert "CORRECTION-TEXT" in calls[2][1] and calls[2][1].startswith("SPEC-TEXT")


def test_run_one_stops_after_max_rounds(src, tmp_path):
    out, calls = tmp_path / "out", []
    _spec(out)
    r = run.run_one("arm", {"model": "coder", "style": "standard"}, FEATURE, 1, src, out, tmp_path / "work", _fake(calls, 99))
    assert (r["passed_final"], r["rounds"]) == (False, run.MAX_ROUNDS)
    assert sum(1 for m, _ in calls if m == "coder") == run.MAX_ROUNDS + 1


def test_finished_run_is_not_repeated(src, tmp_path):
    out, calls = tmp_path / "out", []
    _spec(out)
    args = ("arm", {"model": "coder", "style": "standard"}, FEATURE, 1, src, out, tmp_path / "work")
    first = run.run_one(*args, _fake(calls, 1))
    n = len(calls)
    assert run.run_one(*args, _fake(calls, 1)) == first and len(calls) == n
    run.run_one("arm", {"model": "coder", "style": "standard"}, FEATURE, 2, src, out, tmp_path / "work", _fake(calls, 1))
    assert len(calls) == n + 1                                                # another repeat does run


def test_parse_stream_counts_tools_errors_and_outside_reads(tmp_path):
    ev = [{"type": "assistant", "message": {"content": [
              {"type": "tool_use", "name": "Read", "input": {"file_path": str(tmp_path / "a.py")}},
              {"type": "tool_use", "name": "Read", "input": {"file_path": "/etc/hostname"}}]}},
          {"type": "user", "message": {"content": [{"type": "tool_result", "is_error": True, "content": "no"}]}},
          {"type": "system", "message": "plain text, not a message object"}, ["not", "an", "event"],
          {"type": "result", "is_error": False, "result": "done", "num_turns": 3, "duration_api_ms": 2000,
           "usage": {"input_tokens": 5, "output_tokens": 7}}]
    r = run.parse_stream("noise\n" + "\n".join(json.dumps(e) for e in ev), tmp_path)
    assert (r["ok"], r["result"], r["turns"], r["out_tokens"]) == (True, "done", 3, 7)
    assert (r["tool_calls"], r["tool_errors"], r["outside_paths"]) == (2, 1, ["/etc/hostname"])
    assert run.parse_stream("", tmp_path)["ok"] is False                      # no result event = failed session


def test_wilson_interval_known_values():
    lo, hi = report.wilson(8, 16)
    assert lo == pytest.approx(0.2800, abs=1e-3) and hi == pytest.approx(0.7200, abs=1e-3)
    lo, hi = report.wilson(16, 16)
    assert lo == pytest.approx(0.8064, abs=1e-3) and hi == 1.0
    assert report.wilson(0, 0) == (0.0, 1.0)


def test_summarise_counts_and_speed():
    mk = lambda first, final, wall: {"passed_first": first, "passed_final": final, "rounds": 0 if first else 1,
                                     "total_wall_s": wall, "out_of_scope": [], "corrections": [{"cost_usd": 0.25}] * (not first),
                                     "attempts": [{"coder": {"out_tokens": 300, "api_ms": 10000, "tool_errors": 1}}]}
    s = report.summarise([mk(True, True, 10), mk(False, True, 30), mk(False, False, 50)])
    assert (s["n"], s["first"], s["final"], s["rounds"]) == (3, 1, 2, 2)
    assert (s["median_wall_s"], s["max_wall_s"], s["coder_tok_s"], s["tool_errors"]) == (30, 50, 30.0, 3)
    assert s["lead_cost_usd"] == 0.5


def test_score_survives_an_implementation_that_eats_memory(src, tmp_path, monkeypatch):
    import shutil
    if not shutil.which("systemd-run"):
        pytest.skip("no systemd-run on this machine: the memory cap is a no-op here")
    monkeypatch.setenv("CODERBENCH_MEM", "200M")
    wt = mt.prepare(FEATURE, src, tmp_path / "wt")
    (wt / "lib.py").write_text(LIB.replace("y = x * 2", "y = [bytearray(10 ** 7) for _ in iter(int, 1)]"))
    s = mt.score(FEATURE, src, wt, timeout=120)
    assert s["hidden"] is False and s["passed"] is False
    monkeypatch.setenv("CODERBENCH_MEM", "2G")
    (wt / "lib.py").write_text(LIB)
    assert mt.score(FEATURE, src, wt)["passed"] is True                       # the cap does not break a normal run


CLS = '''class Box:
    """Hold one value."""

    def __init__(self, v):
        self.v = v

    def get(self):
        return self.v


def after():
    return 1
'''


def test_stub_of_a_class_keeps_docstring_and_drops_methods():
    out = mt.stub_function(CLS, "Box")
    assert '"""Hold one value."""\n\n    def __init__(self, *args, **kwargs):\n        raise NotImplementedError\n' in out
    assert "def get" not in out and "def after():\n    return 1" in out
    compile(out, "x", "exec")


MULTI = {"id": "m", "kind": "bugfix", "size": "hard", "statement": "two bugs",
         "edits": [{"file": "lib.py", "target": "add", "op": "bug", "old": "a + b", "new": "a - b"},
                   {"file": "lib.py", "target": "double", "op": "stub"}],
         "hidden": [{"test_file": "tests/test_lib.py", "test_class": "AddTests"},
                    {"test_file": "tests/test_lib.py", "test_class": "DoubleTests"}]}


def test_multi_edit_task_needs_every_edit_undone(src, tmp_path):
    wt = mt.prepare(MULTI, src, tmp_path / "wt")
    code = (wt / "lib.py").read_text()
    assert "a - b" in code and "raise NotImplementedError" in code
    assert "class" not in (wt / "tests" / "test_lib.py").read_text()          # both test classes are hidden
    (wt / "lib.py").write_text(code.replace("a - b", "a + b"))                # only one of the two repaired
    assert mt.score(MULTI, src, wt)["hidden"] is False
    (wt / "lib.py").write_text(LIB)
    assert mt.score(MULTI, src, wt)["passed"] is True
    assert mt.allowed_files(MULTI) == ["lib.py", "tests/test_lib.py"]
    assert mt.allowed_files(FEATURE) == ["lib.py", "tests/test_lib.py"]       # the one-edit shape still works


def test_raw_spec_is_the_statement_and_never_calls_the_lead(src, tmp_path):
    def boom(*a, **k):
        raise AssertionError("the lead must not be called for a raw spec")
    text = run.write_spec(FEATURE, "raw", src, tmp_path / "out", tmp_path / "work", boom)
    assert "implement double" in text and (tmp_path / "out" / "specs" / "f.raw.md").read_text() == text


# ---------- other harnesses as the coder (Codex, Freehand) ----------
def test_an_arm_with_a_harness_codes_with_it_and_keeps_claude_as_the_lead(src, tmp_path, monkeypatch):
    out, calls, lead = tmp_path / "out", [], []
    _spec(out)
    coder = _fake(calls, 2)
    monkeypatch.setitem(run.HARNESS, "other", lambda prompt, cwd, model, *a, **k: coder(prompt, cwd, "coder", *a, **k))
    r = run.run_one("arm", {"harness": "other", "model": "", "style": "standard"}, FEATURE, 1, src, out, tmp_path / "work", _fake(lead, 99))
    assert (r["passed_first"], r["passed_final"], r["rounds"]) == (False, True, 1)
    assert [m for m, _ in calls] == ["coder", "coder"] and [m for m, _ in lead] == [run.LEAD_MODEL]


def test_a_coder_out_of_quota_stops_the_run_with_no_record_and_no_lead_call(src, tmp_path, monkeypatch):
    out, lead = tmp_path / "out", []
    _spec(out)
    monkeypatch.setitem(run.HARNESS, "other", lambda *a, **k: {"ok": False, "result": "", "wall_s": 3.3, "exit": 1,
                                                               "error": "ERROR: You\u2019ve hit your usage limit. Upgrade"})
    with pytest.raises(SystemExit, match="usage limit"):
        run.run_one("arm", {"harness": "other", "model": "", "style": "standard"}, FEATURE, 1, src, out, tmp_path / "work", _fake(lead, 99))
    assert lead == [] and not (out / "runs" / "arm").exists()
    monkeypatch.setitem(run.HARNESS, "other", lambda *a, **k: {"ok": False, "result": "", "wall_s": 3.3, "exit": 1, "error": "boom"})
    r = run.run_one("arm", {"harness": "other", "model": "", "style": "standard"}, FEATURE, 1, src, out, tmp_path / "work", _fake(lead, 99))
    assert r["passed_final"] is False and lead                               # any other failure is still the coder's


def _docker(monkeypatch, result):
    seen = []

    def fake(cmd, **kw):
        seen.append((cmd, kw))
        if isinstance(result, Exception) and "run" in cmd[3]:
            raise result
        return subprocess.CompletedProcess(cmd, *(result if not isinstance(result, Exception) else (0, "", "")))
    monkeypatch.setattr(run.subprocess, "run", fake)
    return seen


def test_freehand_runs_in_a_container_that_sees_only_the_task_and_its_own_sign_in(tmp_path, monkeypatch):
    seen = _docker(monkeypatch, (0, "done: 3 tests pass\n", "activity"))
    prompt = "fix `it`; don't touch $HOME\nsecond line"
    r = run.freehand(prompt, str(tmp_path), "m1", None, None, log=tmp_path / "logs" / "a.log")
    cmd, kw = seen[0]
    assert cmd[:3] == ["sg", "docker", "-c"] and kw["cwd"] == str(tmp_path)
    args = shlex.split(cmd[3])
    assert args[:2] == ["docker", "run"] and args[args.index("--memory") + 1] == "8g"
    vols = [args[i + 1] for i, a in enumerate(args) if a == "-v"]
    assert vols == [f"{tmp_path}:/work", os.path.expanduser("~/.freehand-container") + ":/freehand-home"]
    i = args.index(run.IMAGE)
    assert args[i + 1:] == ["-p", prompt, "--model", "m1"]            # the prompt survives the shell untouched
    run.freehand("p", str(tmp_path), "m1", None, None, settings="high")
    assert shlex.split(seen[1][0][3])[-6:] == ["-p", "p", "--model", "m1", "--effort", "high"]
    assert r["ok"] and r["result"] == "done: 3 tests pass" and r["exit"] == 0 and "error" not in r
    assert "activity" in (tmp_path / "logs" / "a.log").read_text()


def test_codex_gets_the_brief_on_stdin_and_only_its_own_files(tmp_path, monkeypatch):
    seen = _docker(monkeypatch, (0, "ok\n", ""))
    run.codex("BRIEF", str(tmp_path), "", None, None)
    cmd, kw = seen[0]
    args = shlex.split(cmd[3])
    assert kw["input"] == "BRIEF" and args[-1] == "-" and "-m" not in args[args.index(run.IMAGE):]
    run.codex("BRIEF", str(tmp_path), "m1", None, None, settings="high")
    tail = shlex.split(seen[1][0][3]); tail = tail[tail.index(run.IMAGE):]
    assert tail[-5:] == ["-m", "m1", "-c", "model_reasoning_effort=high", "-"]
    vols = [args[i + 1] for i, a in enumerate(args) if a == "-v"]
    home = os.path.expanduser("~")
    assert vols == [f"{tmp_path}:/work", f"{home}/.codex:/codex-home", f"{home}/.local/bin/codex:/usr/local/bin/codex:ro",
                    f"{home}/.local/bin/codex-code-mode-host:/usr/local/bin/codex-code-mode-host:ro"]
    assert "--dangerously-bypass-approvals-and-sandbox" in args and args[args.index("--entrypoint") + 1] == "codex"


def test_a_harness_that_fails_or_says_nothing_is_not_ok(tmp_path, monkeypatch):
    _docker(monkeypatch, (1, "partial", "boom"))
    r = run.freehand("p", str(tmp_path), "", None, None)
    assert r["ok"] is False and r["error"] == "boom" and r["exit"] == 1
    _docker(monkeypatch, (0, "  \n", ""))
    assert run.freehand("p", str(tmp_path), "", None, None)["ok"] is False


def test_a_harness_over_its_time_limit_has_its_container_killed(tmp_path, monkeypatch):
    seen = _docker(monkeypatch, subprocess.TimeoutExpired("docker", 5, output=b"half", stderr=b"e"))
    r = run.freehand("p", str(tmp_path), "", None, None, timeout=5)
    assert r["ok"] is False and r["exit"] == 124 and "TIMEOUT after 5 s" in r["error"] and r["result"] == "half"
    name = shlex.split(seen[0][0][3])[shlex.split(seen[0][0][3]).index("--name") + 1]
    assert seen[1][0] == ["sg", "docker", "-c", f"docker kill {name}"]
