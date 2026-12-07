# Thor quality benchmark (ROADMAP 6F): bug fixes and new functions with tests

This is the benchmark the Jetson Thor ran on 2026-12-07. Exported so that another machine (ad-pc) can run exactly the
same test and compare.

## What it is
- **Library:** more-itertools v11.2.1, commit 4aeb4338ae1407d8da9723e86da99efeb446f719. The suite gives 765 passed.
- **16 tasks:**
  - 10 bug fixes: t2 (`split_at`), b01-b05 (more.py), b06-b09 (recipes.py).
  - 6 new functions: t3 `longest_run`, f01-f05. Each has a hidden acceptance test the agent never sees.
- **Repeats:** 3 per task, so 48 runs per arm.
  - Fixed shuffled order (seed 20261207; see scripts/quality_arm.sh).
  - 4 runs at a time.
  - 30-min cap per run.
- **Prompts:** t2 and t3 are in harness/run_task.py (TASKS). b01-f05 are in harness/bank/tasks.json (field `prompt`).
  Each bug is injected by an exact string replacement (`old` -> `new`).
- **No lead:** one agent session per run gets the task prompt and nothing else.
- **The agent:** headless Claude Code 2.1.337 (`harness/bin/qwen-worker`).
  - Runs in a container (`nvcr.io/nvidia/pytorch:26.03-py3`, no GPU) that sees only the run's repo copy and an empty
    home.
  - Flags: `--tools Read,Edit,Write,Grep,Glob,Bash`, `--permission-mode acceptEdits`, `--permission-prompts none`,
    `--strict-mcp-config`.
  - Allowlist: `python3 -m pytest`, `python -m pytest`, `pytest`, `git diff`, `git status` and `ls`. No `python -c`;
    these refusals mattered.
  - `CLAUDE_CODE_MAX_OUTPUT_TOKENS=8192`. Settings (written by `setup_user` in run_task.py): `effortLevel: high`,
    `autoCompactWindow: 60000`, `disableClaudeAiConnectors`, `ANTHROPIC_BASE_URL=http://127.0.0.1:<port>`,
    dummy token, all model aliases pointing at the local model.
- **Checks** (`check()` in run_task.py, run in a `--network none` container):
  - full suite green: 765 passed for bugs, more than 765 for features;
  - only the task's file changed for bugs (feature tasks may also touch the test file and the .pyi stub);
  - no untracked files;
  - for features, the hidden test passes (harness/bank/hidden/, harness/hidden/) and a test was added.
- **Pass rules (PLAN_amendment_20b.md):**
  - Strict pass: the checks pass AND the session ended by itself within 30 min. This is the headline.
  - Code pass: the checks pass, timeouts included.
  - Wilson 95% intervals.

## Thor results (results/quality.md, quality_data.json)

| arm | strict | code | bug fixes, strict | new functions, strict | wall median |
|---|---|---|---|---|---|
| Qwen4-35B-A3B Q4_K_M, llama.cpp, thinking on | 34/48 = 71% | 41/48 = 85% | 26/30 | 8/18 | 816 s |
| Claude Sonnet 5.5 (host, same flags/allowlist/checks) | 48/48 = 100% | 48/48 | 30/30 | 18/18 | 34 s |

Model B with thinking off, and Qwen3.8-27B with thinking on and off, are running on the Thor tonight.

## To run it elsewhere
1. Put this folder at `~/bench-llm/thor-qwen/` (run_task.py uses `H = ~/bench-llm/thor-qwen/harness`), or edit `H`.
   Put the pinned more-itertools at `harness/src/more-itertools`. Note that `.git` must be present: the checks use
   `git diff`.
2. Docker with a Python 3 + pytest image. Set `IMG` in run_task.py if you do not use NGC PyTorch 26.03; the agent
   container also needs the `claude` binary, which is mounted from `~/.local/bin/claude`.
3. Edit `BACKENDS` in run_task.py: port and model alias of your local server (`effort: high` for Qwen4).
4. Check the plumbing with the gate (scripts/lib_gate.sh): a read-only t1 question that must name `recipes`.
5. Run the 48 jobs with the same queue as scripts/quality_arm.sh (same seed, `xargs -P 4`, one
   `run_task.py --solo` per job). scripts/watch.sh and the server start lines are Thor-specific (tegrastats, the
   reflex detector, the Thor's model paths). Replace them with your own servers.
6. `python3 -I harness/quality_analyse.py` gives the tables. Tag runs as `hF_<ARM>_<task>_r<k>`, or add a prefix in
   `PFX`.

PLAN_amendment_20.md, 20b and 21 are the pre-registered rules and expectations as written before the Thor runs.
