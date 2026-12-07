## Amendment 21 (2026-12-07 13:52, before running): Claude baseline arm for 6F (Sonnet 5.5)
earth, after being told what it needs (data to Anthropic, a run under earth's login, usage on the account): "add the
baseline but run it now". earth also says the Thor may shut down at any time, so the arm is resumable and detached.
- **Question:** is model B's 71% strict (44% on new functions) a Qwen limit, or is it the harness (30-min cap, worker
  allowlist without `python -c`) and the tasks?
- **Arm S_on:** Claude Sonnet 5.5 (claude-sonnet-5-5) on the same 16 tasks x 3, with:
  - the same seeded order (20261207), 4 at a time, and the 30-min cap;
  - the same task prompts, Claude Code 2.1.337, flags, tools, allowlist, 8,192 output cap, effortLevel high and
    autoCompactWindow;
  - the same checks (run in the no-network container) and the same strict and code pass rules (amendment 20b).
  Run tags are sF_S_on_<task>_r<k>.
- **Differences from the Qwen arms (unavoidable):**
  - Sessions run on the host (harness/bin/sonnet-worker), not in the worker container, because the API needs earth's
    login. No credential is copied into any file.
  - Tests the session runs itself use the host's Python 3.12.3 and pytest 7.4.4. The suite gives 765 passed there
    (checked just before this amendment).
  - Isolation is by rules: user settings, hooks and plugins are not loaded, and Read deny rules cover harness/bank,
    harness/hidden, other runs (harness/runs/h*), results, raw, the study notes, ~/.claude and /tmp/claude-1000.
    `git diff --no-index` is denied.
  - Contamination audit after the arm: any tool call naming bank/, hidden/, ref/, another run's path or the study notes
    marks that run "contaminated". It is reported and kept out of the headline rate.
- **No GPU use.** Reflex is logged by watch.sh as in every run. Cost per run is recorded from the session result.
- **Expectation (before running):**
  - Sonnet strict 85-100% overall, bug fixes 90-100%, new functions 80-100%;
  - wall medians: bug fix 2-5 min, new function 4-10 min; timeouts 0-2.
  - If Sonnet's new-function strict rate is 80% or more, model B's gap there is Qwen's. If it is well below, the
    harness and the cap explain part of it.
- **Gate:** the same read-only t1 question as the Qwen arms, run through sonnet-worker. If it fails, the arm is
  recorded as blocked.

