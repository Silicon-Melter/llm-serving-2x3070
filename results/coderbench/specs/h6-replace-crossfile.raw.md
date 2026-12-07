ROLE: You are the coder for this task. Work only in the current directory (a Python library). Do not use git.
You may run only `python -m pytest ...`; no other shell commands.

TASK
Bug report: `more_itertools.replace` loses items after a match when `window_size` is larger than 1. `list(replace([0, 1, 2, 5, 0, 1, 2, 5], lambda *a: a == (0, 1, 2), [3, 4], window_size=3))` returns `[3, 4, 3, 4]`; expected `[3, 4, 5, 3, 4, 5]`. Other functions may be affected by the same cause. Find the root cause in the library and fix it there.

DONE WHEN: the behaviour is correct, including edge cases, and the library's existing tests still pass.
REPORT: files changed, the test command you ran and its last line of output.