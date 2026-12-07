ROLE: You are the coder for this task. Work only in the current directory (a Python library). Do not use git.
You may run only `python -m pytest ...`; no other shell commands.

TASK
Bug report: `more_itertools.minmax` returns a wrong minimum for some inputs. `minmax([5, 2, 3, 3, 4])` returns `(3, 5)`; expected `(2, 5)`. A user also says results with `key=` looked wrong once but gave no example. Review the whole function and fix everything that is wrong in it.

DONE WHEN: the behaviour is correct, including edge cases, and the library's existing tests still pass.
REPORT: files changed, the test command you ran and its last line of output.