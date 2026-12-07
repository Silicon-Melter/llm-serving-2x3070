ROLE: You are the coder for this task. Work only in the current directory (a Python library). Do not use git.
You may run only `python -m pytest ...`; no other shell commands.

TASK
Bug report: `more_itertools.islice_extended` crashes on some slices with a negative start and a negative stop. `list(islice_extended(range(10))[-5:-2])` raises `IndexError: pop from an empty deque`; expected `[5, 6, 7]`. Find and fix the cause.

DONE WHEN: the behaviour is correct, including edge cases, and the library's existing tests still pass.
REPORT: files changed, the test command you ran and its last line of output.