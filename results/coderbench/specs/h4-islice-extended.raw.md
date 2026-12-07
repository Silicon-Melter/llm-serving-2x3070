ROLE: You are the coder for this task. Work only in the current directory (a Python library). Do not use git.
You may run only `python -m pytest ...`; no other shell commands.

TASK
The class `islice_extended` and its helper `_islice_helper(it, s)` in `more_itertools/more.py` are not implemented yet (both only raise NotImplementedError). Implement both so that `islice_extended` behaves exactly as its docstring describes: slicing with negative start, stop and step, without reading more of the iterable into memory than needed, and usable both as `islice_extended(it, start, stop, step)` and as `islice_extended(it)[start:stop:step]`.

DONE WHEN: the behaviour is correct, including edge cases, and the library's existing tests still pass.
REPORT: files changed, the test command you ran and its last line of output.