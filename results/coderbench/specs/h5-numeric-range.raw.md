ROLE: You are the coder for this task. Work only in the current directory (a Python library). Do not use git.
You may run only `python -m pytest ...`; no other shell commands.

TASK
The class `numeric_range` in `more_itertools/more.py` is not implemented yet: only its docstring and an `__init__` that raises NotImplementedError are there. Implement it so that it behaves exactly as its docstring describes, including the error cases and edge cases the docstring mentions. It must behave like the built-in `range` as a sequence (len, indexing, slicing, containment, count, index, equality, hash, reversed, repr, bool) for any numeric-like types the docstring mentions.

DONE WHEN: the behaviour is correct, including edge cases, and the library's existing tests still pass.
REPORT: files changed, the test command you ran and its last line of output.