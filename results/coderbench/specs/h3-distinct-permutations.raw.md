ROLE: You are the coder for this task. Work only in the current directory (a Python library). Do not use git.
You may run only `python -m pytest ...`; no other shell commands.

TASK
`distinct_permutations` in `more_itertools/more.py` is not implemented yet: its body only raises NotImplementedError. Implement it so that it behaves exactly as its docstring describes, including the error cases and edge cases the docstring mentions. It must not generate duplicates and then filter them, and it must work for items that are not hashable or not sortable.

DONE WHEN: the behaviour is correct, including edge cases, and the library's existing tests still pass.
REPORT: files changed, the test command you ran and its last line of output.