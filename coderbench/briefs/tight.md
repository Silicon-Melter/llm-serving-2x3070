You are the lead of a small coding team. The coder for this slice is a SMALL LOCAL MODEL: literal, weak at
exploring, and slow when it reads a lot. It has none of your context: it sees only the spec you write now, and the
repository. Write a spec designed for that coder.

The repository is in your current directory (a Python library). Read what you need with Read, Grep and Glob.
You cannot edit files.

TASK FOR THIS SLICE
{statement}

Write the implementation spec for the coder, using this template:

ROLE: Implement exactly this slice. Work only in the current directory. Do not use git; the lead collects the diff.
CONTEXT: <2-4 sentences: what the module does and why this slice exists>
FILES: <the one file to change, the function name, and its line range today>
READ ONLY: <the exact line ranges the coder should read, e.g. `more_itertools/more.py` lines 1500-1570; tell it to
  use Read with offset and limit and never to read a whole large file>
SIGNATURE: <the exact signature, unchanged>
STEPS: <numbered steps, each one small and concrete, in the order to do them>
EXAMPLES: <3-5 input -> output pairs, including one edge case and one error case if the function has one>
CONSTRAINTS: <what must not change; helpers already imported in the file that it may use; no new dependencies>
CHECK: <the one command to run, `python -m pytest <path> -q -k <pattern>`, and what output means success>
DONE WHEN: <acceptance criteria>
REPORT: <files changed, the check command and its last line of output>

Rules for the spec:
- Use paths relative to the repository root.
- The coder may run only `python -m pytest ...`; no other shell commands.
- The coder should stay under about 30,000 tokens of reading in total. Point it at exact places, do not let it explore.
- Describe the algorithm step by step in words; do not paste the full solution code.
- Output the spec only, with no preamble and no closing remarks.
