## Amendment 20 (2026-12-07 06:05, before running): ROADMAP 6F, quality between the two models
16 tasks with automatic acceptance checks: t2, t3 and the 14 validated bank tasks (b01-b09 bug fixes in more.py and
recipes.py, f01-f05 new functions with hidden tests). Each task 3 times, no lead (the model's own quality), per arm:
B thinking on; B thinking off (llama-server --reasoning-budget 0, amendment 14); A thinking on; A thinking off (vLLM
`--default-chat-template-kwargs '{"enable_thinking": false}'`, not yet tried: the usual gate decides; if it fails, A-off
is recorded as blocked). 48 runs per arm, run 4 at a time (a queue with 4 parallel sessions, fixed shuffled order).
Wall times are therefore "with 4 sessions running", the office load already measured. 30-min cap.
Pass: bug tasks leave exactly 765 passing, 0 failed, and change only the task's file; feature tasks pass the hidden
test, leave the suite clean with more than 765 passing, and add a test that names the function; t2 and t3 as before.
Servers: B on the service server (-np 16 -c 524288 --kv-unified, plus --reasoning-budget 0 for B-off); A on the
amendment 10 vLLM server (MTP k=3), plus the template default for A-off.
Reported: pass rate with counts and a Wilson 95% interval per arm; per task the passes out of 3; wall median and range.
Expectation (before running): B on 80-95%; B off within 10 points of B on; A on 80-95%; A off lower than A on.
Wall median: B ~5-8 min, A ~12-18 min. The soak already showed two failure modes (a wrong agent-written test; a
response that hit the 8,192-token output cap while thinking), so expect a few such failures in the thinking-on arms.

