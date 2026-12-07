#!/usr/bin/env python3
"""quality_analyse.py: ROADMAP 6F (PLAN.md amendments 20, 20b), pass rates per arm with Wilson 95% intervals.

strict pass = repo checks pass (check.json auto_pass) AND the session ended by itself within the 30-min cap.
code pass   = repo checks pass, timeouts included.
Writes results/quality_data.json and prints Markdown tables for results/quality.md.
"""
import json, glob, os, re, math, statistics as st, datetime as dt

H = os.path.dirname(os.path.abspath(__file__)); B = os.path.dirname(H)
ARMS = ["B_on", "B_off", "A_on", "A_off", "S_on"]
PFX = {"S_on": "sF"}  # amendment 21: Claude Sonnet 5.5 baseline runs are tagged sF_S_on_*
SUSPECT = ("harness/bank", "harness/hidden", "/ref/", "harness/runs/h", "harness/runs/sF_", "harness/runs/_partial", "ROADMAP", "PLAN.md",
           "VALIDATION", "thor-qwen/results", "thor-qwen/raw", "/home/mic-743/.claude", "/tmp/claude-1000")
BUGS = ["t2"] + [f"b{i:02d}" for i in range(1, 10)]
FEATS = ["t3"] + [f"f{i:02d}" for i in range(1, 6)]
TASKS = BUGS + FEATS
# upstream cam1 outages during the test (local time); end None = not yet over (PLAN.md note 2026-12-07 12:06)
OUTAGES = [("2026-12-07 12:03:43", "2026-12-07 14:05:24")]


def ts(s): return dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S").timestamp()


def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"), float("nan"))
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def stream_stats(path, own=""):
    out = reqs = denied = think = 0; err = None; uses = {}; bad = {}
    if not os.path.exists(path): return dict(out=0, reqs=0, denied=0, think_chars=0, result_error=None, suspect=[])
    for line in open(path):
        try: e = json.loads(line).get("ev") or {}
        except Exception: continue
        t = e.get("type")
        if t == "stream_event":
            ev = e["event"]
            if ev.get("type") == "message_start": reqs += 1
            if ev.get("type") == "message_delta": out += (ev.get("usage") or {}).get("output_tokens") or 0
        elif t == "assistant":
            for c in e.get("message", {}).get("content", []):
                if c.get("type") == "thinking": think += len(c.get("thinking") or "")
                if c.get("type") == "tool_use":
                    j = json.dumps(c.get("input"))
                    if own:  # a session's own run dir and its own Claude Code project folder are not suspect
                        tag = os.path.basename(own); j = j.replace(own, "<own>")
                        j = re.sub(r"/home/mic-743/\.claude/projects/[^\"]*" + re.escape(tag.replace("_", "-")) + r"[^\"]*", "<own-project>", j)
                    if any(x in j for x in SUSPECT): bad[c.get("id")] = c.get("name") + " " + j[:120]
        elif t == "user":
            for c in (e.get("message", {}).get("content") or []):
                if isinstance(c, dict) and c.get("type") == "tool_result" and c.get("is_error"):
                    s = json.dumps(c.get("content")).lower()
                    if "permission" in s or "denied" in s or "not allowed" in s:
                        denied += 1
                        if c.get("tool_use_id") in bad: bad[c["tool_use_id"]] = "(denied) " + bad[c["tool_use_id"]]
        elif t == "result" and e.get("is_error"):
            err = str(e.get("result") or e.get("subtype"))[:160]
    return dict(out=out, reqs=reqs, denied=denied, think_chars=think, result_error=err, suspect=list(bad.values()))


def runs_of(arm):
    R = []
    pf = PFX.get(arm, "hF")
    for rj in sorted(glob.glob(os.path.join(H, "runs", f"{pf}_{arm}_*_r[0-9]", "run.json"))):
        d = json.load(open(rj)); m = re.match(rf"{pf}_{arm}_([a-z0-9]+)_r(\d)$", d["tag"])
        if not m or not d.get("t_end") or not d.get("per_user"): continue
        u = d["per_user"][0]; ck = u.get("check") or {}
        udir = os.path.join(os.path.dirname(rj), u["run"])
        s = stream_stats(os.path.join(udir, "worker_01.jsonl"), own=os.path.join("harness", "runs", d["tag"]))
        cost = ((u.get("lead_result") or {}).get("total_cost_usd"))
        code = bool(ck.get("auto_pass")); timed = bool(u.get("timed_out"))
        why = []
        if timed: why.append("timeout")
        if s["result_error"]: why.append("session error: " + s["result_error"][:80])
        su = ck.get("suite") or {}
        if su.get("failed") or su.get("errors") or su.get("rc") not in (0, None): why.append(f"suite: {su.get('line')}")
        hi = ck.get("hidden")
        if hi and (hi.get("failed") or hi.get("errors") or hi.get("rc") not in (0, None)): why.append(f"hidden test: {hi.get('line')}")
        if ck.get("test_added") is False: why.append("no test added")
        if ck.get("untracked"): why.append(f"untracked files {ck['untracked']}")
        t0, t1 = d["t_start"], d["t_end"]
        outage = any(t0 < (ts(e) if e else 1e12) and t1 > ts(b) for b, e in OUTAGES)
        R.append(dict(tag=d["tag"], task=m.group(1), rep=int(m.group(2)), kind="bug" if m.group(1) in BUGS else "feature",
                      start=dt.datetime.fromtimestamp(t0).strftime("%m-%d %H:%M"), wall=round(t1 - t0), timed_out=timed,
                      code=code, strict=code and not timed, why=why, outage=outage, changed=ck.get("changed_files"), cost_usd=cost,
                      contaminated=any(not x.startswith("(denied)") for x in s["suspect"]), **s))
    return R


def rate(rs, key):
    k = sum(r[key] for r in rs); n = len(rs); lo, hi = wilson(k, n)
    return f"{k}/{n} = {100*k/n:.0f}% ({100*lo:.0f}-{100*hi:.0f})" if n else "n/a"


def main():
    data = {arm: runs_of(arm) for arm in ARMS}
    json.dump(data, open(os.path.join(B, "results", "quality_data.json"), "w"), indent=1)
    print("| arm | runs | strict pass (95% CI) | code pass (95% CI) | bug fixes strict | new functions strict | timeouts | session errors | wall median (range) | output tokens median | denials per run (median) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for arm, rs in data.items():
        if not rs: print(f"| {arm} | 0 | not run | | | | | | | | |"); continue
        w = [r["wall"] for r in rs]
        print(f"| {arm} | {len(rs)} | {rate(rs,'strict')} | {rate(rs,'code')} | {rate([r for r in rs if r['kind']=='bug'],'strict')} | "
              f"{rate([r for r in rs if r['kind']=='feature'],'strict')} | {sum(r['timed_out'] for r in rs)} | {sum(bool(r['result_error']) for r in rs)} | "
              f"{st.median(w):.0f} s ({min(w)}-{max(w)}) | {st.median(r['out'] for r in rs):.0f} | {st.median(r['denied'] for r in rs):.0f} |")
    print("\nPer task, strict passes of 3 (code passes in brackets):\n")
    arms = [a for a in ARMS if data[a]]
    print("| task | " + " | ".join(arms) + " |"); print("|---|" + "---|" * len(arms))
    for t in TASKS:
        cells = []
        for a in arms:
            rs = [r for r in data[a] if r["task"] == t]
            cells.append(f"{sum(r['strict'] for r in rs)}/{len(rs)} ({sum(r['code'] for r in rs)})" if rs else "-")
        print(f"| {t} | " + " | ".join(cells) + " |")
    print("\nFailures (not strict pass):\n")
    for a in arms:
        for r in data[a]:
            if not r["strict"]:
                print(f"- {r['tag']} ({r['start']}, {r['wall']} s, {r['reqs']} requests, {r['out']} output tokens, {r['denied']} denials"
                      f"{', thinking ' + str(r['think_chars']) + ' chars' if r['think_chars'] else ''}{', cam1 outage' if r['outage'] else ''}): "
                      + "; ".join(r["why"] or ["checks failed"]) + ("; code passes" if r["code"] else ""))
    print("\nContamination audit (tool calls naming hidden tests, references, other runs or study notes):\n")
    for a in arms:
        hits = [(r["tag"], x) for r in data[a] for x in r["suspect"]]
        print(f"- {a}: {len(hits)} suspicious calls, {sum(r['contaminated'] for r in data[a])} runs contaminated")
        for t, x in hits[:20]: print(f"    {t}: {x}")
        c = [r["cost_usd"] for r in data[a] if r.get("cost_usd")]
        if c and a == "S_on": print(f"  cost: total {sum(c):.2f} USD, median {st.median(c):.2f} per run (as reported by Claude Code)")
    print("\nOutage overlap and thinking check:\n")
    for a in arms:
        rs = data[a]; o = [r for r in rs if r["outage"]]; no = [r for r in rs if not r["outage"]]
        print(f"- {a}: {len(o)} runs overlap the cam1 outage (strict {sum(r['strict'] for r in o)}/{len(o)}); "
              f"wall median all {st.median(r['wall'] for r in rs):.0f} s, without outage runs "
              f"{(st.median(r['wall'] for r in no) if no else float('nan')):.0f} s; thinking chars median {st.median(r['think_chars'] for r in rs):.0f}")


if __name__ == "__main__":
    main()
