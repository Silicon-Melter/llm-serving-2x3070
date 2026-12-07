#!/usr/bin/env python3
"""Summarise results/coderbench/runs/*/*.json into one table per arm (Markdown on stdout).

  report.py [RUNS_DIR]
"""
import json, math, statistics, sys
from pathlib import Path


def wilson(k, n, z=1.96):
    """Wilson score interval for k successes in n trials, as (low, high) fractions."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def summarise(runs):
    """One summary dict for a list of run records of the same arm."""
    n = len(runs)
    first = sum(r["passed_first"] for r in runs)
    final = sum(r["passed_final"] for r in runs)
    out = sum((a["coder"].get("out_tokens") or 0) for r in runs for a in r["attempts"])
    api = sum((a["coder"].get("api_ms") or 0) for r in runs for a in r["attempts"]) / 1000
    walls = sorted(r["total_wall_s"] for r in runs)
    return {"n": n, "first": first, "final": final, "first_ci": wilson(first, n), "final_ci": wilson(final, n),
            "rounds": sum(r["rounds"] for r in runs),
            "median_wall_s": statistics.median(walls) if walls else None, "max_wall_s": walls[-1] if walls else None,
            "coder_tok_s": round(out / api, 1) if api else None,
            "tool_errors": sum(a["coder"].get("tool_errors") or 0 for r in runs for a in r["attempts"]),
            "out_of_scope": sum(1 for r in runs if r["out_of_scope"]),
            "outside_reads": sum(1 for r in runs if any(a["coder"].get("outside_paths") for a in r["attempts"])),
            "lead_cost_usd": round(sum((c.get("cost_usd") or 0) for r in runs for c in r["corrections"]), 2),
            "coder_cost_usd": round(sum((a["coder"].get("cost_usd") or 0) for r in runs for a in r["attempts"]), 2)}


def load(runs_dir):
    arms = {}
    for f in sorted(Path(runs_dir).glob("*/*.json")):
        arms.setdefault(f.parent.name, []).append(json.loads(f.read_text()))
    return arms


def table(arms):
    pct = lambda ci: f"{100 * ci[0]:.0f}-{100 * ci[1]:.0f} %"
    rows = ["| Arm | Runs | Pass first try | Pass after corrections | 95 % interval (final) | Corrections | Median wait | Worst wait | Coder tok/s | Tool errors | Out-of-scope edits |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, runs in arms.items():
        s = summarise(runs)
        rows.append(f"| {name} | {s['n']} | {s['first']}/{s['n']} | {s['final']}/{s['n']} | {pct(s['final_ci'])} | {s['rounds']} | "
                    f"{s['median_wall_s']:.0f} s | {s['max_wall_s']:.0f} s | {s['coder_tok_s']} | {s['tool_errors']} | {s['out_of_scope']} |")
    return "\n".join(rows)


def per_task(arms):
    tasks = sorted({r["task"] for runs in arms.values() for r in runs})
    rows = ["| Task | " + " | ".join(arms) + " |", "|---|" + "---|" * len(arms)]
    for t in tasks:
        cells = []
        for runs in arms.values():
            rs = [r for r in runs if r["task"] == t]
            cells.append(" ".join(("P" if r["passed_first"] else "p" if r["passed_final"] else "F") + f"{r['total_wall_s']:.0f}s" for r in rs) or "-")
        rows.append(f"| {t} | " + " | ".join(cells) + " |")
    return "\n".join(rows) + "\n\nP = passed first try, p = passed after a correction, F = failed; the number is the wait in seconds."


if __name__ == "__main__":
    arms = load(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "results" / "coderbench" / "runs")
    print(table(arms) + "\n\n" + per_task(arms))
