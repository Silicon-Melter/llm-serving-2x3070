"""H7: do the phase-1 switches change any output token? Client and comparison for scripts/18_same_tokens.sh.

  collect: send the first N GSM8K questions one at a time (1 user, so every arm runs the same batch shapes and the same
           kernels) as greedy completions to a running server and save each answer's token ids
      python scripts/18_same_tokens.py collect --port 8000 --model M --n 24 --max-tokens 160 --out <arm>.json
  compare: every arm against the first, token by token
      python scripts/18_same_tokens.py compare a.json b.json c.json [--out summary.json]

The prompts come from the BF16 reference's lm-eval GSM8K samples (results/quality/m4-18e63e5/ref8b-bf16_tp2), so
they are real text, the same in every run, and need no download.
"""
import argparse
import gzip
import json
import pathlib
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
SAMPLES = sorted((ROOT / "results/quality/m4-18e63e5/ref8b-bf16_tp2/lm_eval").glob("*/samples_gsm8k_*.jsonl*"))


def questions(n, files=SAMPLES):
    """The first n GSM8K questions in lm-eval's sample order (doc_id), as 'Question: ...\\nAnswer:' prompts."""
    if not files:
        raise SystemExit("no GSM8K samples file found under results/quality/m4-18e63e5/ref8b-bf16_tp2/lm_eval")
    f = files[0]
    opener = gzip.open if f.suffix == ".gz" else open
    with opener(f, "rt") as fh:
        docs = sorted((json.loads(line) for line in fh), key=lambda d: d["doc_id"])
    return [f"Question: {d['doc']['question']}\nAnswer:" for d in docs[:n]]


def complete(port, model, prompt, max_tokens):
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0,
            "return_token_ids": True}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        choice = json.loads(r.read())["choices"][0]
    if choice.get("token_ids") is None:
        raise SystemExit("the server returned no token_ids (return_token_ids unsupported?)")
    return {"token_ids": choice["token_ids"], "text": choice["text"]}


def compare(arms):
    """arms: [(name, [ {token_ids, text}, ... ])]. Each arm against the first: answers identical, and for each answer
    that differs the first position where it does."""
    base_name, base = arms[0]
    out = {"reference": base_name, "answers": len(base), "arms": {}}
    for name, answers in arms[1:]:
        if len(answers) != len(base):
            raise ValueError(f"{name}: {len(answers)} answers, {base_name}: {len(base)}")
        diffs = []
        for i, (a, b) in enumerate(zip(base, answers)):
            ta, tb = a["token_ids"], b["token_ids"]
            if ta != tb:
                pos = next((k for k, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
                diffs.append({"answer": i, "first_different_token": pos, "lengths": [len(ta), len(tb)]})
        out["arms"][name] = {"identical": len(base) - len(diffs), "different": diffs,
                             "tokens": sum(len(a["token_ids"]) for a in answers)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--port", type=int, default=8000); c.add_argument("--model", required=True)
    c.add_argument("--n", type=int, default=24); c.add_argument("--max-tokens", type=int, default=160)
    c.add_argument("--out", required=True)
    m = sub.add_parser("compare")
    m.add_argument("files", nargs="+"); m.add_argument("--out")
    a = ap.parse_args(argv)
    if a.cmd == "collect":
        answers = [complete(a.port, a.model, p, a.max_tokens) for p in questions(a.n)]
        json.dump({"model": a.model, "max_tokens": a.max_tokens, "answers": answers}, open(a.out, "w"))
        print(f"{len(answers)} answers, {sum(len(x['token_ids']) for x in answers)} tokens -> {a.out}")
        return 0
    arms = [(pathlib.Path(f).stem, json.load(open(f))["answers"]) for f in a.files]
    res = compare(arms)
    for name, r in res["arms"].items():
        print(f"{name} vs {res['reference']}: {r['identical']} of {res['answers']} answers identical"
              + (f"; first differences: {r['different'][:3]}" if r["different"] else ""))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0 if all(not r["different"] for r in res["arms"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
