"""scripts/18_same_tokens.py: the prompt loader and the token-by-token comparison (no server needed)."""
import gzip
import importlib.util
import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("same_tokens", ROOT / "scripts/18_same_tokens.py")
st = importlib.util.module_from_spec(spec)
spec.loader.exec_module(st)


def _arm(*answers):
    return [{"token_ids": list(a), "text": ""} for a in answers]


def test_identical_arms_have_no_differences():
    r = st.compare([("h6", _arm([1, 2, 3], [4, 5])), ("xchg", _arm([1, 2, 3], [4, 5]))])
    assert r["reference"] == "h6" and r["answers"] == 2
    assert r["arms"]["xchg"] == {"identical": 2, "different": [], "tokens": 5}


def test_a_difference_is_reported_at_its_first_token():
    r = st.compare([("a", _arm([1, 2, 3, 4], [9])), ("b", _arm([1, 2, 7, 4], [9])), ("c", _arm([1, 2, 3], [9]))])
    assert r["arms"]["b"]["different"] == [{"answer": 0, "first_different_token": 2, "lengths": [4, 4]}]
    # one answer a prefix of the other: the first missing token is the difference
    assert r["arms"]["c"]["different"] == [{"answer": 0, "first_different_token": 3, "lengths": [4, 3]}]
    assert r["arms"]["b"]["identical"] == 1 and r["arms"]["c"]["identical"] == 1


def test_arms_with_different_answer_counts_are_refused():
    with pytest.raises(ValueError):
        st.compare([("a", _arm([1], [2])), ("b", _arm([1]))])


def test_questions_follow_doc_id_order_and_the_prompt_format(tmp_path):
    f = tmp_path / "samples_gsm8k_x.jsonl.gz"
    with gzip.open(f, "wt") as fh:
        for i in (2, 0, 1):
            fh.write(json.dumps({"doc_id": i, "doc": {"question": f"q{i}?", "answer": "#### 1"}}) + "\n")
    assert st.questions(2, files=[f]) == ["Question: q0?\nAnswer:", "Question: q1?\nAnswer:"]
    with pytest.raises(SystemExit):
        st.questions(2, files=[])


def test_compare_command_fails_when_any_answer_differs(tmp_path):
    for name, ids in (("a", [1, 2]), ("b", [1, 2]), ("c", [1, 3])):
        json.dump({"answers": _arm(ids)}, open(tmp_path / f"{name}.json", "w"))
    assert st.main(["compare", str(tmp_path / "a.json"), str(tmp_path / "b.json")]) == 0
    out = tmp_path / "cmp.json"
    assert st.main(["compare", str(tmp_path / "a.json"), str(tmp_path / "c.json"), "--out", str(out)]) == 1
    assert json.load(open(out))["arms"]["c"]["different"][0]["first_different_token"] == 1
