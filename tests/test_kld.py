"""Tests for scripts/07_kld.py (the quick quality screen). Pure maths, no server needed."""
import importlib.util
import math
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("kld", ROOT / "scripts/07_kld.py")
kld = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kld)


def lp(ps):
    return [(t, math.log(p)) for t, p in ps]


def exact_kl(p, q):
    return sum(pi * math.log(pi / q[t]) for t, pi in p.items())


def test_identical_distributions_have_zero_kl():
    top = lp([(1, 0.6), (2, 0.3), (3, 0.1)])
    assert kld.kl_topk(top, top) == pytest.approx(0.0, abs=1e-9)


def test_kl_matches_exact_value_when_top_k_covers_everything():
    p = {1: 0.7, 2: 0.2, 3: 0.1}
    q = {1: 0.5, 2: 0.3, 3: 0.2}
    assert kld.kl_topk(lp(p.items()), lp(q.items())) == pytest.approx(exact_kl(p, q), rel=1e-6)


def test_kl_includes_mass_outside_the_top_k():
    # reference keeps 0.5 outside its listed tokens, test keeps 0.1: the bucket term must count that difference
    ref = lp([(1, 0.5)])
    test = lp([(1, 0.9)])
    expected = 0.5 * math.log(0.5 / 0.9) + 0.5 * math.log(0.5 / 0.1)
    assert kld.kl_topk(ref, test) == pytest.approx(expected, rel=1e-6)


def test_compare_reports_agreement_and_perplexity():
    row = lambda real, top: {"real_lp": math.log(real), "top": lp(top)}  # noqa: E731
    ref = [[row(0.5, [(1, 0.5), (2, 0.4)]), row(0.5, [(3, 0.5), (4, 0.4)])]] * 3
    test = [[row(0.5, [(1, 0.5), (2, 0.4)]), row(0.25, [(4, 0.5), (3, 0.25)])]] * 3
    r = kld.compare(ref, test)
    assert r["positions"] == 6 and r["top1_agree"] == pytest.approx(0.5)
    assert r["ppl_ref"] == pytest.approx(2.0)
    assert r["ppl_test"] == pytest.approx(math.exp((math.log(2) + math.log(4)) / 2))
    assert r["kl_mean"] > 0


def test_compare_refuses_different_corpora():
    row = {"real_lp": -1.0, "top": [(1, -1.0)]}
    with pytest.raises(SystemExit):
        kld.compare([[row, row]], [[row]])


def test_token_missing_from_the_test_top_k_gets_the_test_floor():
    # token 2 is in the reference's top-K but not the test's: it gets the test's lowest listed probability (0.35)
    ref = lp([(1, 0.5), (2, 0.3)])
    test = lp([(1, 0.6), (3, 0.35)])
    expected = 0.5 * math.log(0.5 / 0.6) + 0.3 * math.log(0.3 / 0.35) + 0.2 * math.log(0.2 / (1 - 0.6 - 0.35))
    assert kld.kl_topk(ref, test) == pytest.approx(expected, rel=1e-6)


def test_sglang_rows_match_the_vllm_row_format():
    """SGLang's /generate gives (logprob, token id, text) triples per prompt position, the first one empty."""
    ids = [7, 8, 9]
    meta = {"input_token_logprobs": [[None, 7, None], [-0.5, 8, "b"], [-3.0, 9, "c"]],
            "input_top_logprobs": [None, [[-2.0, 4, "x"], [-0.5, 8, "b"]], [[-0.1, 5, "y"], [-2.5, 6, "z"]]]}
    rows = kld.sglang_rows(meta, ids)
    assert rows == [{"real_lp": -0.5, "top": [(8, -0.5), (4, -2.0)]},      # sorted by log-probability
                    {"real_lp": -3.0, "top": [(5, -0.1), (6, -2.5)]}]      # the real token need not be in the top-K
    assert len(rows) == len(ids) - 1                                         # as the vLLM path: no row for position 0


def test_sglang_rows_refuse_a_reply_for_other_tokens():
    meta = {"input_token_logprobs": [[None, 7, None], [-0.5, 8, "b"]], "input_top_logprobs": [None, [[-0.5, 8, "b"]]]}
    with pytest.raises(SystemExit):
        kld.sglang_rows(meta, [7, 9])            # a different token id
    with pytest.raises(SystemExit):
        kld.sglang_rows(meta, [7, 8, 9])         # a shorter reply than the prompt


def test_sglang_rows_keep_only_the_top_k():
    top = [[-float(i), 100 + i, "t"] for i in range(kld.TOPK + 5)]
    meta = {"input_token_logprobs": [[None, 1, None], [-1.0, 101, "t"]], "input_top_logprobs": [None, top]}
    rows = kld.sglang_rows(meta, [1, 101])
    assert [t for t, _ in rows[0]["top"]] == list(range(100, 100 + kld.TOPK))
