"""Tests for scripts/09_roofline.py: the ceiling must follow the physics it states."""
import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("roof", ROOT / "scripts/09_roofline.py")
roof = importlib.util.module_from_spec(spec)
spec.loader.exec_module(roof)


def test_single_user_decode_ceiling_is_bandwidth_over_bytes():
    x = roof.model_numbers("8b", "awq")
    assert x["w_read"] == pytest.approx(4.93e9, rel=0.02)          # INT4 linears + BF16 output layer
    assert roof.decode_ceiling_single("8b", "awq", "1gpu") == pytest.approx(448e9 / x["w_read"])
    assert roof.decode_ceiling_single("8b", "awq", "tp2") == pytest.approx(2 * 448e9 / x["w_read"])


def test_weights_match_vllm_reported_size():
    assert roof.model_numbers("8b", "awq")["w_mem"] / 2 ** 30 == pytest.approx(5.71, rel=0.02)  # "Model loading took 5.71 GiB"


def test_two_copies_double_one_gpu_when_kv_is_not_the_limit():
    one, _ = roof.ceiling("4b", "awq", "1gpu", 4)
    two, _ = roof.ceiling("4b", "awq", "dp2", 8)
    assert two == pytest.approx(2 * one)


def test_kv_capacity_caps_the_batch():
    _, b = roof.ceiling("8b", "awq", "1gpu", 64)
    assert b == 21                                                  # (8 GiB - 5.68 GiB) / 144 KiB / 768 tokens
    _, b = roof.ceiling("8b", "awq", "tp2", 64)
    assert b == 64


def test_pipeline_with_one_user_is_no_faster_than_one_gpu():
    assert roof.ceiling("8b", "awq", "pp2", 1)[0] == pytest.approx(roof.ceiling("8b", "awq", "1gpu", 1)[0])


def test_model_that_does_not_fit_has_no_ceiling():
    c, b = roof.ceiling("8b", "bf16", "1gpu", 1)
    assert b == 0 and c != c                                        # NaN


def test_card_is_a_parameter_and_defaults_to_the_3070():
    assert roof.ceiling("8b", "awq", "tp2", 16, hw=roof.HW) == roof.ceiling("8b", "awq", "tp2", 16)
    fast = dict(roof.HW, bw=2 * roof.HW["bw"])
    assert roof.decode_ceiling_single("8b", "awq", "1gpu", fast) == pytest.approx(
        2 * roof.decode_ceiling_single("8b", "awq", "1gpu"))


def test_more_vram_lifts_the_kv_cap():
    big = dict(roof.HW, vram=16 * 2 ** 30)
    assert roof.ceiling("8b", "awq", "1gpu", 64)[1] == 21
    assert roof.ceiling("8b", "awq", "1gpu", 64, hw=big)[1] == 64


def test_fp8_kv_halves_the_kv_bytes():
    """1 byte per KV value: twice the requests fit, and a KV-bound step reads fewer bytes, so the ceiling rises."""
    assert roof.model_numbers("8b", "awq", kv_bytes=1)["kv_tok"] * 2 == roof.model_numbers("8b", "awq")["kv_tok"]
    bf16, b_bf16 = roof.ceiling("8b", "awq", "1gpu", 64)
    fp8, b_fp8 = roof.ceiling("8b", "awq", "1gpu", 64, kv_bytes=1)
    assert b_bf16 < 64 and b_fp8 in (2 * b_bf16, 2 * b_bf16 + 1) and fp8 > bf16       # one card: KV caps the batch
    w_bf16, wb = roof.ceiling("8b", "w8a8", "tp2", 64)
    w_fp8, wb8 = roof.ceiling("8b", "w8a8", "tp2", 64, kv_bytes=1)
    assert wb == wb8 == 64 and w_fp8 > 1.1 * w_bf16                                    # same batch, fewer bytes per step


def test_table_gives_fp8_kv_configs_their_own_ceiling():
    import pandas as pd
    assert roof.kv_bytes_of("8b-w8a8_tp2_fp8kv_nopg") == 1 and roof.kv_bytes_of("8b-w8a8_tp2") == 2
    df = roof.table(pd.DataFrame({"config": ["8b-w8a8_tp2", "8b-w8a8_tp2_fp8kv"], "concurrency": [64, 64],
                                  "out_tok_s": [800.0, 800.0], "tpot_p50": [40.0, 40.0]}))
    plain, fp8 = df.ceiling.tolist()
    assert plain == pytest.approx(roof.ceiling("8b", "w8a8", "tp2", 64)[0])
    assert fp8 == pytest.approx(roof.ceiling("8b", "w8a8", "tp2", 64, kv_bytes=1)[0]) and fp8 > plain
