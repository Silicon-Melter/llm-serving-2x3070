"""Tests for scripts/12_frontier_share.py: each community result is judged against its own card."""
import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fs", ROOT / "scripts/12_frontier_share.py")
fs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fs)


def test_single_stream_ceiling_is_cards_times_bandwidth_over_streamed_bytes():
    df = fs.community()
    r = df[(df.source.str.startswith("XiongjieDai"))].iloc[0]
    assert r.ceiling == pytest.approx(448e9 / (4_912_898_048 - 295_501_824))   # 97.0 tok/s
    tensor = df[df.setup.str.contains("tensor") & df.model.str.startswith("Qwen3-14B")].iloc[0]
    layer = df[df.setup.str.contains("layer") & df.model.str.startswith("Qwen3-14B")].iloc[0]
    assert tensor.ceiling == pytest.approx(2 * layer.ceiling)                  # layer split runs cards in turn


def test_batched_rows_use_the_source_card_not_the_3070():
    df = fs.community()
    r = df[df.source.str.startswith("arXiv") & (df.setup == "1gpu") & (df.users == 128)].iloc[0]
    card = fs.GPUS["RTX 5060 Ti 16GB"]
    on_16gb, b16 = fs.roof.ceiling("8b", "nvfp4", "1gpu", 128, 256, 256, card)
    on_8gb, b8 = fs.roof.ceiling("8b", "nvfp4", "1gpu", 128, 256, 256, dict(card, vram=8 * 2 ** 30))
    assert r.ceiling == pytest.approx(on_16gb)
    assert b16 == 128 and b8 < 128 and on_8gb < on_16gb                          # 16 GB holds the whole batch
    assert (df.share > 0).all() and (df.share < 1).all()


def test_ours_come_from_the_roofline_table(tmp_path):
    p = tmp_path / "roof.csv"
    p.write_text("config,users,measured,ceiling,batch_ceiling,share,decode_measured,decode_ceiling,decode_share\n"
                 "8b-awq_1gpu,1,70,85,1,0.82,74,92,0.80\n8b-awq_1gpu,64,364,705,21,0.52,,,\n")
    df = fs.ours(p)
    assert list(df.regime) == ["single stream", "batched", "batched"]
    assert df.share.tolist() == [0.80, 0.82, 0.52]


def _raw(tmp_path):
    """A scratch results folder: one llama-bench file and two batched configs, 2 repeats each."""
    import json
    lc = tmp_path / "llamacpp/r1"; lc.mkdir(parents=True)
    (lc / "b.json").write_text(json.dumps([{"n_prompt": 512, "n_gen": 0, "avg_ts": 2300.0},
                                           {"n_prompt": 0, "n_gen": 128, "avg_ts": 76.0}]))
    for engine, run, cfg, users, vals in (("vllm", "r2", "8b-w8a8_tp2_fp8kv", 64, (1000.0, 1100.0)),
                                          ("vllm", "r2", "8b-w8a8_tp2", 64, (800.0, 800.0)),
                                          ("sglang", "r3", "4b-awq_1gpu", 32, (1900.0, 2000.0))):
        d = tmp_path / engine / run; d.mkdir(parents=True, exist_ok=True)
        for i, v in enumerate(vals, 1):
            (d / f"{cfg}_c{users}_r{i}.json").write_text(json.dumps({"output_throughput": v}))
        (d / f"{cfg}_c{users * 2}_r1.json").write_text(json.dumps({"output_throughput": 1.0}))   # another load: unused
    return tmp_path


def test_our_tuned_points_are_read_from_the_raw_results(tmp_path):
    single = [dict(run="r1", bench="b", cards=2, engine="llama.cpp, tensor split x2", model="m", read=8e9)]
    batched = [dict(engine="vllm", run="r2", config="8b-w8a8_tp2_fp8kv", users=64),
               dict(engine="vllm", run="r2", config="8b-w8a8_tp2", users=64),
               dict(engine="sglang", run="r3", config="4b-awq_1gpu", users=32, prompt=120)]
    df = fs.ours_tuned(_raw(tmp_path), single, batched)
    assert (df.side == "ours").all() and (df.hardware == "RTX 3070 8GB").all()
    s, fp8, bf16, short = (r for r in df.itertuples())
    assert s.measured == 76.0 and s.ceiling == pytest.approx(2 * 448e9 / 8e9)          # the generation row, 2 cards
    assert fp8.measured == pytest.approx(1050.0) and bf16.measured == 800.0            # mean of the repeats at c=64
    assert fp8.ceiling == pytest.approx(fs.roof.ceiling("8b", "w8a8", "tp2", 64, kv_bytes=1)[0]) and fp8.ceiling > bf16.ceiling
    assert short.measured == 1950.0 and "SGLang" in short.source and "120 in" in short.model
    assert short.ceiling == pytest.approx(fs.roof.ceiling("4b", "awq", "1gpu", 32, 120, 256)[0])
    assert short.ceiling != pytest.approx(fs.roof.ceiling("4b", "awq", "1gpu", 32)[0])
    assert df.share.tolist() == pytest.approx((df.measured / df.ceiling).tolist())


def test_a_listed_result_that_is_missing_is_an_error(tmp_path):
    with pytest.raises(SystemExit):
        fs.ours_tuned(_raw(tmp_path), [], [dict(engine="vllm", run="r2", config="8b-awq_tp2", users=64)])


def test_every_listed_point_exists_in_the_committed_results():
    df = fs.ours_tuned(ROOT / "results")
    assert len(df) == len(fs.OURS_SINGLE) + len(fs.OURS_BATCHED) and (df.share > 0).all() and (df.share < 1).all()
