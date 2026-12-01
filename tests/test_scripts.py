"""Checks for the shell scripts in scripts/. Run: python -m pytest tests -q
The library test needs the envs and nccl-tests build from scripts/01_setup.sh; it is skipped (with a reason) if they
are missing, so the syntax checks still run on any machine."""
import gzip
import os
import pathlib
import re
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = sorted((ROOT / "scripts").glob("*.sh"))


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_bash_syntax(script):
    r = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def _nccl_env():
    r = subprocess.run(["bash", str(ROOT / "scripts/02_nccl.sh"), "--print-env"], capture_output=True, text=True,
                       cwd=ROOT)
    if r.returncode != 0:
        pytest.skip(f"02_nccl.sh --print-env failed (envs not set up?): {r.stderr.strip()[-200:]}")
    env = dict(line.split("=", 1) for line in r.stdout.strip().splitlines())
    if not os.path.exists(env["BIN"]):
        pytest.skip(f"nccl-tests not built at {env['BIN']}")
    return env


def test_nccl_binary_resolves_all_libraries():
    """The environment 02_nccl.sh exports must let all_reduce_perf load every shared library
    (the first M1 run failed with 'libcudart.so.13: cannot open shared object file')."""
    env = _nccl_env()
    r = subprocess.run(["ldd", env["BIN"]], capture_output=True, text=True,
                       env={**os.environ, "LD_LIBRARY_PATH": env["LD_LIBRARY_PATH"]})
    missing = [l.strip() for l in r.stdout.splitlines() if "not found" in l]
    assert not missing, f"unresolved libraries: {missing}"
    assert "libnccl.so" in r.stdout and "libcudart.so.13" in r.stdout


BENCH_FAILED = "Successful requests:                     0         \nFailed requests:                         128       \n"
BENCH_OK = "Successful requests:                     128       \nFailed requests:                         0         \n"
BENCH_OK_NO_FAILED_LINE = "Successful requests:                     128       \n"
BENCH_ZERO_NO_FAILED_LINE = "Successful requests:                     0         \n"
BENCH_PARTIAL = "Successful requests:                     120       \nFailed requests:                         8         \n"


@pytest.mark.parametrize("text,ok", [(BENCH_FAILED, False), (BENCH_OK, True), (BENCH_OK_NO_FAILED_LINE, True),
                                     (BENCH_PARTIAL, False), (BENCH_ZERO_NO_FAILED_LINE, False),
                                     ("Traceback: server died\n", False)],
                         ids=["all-failed", "ok", "ok-no-failed-line", "partial", "zero-no-failed-line", "no-summary"])
def test_sweep_bench_ok(tmp_path, text, ok):
    """03_sweep_vllm.sh must not count a benchmark with failed requests as a result (M2 run 2: 128 x 500 errors
    were reported as 0.00 tok/s)."""
    log = tmp_path / "bench.log"
    log.write_text(text)
    r = subprocess.run(["bash", str(ROOT / "scripts/03_sweep_vllm.sh"), "--check-bench-log", str(log)])
    assert (r.returncode == 0) == ok


# Real lines from results/vllm/m3-581eb68/8b-awq_tp2.try-auto.log (TP=2: each rank reports its own sizes)
KV_RANK1 = ("Replace gpu_memory_utilization config with `--kv-cache-memory=4557176832` (4.24 GiB) to fit into requested "
            "memory, or `--kv-cache-memory=4185915392` (3.9 GiB) to fully utilize gpu memory.\n"
            "Memory after warmup: 4.06 GiB free; 512 KV cache blocks (2.25 GiB) fit within the requested 7.66 GiB.\n")
KV_RANK0 = ("Replace gpu_memory_utilization config with `--kv-cache-memory=4548263936` (4.24 GiB) to fit into requested "
            "memory, or `--kv-cache-memory=3607560192` (3.36 GiB) to fully utilize gpu memory.\n"
            "Memory after warmup: 3.52 GiB free; 384 KV cache blocks (1.69 GiB) fit within the requested 7.65 GiB.\n")


@pytest.mark.parametrize("text,expected", [
    (KV_RANK0 + KV_RANK1, "3607560192 1814623682"),
    (KV_RANK1 + KV_RANK0, "3607560192 1814623682"),   # rank order in the log must not matter
    ("Traceback: no memory report\n", " 0"),
], ids=["rank0-first", "rank1-first", "no-report"])
def test_sweep_kv_parse_takes_smallest_rank(tmp_path, text, expected):
    """The KV rule must size from the tightest GPU: GPU0 also drives the display, so its numbers are smaller.
    Taking the last line in the log (as 581eb68 did for the automatic size) depends on rank print order."""
    log = tmp_path / "server.log"
    log.write_text(text)
    r = subprocess.run(["bash", str(ROOT / "scripts/03_sweep_vllm.sh"), "--parse-kv-log", str(log)],
                       capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip("\n") == expected, r.stdout + r.stderr


def _stage_done(d, stage):
    return subprocess.run(["bash", str(ROOT / "scripts/06_quality.sh"), "--stage-done", str(d), stage]).returncode == 0


def test_quality_stage_done_rejects_files_cut_off_by_a_reset(tmp_path):
    """After the 2026-11-23 reset, lm-eval's sample files were 0 bytes: such a stage must be redone, not skipped."""
    import gzip
    d = tmp_path / "cfg"; lm = d / "lm_eval" / "m"; lm.mkdir(parents=True)
    assert not any(_stage_done(d, s) for s in ("kld", "gsm8k", "mmlu"))            # nothing there yet
    (lm / "samples_gsm8k_x.jsonl").write_text("")                                  # 0 bytes, as after the reset
    assert not _stage_done(d, "gsm8k")
    (lm / "samples_gsm8k_x.jsonl").write_text('{"doc_id": 0}\n')
    assert _stage_done(d, "gsm8k")
    good = gzip.compress(b'{"i": 0}\n' * 2000)
    (d / "logprobs.jsonl.gz").write_bytes(good[: len(good) // 2])                  # cut off mid-write
    assert not _stage_done(d, "kld")
    (d / "logprobs.jsonl.gz").write_bytes(good)
    assert _stage_done(d, "kld")
    for i in range(56):
        (lm / f"samples_mmlu_s{i}_x.jsonl").write_text('{"doc_id": 0}\n')
    assert not _stage_done(d, "mmlu")                                              # 56 of 57 subjects
    (lm / "samples_mmlu_s56_x.jsonl").write_text('{"doc_id": 0}\n')
    assert _stage_done(d, "mmlu")


def test_quality_stage_done_reads_gzipped_samples(tmp_path):
    """Committed results keep lm-eval samples gzipped: a resumed run must still see them as done."""
    import gzip
    d = tmp_path / "cfg"; lm = d / "lm_eval" / "m"; lm.mkdir(parents=True)
    (lm / "samples_gsm8k_x.jsonl.gz").write_bytes(gzip.compress(b""))              # empty inside
    assert not _stage_done(d, "gsm8k")
    (lm / "samples_gsm8k_x.jsonl.gz").write_bytes(gzip.compress(b'{"doc_id": 0}\n'))
    assert _stage_done(d, "gsm8k")
    for i in range(29):                                                            # 29 subjects, each plain + gz
        (lm / f"samples_mmlu_s{i}_x.jsonl").write_text('{"doc_id": 0}\n')
        (lm / f"samples_mmlu_s{i}_x.jsonl.gz").write_bytes(gzip.compress(b'{"doc_id": 0}\n'))
    assert not _stage_done(d, "mmlu")                                              # 58 files, 29 subjects
    for i in range(29, 57):
        (lm / f"samples_mmlu_s{i}_x.jsonl.gz").write_bytes(gzip.compress(b'{"doc_id": 0}\n'))
    assert _stage_done(d, "mmlu")


def test_sweep_sets_the_flashinfer_build_environment_only_for_fp8_kv():
    """FP8 KV on sm_86 goes through FlashInfer's JIT: CUDA_HOME must be the CUDA 13.0 toolkit 01b builds, ninja on PATH."""
    run = lambda extra: subprocess.run(["bash", str(ROOT / "scripts/03_sweep_vllm.sh"), "--kv-env", extra],  # noqa: E731
                                       capture_output=True, text=True, env={**os.environ, "BULK": "/b"}).stdout.split()
    env = dict(kv.split("=", 1) for kv in run("--tensor-parallel-size 2 --kv-cache-dtype fp8"))
    home = subprocess.run(["bash", str(ROOT / "scripts/01b_jit_toolkit.sh"), "--home"], capture_output=True, text=True,
                          env={**os.environ, "BULK": "/b"}).stdout.strip()
    assert env["CUDA_HOME"] == home == "/b/cuda-jit-13.0/nvidia/cu13"
    assert env["PATH"].split(":")[:2] == ["/b/envs/serve-vllm/bin", env["CUDA_HOME"] + "/bin"]
    assert env["FLASHINFER_CUDA_ARCH_LIST"] == "8.6"
    assert run("--tensor-parallel-size 2") == [] and run("") == []
    # the BF16-KV control on FlashInfer needs the same JIT environment
    assert run("--tensor-parallel-size 2 --attention-backend FLASHINFER") == run("--kv-cache-dtype fp8")


def test_quality_and_sweep_use_the_same_fp8_kv_environment():
    out = lambda script, extra: subprocess.run(["bash", str(ROOT / "scripts" / script), "--kv-env", extra],  # noqa: E731
                                               capture_output=True, text=True, env={**os.environ, "BULK": "/b"}).stdout
    for extra in ("--tensor-parallel-size 2 --kv-cache-dtype fp8 --kv-cache-memory-bytes 1", "--tensor-parallel-size 2",
                  "--tensor-parallel-size 2 --attention-backend FLASHINFER"):
        assert out("06_quality.sh", extra) == out("03_sweep_vllm.sh", extra)
    assert out("06_quality.sh", "--kv-cache-dtype fp8").startswith("CUDA_HOME=")


def _quality_run(tmp_path, **env):
    """06_quality.sh in a scratch folder: a vllm that exits at once, an nvidia-smi that reports idle GPUs."""
    fake = tmp_path / "bin"; fake.mkdir(exist_ok=True)
    (fake / "nvidia-smi").write_text("#!/bin/sh\necho 0\n"); (fake / "nvidia-smi").chmod(0o755)
    venv = tmp_path / "bulk/envs/serve-vllm/bin"; venv.mkdir(parents=True, exist_ok=True)
    (venv / "vllm").write_text("#!/bin/sh\necho 'ValueError: fake server' >&2\nexit 1\n"); (venv / "vllm").chmod(0o755)
    (tmp_path / "results/quality").mkdir(parents=True, exist_ok=True); (tmp_path / "results/quality/corpus.json").write_text("{}")
    base = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}", "BULK": str(tmp_path / "bulk"), "PORT": "59997",
            "RUN_ID": "t", "ONLY": "4b-fp8_1gpu", "STAGES": "kld", "CPUSET": "0"}
    return subprocess.run(["bash", str(ROOT / "scripts/06_quality.sh")], cwd=tmp_path, capture_output=True, text=True,
                          env={**base, **env}, timeout=120)


def test_quality_exits_nonzero_when_a_stage_is_left_undone(tmp_path):
    r = _quality_run(tmp_path)
    assert "did not start" in r.stdout and "incomplete: 4b-fp8_1gpu:kld" in r.stdout
    assert r.returncode == 1


def test_quality_exits_zero_when_every_stage_is_done(tmp_path):
    d = tmp_path / "results/quality/t/4b-fp8_1gpu"; d.mkdir(parents=True)
    (d / "logprobs.jsonl.gz").write_bytes(gzip.compress(b'{"x": 1}\n'))
    r = _quality_run(tmp_path)
    assert "already done, skipped" in r.stdout and "incomplete" not in r.stdout
    assert r.returncode == 0


def _configs(script):
    """The CONFIGS array of a sweep script, evaluated by bash itself (the rest of the script is not run)."""
    cmd = f'eval "$(sed -n "/^CONFIGS=(/,/^)/p" "{script}")"; printf "%s\\n" "${{CONFIGS[@]}}"'
    out = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=True).stdout
    return [line.split("|") for line in out.splitlines()]


VARIANT_FLAG = {"_fp8kv": "--kv-cache-dtype fp8", "_fi": "--attention-backend FLASHINFER", "_s128": "--max-num-seqs 128",
                **{f"_mbt{n}": f"--max-num-batched-tokens {n}" for n in (512, 1024, 4096)}}


@pytest.mark.parametrize("script", ["03_sweep_vllm.sh", "06_quality.sh"])
def test_config_tables_change_one_thing_per_variant(script):
    """Every row has 4 fields and a unique name; a variant row (VARIANT_FLAG suffix) is its twin plus exactly one flag."""
    rows = _configs(ROOT / "scripts" / script)
    assert len(rows) > 5 and all(len(r) == 4 for r in rows)
    by_name = {r[0]: r for r in rows}
    assert len(by_name) == len(rows)
    assert all(gpus in ("0", "1", "0,1") for _, gpus, _, _ in rows)
    variants = 0
    for name, gpus, model, extra in rows:
        for suffix, flag in VARIANT_FLAG.items():
            if name.endswith(suffix) and name[: -len(suffix)] in by_name:
                _, tgpus, tmodel, textra = by_name[name[: -len(suffix)]]
                assert flag in extra, name
                assert (gpus, model) == (tgpus, tmodel), name
                assert " ".join(extra.replace(flag, " ").split()) == " ".join(textra.split()), name
                variants += 1
    assert variants >= 2


def test_sweep_max_num_seqs_defaults_to_64_and_follows_the_config():
    seqs = lambda extra: subprocess.run(["bash", str(ROOT / "scripts/03_sweep_vllm.sh"), "--seqs", extra],  # noqa: E731
                                        capture_output=True, text=True).stdout.strip()
    assert seqs("--tensor-parallel-size 2") == "64" and seqs("") == "64"
    assert seqs("--tensor-parallel-size 2 --kv-cache-dtype fp8 --max-num-seqs 128") == "128"
    assert seqs("--max-num-seqs 32 --tensor-parallel-size 2") == "32"


def test_sweep_server_gets_max_num_seqs_exactly_once():
    """COMMON has no --max-num-seqs: 64 is added for plain configs, nothing when the config sets its own."""
    arg = lambda extra: subprocess.run(["bash", str(ROOT / "scripts/03_sweep_vllm.sh"), "--seq-arg", extra],  # noqa: E731
                                       capture_output=True, text=True).stdout.split()
    assert arg("--tensor-parallel-size 2 --kv-cache-dtype fp8") == ["--max-num-seqs", "64"]
    assert arg("") == ["--max-num-seqs", "64"]
    assert arg("--tensor-parallel-size 2 --max-num-seqs 128") == []
    common = subprocess.run(["bash", "-c", f'grep -E "^COMMON=" "{ROOT / "scripts/03_sweep_vllm.sh"}"'],
                            capture_output=True, text=True).stdout
    assert "--max-model-len 4096" in common and "--max-num-seqs" not in common


def _fake_sweep(tmp_path, **extra_env):
    """The real sweep loop against a fake vllm: `serve` answers /health (python http.server), `bench` logs its
    arguments and fails, so every config ends after its first smoke test. Returns (stdout, words of a result file)."""
    fake = tmp_path / "bin"; fake.mkdir()
    (fake / "nvidia-smi").write_text("#!/bin/sh\necho 0\n"); (fake / "nvidia-smi").chmod(0o755)
    www = tmp_path / "www"; www.mkdir(); (www / "health").write_text("ok")
    # bash starts background jobs with SIGINT ignored; the fake server restores it so stop_server's INT works
    (tmp_path / "server.py").write_text(
        "import functools, http.server, signal\n"
        "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
        f"h = functools.partial(http.server.SimpleHTTPRequestHandler, directory={str(www)!r})\n"
        "http.server.ThreadingHTTPServer(('127.0.0.1', 59996), h).serve_forever()\n")
    venv = tmp_path / "bulk/envs/serve-vllm/bin"; venv.mkdir(parents=True)
    (venv / "vllm").write_text(f"""#!/bin/sh
echo "ARGS $*"
[ "$1" = serve ] && exec python3 -I {tmp_path / "server.py"} 2>/dev/null
exit 1
""")
    (venv / "vllm").chmod(0o755)
    for tool in ("hf", "huggingface-cli"):
        (venv / tool).write_text("#!/bin/sh\nexit 0\n"); (venv / tool).chmod(0o755)
    env = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}", "BULK": str(tmp_path / "bulk"), "PORT": "59996",
           "RUN_ID": "t", "ONLY": "8b-awq_tp2 8b-awq_tp2_fp8kv_s128", "CPUSET": "0", "KV_STEPS": "0.95",
           **extra_env}
    r = subprocess.run(["bash", str(ROOT / "scripts/03_sweep_vllm.sh")], cwd=tmp_path, capture_output=True, text=True,
                       env=env, timeout=180)
    out = tmp_path / "results/vllm/t"
    return r.stdout, lambda f: (out / f).read_text().split()


def _after(words, flag):
    return [words[i + 1] for i, w in enumerate(words) if w == flag]


def test_sweep_starts_each_server_with_the_right_max_num_seqs(tmp_path):
    """Server command line and KV smoke-test concurrency per config (64 for plain configs, 128 for *_s128)."""
    stdout, words = _fake_sweep(tmp_path)
    assert "failed the c=64 smoke test" in stdout and "failed the c=128 smoke test" in stdout, stdout
    assert _after(words("8b-awq_tp2.try-auto.log"), "--max-num-seqs") == ["64"]
    assert _after(words("8b-awq_tp2_fp8kv_s128.try-auto.log"), "--max-num-seqs") == ["128"]
    assert _after(words("8b-awq_tp2.try-auto.smoke.log"), "--max-concurrency") == ["64"]
    assert _after(words("8b-awq_tp2_fp8kv_s128.try-auto.smoke.log"), "--max-concurrency") == ["128"]
    assert _after(words("8b-awq_tp2.try-auto.smoke.log"), "--random-input-len") == ["512"]
    assert words("run.txt")[words("run.txt").index("in") + 1] == "512"


def test_sweep_prompt_length_can_be_set(tmp_path):
    """IN / OUTLEN override the 512 / 256 workload (T4 compares at 120 in / 256 out)."""
    _, words = _fake_sweep(tmp_path, IN="120", OUTLEN="200", ONLY="8b-awq_tp2")
    assert _after(words("8b-awq_tp2.try-auto.smoke.log"), "--random-input-len") == ["120"]
    run = words("run.txt"); assert run[run.index("in") + 1] == "120" and run[run.index("out") + 1] == "200"


def test_sglang_kv_tokens_takes_the_smallest_rank(tmp_path):
    log = tmp_path / "s.log"
    log.write_text("[TP0] max_total_num_tokens=51234, chunked_prefill_size=2048\n[TP1] max_total_num_tokens=50990, x\n")
    out = subprocess.run(["bash", str(ROOT / "scripts/04_sweep_sglang.sh"), "--kv-tokens", str(log)],
                         capture_output=True, text=True).stdout.strip()
    assert out == "50990"


@pytest.mark.parametrize("text,ok", [
    ("Successful requests:                     128\nFailed requests:                         0\n", True),
    ("Successful requests:                     120\nFailed requests:                         8\n", False),
    ("Successful requests:                     0\n", False),
])
def test_sglang_bench_ok_matches_the_vllm_sweep(tmp_path, text, ok):
    log = tmp_path / "b.log"; log.write_text(text)
    for script in ("03_sweep_vllm.sh", "04_sweep_sglang.sh"):
        r = subprocess.run(["bash", str(ROOT / "scripts" / script), "--check-bench-log", str(log)])
        assert (r.returncode == 0) == ok, script


def test_sglang_uses_the_same_jit_toolkit_as_vllm_fp8_kv():
    sgl = dict(kv.split("=", 1) for kv in subprocess.run(
        ["bash", str(ROOT / "scripts/04_sweep_sglang.sh"), "--jit-env"], capture_output=True, text=True,
        env={**os.environ, "BULK": "/b"}).stdout.split())
    vll = dict(kv.split("=", 1) for kv in subprocess.run(
        ["bash", str(ROOT / "scripts/03_sweep_vllm.sh"), "--kv-env", "--kv-cache-dtype fp8"], capture_output=True,
        text=True, env={**os.environ, "BULK": "/b"}).stdout.split())
    assert sgl["CUDA_HOME"] == vll["CUDA_HOME"] == "/b/cuda-jit-13.0/nvidia/cu13"
    assert sgl["PATH"].split(":")[:2] == ["/b/envs/serve-sglang/bin", sgl["CUDA_HOME"] + "/bin"]   # SGLang's ninja
    assert sgl["FLASHINFER_CUDA_ARCH_LIST"] == "8.6"


def test_sglang_sweep_starts_servers_and_benches_like_the_vllm_sweep(tmp_path):
    """The real 04 loop against a fake SGLang server (answers /health, logs its arguments) and a fake bench client
    that fails, so the mem-fraction ladder runs to the end."""
    fake = tmp_path / "bin"; fake.mkdir()
    (fake / "nvidia-smi").write_text("#!/bin/sh\necho 0\n"); (fake / "nvidia-smi").chmod(0o755)
    www = tmp_path / "www"; www.mkdir(); (www / "health").write_text("ok")
    (tmp_path / "server.py").write_text(
        "import functools, http.server, signal\n"
        "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
        f"h = functools.partial(http.server.SimpleHTTPRequestHandler, directory={str(www)!r})\n"
        "http.server.ThreadingHTTPServer(('127.0.0.1', 59995), h).serve_forever()\n")
    sgl = tmp_path / "bulk/envs/serve-sglang/bin"; sgl.mkdir(parents=True)
    (sgl / "python").write_text(f"""#!/bin/sh
echo "ARGS $*"
[ "$2" = sglang.launch_server ] && {{ echo "max_total_num_tokens=4321, x"; exec python3 -I {tmp_path / "server.py"} 2>/dev/null; }}
exit 0
""")
    vll = tmp_path / "bulk/envs/serve-vllm/bin"; vll.mkdir(parents=True)
    (vll / "vllm").write_text('#!/bin/sh\necho "ARGS $*"\nexit 1\n')
    for f in (sgl / "python", vll / "vllm"):
        f.chmod(0o755)
    env = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}", "BULK": str(tmp_path / "bulk"), "PORT": "59995",
           "RUN_ID": "t", "ONLY": "8b-w8a8_tp2_fp8kv", "CPUSET": "0", "MEM_STEPS": "0.85 0.80"}
    r = subprocess.run(["bash", str(ROOT / "scripts/04_sweep_sglang.sh")], cwd=tmp_path, capture_output=True,
                       text=True, env=env, timeout=180)
    assert r.stdout.count("failed the c=64 smoke test") == 2 and "does not fit" in r.stdout, r.stdout
    out = tmp_path / "results/sglang/t"
    server = (out / "8b-w8a8_tp2_fp8kv.try-0.85.log").read_text().split()
    assert _after(server, "--mem-fraction-static") == ["0.85"] and _after(server, "--max-running-requests") == ["64"]
    assert _after(server, "--host") == ["127.0.0.1"] and "--disable-radix-cache" in server
    assert _after(server, "--kv-cache-dtype") == ["fp8_e4m3"] and _after(server, "--tp-size") == ["2"]
    smoke = (out / "8b-w8a8_tp2_fp8kv.try-0.80.smoke.log").read_text().split()
    assert _after(smoke, "--backend") == ["openai"] and _after(smoke, "--max-concurrency") == ["64"]
    assert "--ignore-eos" in smoke and _after(smoke, "--temperature") == ["0"]
    assert _after(smoke, "--random-input-len") == ["512"]


def test_llamacpp_bench_runs_each_split_on_the_right_cards(tmp_path):
    """13_llamacpp.sh bench step with a fake llama-bench (JSON as llama-bench -o json writes it)."""
    fake = tmp_path / "bin"; fake.mkdir()
    (fake / "nvidia-smi").write_text("#!/bin/sh\necho 0, 600 MiB\n"); (fake / "nvidia-smi").chmod(0o755)
    b = tmp_path / "bulk/build/llama.cpp/build/bin"; b.mkdir(parents=True)
    (b / "llama-bench").write_text("#!/bin/sh\necho \"CVD=$CUDA_VISIBLE_DEVICES ARGS $*\" >&2\n"
                                   "echo '[{\"n_prompt\": 512, \"n_gen\": 0, \"avg_ts\": 1000.5, \"stddev_ts\": 2.0},"
                                   " {\"n_prompt\": 0, \"n_gen\": 128, \"avg_ts\": 50.25, \"stddev_ts\": 0.5}]'\n")
    (b / "llama-bench").chmod(0o755)
    env = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}", "BULK": str(tmp_path / "bulk"), "STEPS": "bench",
           "RUN_ID": "t", "REPS": "2", "CPUSET": "0", "ONLY": "t1-qwen3-14b_tensor t2-llama3-8b_1gpu_fa0"}
    r = subprocess.run(["bash", str(ROOT / "scripts/13_llamacpp.sh")], cwd=tmp_path, capture_output=True, text=True,
                       env=env, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "t1-qwen3-14b_tensor: pp512 1000.50±2.00, tg128 50.25±0.50" in r.stdout, r.stdout
    out = tmp_path / "results/llamacpp/t"
    t1 = (out / "t1-qwen3-14b_tensor.log").read_text().split()
    assert t1[0] == "CVD=0,1" and _after(t1, "-sm") == ["tensor"] and _after(t1, "-r") == ["2"]
    assert _after(t1, "-m") == [str(tmp_path / "bulk/gguf/qwen3-14b/Qwen3-14B-Q4_K_M.gguf")]
    t2 = (out / "t2-llama3-8b_1gpu_fa0.log").read_text().split()
    assert t2[0] == "CVD=1" and _after(t2, "-fa") == ["0"] and _after(t2, "-n") == ["512"] and "-sm" not in t2
    assert sorted(p.name for p in out.glob("*.json")) == ["t1-qwen3-14b_tensor.json", "t2-llama3-8b_1gpu_fa0.json"]


def test_sglang_flags_exist_in_the_installed_sglang():
    """Every flag 04 passes must be an exact option of the installed SGLang: argparse refuses an ambiguous prefix
    (0.5.23 split --cuda-graph-max-bs into -decode / -prefill and m5h's first try died on it)."""
    py = pathlib.Path(os.environ.get("BULK", "/media/earth/SSD2/llm-serving")) / "envs/serve-sglang/bin/python"
    if not py.exists():
        pytest.skip(f"SGLang env not set up at {py} (scripts/01_setup.sh)")
    helptext = subprocess.run([str(py), "-m", "sglang.launch_server", "--help"], capture_output=True, text=True,
                              env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, timeout=600).stdout
    options = set(re.findall(r"--[a-z0-9][a-z0-9-]*", helptext))
    assert len(options) > 100, helptext[-500:]
    flags = subprocess.run(["bash", str(ROOT / "scripts/04_sweep_sglang.sh"), "--flags"], capture_output=True,
                           text=True).stdout.split()
    assert "--mem-fraction-static" in flags and "--tp-size" in flags
    assert [f for f in flags if f not in options] == []


def test_sglang_fail_reason_skips_the_peer_access_warning(tmp_path):
    log = tmp_path / "s.log"
    log.write_text("[2026-11-27 22:04:00 TP0] Setup Custom allreduce failed with CUDART error: peer access is not supported\n"
                   "[2026-11-27 22:04:18 TP0] AcceleratorError: CUDA error: out of memory\n"
                   "RuntimeError: NCCL error: unhandled cuda error\n")
    reason = lambda: subprocess.run(["bash", str(ROOT / "scripts/04_sweep_sglang.sh"), "--fail-reason", str(log)],  # noqa: E731
                                    capture_output=True, text=True).stdout.strip()
    assert reason() == "AcceleratorError: CUDA error: out of memory"
    log.write_text("Setup Custom allreduce failed with CUDART error: peer access\nValueError: Loaded weights leave no GPU memory\n")
    assert reason() == "ValueError: Loaded weights leave no GPU memory"


def _sgl_quality_flags():
    """Every SGLang server flag 06_quality.sh passes: its SGL_COMMON line plus the extra args of the sgl-* rows."""
    script = ROOT / "scripts/06_quality.sh"
    common = re.search(r'^SGL_COMMON="(.*)"$', script.read_text(), re.M).group(1)
    rows = [r for r in _configs(script) if r[0].startswith("sgl-")]
    assert rows
    return sorted({w for w in (common + " " + " ".join(r[3] for r in rows)).split() if w.startswith("--")})


def test_quality_sglang_flags_exist_in_the_installed_sglang():
    """As for 04: argparse refuses an ambiguous prefix, so each flag must be an exact option of the installed SGLang."""
    py = pathlib.Path(os.environ.get("BULK", "/media/earth/SSD2/llm-serving")) / "envs/serve-sglang/bin/python"
    if not py.exists():
        pytest.skip(f"SGLang env not set up at {py} (scripts/01_setup.sh)")
    helptext = subprocess.run([str(py), "-m", "sglang.launch_server", "--help"], capture_output=True, text=True,
                              env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, timeout=600).stdout
    options = set(re.findall(r"--[a-z0-9][a-z0-9-]*", helptext))
    assert len(options) > 100, helptext[-500:]
    flags = _sgl_quality_flags()
    assert "--chunked-prefill-size" in flags and "--disable-prefill-cuda-graph" in flags
    assert [f for f in flags if f not in options] == []


def test_quality_sglang_row_is_the_speed_config_plus_memory_flags():
    """The sgl-* quality row certifies 04's config of the same name: same GPUs, model and engine flags; it may add
    only the memory share and the prefill step size."""
    speed = {r[0]: r for r in _configs(ROOT / "scripts/04_sweep_sglang.sh")}
    rows = [r for r in _configs(ROOT / "scripts/06_quality.sh") if r[0].startswith("sgl-")]
    for name, gpus, model, extra in rows:
        _, sgpus, smodel, sextra = speed[name[len("sgl-"):]]
        assert (gpus, model) == (sgpus, smodel), name
        words, swords = extra.split(), sextra.split()
        assert words[: len(swords)] == swords, name
        added = words[len(swords):]
        assert added[0::2] == ["--mem-fraction-static", "--chunked-prefill-size"] and len(added) == 4, name


def test_quality_starts_sglang_for_sgl_configs_and_collects_from_it(tmp_path):
    """The real 06 loop on the sgl-* row: a fake SGLang server (answers /health, logs its arguments and environment)
    and a fake Stage A client that logs its arguments and fails. vllm must not be started."""
    fake = tmp_path / "bin"; fake.mkdir()
    (fake / "nvidia-smi").write_text("#!/bin/sh\necho 0\n"); (fake / "nvidia-smi").chmod(0o755)
    www = tmp_path / "www"; www.mkdir(); (www / "health").write_text("ok")
    (tmp_path / "server.py").write_text(
        "import functools, http.server, signal\n"
        "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
        f"h = functools.partial(http.server.SimpleHTTPRequestHandler, directory={str(www)!r})\n"
        "http.server.ThreadingHTTPServer(('127.0.0.1', 59994), h).serve_forever()\n")
    sgl = tmp_path / "bulk/envs/serve-sglang/bin"; sgl.mkdir(parents=True)
    (sgl / "python").write_text(f"""#!/bin/sh
echo "ARGS $*"; echo "CUDA_HOME $CUDA_HOME"
echo "server_args={{'quantization': None, 'kv_cache_dtype': 'fp8_e4m3', 'attention_backend': 'flashinfer', 'x': 1}}"
echo "max_total_num_tokens=4321, chunked_prefill_size=256, x"
exec python3 -I {tmp_path / "server.py"} 2>/dev/null
""")
    vll = tmp_path / "bulk/envs/serve-vllm/bin"; vll.mkdir(parents=True)
    (vll / "vllm").write_text(f'#!/bin/sh\necho "$*" > {tmp_path}/vllm-was-called\nexit 1\n')
    (vll / "python").write_text(f'#!/bin/sh\necho "$*" > {tmp_path}/collect-args\nexit 1\n')
    for f in (sgl / "python", vll / "vllm", vll / "python"):
        f.chmod(0o755)
    (tmp_path / "results/quality").mkdir(parents=True); (tmp_path / "results/quality/corpus.json").write_text("{}")
    env = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}", "BULK": str(tmp_path / "bulk"), "PORT": "59994",
           "RUN_ID": "t", "ONLY": "sgl-8b-w8a8_tp2_fp8kv_nopg", "STAGES": "kld", "CPUSET": "0"}
    r = subprocess.run(["bash", str(ROOT / "scripts/06_quality.sh")], cwd=tmp_path, capture_output=True, text=True,
                       env=env, timeout=180)
    assert "kld: FAILED" in r.stdout and "incomplete: sgl-8b-w8a8_tp2_fp8kv_nopg:kld" in r.stdout, r.stdout + r.stderr
    assert r.returncode == 1 and not (tmp_path / "vllm-was-called").exists()
    d = tmp_path / "results/quality/t/sgl-8b-w8a8_tp2_fp8kv_nopg"
    server = (d / "server.log").read_text().split()
    assert server[1:3] == ["-m", "sglang.launch_server"] and _after(server, "--model-path") == ["nm-testing/Qwen3-8B-W8A8-INT8"]
    assert _after(server, "--max-running-requests") == ["32"] and _after(server, "--port") == ["59994"]
    assert _after(server, "--kv-cache-dtype") == ["fp8_e4m3"] and "--disable-prefill-cuda-graph" in server
    assert _after(server, "--mem-fraction-static") == ["0.75"] and "--max-model-len" not in server
    assert _after(server, "CUDA_HOME") == [str(tmp_path / "bulk/cuda-jit-13.0/nvidia/cu13")]      # 04's JIT toolkit
    assert sorted((d / "server.txt").read_text().splitlines()) == [                               # SGLang's real log format
        "'attention_backend': 'flashinfer'", "'kv_cache_dtype': 'fp8_e4m3'", "chunked_prefill_size=256",
        "max_total_num_tokens=4321"]
    collect = (tmp_path / "collect-args").read_text().split()
    assert _after(collect, "--engine") == ["sglang"] and _after(collect, "--base-url") == ["http://127.0.0.1:59994"]


def test_quality_collects_from_vllm_on_the_port_it_started(tmp_path):
    """A vllm row: Stage A is told the engine and the port of the server 06 started (it used to assume port 8000)."""
    fake = tmp_path / "bin"; fake.mkdir()
    (fake / "nvidia-smi").write_text("#!/bin/sh\necho 0\n"); (fake / "nvidia-smi").chmod(0o755)
    www = tmp_path / "www"; www.mkdir(); (www / "health").write_text("ok")
    (tmp_path / "server.py").write_text(
        "import functools, http.server, signal\n"
        "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
        f"h = functools.partial(http.server.SimpleHTTPRequestHandler, directory={str(www)!r})\n"
        "http.server.ThreadingHTTPServer(('127.0.0.1', 59993), h).serve_forever()\n")
    vll = tmp_path / "bulk/envs/serve-vllm/bin"; vll.mkdir(parents=True)
    (vll / "vllm").write_text(f'#!/bin/sh\necho "ARGS $*"\nexec python3 -I {tmp_path / "server.py"} 2>/dev/null\n')
    (vll / "python").write_text(f'#!/bin/sh\necho "$*" > {tmp_path}/collect-args\nexit 1\n')
    for f in (vll / "vllm", vll / "python"):
        f.chmod(0o755)
    (tmp_path / "results/quality").mkdir(parents=True); (tmp_path / "results/quality/corpus.json").write_text("{}")
    env = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}", "BULK": str(tmp_path / "bulk"), "PORT": "59993",
           "RUN_ID": "t", "ONLY": "4b-fp8_1gpu", "STAGES": "kld", "CPUSET": "0"}
    r = subprocess.run(["bash", str(ROOT / "scripts/06_quality.sh")], cwd=tmp_path, capture_output=True, text=True,
                       env=env, timeout=180)
    assert "kld: FAILED" in r.stdout and r.returncode == 1, r.stdout + r.stderr
    server = (tmp_path / "results/quality/t/4b-fp8_1gpu/server.log").read_text().split()
    assert server[1:3] == ["serve", "Qwen/Qwen3-4B-FP8"] and _after(server, "--max-num-seqs") == ["32"]
    collect = (tmp_path / "collect-args").read_text().split()
    assert _after(collect, "--engine") == ["vllm"] and _after(collect, "--base-url") == ["http://127.0.0.1:59993"]


def _fake_profile(tmp_path, **extra_env):
    """The real 10_profile_tp.sh against a fake vllm: `serve` answers /health and the two profile endpoints and writes
    a small trace per rank on stop_profile; `bench` logs its arguments and reports success. The real
    11_trace_breakdown.py reads the traces. Returns (result, output dir)."""
    fake = tmp_path / "bin"; fake.mkdir()
    (fake / "nvidia-smi").write_text("#!/bin/sh\necho 7\n"); (fake / "nvidia-smi").chmod(0o755)
    (tmp_path / "server.py").write_text(r'''
import gzip, http.server, json, os, signal, sys
signal.signal(signal.SIGINT, signal.default_int_handler)
d = json.loads(sys.argv[sys.argv.index("--profiler-config") + 1])["torch_profiler_dir"]
k = lambda name, ts, dur: {"ph": "X", "cat": "kernel", "name": name, "ts": ts, "dur": dur}
ev, t = [k("ncclDevKernel_AllGather", 0, 10)], 10
for i in range(3):
    ev += [k("cutlass_int8_gemm", t, 600), k("ncclDevKernel_AllReduce", t + 600, 100), k("ncclDevKernel_AllGather", t + 700, 100)]
    t += 800
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self): self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def do_POST(self):
        if self.path == "/stop_profile":
            for r in (0, 1):
                with gzip.open(os.path.join(d, f"rank{r}.pt.trace.json.gz"), "wt") as f: json.dump({"traceEvents": ev}, f)
        self.send_response(200); self.end_headers()
http.server.ThreadingHTTPServer(("127.0.0.1", 59992), H).serve_forever()
''')
    venv = tmp_path / "bulk/envs/serve-vllm/bin"; venv.mkdir(parents=True)
    (venv / "vllm").write_text(f"""#!/bin/sh
echo "ARGS $*"; echo "CUDA_HOME=${{CUDA_HOME:-unset}}"; echo "XCHG=${{VLLM_SM86_XCHG:-unset}}"
[ "$1" = serve ] && exec python3 -I {tmp_path / "server.py"} "$@"
printf '{BENCH_OK}Output token throughput (tok/s):         99.0\\n'
""")
    (venv / "vllm").chmod(0o755)
    (venv / "python").write_text('#!/bin/sh\nexec python3 "$@"\n'); (venv / "python").chmod(0o755)
    env = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}", "BULK": str(tmp_path / "bulk"), "PORT": "59992",
           "RUN_ID": "t", "CPUSET": "0", "TRACE_WAIT": "0", **extra_env}
    r = subprocess.run(["bash", str(ROOT / "scripts/10_profile_tp.sh")], cwd=tmp_path, capture_output=True, text=True,
                       env=env, timeout=120)
    return r, tmp_path / "results/profile/t"


def test_profile_runs_a_given_config_and_breaks_its_trace_down(tmp_path):
    """H6: the profile script takes any TP=2 config (model, extra flags, KV size) and the workload; FP8 KV gets the
    FlashInfer build environment; a batched run is broken down per kind of step with the top kernels."""
    import json
    r, out = _fake_profile(tmp_path, MODEL="org/model-w8a8", EXTRA="--kv-cache-dtype fp8", CS="64", OUTLEN="48",
                           IN="300", KV="--kv-cache-memory-bytes 123 --gpu-memory-utilization 0.85",
                           SERVER_ENV="VLLM_SM86_XCHG=/x/lib.so")
    assert r.returncode == 0, r.stdout + r.stderr
    srv = (out / "server.log").read_text(); words = srv.split()
    assert words[1:3] == ["serve", "org/model-w8a8"] and _after(words, "--tensor-parallel-size") == ["2"]
    assert _after(words, "--kv-cache-dtype") == ["fp8"] and _after(words, "--kv-cache-memory-bytes") == ["123"]
    assert _after(words, "--max-num-seqs") == ["64"] and "--disable-prefix-caching" in words
    prof = json.loads(_after(words, "--profiler-config")[0])
    assert prof["profiler"] == "torch" and prof["torch_profiler_with_stack"] is False and prof["max_iterations"] == 120
    assert "CUDA_HOME=unset" not in srv and "cuda-jit-13.0" in srv
    bench = (out / "c64.bench.log").read_text().split()
    assert _after(bench, "--model") == ["org/model-w8a8"] and _after(bench, "--max-concurrency") == ["64"]
    assert _after(bench, "--num-prompts") == ["128"] and _after(bench, "--random-output-len") == ["48"]
    assert _after(bench, "--random-input-len") == ["300"]
    b = json.loads((out / "c64/breakdown.json").read_text())
    assert sorted(b) == ["rank0.pt.trace.json.gz", "rank1.pt.trace.json.gz"]
    row = b["rank0.pt.trace.json.gz"]
    assert row["by_step"]["decode"]["steps"] == 3 and row["by_step"]["decode"]["mean_step_ms"] == pytest.approx(0.8)
    assert row["top_kernels"]["decode"][0][0] == "cutlass_int8_gemm"
    run = (out / "run.txt").read_text()
    assert "model org/model-w8a8" in run and "extra --kv-cache-dtype fp8" in run and "in 300 out 48 users 64" in run
    assert "server_env VLLM_SM86_XCHG=/x/lib.so" in run and "XCHG=/x/lib.so" in srv               # the server gets it
    assert "XCHG=unset" in (out / "c64.bench.log").read_text()                                  # the client does not


def test_profile_defaults_are_the_h3_run_and_a_failed_bench_fails_the_job(tmp_path):
    """Without settings the script profiles 8B-AWQ at 1 and 64 users as in H3 (no FlashInfer environment, the
    single-user run is not split by step). A benchmark with no successful request makes the script exit non-zero."""
    import json
    r, out = _fake_profile(tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    srv = (out / "server.log").read_text(); words = srv.split()
    assert words[2] == "Qwen/Qwen3-8B-AWQ" and "CUDA_HOME=unset" in srv
    assert _after(words, "--kv-cache-memory-bytes") == ["3429174476"]
    c1 = (out / "c1.bench.log").read_text().split()
    assert _after(c1, "--num-prompts") == ["4"] and _after(c1, "--random-output-len") == ["64"]
    assert "by_step" not in json.loads((out / "c1/breakdown.json").read_text())["rank0.pt.trace.json.gz"]
    assert "by_step" in json.loads((out / "c64/breakdown.json").read_text())["rank0.pt.trace.json.gz"]
    vllm = tmp_path / "bulk/envs/serve-vllm/bin/vllm"
    vllm.write_text(vllm.read_text().replace("128       ", "0         ", 1))      # bench now reports 0 successful
    r2 = subprocess.run(["bash", str(ROOT / "scripts/10_profile_tp.sh")], cwd=tmp_path, capture_output=True, text=True,
                        env={**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "BULK": str(tmp_path / "bulk"),
                             "PORT": "59992", "RUN_ID": "t2", "CPUSET": "0", "TRACE_WAIT": "0", "CS": "64"}, timeout=120)
    assert r2.returncode == 1 and "bench FAILED" in r2.stdout


def test_sweep_passes_server_env_to_the_server_only_when_given(tmp_path):
    """H6: SERVER_ENV reaches the server process (it switches plugin kernels on) and is recorded in run.txt; without it
    the server's environment is unchanged."""
    venv = tmp_path / "bulk/envs/serve-vllm/bin"
    _, words = _fake_sweep(tmp_path, ONLY="8b-awq_tp2", SERVER_ENV="VLLM_SM86_OPS=/x/lib.so")
    assert "server_env VLLM_SM86_OPS=/x/lib.so" in (tmp_path / "results/vllm/t/run.txt").read_text()
    vllm = venv / "vllm"                       # the fake prints its arguments; make it print the variable too
    vllm.write_text(vllm.read_text().replace('echo "ARGS $*"', 'echo "ARGS $*"; echo "SM86=${VLLM_SM86_OPS:-unset}"'))
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "BULK": str(tmp_path / "bulk"),
           "PORT": "59996", "ONLY": "8b-awq_tp2", "CPUSET": "0", "KV_STEPS": "0.95"}
    for run, extra, expect in (("with", {"SERVER_ENV": "VLLM_SM86_OPS=/x/lib.so"}, "SM86=/x/lib.so"), ("without", {}, "SM86=unset")):
        subprocess.run(["bash", str(ROOT / "scripts/03_sweep_vllm.sh")], cwd=tmp_path, capture_output=True, text=True,
                       env={**env, "RUN_ID": run, **extra}, timeout=180)
        assert expect in (tmp_path / f"results/vllm/{run}/8b-awq_tp2.try-auto.log").read_text()
        assert "SM86=unset" in (tmp_path / f"results/vllm/{run}/8b-awq_tp2.try-auto.smoke.log").read_text()   # never the client


def test_quality_variant_gets_its_environment_and_its_own_folder(tmp_path):
    """H6: SERVER_ENV reaches the server of a quality run and VARIANT keeps its results apart from the plain config's."""
    fake = tmp_path / "bin"; fake.mkdir()
    (fake / "nvidia-smi").write_text("#!/bin/sh\necho 0\n"); (fake / "nvidia-smi").chmod(0o755)
    www = tmp_path / "www"; www.mkdir(); (www / "health").write_text("ok")
    (tmp_path / "server.py").write_text(
        "import functools, http.server, signal\n"
        "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
        f"h = functools.partial(http.server.SimpleHTTPRequestHandler, directory={str(www)!r})\n"
        "http.server.ThreadingHTTPServer(('127.0.0.1', 59991), h).serve_forever()\n")
    vll = tmp_path / "bulk/envs/serve-vllm/bin"; vll.mkdir(parents=True)
    (vll / "vllm").write_text(f'#!/bin/sh\necho "ARGS $*"; echo "SIM=${{VLLM_SM86_AR_SIM:-unset}}"\nexec python3 -I {tmp_path / "server.py"} 2>/dev/null\n')
    (vll / "python").write_text(f'#!/bin/sh\necho "SIM=${{VLLM_SM86_AR_SIM:-unset}} $*" > {tmp_path}/collect-args\nexit 1\n')
    for f in (vll / "vllm", vll / "python"):
        f.chmod(0o755)
    (tmp_path / "results/quality").mkdir(parents=True); (tmp_path / "results/quality/corpus.json").write_text("{}")
    env = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}", "BULK": str(tmp_path / "bulk"), "PORT": "59991",
           "RUN_ID": "t", "ONLY": "4b-fp8_1gpu", "STAGES": "kld", "CPUSET": "0"}
    subprocess.run(["bash", str(ROOT / "scripts/06_quality.sh")], cwd=tmp_path, capture_output=True, text=True, timeout=180,
                   env={**env, "SERVER_ENV": "VLLM_SM86_AR_SIM=fp8_sym", "VARIANT": "arfp8sym"})
    d = tmp_path / "results/quality/t/4b-fp8_1gpu+arfp8sym"
    assert "SIM=fp8_sym" in (d / "server.log").read_text()
    assert "server_env VLLM_SM86_AR_SIM=fp8_sym" in (d / "server.txt").read_text()
    args = (tmp_path / "collect-args").read_text()
    assert args.startswith("SIM=unset ") and f"--out {d.relative_to(tmp_path)}/logprobs.jsonl.gz" in args   # the client is not given it
    subprocess.run(["bash", str(ROOT / "scripts/06_quality.sh")], cwd=tmp_path, capture_output=True, text=True, timeout=180, env=env)
    plain = tmp_path / "results/quality/t/4b-fp8_1gpu"
    assert "SIM=unset" in (plain / "server.log").read_text() and "server_env" not in (plain / "server.txt").read_text()
