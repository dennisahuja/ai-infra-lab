import pytest
from memest import GIB, GPUS, MODELS, estimate, kv_bytes_per_token, main, min_tp_to_fit

L8B = MODELS["llama-3.1-8b"]
L70B = MODELS["llama-3.1-70b"]


def test_kv_per_token_llama_8b_bf16():
    # 2 * 32 layers * 8 kv heads * 128 dim * 2 bytes = 128 KiB
    assert kv_bytes_per_token(L8B) == 128 * 1024


def test_kv_per_token_llama_70b_bf16():
    # 2 * 80 * 8 * 128 * 2 = 320 KiB
    assert kv_bytes_per_token(L70B) == 320 * 1024


def test_fp8_kv_halves_cache():
    assert kv_bytes_per_token(L8B, "fp8") == kv_bytes_per_token(L8B, "bf16") / 2


def test_tp_shards_kv_heads_but_not_below_one():
    assert kv_bytes_per_token(L70B, tp=4) == kv_bytes_per_token(L70B) / 4
    # 8 kv heads, tp=16 -> each rank still holds a full head (replication)
    assert kv_bytes_per_token(L70B, tp=16) == kv_bytes_per_token(L70B, tp=8)


def test_8b_fits_on_a100_80():
    e = estimate(L8B, GPUS["a100-80"], context_len=8192)
    assert e.fits
    assert e.weights_gib == pytest.approx(8.03e9 * 2 / GIB)
    # 72 GiB usable - ~15 GiB weights - 1.5 GiB overhead ~= 55.5 GiB of KV
    assert 50 < e.kv_budget_gib < 60
    # 1 GiB per 8k-token sequence
    assert e.kv_gib_per_seq == pytest.approx(1.0)
    assert e.max_concurrent_seqs == int(e.kv_budget_gib)


def test_70b_bf16_does_not_fit_single_h100():
    assert not estimate(L70B, GPUS["h100-80"], context_len=4096).fits


def test_70b_min_tp():
    assert min_tp_to_fit(L70B, GPUS["h100-80"], 8192) == 2
    assert min_tp_to_fit(L70B, GPUS["l4"], 8192) == 8
    assert min_tp_to_fit(L70B, GPUS["t4"], 8192) is None


def test_int4_weights_allow_70b_on_single_h100():
    assert estimate(L70B, GPUS["h100-80"], 4096, weight_dtype="int4").fits


@pytest.mark.parametrize(
    "kwargs",
    [
        {"weight_dtype": "fp64"},
        {"kv_dtype": "nope"},
        {"tp": 0},
        {"context_len": 0},
        {"gpu_memory_utilization": 1.5},
    ],
)
def test_invalid_inputs(kwargs):
    args = {"model": L8B, "gpu": GPUS["l4"], "context_len": 1024, **kwargs}
    with pytest.raises(ValueError):
        estimate(**args)


def test_cli_single(capsys):
    assert main(["--model", "llama-3.1-8b", "--gpu", "l4", "--context", "4096"]) == 0
    out = capsys.readouterr().out
    assert "max concurrent seqs" in out


def test_cli_sweep(capsys):
    assert main(["--model", "llama-3.1-70b", "--sweep"]) == 0
    out = capsys.readouterr().out
    assert "h100-80" in out and "min tp" in out
