import math

import pytest
from lora_plan import (
    ALL_LINEAR,
    ATTN_ONLY,
    GIB,
    MODELS,
    adapter_params,
    kv_bytes_per_token,
    main,
    packed_modules,
    plan,
    slot_elems_per_rank,
)

LLAMA8 = MODELS["llama-3.1-8b"]
LLAMA70 = MODELS["llama-3.1-70b"]


@pytest.mark.parametrize(
    "name,published_b",
    [
        ("llama-3.1-8b", 8.03),
        ("mistral-7b-v0.3", 7.25),
        ("qwen2.5-7b", 7.62),
        ("llama-3.1-70b", 70.6),
    ],
)
def test_param_counts_match_published_sizes(name, published_b):
    assert MODELS[name].param_count() / 1e9 == pytest.approx(published_b, rel=0.005)


def test_adapter_params_match_peft_count():
    # PEFT prints "trainable params: 41,943,040" for Llama-3-8B, r=16, all linear layers.
    assert adapter_params(LLAMA8, 16, ALL_LINEAR) == 41_943_040
    # attention only: r * (4096+4096 + 4096+1024 + 4096+1024 + 4096+4096) * 32
    assert adapter_params(LLAMA8, 16, ATTN_ONLY) == 16 * 26624 * 32
    assert adapter_params(LLAMA8, 64, ALL_LINEAR) == 4 * 41_943_040


def test_unknown_target_rejected():
    with pytest.raises(ValueError):
        adapter_params(LLAMA8, 16, ("lm_head",))
    with pytest.raises(ValueError):
        packed_modules(())


@pytest.mark.parametrize("model", list(MODELS.values()), ids=lambda m: m.name)
def test_tp1_slot_equals_adapter_at_max_rank(model):
    # Packing qkv / gate_up keeps one A per slice, so at tp=1 a slot is exactly a
    # max-rank all-linear adapter.
    for r in (8, 16, 64):
        assert slot_elems_per_rank(model, r) == adapter_params(model, r, ALL_LINEAR)


def test_target_filter_allocates_whole_packed_module():
    # Targeting only q_proj still allocates the packed qkv_proj (all three slices).
    assert packed_modules(("q_proj",)) == {"qkv_proj"}
    qkv = adapter_params(LLAMA8, 16, ("q_proj", "k_proj", "v_proj"))
    assert slot_elems_per_rank(LLAMA8, 16, target_modules=("q_proj",)) == qkv
    attn = slot_elems_per_rank(LLAMA8, 16, target_modules=ATTN_ONLY)
    assert attn == adapter_params(LLAMA8, 16, ATTN_ONLY)
    assert attn < slot_elems_per_rank(LLAMA8, 16) / 3


def test_tp2_slot_hand_computed():
    # Per layer, r=16, tp=2 (Llama-3.1-8B):
    # qkv  (col): A 3*16*4096 = 196608, B 16*(2048+512+512) = 49152
    # o    (row): A 16*2048   = 32768,  B 4096*16           = 65536
    # g/u  (col): A 2*16*4096 = 131072, B 16*(7168+7168)    = 229376
    # down (row): A 16*7168   = 114688, B 4096*16           = 65536
    per_layer = 196608 + 49152 + 32768 + 65536 + 131072 + 229376 + 114688 + 65536
    assert per_layer == 884736
    assert slot_elems_per_rank(LLAMA8, 16, tp=2) == per_layer * 32


@pytest.mark.parametrize("tp", [2, 4, 8])
def test_sum_over_ranks_identity(tp):
    """Sum over ranks = tp1 total + (tp-1) copies of each replicated factor."""
    m, r = LLAMA8, 16
    one = slot_elems_per_rank(m, r, 1)
    # fully sharded: nothing replicated, ranks partition the slot exactly
    assert tp * slot_elems_per_rank(m, r, tp, fully_sharded=True) == one
    # default: column A (qkv, gate_up) and row B (o, down) are replicated
    replicated = m.layers * r * (3 * m.hidden + 2 * m.hidden + m.hidden + m.hidden)
    assert tp * slot_elems_per_rank(m, r, tp) == one + (tp - 1) * replicated


def test_tp_overhead_vs_ideal_grows_with_tp():
    ratios = [
        slot_elems_per_rank(LLAMA70, 16, tp) / (slot_elems_per_rank(LLAMA70, 16) / tp)
        for tp in (1, 2, 4, 8)
    ]
    assert ratios[0] == 1
    assert ratios == sorted(ratios) and ratios[-1] > 3


def test_kv_heads_replicated_beyond_kv_heads():
    assert kv_bytes_per_token(LLAMA8) == 131072  # 2*32*8*128*2 = 128 KiB
    assert kv_bytes_per_token(LLAMA8, tp=8) == 131072 // 8
    assert kv_bytes_per_token(LLAMA8, tp=16) == kv_bytes_per_token(LLAMA8, tp=8)
    # LoRA B for k/v at tp=16: one 128-wide head per rank, not 1024/16 = 64
    s16 = slot_elems_per_rank(LLAMA8, 16, tp=16, target_modules=("k_proj",))
    q = math.ceil(32 / 16) * 128
    assert s16 == 32 * (3 * 16 * 4096 + 16 * (q + 128 + 128))


def test_plan_accounting():
    base = plan(LLAMA8, 80, 0, 16)
    assert base.slot_gib == 0 and base.kv_lost_pct == 0
    p = plan(LLAMA8, 80, 22, 16)
    assert p.slot_gib == pytest.approx(22 * 41_943_040 * 2 / GIB)
    expect = int(
        (80 * GIB * 0.9 - LLAMA8.param_count() * 2 - 1.5 * GIB - 22 * 41_943_040 * 2) // 131072
    )
    assert p.kv_tokens == expect
    assert p.max_seqs == expect // 4096
    # slots are linear in max_loras and in max_rank
    assert plan(LLAMA8, 80, 22, 64).slot_gib == pytest.approx(4 * p.slot_gib)
    assert plan(LLAMA8, 80, 44, 16).slot_gib == pytest.approx(2 * p.slot_gib)


def test_plan_monotone_and_fully_sharded_helps():
    prev = None
    for n in (1, 4, 8, 16, 32):
        p = plan(LLAMA70, 80, n, 64, tp=4)
        assert prev is None or p.kv_tokens < prev
        prev = p.kv_tokens
    a = plan(LLAMA70, 80, 22, 64, tp=4)
    b = plan(LLAMA70, 80, 22, 64, tp=4, fully_sharded=True)
    assert b.kv_tokens > a.kv_tokens and b.slot_gib < a.slot_gib / 2


def test_plan_validation():
    with pytest.raises(ValueError):
        plan(LLAMA8, 80, 4, 24)  # not a vLLM --max-lora-rank choice
    with pytest.raises(ValueError):
        plan(LLAMA8, 80, -1, 16)
    assert plan(LLAMA8, 16, 4, 16).kv_tokens == 0  # does not fit: clamp, no negatives


def test_cli_runs(capsys):
    main(["sweep", "--loras", "1", "22", "--ranks", "16"])
    main(["tp", "--model", "llama-3.1-70b", "--ranks", "16"])
    main(["adapter", "--ranks", "16"])
    out = capsys.readouterr().out
    assert "41,943,040" in out and "2.06" in out
