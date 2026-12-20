import math

import pytest
from cbsim import (
    SLO,
    ChunkedPrefill,
    ContinuousBatching,
    CostModel,
    Engine,
    Request,
    StaticBatching,
    chunked_equilibrium_batch,
    main,
    make_workload,
    max_sustainable_rate,
    percentile,
    simulate,
)

COST = CostModel()
BIG_KV = COST.kv_capacity_tokens(40)


def fixed(n: int, prompt: int, output: int, gap: float = 0.0) -> list[Request]:
    return [Request(i, i * gap, prompt, output) for i in range(n)]


# ---------------------------------------------------------------- cost model


def test_llama31_8b_kv_bytes_per_token():
    # 2 (K,V) * 32 layers * 8 KV heads * 128 head_dim * 2 bytes = 128 KiB
    assert COST.kv_bytes_per_token == 131072


def test_batch1_decode_is_weight_bandwidth_bound():
    t = COST.step_time([], [0])
    expected = COST.overhead_s + COST.weight_bytes / (COST.mem_bw * COST.mbu)
    assert t == pytest.approx(expected, rel=1e-3)


def test_decode_batching_is_nearly_free_below_ridge():
    t1 = COST.step_time([], [0])
    t64 = COST.step_time([], [0] * 64)
    assert t64 < 1.1 * t1  # 64x the tokens for <10% more time
    assert 100 < COST.ridge_batch() < 300


def test_long_context_decode_is_kv_bound():
    tc, tm = COST.roofline([], [8192] * 64)
    assert tm > tc
    # KV read alone exceeds the weight read at 64 * 8k tokens
    assert 64 * 8193 * COST.kv_bytes_per_token > COST.weight_bytes


def test_large_prefill_is_compute_bound():
    tc, tm = COST.roofline([(0, 4096)], [])
    assert tc > tm


def test_step_time_monotone_and_empty():
    assert COST.step_time([], []) == 0.0
    times = [COST.step_time([], [512] * b) for b in (1, 2, 8, 64, 256, 1024)]
    assert times == sorted(times)
    assert COST.step_time([(0, 1024)], []) > COST.step_time([(0, 512)], [])


def test_chunked_prefill_costs_at_least_one_shot_prefill():
    whole = COST.step_time([(0, 2048)], []) - COST.overhead_s
    chunks = sum(COST.step_time([(c, 512)], []) - COST.overhead_s for c in range(0, 2048, 512))
    # same FLOPs (attention sums match exactly), but the KV prefix is re-read each chunk
    assert chunks >= whole * 0.999


# ---------------------------------------------------------------- workload


def test_workload_deterministic_and_bounded():
    a = make_workload(200, 5, seed=3)
    b = make_workload(200, 5, seed=3)
    assert [(r.arrival, r.prompt_len, r.output_len) for r in a] == [
        (r.arrival, r.prompt_len, r.output_len) for r in b
    ]
    assert all(16 <= r.prompt_len <= 4096 and 1 <= r.output_len <= 1024 for r in a)
    assert all(x.arrival <= y.arrival for x, y in zip(a, a[1:], strict=False))
    assert all(r.arrival == 0 for r in make_workload(10, 0))


def test_poisson_rate_roughly_right():
    reqs = make_workload(4000, 10, seed=1)
    assert reqs[-1].arrival == pytest.approx(400, rel=0.06)


def test_request_validation():
    with pytest.raises(ValueError):
        Request(0, 0, 0, 5)


# ---------------------------------------------------------------- engine invariants


@pytest.mark.parametrize(
    "policy",
    [StaticBatching(16), ContinuousBatching(64), ChunkedPrefill(64, 256)],
    ids=lambda p: p.name,
)
def test_every_request_finishes_with_exact_token_count(policy):
    reqs = make_workload(150, 8, seed=2)
    res = simulate(reqs, policy)
    assert len(res.requests) == 150
    for r in res.requests:
        assert r.generated == r.output_len
        assert r.arrival <= r.first_token <= r.finish
        assert r.blocks == 0
    # one emitted token per decode slot plus one per completed prefill
    decode_tokens = sum(s.decode_seqs for s in res.steps)
    prefill_tokens = sum(s.prefill_tokens for s in res.steps)
    assert decode_tokens + 150 == res.output_tokens
    assert prefill_tokens == sum(r.prompt_len for r in reqs)  # no preemption here


def test_single_request_timing_is_analytic():
    r = [Request(0, 0.0, 512, 10)]
    res = simulate(r, ContinuousBatching())
    out = res.requests[0]
    t_prefill = COST.step_time([(0, 512)], [])
    assert out.ttft == pytest.approx(t_prefill)
    decode = [COST.step_time([], [512 + i]) for i in range(9)]
    assert out.finish == pytest.approx(t_prefill + sum(decode))
    assert out.tpot == pytest.approx(sum(decode) / 9)


def test_one_token_output_finishes_at_prefill():
    res = simulate([Request(0, 0, 100, 1)], ChunkedPrefill(token_budget=64))
    r = res.requests[0]
    assert r.finish == r.first_token and r.tpot == 0.0
    assert [s.prefill_tokens for s in res.steps] == [64, 36]


def test_deterministic_results():
    reqs = make_workload(200, 12, seed=5)
    a = simulate(reqs, ChunkedPrefill()).summary(SLO())
    b = simulate(reqs, ChunkedPrefill()).summary(SLO())
    assert a == b


def test_simulate_does_not_mutate_input():
    reqs = make_workload(20, 5)
    simulate(reqs, ContinuousBatching())
    assert all(r.generated == 0 and r.finish is None for r in reqs)


def test_request_larger_than_cache_rejected():
    with pytest.raises(ValueError):
        simulate([Request(0, 0, 900, 200)], ContinuousBatching(), kv_capacity_tokens=1024)


# ---------------------------------------------------------------- policy behaviour


def test_static_equals_continuous_when_lengths_identical():
    # The win from continuous batching comes from output-length variance.
    reqs = fixed(64, 256, 64)
    s = simulate(reqs, StaticBatching(batch_size=32, max_wait_s=0))
    c = simulate(reqs, ContinuousBatching(max_num_seqs=32))
    assert s.makespan == pytest.approx(c.makespan)


def test_static_never_admits_mid_batch():
    reqs = make_workload(100, 50, seed=4)
    res = simulate(reqs, StaticBatching(batch_size=8, max_wait_s=0.01))
    prefill_steps = [s for s in res.steps if s.prefill_tokens]
    assert all(s.decode_seqs == 0 for s in prefill_steps)
    # between two prefill steps the decode batch only shrinks (empty slots stay empty)
    for prev, cur in zip(res.steps, res.steps[1:], strict=False):
        if cur.decode_seqs and prev.decode_seqs:
            assert cur.decode_seqs <= prev.decode_seqs


def test_static_waits_for_timeout_then_runs_partial_batch():
    reqs = [Request(0, 0.0, 64, 4)]
    res = simulate(reqs, StaticBatching(batch_size=8, max_wait_s=0.2))
    assert res.requests[0].ttft == pytest.approx(0.2 + COST.step_time([(0, 64)], []))


def test_static_timeout_float_edge_does_not_hang():
    # arrival + wait - arrival != wait in floating point for these values
    a, w = 0.1 + 0.2, 0.05
    assert (a + w) - a < w
    res = simulate([Request(0, a, 32, 2)], StaticBatching(batch_size=4, max_wait_s=w))
    assert res.requests[0].finish is not None


def test_continuous_beats_static_with_varied_lengths():
    reqs = make_workload(400, 0, seed=7)
    s = simulate(reqs, StaticBatching(batch_size=32, max_wait_s=0))
    c = simulate(reqs, ContinuousBatching(max_num_seqs=32))
    assert c.throughput > 1.5 * s.throughput
    assert c.mean_decode_batch() > 2 * s.mean_decode_batch()


def test_continuous_prefill_step_stalls_decodes():
    # A long prompt arriving mid-generation stalls the running decode for a full prefill.
    reqs = [Request(0, 0.0, 128, 50), Request(1, 0.05, 4096, 2)]
    res = simulate(reqs, ContinuousBatching())
    stall = COST.step_time([(0, 4096)], [])
    # the gap is the prefill step plus the decode step that follows it
    assert stall < res.requests[0].max_itl < stall + 2 * COST.step_time([], [256, 4096])
    res2 = simulate(reqs, ChunkedPrefill(token_budget=256))
    assert res2.requests[0].max_itl < stall / 5


def test_chunked_respects_token_budget_and_max_seqs():
    reqs = make_workload(300, 30, seed=8)
    res = simulate(reqs, ChunkedPrefill(max_num_seqs=40, token_budget=300))
    assert all(s.prefill_tokens + s.decode_seqs <= 300 for s in res.steps)
    assert max(s.decode_seqs for s in res.steps) <= 40


def test_continuous_respects_max_num_seqs():
    reqs = make_workload(300, 0, seed=8)
    res = simulate(reqs, ContinuousBatching(max_num_seqs=24))
    assert max(s.decode_seqs for s in res.steps) <= 24


def test_chunked_equilibrium_batch_matches_simulation():
    reqs = make_workload(1000, 0, seed=0)
    res = simulate(reqs, ChunkedPrefill(max_num_seqs=1024, token_budget=512))
    mp = sum(r.prompt_len for r in reqs) / len(reqs)
    mo = sum(r.output_len for r in reqs) / len(reqs)
    last = max(r.first_token for r in res.requests)
    mid = [s.decode_seqs for s in res.steps if 0.1 * last < s.start < 0.9 * last]
    assert sum(mid) / len(mid) == pytest.approx(chunked_equilibrium_batch(512, mp, mo), rel=0.05)


def test_chunked_holds_slo_at_higher_rate_than_continuous():
    reqs = make_workload(600, 30, seed=0)
    c = simulate(reqs, ContinuousBatching()).attainment(SLO())
    ch = simulate(reqs, ChunkedPrefill(token_budget=512)).attainment(SLO())
    assert ch > c + 0.2


# ---------------------------------------------------------------- KV pressure


@pytest.mark.parametrize(
    "policy", [ContinuousBatching(64), ChunkedPrefill(64, 256)], ids=lambda p: p.name
)
def test_kv_pressure_preempts_and_still_completes(policy):
    reqs = make_workload(80, 0, seed=9, prompt_median=256, output_median=256)
    cap = 8192
    eng = Engine(COST, cap, block_size=16)
    fresh = [Request(r.id, r.arrival, r.prompt_len, r.output_len) for r in reqs]
    res = eng.run(fresh, policy)
    assert res.preemptions > 0
    assert all(s.kv_blocks_used <= cap // 16 for s in res.steps)
    assert eng.free_blocks == eng.total_blocks
    assert all(r.generated == r.output_len for r in res.requests)
    # recompute: preempted sequences re-prefill prompt + generated tokens
    prefill_tokens = sum(s.prefill_tokens for s in res.steps)
    assert prefill_tokens > sum(r.prompt_len for r in reqs)


def test_preemption_victim_is_latest_arrival():
    eng = Engine(COST, 64, block_size=16)
    a, b = Request(0, 0.0, 20, 40), Request(1, 0.1, 20, 40)
    for r in (a, b):
        eng.running.append(r)
        assert eng.try_alloc(r, 32)
        r.computed, r.prefilling, r.generated = 32, False, 1
    # both need a 3rd block, only 0 free -> b is preempted, then a fits
    kept = eng.ensure_decode_capacity([a, b])
    assert kept == [a] and b in eng.waiting and b.preemptions == 1
    assert b.prefill_target == 21 and b.computed == 0 and b.blocks == 0


def test_block_rounding():
    eng = Engine(COST, 1024, block_size=16)
    r = Request(0, 0, 33, 1)
    assert eng.blocks_for(33) == 3 and eng.blocks_for(32) == 2
    assert eng.try_alloc(r, 33) and r.blocks == 3 and eng.free_blocks == 64 - 3


# ---------------------------------------------------------------- helpers + CLI


def test_percentile_interpolates():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 99) == 5
    assert percentile(list(range(101)), 99) == pytest.approx(99)
    with pytest.raises(ValueError):
        percentile([], 50)


def test_max_sustainable_rate_requires_all_lower_rates():
    assert max_sustainable_rate([1, 2, 3, 4], [1.0, 0.95, 0.5, 0.95]) == 2
    assert max_sustainable_rate([1, 2], [0.5, 1.0]) is None


def test_equilibrium_formula_edges():
    assert chunked_equilibrium_batch(512, 0, 100) == pytest.approx(512)
    assert chunked_equilibrium_batch(512, 100, 1) == 0
    assert math.isclose(chunked_equilibrium_batch(512, 706, 186), 512 * 185 / 891)


@pytest.mark.parametrize(
    "argv",
    [
        ["costs"],
        ["compare", "--n", "60", "--rate", "10"],
        ["sweep", "--n", "60", "--rates", "5,10"],
        ["batch", "--n", "60"],
        ["chunk", "--n", "60"],
    ],
)
def test_cli_smoke(argv, capsys):
    assert main(argv) == 0
    assert capsys.readouterr().out.strip()
