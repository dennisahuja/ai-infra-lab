import itertools
import math
import random

import pytest
from lora_sched_sim import (
    Request,
    SimConfig,
    active_adapter_pmf,
    main,
    make_workload,
    pct,
    quantile_from_pmf,
    required_max_loras,
    simulate,
    size_report,
    zipf_weights,
)

FAST = dict(step_base_s=0.02, step_per_seq_s=0.0, disk_load_s=0.0, slot_load_s=0.0)


def req(rid, adapter, arrival, out):
    return Request(rid, adapter, arrival, out)


def test_zipf_weights():
    w = zipf_weights(64, 1.1)
    assert sum(w) == pytest.approx(1)
    assert all(a > b for a, b in itertools.pairwise(w))
    assert w[0] / w[1] == pytest.approx(2**1.1)


def test_workload_deterministic_and_calibrated():
    cfg = SimConfig(rate=5, duration_s=2000, seed=3)
    a, b = make_workload(cfg), make_workload(cfg)
    assert [(r.adapter, r.arrival, r.out_tokens) for r in a] == [
        (r.adapter, r.arrival, r.out_tokens) for r in b
    ]
    assert len(a) / 2000 == pytest.approx(5, rel=0.05)
    assert sum(r.out_tokens for r in a) / len(a) == pytest.approx(200, rel=0.05)
    assert min(r.out_tokens for r in a) >= 1


def test_config_validation():
    with pytest.raises(ValueError):
        simulate(SimConfig(max_loras=8, max_cpu_loras=4))  # vLLM: cpu >= gpu
    with pytest.raises(ValueError):
        simulate(SimConfig(policy="lifo"))


@pytest.mark.parametrize("policy", ["vllm", "aging"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_invariants(policy, seed):
    rng = random.Random(seed)
    L = rng.choice([1, 2, 4, 8])
    cfg = SimConfig(
        n_adapters=24, rate=rng.uniform(1, 6), duration_s=120, max_seqs=rng.choice([8, 32]),
        max_loras=L, max_cpu_loras=L + rng.choice([0, 4]), policy=policy, seed=seed,
    )  # fmt: skip
    res = simulate(cfg)
    assert res.max_active_adapters <= L
    assert max(res.active_time) <= L
    assert res.max_running <= cfg.max_seqs
    assert all(r.finished is not None for r in res.requests)  # drains, nothing lost
    assert all(r.arrival <= r.admitted < r.first_token <= r.finished for r in res.requests)
    assert res.tokens == sum(r.out_tokens for r in res.requests)
    # FCFS within one adapter
    by = {}
    for r in sorted(res.requests, key=lambda r: r.arrival):
        assert r.admitted >= by.get(r.adapter, -1)
        by[r.adapter] = r.admitted


def test_skip_semantics_match_vllm():
    # max_loras=1: A is running; B (other adapter) is skipped, the later A request is not.
    reqs = [req(0, 0, 0.0, 10), req(1, 1, 0.001, 5), req(2, 0, 0.002, 10)]
    simulate(SimConfig(max_loras=1, max_cpu_loras=1, **FAST), reqs)
    a1, b, a2 = reqs
    assert a2.admitted < b.admitted
    assert b.admitted >= max(a1.finished, a2.finished)


def _hot_and_cold():
    # Hot adapter: overlapping 50-token requests every 0.1 s for 30 s (always running).
    hot = [req(i, 0, 0.1 * i, 50) for i in range(300)]
    return hot + [req(999, 1, 0.5, 5)]


def test_vllm_starves_cold_adapter_until_hot_traffic_stops():
    reqs = _hot_and_cold()
    simulate(SimConfig(max_loras=1, max_cpu_loras=1, **FAST), reqs)
    cold = reqs[-1]
    last_hot = max(r.finished for r in reqs[:-1])
    assert cold.admitted - cold.arrival > 25
    assert cold.admitted >= last_hot


def test_aging_bounds_cold_wait():
    reqs = _hot_and_cold()
    simulate(SimConfig(max_loras=1, max_cpu_loras=1, policy="aging", age_s=1.0, **FAST), reqs)
    cold = reqs[-1]
    # waits age_s, then the victim drains (<= 50 steps * 20 ms) and the slot is handed over
    assert cold.admitted - cold.arrival < 1.0 + 50 * 0.02 + 0.1
    # the hot requests blocked during the drain resume right after
    assert all(r.finished is not None for r in reqs)


def test_adapter_load_stalls_whole_batch():
    cfg = SimConfig(max_loras=2, max_cpu_loras=2, step_base_s=0.02, step_per_seq_s=0.0,
                    disk_load_s=1.0, slot_load_s=0.1)  # fmt: skip
    reqs = [req(0, 0, 0.0, 100), req(1, 1, 0.5, 1)]
    res = simulate(cfg, reqs)
    a, b = reqs
    assert a.first_token == pytest.approx(1.12)  # cold load on the first step
    # B's cold load lands mid-decode and delays A's completion by the same 1.1 s
    assert a.finished == pytest.approx(1.12 + 99 * 0.02 + 1.1)
    assert b.first_token - b.admitted == pytest.approx(1.12)
    assert res.disk_loads == 2 and res.stall_s == pytest.approx(2.2)


def test_cpu_cache_equal_to_gpu_slots_makes_every_swap_a_disk_load():
    base = dict(n_adapters=32, rate=4, duration_s=200, max_loras=8, seed=1)
    tight = simulate(SimConfig(max_cpu_loras=8, **base))  # vLLM default
    roomy = simulate(SimConfig(max_cpu_loras=32, **base))
    assert tight.disk_loads == tight.slot_loads
    used = len({r.adapter for r in roomy.requests})
    assert roomy.disk_loads == used < roomy.slot_loads
    assert tight.stall_s > 3 * roomy.stall_s


def test_active_pmf_exact_against_bruteforce():
    w = zipf_weights(6, 1.2)
    rate, T = 2.0, 1.5
    pmf = active_adapter_pmf(rate, w, T)
    ps = [1 - math.exp(-rate * x * T) for x in w]
    brute = [0.0] * 7
    for bits in itertools.product((0, 1), repeat=6):
        pr = math.prod(p if b else 1 - p for p, b in zip(ps, bits, strict=True))
        brute[sum(bits)] += pr
    assert pmf == pytest.approx(brute, abs=1e-12)
    assert sum(k * v for k, v in enumerate(pmf)) == pytest.approx(sum(ps))


def test_quantiles():
    assert quantile_from_pmf([0.1, 0.2, 0.7], 0.3) == 1
    assert quantile_from_pmf({3: 1.0, 5: 3.0}, 0.25) == 3
    assert quantile_from_pmf({3: 1.0, 5: 3.0}, 0.26) == 5
    assert pct([1, 2, 3, 4], 50) == 2 and pct([1, 2, 3, 4], 99) == 4
    assert math.isnan(pct([], 50))
    assert required_max_loras(0.001, zipf_weights(10, 1), 1.0) == 1


def test_analytic_sizing_matches_simulation_and_holds_the_tail():
    s = size_report(SimConfig(rate=5.0, duration_s=600, seed=0))
    assert s["mean_analytic"] == pytest.approx(s["mean_sim"], rel=0.05)
    assert abs(s["q_analytic"] - s["q_sim"]) <= 1
    # at the analytic size the TTFT tail is that of an uncapped server ...
    assert s["at_p99"] < 2 * s["free_p99"]
    # ... at half of it, throughput barely moves but the tail explodes
    assert s["half_tok_s"] > 0.95 * s["free_tok_s"]
    assert s["half_p99"] > 20 * s["free_p99"]


def test_cli_runs(capsys):
    main(["sweep", "--duration", "60", "--loras", "4", "16"])
    main(["size", "--duration", "60", "--rates", "2"])
    out = capsys.readouterr().out
    assert "aging" in out and "uncapped" in out
