import math

import pytest
from tokencost import (
    GPUS,
    MODELS,
    Efficiency,
    Prices,
    Replica,
    Workload,
    api_cost_per_m_blended,
    breakeven_utilization,
    diurnal_profile,
    main,
    operating_point,
    plan_fleet,
    replica_hourly,
    token_cost,
)

L8, L70 = MODELS["llama-3.1-8b"], MODELS["llama-3.1-70b"]
H100 = GPUS["h100-sxm"]
CHAT = Workload(500, 250)


# ---------------------------------------------------------------- specs


def test_kv_bytes_per_token_llama31():
    # 2 (K,V) * layers * 8 KV heads * 128 head_dim * 2 bytes
    assert L8.kv_bytes_per_token == 131072  # 128 KiB
    assert L70.kv_bytes_per_token == 327680  # 320 KiB


def test_70b_needs_more_than_two_h100_with_conservative_accounting():
    # 141.2 GB of BF16 weights vs 2 * (80 * 0.9 - 2) = 140 GB usable: TP2 has no KV room.
    assert not Replica(L70, H100, 1).fits()
    assert not Replica(L70, H100, 2).fits()
    assert Replica(L70, H100, 4).fits()
    loose = Efficiency(gpu_mem_util=0.95)
    assert 0 < Replica(L70, H100, 2, loose).kv_capacity_bytes() < 10e9
    assert operating_point(Replica(L70, H100, 1), CHAT, 1.0) is None


def test_workload_validation_and_derived_values():
    with pytest.raises(ValueError):
        Workload(10, 0)
    w = Workload(400, 100)
    assert w.prefill_per_output == 4
    assert w.mean_context == 450


# ---------------------------------------------------------------- step model


def test_batch1_decode_only_is_weight_bandwidth_bound():
    rep = Replica(L8, H100)
    w = Workload(0, 1)  # no prefill, negligible KV
    eff = Efficiency()
    expected = eff.overhead_s + L8.weight_bytes / (H100.hbm_tbps * 1e12 * eff.mbu)
    assert rep.step_time(1, w) == pytest.approx(expected, rel=1e-3)
    tc, tm = rep.roofline(1, w)
    assert tm > 50 * tc


def test_step_time_strictly_increasing_in_batch():
    rep = Replica(L8, H100)
    times = [rep.step_time(b, CHAT) for b in (1, 2, 8, 64, 256, 512)]
    assert all(a < b for a, b in zip(times, times[1:], strict=False))


def test_prefill_heavy_mix_turns_compute_bound_at_smaller_batch():
    rep = Replica(L8, H100)

    def crossover(w: Workload) -> int:
        return next(b for b in range(1, 4096) if rep.roofline(b, w)[0] >= rep.roofline(b, w)[1])

    assert crossover(Workload(4000, 300)) < crossover(CHAT) < crossover(Workload(0, 1))


def test_tensor_parallel_divides_per_gpu_work_and_pays_efficiency():
    r2, r4 = Replica(L70, H100, 2), Replica(L70, H100, 4)
    tc2, tm2 = r2.roofline(16, CHAT)
    tc4, tm4 = r4.roofline(16, CHAT)
    assert tc4 == pytest.approx(tc2 / 2)
    assert tm4 == pytest.approx(tm2 / 2)
    eff = Efficiency()
    assert r4.step_time(16, CHAT) == pytest.approx(
        eff.overhead_s + max(tc4, tm4) / eff.tp_efficiency
    )


# ---------------------------------------------------------------- operating point


def test_operating_point_is_the_largest_batch_meeting_slo():
    rep, slo = Replica(L8, H100), 0.030
    op = operating_point(rep, CHAT, slo)
    assert op is not None and op.limit == "slo"
    assert rep.step_time(op.batch, CHAT) <= slo < rep.step_time(op.batch + 1, CHAT)
    assert op.output_tps == pytest.approx(op.batch / op.step_s)
    assert op.input_tps == pytest.approx(2 * op.output_tps)  # r = 500/250


def test_infeasible_when_batch1_misses_slo():
    rep = Replica(L70, H100, 4)
    t1 = rep.step_time(1, CHAT)
    assert operating_point(rep, CHAT, t1 * 0.99) is None
    assert operating_point(rep, CHAT, t1 * 1.01).batch >= 1


def test_kv_limit_binds_for_long_context():
    rep = Replica(L8, H100)
    w = Workload(30000, 1000)
    op = operating_point(rep, w, 10.0)
    assert op.limit == "kv"
    assert op.batch == rep.kv_batch_limit(w)
    used = op.batch * w.mean_context * L8.kv_bytes_per_token
    assert used <= rep.kv_capacity_bytes() < used + w.mean_context * L8.kv_bytes_per_token


def test_batch_cap_limit():
    op = operating_point(Replica(L8, H100), Workload(10, 500), 10.0, max_batch=8)
    assert op.batch == 8 and op.limit == "batch-cap"


def test_looser_slo_never_reduces_throughput():
    rep = Replica(L8, H100)
    w = Workload(200, 1500)
    tps = [operating_point(rep, w, s / 1e3).output_tps for s in (15, 20, 30, 50, 80)]
    assert all(a <= b + 1e-9 for a, b in zip(tps, tps[1:], strict=False))


def test_compute_bound_throughput_plateaus_near_mfu_ceiling():
    # Once compute-bound, tokens/s ~= peak * MFU / (2N) and a looser SLO buys ~nothing.
    rep = Replica(L8, H100)
    op = operating_point(rep, CHAT, 0.050)
    assert op.regime == "compute"
    ceiling = H100.bf16_tflops * 1e12 * Efficiency().mfu / (2 * L8.n_params)
    assert 0.85 * ceiling < op.total_tps < ceiling


def test_h200_bandwidth_does_not_help_a_compute_bound_mix():
    w = Workload(4000, 300)
    a = operating_point(Replica(L8, H100), w, 0.05)
    b = operating_point(Replica(L8, GPUS["h200"]), w, 0.05)
    assert a.regime == b.regime == "compute"
    assert b.output_tps == pytest.approx(a.output_tps, rel=0.02)


def test_h200_bandwidth_helps_a_memory_bound_mix():
    w = Workload(200, 1500)
    a = operating_point(Replica(L8, H100), w, 0.015)
    b = operating_point(Replica(L8, GPUS["h200"]), w, 0.015)
    assert a.regime == "memory"
    assert b.output_tps > 1.2 * a.output_tps


# ---------------------------------------------------------------- cost


def test_token_cost_arithmetic():
    rep = Replica(L8, H100)
    op = operating_point(rep, CHAT, 0.05)
    prices = Prices(gpu_hourly=3.0, overhead_frac=0.1)
    assert replica_hourly(rep, prices) == pytest.approx(3.3)
    c = token_cost(rep, op, CHAT, prices)
    assert c.per_m_blended == pytest.approx(3.3 / 3600 / op.total_tps * 1e6)
    assert c.per_m_output == pytest.approx(3 * c.per_m_blended)  # 1/3 of tokens are output
    req_s = op.output_tps / 250
    assert c.per_1k_requests == pytest.approx(3.3 / 3600 / req_s * 1e3)


def test_cost_scales_inversely_with_utilization():
    rep = Replica(L8, H100)
    op = operating_point(rep, CHAT, 0.05)
    full = token_cost(rep, op, CHAT, Prices(2.5)).per_m_blended
    quarter = token_cost(rep, op, CHAT, Prices(2.5), 0.25).per_m_blended
    assert quarter == pytest.approx(4 * full)
    with pytest.raises(ValueError):
        token_cost(rep, op, CHAT, Prices(2.5), 0)


def test_api_blended_price_and_breakeven():
    assert api_cost_per_m_blended(Workload(750, 250), 1.0, 3.0) == pytest.approx(1.5)
    rep = Replica(L8, H100)
    op = operating_point(rep, CHAT, 0.05)
    prices = Prices(2.5, 0.15)
    full = token_cost(rep, op, CHAT, prices).per_m_blended
    api = api_cost_per_m_blended(CHAT, 0.2, 0.6)
    u = breakeven_utilization(full, api)
    assert token_cost(rep, op, CHAT, prices, u).per_m_blended == pytest.approx(api)


# ---------------------------------------------------------------- fleet


def test_diurnal_profile_shape():
    rates = diurnal_profile(100, 0.2, peak_hour=14)
    assert len(rates) == 24
    assert max(rates) == pytest.approx(100) and rates[14] == pytest.approx(100)
    assert min(rates) == pytest.approx(20) and rates[2] == pytest.approx(20)
    assert sum(rates) / 24 == pytest.approx(60)
    with pytest.raises(ValueError):
        diurnal_profile(10, 1.5)


def test_static_fleet_utilization_is_mean_over_provisioned_peak():
    rates = diurnal_profile(100, 0.2)
    f = plan_fleet(rates, capacity_rps=10, policy="static", headroom=0.2)
    assert f.replicas == [12] * 24  # ceil(100 * 1.2 / 10)
    assert f.utilization == pytest.approx(60 / 120)


def test_autoscale_beats_static_and_floor_costs_hours():
    rates = diurnal_profile(100, 0.1)
    static = plan_fleet(rates, 10, "static")
    auto = plan_fleet(rates, 10, "autoscale", min_replicas=1)
    floored = plan_fleet(rates, 10, "autoscale", min_replicas=6)
    assert auto.replica_hours < floored.replica_hours < static.replica_hours
    assert auto.utilization > floored.utilization > static.utilization
    # headroom caps achievable utilization at 1 / (1 + headroom)
    assert auto.utilization <= 1 / 1.2 + 1e-9
    for r, n in zip(rates, auto.replicas, strict=True):
        assert n * 10 >= r * 1.2 - 1e-9


def test_exact_capacity_multiple_does_not_round_up():
    f = plan_fleet([10.0], capacity_rps=4.0, policy="autoscale", headroom=0.2)
    assert f.replicas == [3]  # 12 / 4 exactly, float noise must not make it 4


def test_plan_fleet_rejects_bad_input():
    with pytest.raises(ValueError):
        plan_fleet([1.0], 0)
    with pytest.raises(ValueError):
        plan_fleet([1.0], 1, policy="yolo")


# ---------------------------------------------------------------- CLI


@pytest.mark.parametrize("cmd", ["point", "gpus", "slo", "mix", "fleet"])
def test_cli_runs(cmd, capsys):
    main([cmd])
    out = capsys.readouterr().out
    assert "llama-3.1-8b" in out
    assert "$" in out or "infeasible" in out or "out tok/s" in out


def test_cli_gpus_70b_marks_l4_infeasible(capsys):
    main(["gpus", "--model", "llama-3.1-70b"])
    out = capsys.readouterr().out
    assert any(line.startswith("l4") and "infeasible" in line for line in out.splitlines())


def test_cli_point_reports_breakeven(capsys):
    main(["point", "--util", "0.5"])
    out = capsys.readouterr().out
    m = [line for line in out.splitlines() if "break-even" in line]
    assert m and math.isfinite(float(m[0].split(":")[1].strip().rstrip("%")))
