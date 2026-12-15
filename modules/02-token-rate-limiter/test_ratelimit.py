import math

import pytest
from ratelimit import (
    FakeClock,
    TenantConfig,
    TenantLimiter,
    TokenBucket,
    jain_index,
    main,
    max_min_fair,
    simulate,
)


@pytest.fixture
def clock():
    return FakeClock()


# ----------------------------------------------------------------- TokenBucket


def test_bucket_starts_full_and_refills_linearly(clock):
    b = TokenBucket(rate=10, capacity=100, clock=clock)
    b.take(100)
    assert b.balance == 0
    clock.t = 3
    assert b.balance == pytest.approx(30)
    clock.t = 1000
    assert b.balance == 100  # capped at capacity


def test_retry_after_is_exact_deficit_over_rate(clock):
    b = TokenBucket(rate=10, capacity=100, clock=clock)
    b.take(95)
    assert b.retry_after(5) == 0
    assert b.retry_after(25) == pytest.approx(2.0)
    assert math.isinf(b.retry_after(101))  # larger than burst: never


def test_debt_delays_next_admission(clock):
    b = TokenBucket(rate=10, capacity=100, clock=clock)
    b.take(100)
    b.debit(50)  # request used 50 more than reserved
    assert b.balance == -50
    assert b.retry_after(10) == pytest.approx(6.0)


def test_refund_is_capped_at_capacity(clock):
    b = TokenBucket(rate=10, capacity=100, clock=clock)
    b.take(10)
    b.debit(-500)
    assert b.balance == 100


def test_set_rate_settles_at_old_rate_first(clock):
    b = TokenBucket(rate=10, capacity=100, clock=clock)
    b.take(100)
    clock.t = 2  # +20 at old rate
    b.set_rate(100, capacity=50)
    assert b.balance == pytest.approx(20)
    clock.t = 2.2
    assert b.balance == pytest.approx(40)
    clock.t = 10
    assert b.balance == 50


def test_bucket_rejects_bad_params():
    with pytest.raises(ValueError):
        TokenBucket(rate=-1, capacity=10)
    with pytest.raises(ValueError):
        TokenBucket(rate=1, capacity=0)


# ----------------------------------------------------------------- TenantLimiter


def make_limiter(clock, global_tpm=60_000, tpm=6_000, rpm=60):
    return TenantLimiter(
        global_tpm=global_tpm,
        tenants={
            "a": TenantConfig(tpm, rpm, burst_seconds=60),
            "b": TenantConfig(tpm, rpm, burst_seconds=60),
        },  # fmt: skip
        global_burst_seconds=60,
        clock=clock,
    )


def test_reserves_worst_case_and_refunds_on_settle(clock):
    lim = make_limiter(clock)
    d = lim.acquire("a", prompt_tokens=1000, max_tokens=2000)
    assert d.allowed
    assert lim._tpm["a"].balance == 3000
    assert lim.settle(d.reservation_id, actual_tokens=1200) == 1800
    assert lim._tpm["a"].balance == 4800
    assert lim._global.balance == 60_000 - 1200


def test_settle_above_reservation_creates_debt(clock):
    lim = make_limiter(clock)
    d = lim.acquire("a", 1000, 5000)
    assert lim.settle(d.reservation_id, 7000) == -1000
    assert lim._tpm["a"].balance == -1000
    denied = lim.acquire("a", 10, 0)
    assert not denied.allowed and denied.reason == "tenant_tpm"
    # 1010 tokens short at 100 tok/s
    assert denied.retry_after == pytest.approx(10.1)


def test_tenant_limit_isolated_from_other_tenants(clock):
    lim = make_limiter(clock)
    assert lim.acquire("a", 6000, 0).allowed
    assert not lim.acquire("a", 1, 0).allowed
    assert lim.acquire("b", 6000, 0).allowed


def test_global_limit_binds_across_tenants(clock):
    lim = make_limiter(clock, global_tpm=9_000)
    assert lim.acquire("a", 6000, 0).allowed
    d = lim.acquire("b", 6000, 0)
    assert not d.allowed and d.reason == "global_tpm"
    assert d.retry_after == pytest.approx(3000 / 150)


def test_reject_does_not_partially_charge(clock):
    lim = make_limiter(clock, global_tpm=9_000)
    lim.acquire("a", 6000, 0)
    before_rpm, before_tpm = lim._rpm["b"].balance, lim._tpm["b"].balance
    assert not lim.acquire("b", 6000, 0).allowed
    assert lim._rpm["b"].balance == before_rpm
    assert lim._tpm["b"].balance == before_tpm


def test_rpm_limit(clock):
    lim = make_limiter(clock, rpm=2)
    assert lim.acquire("a", 1, 0).allowed
    assert lim.acquire("a", 1, 0).allowed
    d = lim.acquire("a", 1, 0)
    assert not d.allowed and d.reason == "tenant_rpm"


def test_request_larger_than_burst_is_permanently_rejected(clock):
    lim = make_limiter(clock)
    d = lim.acquire("a", 5000, 4000)  # 9000 > 6000 tenant burst
    assert not d.allowed
    assert math.isinf(d.retry_after)
    assert d.reason == "tenant_tpm_exceeds_burst"


def test_unknown_tenant(clock):
    assert make_limiter(clock).acquire("zzz", 1, 1).reason == "unknown_tenant"


# ----------------------------------------------------------------- fairness


def test_max_min_fair_textbook_example():
    # capacity 10, demands 2, 2.6, 4, 5 -> 2, 2.6, 2.7, 2.7
    alloc = max_min_fair(10, {"a": 2, "b": 2.6, "c": 4, "d": 5})
    assert alloc == pytest.approx({"a": 2, "b": 2.6, "c": 2.7, "d": 2.7})


def test_max_min_fair_weighted():
    alloc = max_min_fair(600, {"x": 1000, "y": 1000}, {"x": 1, "y": 2})
    assert alloc == pytest.approx({"x": 200, "y": 400})


def test_max_min_fair_is_work_conserving_when_underloaded():
    alloc = max_min_fair(100, {"a": 10, "b": 20, "idle": 0})
    assert sum(alloc.values()) == pytest.approx(100)
    assert alloc["a"] >= 10 and alloc["b"] >= 20 and alloc["idle"] > 0


def test_max_min_fair_never_exceeds_capacity_when_overloaded():
    alloc = max_min_fair(100, {"a": 500, "b": 30, "c": 80})
    assert sum(alloc.values()) == pytest.approx(100)
    assert alloc["b"] == pytest.approx(30)
    assert alloc["a"] == pytest.approx(alloc["c"]) == pytest.approx(35)


def test_max_min_fair_rejects_non_positive_weight():
    with pytest.raises(ValueError):
        max_min_fair(10, {"a": 1}, {"a": 0})


def test_jain_index_bounds():
    assert jain_index([1, 1, 1, 1]) == pytest.approx(1.0)
    assert jain_index([1, 0, 0, 0]) == pytest.approx(0.25)
    assert jain_index([]) == 0.0


# ----------------------------------------------------------------- simulation


def test_fair_policy_protects_small_tenants_from_noisy_neighbour():
    g = simulate("global", seconds=200)
    f = simulate("fair", seconds=200)
    for t in ("chat-a", "chat-b"):
        assert f[t]["success_rate"] > g[t]["success_rate"]
        assert f[t]["success_rate"] > 0.8
    assert f["batch-job"]["tokens_per_s"] < g["batch-job"]["tokens_per_s"]


def test_simulation_is_deterministic():
    assert simulate("fair", seconds=50, seed=3) == simulate("fair", seconds=50, seed=3)


def test_simulation_rejects_unknown_policy():
    with pytest.raises(ValueError):
        simulate("lottery")


def test_cli_fair_share(capsys):
    main(["--global-tpm", "600000", "--fair-share", "a=1000000", "b=1000000:2"])
    out = capsys.readouterr().out
    assert "200,000 TPM" in out and "400,000 TPM" in out


def test_cli_simulate(capsys):
    main(["--seconds", "30"])
    out = capsys.readouterr().out
    assert "policy=global" in out and "policy=fair" in out
