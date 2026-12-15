#!/usr/bin/env python3
"""Token-aware, per-tenant rate limiting for an LLM gateway.

Three building blocks:

* ``TokenBucket``: a classic token bucket with an injectable clock, settable
  rate and a balance that may go negative (debt) when a request turns out to be
  more expensive than its reservation.
* ``TenantLimiter``: per-tenant tokens-per-minute (TPM) and requests-per-minute
  (RPM) buckets plus a global TPM bucket, with an atomic reserve -> settle
  protocol, because output tokens are unknown at admission time.
* ``max_min_fair``: weighted max-min fair (water-filling) allocation of a shared
  token budget across tenants, used to set per-tenant rates dynamically.

Run ``python ratelimit.py --simulate`` to compare a global-only limiter with a
fair-share limiter against a noisy-neighbour workload.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field

Clock = Callable[[], float]


class TokenBucket:
    """Token bucket: refills at ``rate`` units/s up to ``capacity``.

    ``balance`` may be negative after ``debit`` (debt); the bucket then has to
    refill past zero before it admits anything again, so the long-run rate is
    still honoured when cost estimates are too low.
    """

    def __init__(self, rate: float, capacity: float, clock: Clock = time.monotonic):
        if rate < 0 or capacity <= 0:
            raise ValueError("rate must be >= 0 and capacity > 0")
        self.rate = rate
        self.capacity = capacity
        self._clock = clock
        self._balance = capacity
        self._last = clock()

    def _refill(self) -> None:
        now = self._clock()
        elapsed = max(0.0, now - self._last)
        self._last = now
        self._balance = min(self.capacity, self._balance + elapsed * self.rate)

    @property
    def balance(self) -> float:
        self._refill()
        return self._balance

    def set_rate(self, rate: float, capacity: float | None = None) -> None:
        """Change rate (and capacity); refill at the old rate up to now first."""
        self._refill()
        self.rate = rate
        if capacity is not None:
            if capacity <= 0:
                raise ValueError("capacity must be > 0")
            self.capacity = capacity
            self._balance = min(self._balance, capacity)

    def retry_after(self, n: float) -> float:
        """Seconds until ``n`` units are available (inf if never)."""
        if n > self.capacity:
            return math.inf
        deficit = n - self.balance
        if deficit <= 0:
            return 0.0
        return math.inf if self.rate == 0 else deficit / self.rate

    def take(self, n: float) -> None:
        """Unconditionally remove ``n`` units (caller has already checked)."""
        self._refill()
        self._balance -= n

    def debit(self, n: float) -> None:
        """Adjust by ``n`` after the fact: positive = extra cost, negative = refund."""
        self._refill()
        self._balance = min(self.capacity, self._balance - n)


@dataclass(frozen=True)
class Decision:
    allowed: bool
    retry_after: float = 0.0
    reason: str = "ok"
    reservation_id: int | None = None


@dataclass
class _Reservation:
    tenant: str
    tokens: int


@dataclass
class TenantConfig:
    tpm: float
    rpm: float
    weight: float = 1.0
    burst_seconds: float = 60.0


@dataclass
class TenantLimiter:
    """Per-tenant TPM/RPM limits plus a shared global TPM budget.

    Admission charges ``prompt_tokens + max_tokens`` up front (the worst case),
    and ``settle`` refunds or debits the difference once the real usage is known.
    """

    global_tpm: float
    tenants: dict[str, TenantConfig]
    global_burst_seconds: float = 60.0
    clock: Clock = time.monotonic
    _tpm: dict[str, TokenBucket] = field(init=False, default_factory=dict)
    _rpm: dict[str, TokenBucket] = field(init=False, default_factory=dict)
    _global: TokenBucket = field(init=False)
    _reservations: dict[int, _Reservation] = field(init=False, default_factory=dict)
    _next_id: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        g = self.global_tpm / 60
        self._global = TokenBucket(g, g * self.global_burst_seconds, self.clock)
        for name, cfg in self.tenants.items():
            self._add_buckets(name, cfg)

    def _add_buckets(self, name: str, cfg: TenantConfig) -> None:
        t, r = cfg.tpm / 60, cfg.rpm / 60
        self._tpm[name] = TokenBucket(t, t * cfg.burst_seconds, self.clock)
        # RPM bucket holds at least one request so a low RPM is still usable.
        self._rpm[name] = TokenBucket(r, max(1.0, r * cfg.burst_seconds), self.clock)

    def set_tenant_tpm(self, name: str, tpm: float) -> None:
        cfg = self.tenants[name]
        cfg.tpm = tpm
        rate = tpm / 60
        self._tpm[name].set_rate(rate, max(rate * cfg.burst_seconds, 1.0))

    def acquire(self, tenant: str, prompt_tokens: int, max_tokens: int) -> Decision:
        if tenant not in self.tenants:
            return Decision(False, math.inf, "unknown_tenant")
        cost = prompt_tokens + max_tokens
        checks = (
            (self._rpm[tenant], 1, "tenant_rpm"),
            (self._tpm[tenant], cost, "tenant_tpm"),
            (self._global, cost, "global_tpm"),
        )
        # Check every bucket before charging any: no partial charges on reject.
        worst, reason = 0.0, "ok"
        for bucket, n, name in checks:
            wait = bucket.retry_after(n)
            if wait > worst:
                worst, reason = wait, name
        if worst > 0:
            if math.isinf(worst):
                reason = f"{reason}_exceeds_burst"  # can never succeed; do not retry
            return Decision(False, worst, reason)
        for bucket, n, _ in checks:
            bucket.take(n)
        self._next_id += 1
        self._reservations[self._next_id] = _Reservation(tenant, cost)
        return Decision(True, 0.0, "ok", self._next_id)

    def settle(self, reservation_id: int, actual_tokens: int) -> int:
        """Reconcile a reservation with real usage. Returns tokens refunded (<0 = debited)."""
        res = self._reservations.pop(reservation_id)
        delta = actual_tokens - res.tokens
        self._tpm[res.tenant].debit(delta)
        self._global.debit(delta)
        return -delta


def max_min_fair(
    capacity: float, demands: dict[str, float], weights: dict[str, float] | None = None
) -> dict[str, float]:
    """Weighted max-min fair allocation (water-filling), work-conserving.

    Tenants demanding less than their weighted share get their full demand; the
    surplus is re-split among the rest by weight. If total demand is below
    capacity, the leftover is spread by weight so idle tenants can still burst.
    """
    weights = weights or {}
    w = {k: weights.get(k, 1.0) for k in demands}
    if any(v <= 0 for v in w.values()):
        raise ValueError("weights must be > 0")
    alloc = dict.fromkeys(demands, 0.0)
    active = {k for k, d in demands.items() if d > 0}
    remaining = capacity
    while active and remaining > 1e-9:
        wsum = sum(w[k] for k in active)
        level = remaining / wsum  # capacity per unit weight this round
        satisfied = {k for k in active if demands[k] - alloc[k] <= level * w[k]}
        if not satisfied:
            for k in active:
                alloc[k] += level * w[k]
            remaining = 0.0
            break
        for k in satisfied:
            remaining -= demands[k] - alloc[k]
            alloc[k] = demands[k]
        active -= satisfied
    if remaining > 1e-9 and alloc:
        wsum = sum(w.values())
        for k in alloc:
            alloc[k] += remaining * w[k] / wsum
    return alloc


def jain_index(xs: list[float]) -> float:
    """Jain's fairness index: 1.0 = perfectly fair, 1/n = one tenant gets everything."""
    if not xs or not any(xs):
        return 0.0
    return sum(xs) ** 2 / (len(xs) * sum(x * x for x in xs))


# --------------------------------------------------------------------------- simulation


@dataclass(frozen=True)
class Workload:
    name: str
    req_per_s: float
    prompt_tokens: int
    max_tokens: int
    actual_output: int


DEFAULT_WORKLOAD = (
    Workload("batch-job", 20.0, 1500, 500, 300),
    Workload("chat-a", 2.0, 600, 400, 250),
    Workload("chat-b", 1.0, 1000, 500, 400),
)


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def simulate(
    policy: str,
    global_tpm: float = 600_000,
    seconds: int = 300,
    seed: int = 7,
    workload: tuple[Workload, ...] = DEFAULT_WORKLOAD,
    ewma_alpha: float = 0.3,
) -> dict[str, dict[str, float]]:
    """Discrete-time simulation (1 s ticks, Poisson arrivals in random order).

    policy="global": only the shared TPM bucket (tenant limits set to infinity).
    policy="fair":   per-tenant TPM recomputed every second as the max-min fair
                     share of global capacity over an EWMA of *offered* demand.
    """
    if policy not in ("global", "fair"):
        raise ValueError(policy)
    rng = random.Random(seed)
    clock = FakeClock()
    unlimited = 1e12
    tenants = {
        w.name: TenantConfig(tpm=unlimited, rpm=unlimited, burst_seconds=5) for w in workload
    }
    lim = TenantLimiter(global_tpm, tenants, global_burst_seconds=5, clock=clock)
    ewma = {w.name: 0.0 for w in workload}
    stats = {w.name: {"offered": 0, "admitted": 0, "tokens": 0, "offered_tokens": 0}
             for w in workload}  # fmt: skip

    for tick in range(seconds):
        clock.t = float(tick)
        if policy == "fair":
            share = max_min_fair(global_tpm / 60, ewma)
            for name, tps in share.items():
                lim.set_tenant_tpm(name, tps * 60)
        arrivals = [w for w in workload for _ in range(_poisson(rng, w.req_per_s))]
        rng.shuffle(arrivals)
        offered = dict.fromkeys(ewma, 0.0)
        for i, w in enumerate(arrivals):
            clock.t = tick + i / max(1, len(arrivals))
            cost = w.prompt_tokens + w.max_tokens
            offered[w.name] += cost
            s = stats[w.name]
            s["offered"] += 1
            s["offered_tokens"] += cost
            d = lim.acquire(w.name, w.prompt_tokens, w.max_tokens)
            if d.allowed:
                used = w.prompt_tokens + w.actual_output
                lim.settle(d.reservation_id, used)
                s["admitted"] += 1
                s["tokens"] += used
        for name in ewma:
            ewma[name] = ewma_alpha * offered[name] + (1 - ewma_alpha) * ewma[name]

    out = {}
    for name, s in stats.items():
        out[name] = {
            "success_rate": s["admitted"] / s["offered"] if s["offered"] else 0.0,
            "tokens_per_s": s["tokens"] / seconds,
            "reserved_demand_per_s": s["offered_tokens"] / seconds,
        }
    return out


def _poisson(rng: random.Random, lam: float) -> int:
    # Knuth's algorithm; fine for the small lambdas used here.
    limit, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def _report(global_tpm: float, seconds: int, seed: int) -> None:
    print(f"global budget {global_tpm:,.0f} TPM ({global_tpm / 60:,.0f} tok/s), "
          f"{seconds}s simulated, seed={seed}")  # fmt: skip
    demand = {w.name: w.req_per_s * (w.prompt_tokens + w.max_tokens) for w in DEFAULT_WORKLOAD}
    fair = max_min_fair(global_tpm / 60, demand)
    for policy in ("global", "fair"):
        res = simulate(policy, global_tpm, seconds, seed)
        print(f"\npolicy={policy}")
        print(f"  {'tenant':<10} {'demand tok/s':>12} {'fair share':>10} "
              f"{'success':>8} {'used tok/s':>10}")  # fmt: skip
        norm = []
        for name, r in res.items():
            print(f"  {name:<10} {demand[name]:>12,.0f} {fair[name]:>10,.0f} "
                  f"{r['success_rate']:>8.1%} {r['tokens_per_s']:>10,.0f}")  # fmt: skip
            norm.append(min(1.0, r["success_rate"] * demand[name] / fair[name]))
        print(f"  Jain fairness (admitted reservation / fair share): {jain_index(norm):.3f}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--simulate", action="store_true", help="run the noisy-neighbour simulation")
    ap.add_argument("--global-tpm", type=float, default=600_000)
    ap.add_argument("--seconds", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--fair-share", nargs="+", metavar="TENANT=DEMAND[:WEIGHT]",
                    help="print the weighted max-min split of --global-tpm")  # fmt: skip
    a = ap.parse_args(argv)
    if a.fair_share:
        demands, weights = {}, {}
        for item in a.fair_share:
            name, spec = item.split("=", 1)
            d, _, wt = spec.partition(":")
            demands[name], weights[name] = float(d), float(wt or 1)
        for name, tpm in max_min_fair(a.global_tpm, demands, weights).items():
            print(f"{name:<12} demand {demands[name]:>12,.0f}  w={weights[name]:<4g} "
                  f"-> {tpm:>12,.0f} TPM")  # fmt: skip
        return
    _report(a.global_tpm, a.seconds, a.seed)


if __name__ == "__main__":
    main()
