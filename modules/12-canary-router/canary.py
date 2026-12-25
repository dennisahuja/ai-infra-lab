#!/usr/bin/env python3
"""Canary and shadow routing between model versions with a sequential promote/rollback decision.

Pieces:
  * sticky, salted hash routing: a key's arm only changes in one direction as the weight grows
  * shadow sampling: mirror a capped, sticky fraction of idempotent requests to the candidate
  * a per-guard Wald SPRT on *bad events* (errors, SLO violations), conditioned on the traffic
    share, so it can be checked after every request without inflating false rollbacks
  * a progressive rollout controller (1% -> 5% -> 25% -> 50% -> 100%) built on those guards
  * experiments: peeking vs SPRT false-rollback rate, power and sample size, rollout blast radius

Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import random
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

# --------------------------------------------------------------------------------------
# Routing
# --------------------------------------------------------------------------------------


def bucket(key: str, salt: str) -> float:
    """Map (salt, key) to a uniform float in [0, 1) using SHA-256 (stable across processes)."""
    digest = hashlib.sha256(f"{salt}\x00{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


class StickyRouter:
    """Route by hashed key. A key is on the canary iff bucket(key) < weight.

    Because the threshold only moves up during a rollout, a user who saw the canary at 5%
    still sees it at 25%: nobody flips back and forth between versions mid-session.
    Use a fresh salt per experiment so the same users are not always the guinea pigs.
    """

    def __init__(self, salt: str, weight: float = 0.0):
        self.salt = salt
        self.weight = 0.0
        self.set_weight(weight)

    def set_weight(self, weight: float) -> None:
        if not 0.0 <= weight <= 1.0:
            raise ValueError("weight must be in [0, 1]")
        self.weight = weight

    def route(self, key: str) -> str:
        return "canary" if bucket(key, self.salt) < self.weight else "baseline"


class ShadowSampler:
    """Decide whether to mirror a request to the candidate (response is discarded).

    Only idempotent requests are mirrored: replaying a tool call that sends an email or
    charges a card doubles the side effect. ``fraction`` caps shadow cost (it duplicates
    GPU work). A separate salt keeps the shadow sample independent of the canary sample.
    """

    def __init__(self, fraction: float, salt: str):
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("fraction must be in [0, 1]")
        self.fraction = fraction
        self.salt = salt
        self.mirrored = 0
        self.skipped_side_effects = 0

    def should_mirror(self, key: str, idempotent: bool = True) -> bool:
        if not idempotent:
            self.skipped_side_effects += 1
            return False
        if bucket(key, self.salt) < self.fraction:
            self.mirrored += 1
            return True
        return False


def normalize_text(s: str) -> str:
    return " ".join(s.lower().split())


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion. Returns (0, 1) for n == 0."""
    if n == 0:
        return 0.0, 1.0
    if not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    lo = 0.0 if k == 0 else max(0.0, centre - half)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return lo, hi


@dataclass
class ShadowReport:
    """Agreement between baseline (served) and candidate (shadow) outputs."""

    n: int = 0
    agree: int = 0
    candidate_errors: int = 0

    def record(self, baseline: str, candidate: str | None) -> bool:
        """candidate=None means the shadow call failed. Returns True on agreement."""
        self.n += 1
        if candidate is None:
            self.candidate_errors += 1
            return False
        same = normalize_text(baseline) == normalize_text(candidate)
        self.agree += same
        return same

    def agreement(self) -> tuple[float, float, float]:
        lo, hi = wilson(self.agree, self.n)
        return (self.agree / self.n if self.n else 0.0), lo, hi


# --------------------------------------------------------------------------------------
# Sequential test on bad events
# --------------------------------------------------------------------------------------


def event_probs(share: float, ratio: float) -> tuple[float, float]:
    """P(a bad event came from the canary) under H0 (equal rates) and H1 (canary rate x ratio).

    With canary traffic share s and per-request bad rates r_c, r_b, a bad event comes from the
    canary with probability s*r_c / (s*r_c + (1-s)*r_b). The baseline rate cancels out, so the
    test needs no estimate of it: under H0 this is s, under H1 it is s*ratio/(s*ratio + 1 - s).
    """
    if not 0.0 < share < 1.0:
        raise ValueError("share must be in (0, 1)")
    if ratio <= 1.0:
        raise ValueError("ratio must be > 1")
    return share, share * ratio / (share * ratio + 1.0 - share)


def wald_bounds(alpha: float, beta: float) -> tuple[float, float]:
    """(upper A, lower B) log-likelihood-ratio thresholds of Wald's SPRT."""
    if not (0 < alpha < 1 and 0 < beta < 1 and alpha + beta < 1):
        raise ValueError("need 0 < alpha, beta and alpha + beta < 1")
    return math.log((1 - beta) / alpha), math.log(beta / (1 - alpha))


@dataclass
class Guard:
    """Wald SPRT for one bad-event type (e.g. 5xx errors, TTFT > SLO).

    H0: canary bad-event rate == baseline rate.  H1: canary rate == ratio x baseline rate.
    Each bad event contributes log(p1/p0) if it came from the canary, else
    log((1-p1)/(1-p0)), with p0/p1 from the traffic share at that moment.
    Upper crossing => FAIL (roll back); being at or below the lower bound => PASS.
    """

    name: str
    ratio: float = 2.0
    alpha: float = 0.05
    beta: float = 0.2
    llr: float = 0.0
    canary_events: int = 0
    baseline_events: int = 0
    failed: bool = False

    def __post_init__(self) -> None:
        self.upper, self.lower = wald_bounds(self.alpha, self.beta)
        if self.ratio <= 1.0:
            raise ValueError("ratio must be > 1")

    def observe(self, from_canary: bool, share: float) -> None:
        if self.failed:
            return
        p0, p1 = event_probs(share, self.ratio)
        if from_canary:
            self.canary_events += 1
            self.llr += math.log(p1 / p0)
        else:
            self.baseline_events += 1
            self.llr += math.log((1 - p1) / (1 - p0))
        if self.llr >= self.upper:
            self.failed = True

    @property
    def passing(self) -> bool:
        return not self.failed and self.llr <= self.lower


def expected_llr_per_event(p_true: float, p0: float, p1: float) -> float:
    return p_true * math.log(p1 / p0) + (1 - p_true) * math.log((1 - p1) / (1 - p0))


def wald_asn(share: float, ratio: float, alpha: float, beta: float, under_h1: bool) -> float:
    """Wald's approximate expected number of bad events until the SPRT decides (no overshoot)."""
    upper, lower = wald_bounds(alpha, beta)
    p0, p1 = event_probs(share, ratio)
    if under_h1:
        return (beta * lower + (1 - beta) * upper) / expected_llr_per_event(p1, p0, p1)
    return ((1 - alpha) * lower + alpha * upper) / expected_llr_per_event(p0, p0, p1)


def fixed_horizon_events(share: float, ratio: float, alpha: float, beta: float) -> float:
    """Bad events a one-sided fixed-sample binomial test needs for the same alpha and power."""
    p0, p1 = event_probs(share, ratio)
    nd = statistics.NormalDist()
    za, zb = nd.inv_cdf(1 - alpha), nd.inv_cdf(1 - beta)
    num = za * math.sqrt(p0 * (1 - p0)) + zb * math.sqrt(p1 * (1 - p1))
    return (num / (p1 - p0)) ** 2


def events_to_canary_requests(events: float, share: float, rate_c: float, rate_b: float) -> float:
    """Convert a count of bad events (both arms) into canary requests served meanwhile."""
    return events * share / (share * rate_c + (1 - share) * rate_b)


# --------------------------------------------------------------------------------------
# Progressive rollout controller
# --------------------------------------------------------------------------------------


@dataclass
class RolloutConfig:
    steps: tuple[float, ...] = (0.01, 0.05, 0.25, 0.50)
    guards: tuple[str, ...] = ("error", "slo_violation")
    ratio: float = 2.0
    alpha_total: float = 0.05  # false-rollback budget for the whole rollout (Bonferroni split)
    beta: float = 0.2  # per step: chance a ratio-x-worse canary passes one step
    min_canary_requests: int = 500  # dwell per step before a PASS is acted on
    max_canary_requests: int = 20_000  # truncation per step

    def __post_init__(self) -> None:
        if not self.steps or any(not 0 < w < 1 for w in self.steps):
            raise ValueError("steps must be in (0, 1); 100% is the promotion itself")
        if list(self.steps) != sorted(set(self.steps)):
            raise ValueError("steps must be strictly increasing")
        if not 0 < self.min_canary_requests <= self.max_canary_requests:
            raise ValueError("need 0 < min_canary_requests <= max_canary_requests")

    @property
    def alpha_per_test(self) -> float:
        return self.alpha_total / (len(self.steps) * len(self.guards))


@dataclass
class StepRecord:
    weight: float
    decision: str  # "pass" | "rollback"
    reason: str
    canary_requests: int
    baseline_requests: int
    events: dict[str, tuple[int, int]]  # guard -> (canary, baseline)


@dataclass
class CanaryRollout:
    cfg: RolloutConfig = field(default_factory=RolloutConfig)
    status: str = "running"  # running | promoted | rolled_back
    step: int = 0
    history: list[StepRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._reset_step()

    @property
    def weight(self) -> float:
        if self.status == "promoted":
            return 1.0
        if self.status == "rolled_back":
            return 0.0
        return self.cfg.steps[self.step]

    def _reset_step(self) -> None:
        self.n_canary = 0
        self.n_baseline = 0
        a = self.cfg.alpha_per_test
        self.guards = {g: Guard(g, self.cfg.ratio, a, self.cfg.beta) for g in self.cfg.guards}

    def _share(self) -> float:
        n = self.n_canary + self.n_baseline
        s = self.n_canary / n if n else self.weight
        # clamp so a lopsided early window can't produce p0 of exactly 0 or 1
        return min(max(s, 1e-6), 1 - 1e-6)

    def record(self, arm: str, bad: Iterable[str] = ()) -> str:
        """Record one completed request; ``bad`` lists the guards it violated."""
        if arm not in ("canary", "baseline"):
            raise ValueError("arm must be 'canary' or 'baseline'")
        events = [(g, arm == "canary") for g in bad]
        return self.record_batch(arm == "canary", arm == "baseline", events)

    def record_batch(
        self, n_canary: int, n_baseline: int, events: Sequence[tuple[str, bool]]
    ) -> str:
        """Record a batch: request counts, then (guard, from_canary) bad events in order."""
        if self.status != "running":
            return self.status
        self.n_canary += n_canary
        self.n_baseline += n_baseline
        share = self._share()
        for g, from_canary in events:
            if g not in self.guards:
                raise KeyError(f"unknown guard {g!r}")
            self.guards[g].observe(from_canary, share)
            if self.guards[g].failed:
                return self._close("rollback", f"{g}: canary worse (SPRT upper bound)")
        if self.n_canary >= self.cfg.max_canary_requests:
            # Wald truncation: decide each undecided guard by the sign of its LLR. Ties
            # (including "no bad events at all") pass: there is no evidence of harm.
            bad = [g.name for g in self.guards.values() if not g.passing and g.llr > 0]
            if bad:
                return self._close("rollback", f"{','.join(bad)}: truncated with LLR > 0")
            return self._close("pass", "truncated, no guard leaning towards harm")
        if self.n_canary >= self.cfg.min_canary_requests and all(
            g.passing for g in self.guards.values()
        ):
            return self._close("pass", "all guards at SPRT lower bound")
        return self.status

    def _close(self, decision: str, reason: str) -> str:
        self.history.append(
            StepRecord(
                self.weight,
                decision,
                reason,
                self.n_canary,
                self.n_baseline,
                {n: (g.canary_events, g.baseline_events) for n, g in self.guards.items()},
            )
        )
        if decision == "rollback":
            self.status = "rolled_back"
        elif self.step + 1 >= len(self.cfg.steps):
            self.status = "promoted"
        else:
            self.step += 1
            self._reset_step()
        return self.status


# --------------------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------------------


def binomial(rng: random.Random, n: int, p: float) -> int:
    """Binomial sample by geometric skipping: O(n*min(p, 1-p)) work, fine for small rates.

    (random.binomialvariate only exists from Python 3.12.)
    """
    if n <= 0 or p <= 0.0:
        return 0
    if p >= 1.0:
        return n
    if p > 0.5:
        return n - binomial(rng, n, 1.0 - p)
    log_q = math.log1p(-p)
    k = pos = 0
    while True:
        pos += int(math.log(1.0 - rng.random()) / log_q) + 1
        if pos > n:
            return k
        k += 1


@dataclass
class RolloutResult:
    status: str
    steps_passed: int
    total_requests: int
    canary_requests: int
    canary_bad_requests: int  # canary requests that hit a bad event (incl. normal ones)
    excess_bad_requests: float  # blast radius: expected bad requests caused by the canary
    history: list[StepRecord]


def simulate_rollout(
    cfg: RolloutConfig,
    canary_rates: dict[str, float],
    baseline_rates: dict[str, float],
    rng: random.Random,
    batch: int = 200,
    max_total: int = 50_000_000,
) -> RolloutResult:
    """Drive a CanaryRollout with Bernoulli traffic split at the current weight."""
    ro = CanaryRollout(cfg)
    total = canary_total = canary_bad = 0
    excess = 0.0
    while ro.status == "running" and total < max_total:
        nc = binomial(rng, batch, ro.weight)
        nb = batch - nc
        events: list[tuple[str, bool]] = []
        for g in cfg.guards:
            ec = binomial(rng, nc, canary_rates[g])
            eb = binomial(rng, nb, baseline_rates[g])
            canary_bad += ec  # guards treated as disjoint bad-event types
            excess += nc * (canary_rates[g] - baseline_rates[g])
            events += [(g, True)] * ec + [(g, False)] * eb
        rng.shuffle(events)
        total += batch
        canary_total += nc
        ro.record_batch(nc, nb, events)
    passed = sum(1 for h in ro.history if h.decision == "pass")
    return RolloutResult(ro.status, passed, total, canary_total, canary_bad, excess, ro.history)


def two_prop_z(ec: int, nc: int, eb: int, nb: int) -> float:
    """Pooled one-sided two-proportion z statistic (canary minus baseline)."""
    if nc == 0 or nb == 0:
        return 0.0
    p = (ec + eb) / (nc + nb)
    se = math.sqrt(p * (1 - p) * (1 / nc + 1 / nb))
    return 0.0 if se == 0 else (ec / nc - eb / nb) / se


@dataclass
class PeekingResult:
    trials: int
    naive_peeking_rejects: int
    fixed_horizon_rejects: int
    sprt_rejects: int
    sprt_mean_canary_requests_at_reject: float | None


def peeking_experiment(
    trials: int,
    rng: random.Random,
    share: float = 0.1,
    rate_b: float = 0.01,
    rate_c: float = 0.01,
    looks: int = 100,
    per_look: int = 1000,
    alpha: float = 0.05,
    beta: float = 0.2,
    ratio: float = 2.0,
) -> PeekingResult:
    """Same data, three rules: z-test at every look, z-test once at the end, SPRT per event."""
    z_crit = statistics.NormalDist().inv_cdf(1 - alpha)
    naive = fixed = sprt = 0
    reject_at: list[int] = []
    for _ in range(trials):
        nc = nb = ec = eb = 0
        g = Guard("error", ratio, alpha, beta)
        peeked = False
        sprt_at = None
        for _ in range(looks):
            dc = binomial(rng, per_look, share)
            db = per_look - dc
            xc, xb = binomial(rng, dc, rate_c), binomial(rng, db, rate_b)
            nc, nb, ec, eb = nc + dc, nb + db, ec + xc, eb + xb
            if sprt_at is None:
                evs = [True] * xc + [False] * xb
                rng.shuffle(evs)
                s = min(max(nc / (nc + nb), 1e-6), 1 - 1e-6)
                for e in evs:
                    g.observe(e, s)
                    if g.failed:
                        sprt_at = nc
                        break
            if not peeked and two_prop_z(ec, nc, eb, nb) > z_crit:
                peeked = True
        naive += peeked
        fixed += two_prop_z(ec, nc, eb, nb) > z_crit
        if sprt_at is not None:
            sprt += 1
            reject_at.append(sprt_at)
    mean_at = statistics.fmean(reject_at) if reject_at else None
    return PeekingResult(trials, naive, fixed, sprt, mean_at)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def cmd_route(a: argparse.Namespace) -> None:
    keys = [f"user-{i}" for i in range(a.users)]
    r = StickyRouter(salt=a.salt)
    prev: set[str] = set()
    flipped_back = 0
    for w in (0.01, 0.05, 0.25, 0.50, 1.0):
        r.set_weight(w)
        on = {k for k in keys if r.route(k) == "canary"}
        flipped_back += len(prev - on)
        print(f"weight {w:4.0%}: {len(on):6d} users on canary ({len(on) / len(keys):6.2%})")
        prev = on
    print(f"users moved canary -> baseline while the weight increased: {flipped_back}")
    other = StickyRouter(salt=a.salt + "-next", weight=0.05)
    first = StickyRouter(salt=a.salt, weight=0.05)
    both = sum(1 for k in keys if first.route(k) == other.route(k) == "canary")
    print(f"overlap of 5% cohorts across two experiments (new salt): {both} users")
    print(f"  (independent cohorts would overlap in ~{0.05 * 0.05 * len(keys):.0f})")
    sh = ShadowSampler(fraction=0.10, salt=a.salt + "-shadow")
    for i, k in enumerate(keys):
        sh.should_mirror(k, idempotent=(i % 20 != 0))
    print(
        f"shadow 10% of idempotent traffic: mirrored {sh.mirrored}, "
        f"refused {sh.skipped_side_effects} side-effecting requests"
    )


def cmd_peeking(a: argparse.Namespace) -> None:
    rng = random.Random(a.seed)
    print(
        f"share={a.share:.0%} baseline error rate={a.rate:.2%}, {a.looks} looks x "
        f"{a.per_look} requests, alpha=0.05, {a.trials} trials per row"
    )
    for label, rc in (("A/A (canary == baseline)", a.rate), ("canary 2x errors", 2 * a.rate)):
        res = peeking_experiment(
            a.trials, rng, share=a.share, rate_b=a.rate, rate_c=rc, looks=a.looks,
            per_look=a.per_look,
        )  # fmt: skip
        t = res.trials
        at = (
            f"{res.sprt_mean_canary_requests_at_reject:,.0f}"
            if res.sprt_mean_canary_requests_at_reject is not None
            else "-"
        )
        print(f"{label}:")
        print(f"  z-test checked at every look : rollback {res.naive_peeking_rejects / t:6.1%}")
        print(f"  z-test once at the end       : rollback {res.fixed_horizon_rejects / t:6.1%}")
        print(
            f"  SPRT checked at every event  : rollback {res.sprt_rejects / t:6.1%}  "
            f"(mean canary requests at rollback {at})"
        )


def cmd_power(a: argparse.Namespace) -> None:
    rng = random.Random(a.seed)
    alpha, beta = 0.05, 0.2
    p0, p1 = event_probs(a.share, a.ratio)
    print(f"share={a.share:.0%}, H1 ratio={a.ratio}, alpha={alpha}, beta={beta}")
    print(f"P(bad event is from canary): H0 {p0:.4f}  H1 {p1:.4f}")
    fh = fixed_horizon_events(a.share, a.ratio, alpha, beta)
    print(f"fixed-horizon test needs {fh:,.0f} bad events")
    for under_h1, true_ratio in ((False, 1.0), (True, a.ratio)):
        wald = wald_asn(a.share, a.ratio, alpha, beta, under_h1)
        p_true = p1 if under_h1 else p0
        decided = []
        rejects = 0
        for _ in range(a.trials):
            g = Guard("x", a.ratio, alpha, beta)
            n = 0
            while not g.failed and not g.passing:
                g.observe(rng.random() < p_true, a.share)
                n += 1
            decided.append(n)
            rejects += g.failed
        label = "H1 (canary 2x)" if under_h1 else "H0 (equal)    "
        print(
            f"{label}: SPRT mean {statistics.fmean(decided):7.1f} events "
            f"(Wald approx {wald:6.1f}), median {statistics.median(decided):5.0f}, "
            f"rollback rate {rejects / a.trials:6.1%}  [true ratio {true_ratio}]"
        )
    rate = a.rate
    for label, events, rc in (
        ("fixed horizon", fh, rate),
        ("SPRT, H0 true", wald_asn(a.share, a.ratio, alpha, beta, False), rate),
        ("SPRT, H1 true", wald_asn(a.share, a.ratio, alpha, beta, True), rate * a.ratio),
    ):
        reqs = events_to_canary_requests(events, a.share, rc, rate)
        print(f"  {label:14s}: ~{reqs:9,.0f} canary requests at {rate:.2%} baseline error rate")
    print("canary exposure to catch a ratio-x regression (Wald ASN under H1) vs traffic share:")
    for s in (0.01, 0.05, 0.10, 0.25, 0.50):
        ev = wald_asn(s, a.ratio, alpha, beta, True)
        reqs = events_to_canary_requests(ev, s, rate * a.ratio, rate)
        print(f"  share {s:4.0%}: {ev:6.1f} bad events, ~{reqs:6,.0f} canary requests")


def _fmt_history(res: RolloutResult) -> str:
    parts = []
    for h in res.history:
        mark = "ok" if h.decision == "pass" else "ROLLBACK"
        parts.append(f"{h.weight:.0%}:{mark}")
    return " ".join(parts)


def cmd_rollout(a: argparse.Namespace) -> None:
    base = {"error": a.error_rate, "slo_violation": a.slo_rate}
    scenarios = {
        "healthy (same rates)": dict(base),
        "errors 3x": {"error": 3 * a.error_rate, "slo_violation": a.slo_rate},
        "latency: SLO violations 2x": {"error": a.error_rate, "slo_violation": 2 * a.slo_rate},
        "slightly worse (errors 1.2x)": {"error": 1.2 * a.error_rate, "slo_violation": a.slo_rate},
    }
    plans = {
        "progressive 1/5/25/50%": RolloutConfig(),
        "single step at 50%": RolloutConfig(steps=(0.5,)),
    }
    rng = random.Random(a.seed)
    print(
        f"baseline: error {a.error_rate:.2%}, SLO violation {a.slo_rate:.2%}; "
        f"H1 ratio 2.0, alpha_total 0.05, beta 0.2/step, {a.trials} runs per row"
    )
    for sname, rates in scenarios.items():
        print(f"\n{sname}")
        for pname, cfg in plans.items():
            runs = [simulate_rollout(cfg, rates, base, rng) for _ in range(a.trials)]
            promoted = sum(r.status == "promoted" for r in runs)
            total = statistics.median(r.total_requests for r in runs)
            canary = statistics.median(r.canary_requests for r in runs)
            excess = sorted(r.excess_bad_requests for r in runs)
            p50, p90 = excess[len(excess) // 2], excess[int(0.9 * (len(excess) - 1))]
            print(
                f"  {pname:23s} promoted {promoted / a.trials:6.1%} | median requests "
                f"{total:8,.0f}, on canary {canary:6,.0f} | "
                f"excess bad p50 {p50:5.0f} p90 {p90:5.0f}"
            )
        example = simulate_rollout(RolloutConfig(), rates, base, random.Random(a.seed))
        print(f"  example progressive run: {_fmt_history(example)} -> {example.status}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("route", help="sticky hashing and shadow sampling demo")
    r.add_argument("--users", type=int, default=100_000)
    r.add_argument("--salt", default="ranker-v7-canary")
    r.set_defaults(fn=cmd_route)
    k = sub.add_parser("peeking", help="false rollbacks: peeking z-test vs SPRT")
    k.add_argument("--trials", type=int, default=2000)
    k.add_argument("--share", type=float, default=0.10)
    k.add_argument("--rate", type=float, default=0.01)
    k.add_argument("--looks", type=int, default=100)
    k.add_argument("--per-look", type=int, default=1000)
    k.add_argument("--seed", type=int, default=12)
    k.set_defaults(fn=cmd_peeking)
    w = sub.add_parser("power", help="SPRT sample size vs Wald approximation vs fixed horizon")
    w.add_argument("--trials", type=int, default=5000)
    w.add_argument("--share", type=float, default=0.10)
    w.add_argument("--ratio", type=float, default=2.0)
    w.add_argument("--rate", type=float, default=0.01)
    w.add_argument("--seed", type=int, default=12)
    w.set_defaults(fn=cmd_power)
    o = sub.add_parser("rollout", help="progressive rollout vs single step: blast radius")
    o.add_argument("--trials", type=int, default=200)
    o.add_argument("--error-rate", type=float, default=0.01)
    o.add_argument("--slo-rate", type=float, default=0.02)
    o.add_argument("--seed", type=int, default=12)
    o.set_defaults(fn=cmd_rollout)
    return p


def main(argv: list[str] | None = None) -> None:
    a = build_parser().parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
