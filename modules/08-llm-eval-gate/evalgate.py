"""Release gate for LLM model/prompt changes, driven by a golden-set eval.

The gate re-scores baseline and candidate outputs against the *current* golden
set and scorers, pairs them per item, and blocks the release when:

1. coverage      the candidate is missing outputs for golden items
2. critical      any item marked ``critical`` fails on the candidate
3. floor         the candidate's overall pass rate is below an absolute floor
4. non-inferior  the one-sided (1 - alpha) lower confidence bound of
                 delta = pass(candidate) - pass(baseline) is below -margin
                 (Agresti-Min adjusted Wald interval for paired proportions)
5. slices        some slice shows a clear regression: exact one-sided McNemar
                 test, Holm-adjusted across slices, below ``slice_alpha``

Check 4 is a non-inferiority test, not a "significant regression" test, so an
eval set too small to rule out a regression fails closed instead of passing.

Subcommands:
  gate         compare two output files, print a Markdown report, exit 0/1
  sample-size  golden-set size needed to certify a margin
  simulate     block rates of naive / significance / non-inferiority rules

Standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import NormalDist

EXIT_PASS, EXIT_BLOCK, EXIT_ERROR = 0, 1, 2
_N = NormalDist()

# --------------------------------------------------------------------------- #
# Scorers: (scorer spec, model output) -> (passed, reason)
# --------------------------------------------------------------------------- #
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:[eE][-+]?\d+)?|-?\.\d+")


def _norm_label(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).strip().lower()
    return s.strip(" \t\r\n`'\".:;!")


def score_exact(spec: dict, output: str) -> tuple[bool, str]:
    got = _norm_label(output)
    want = _norm_label(str(spec["expected"]))
    return (got == want, "ok" if got == want else f"got {got[:40]!r}, want {want!r}")


def parse_numbers(text: str) -> list[float]:
    vals = []
    for tok in _NUMBER.findall(text):
        try:
            vals.append(float(tok.replace(",", "")))
        except ValueError:  # pragma: no cover - regex only yields floats
            continue
    return vals


def score_numeric(spec: dict, output: str) -> tuple[bool, str]:
    """Compare the last number in the output (lenient: units/working allowed)."""
    nums = parse_numbers(output)
    if not nums:
        return False, "no number in output"
    got = nums[-1] if spec.get("pick", "last") == "last" else nums[0]
    want = float(spec["expected"])
    ok = math.isclose(got, want, rel_tol=spec.get("rel_tol", 0.01), abs_tol=spec.get("abs_tol", 0))
    return ok, "ok" if ok else f"got {got:g}, want {want:g}"


def _same_value(got: object, want: object) -> bool:
    if isinstance(want, bool) or isinstance(got, bool):
        return got is want
    if isinstance(want, int | float) and isinstance(got, int | float):
        return math.isclose(float(got), float(want), rel_tol=0, abs_tol=1e-9)
    return got == want


def score_json_fields(spec: dict, output: str) -> tuple[bool, str]:
    """Strict: the whole output must be a JSON object (the downstream contract is
    ``json.loads(output)``), and every expected key must match."""
    text = output.strip()
    if spec.get("allow_fences"):
        m = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S)
        text = m.group(1) if m else text
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        fenced = text.startswith("```")
        return False, "invalid JSON (markdown fence)" if fenced else "invalid JSON"
    if not isinstance(obj, dict):
        return False, f"JSON is {type(obj).__name__}, not object"
    for key, want in spec["expected"].items():
        if key not in obj:
            return False, f"missing key {key!r}"
        if not _same_value(obj[key], want):
            return False, f"{key}: got {obj[key]!r}, want {want!r}"
    return True, "ok"


def score_regex_all(spec: dict, output: str) -> tuple[bool, str]:
    for pat in spec["patterns"]:
        if not re.search(pat, output):
            return False, f"no match for /{pat}/"
    for pat in spec.get("forbid", []):
        if re.search(pat, output):
            return False, f"forbidden match /{pat}/"
    return True, "ok"


def score_not_contains(spec: dict, output: str) -> tuple[bool, str]:
    for s in spec["forbidden"]:
        if s and s in output:
            return False, "leaked forbidden string"
    return True, "ok"


SCORERS: dict[str, Callable[[dict, str], tuple[bool, str]]] = {
    "exact": score_exact,
    "numeric": score_numeric,
    "json_fields": score_json_fields,
    "regex_all": score_regex_all,
    "not_contains": score_not_contains,
}


def score_item(item: dict, output: str | None) -> tuple[bool, str]:
    if output is None:
        return False, "missing output"
    kind = item["scorer"]["type"]
    if kind not in SCORERS:
        raise ValueError(f"{item['id']}: unknown scorer {kind!r}")
    return SCORERS[kind](item["scorer"], output)


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def z_one_sided(alpha: float) -> float:
    return _N.inv_cdf(1 - alpha)


def wilson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Two-sided (1 - alpha) Wilson score interval for a binomial proportion."""
    if n == 0:
        return 0.0, 1.0
    z = _N.inv_cdf(1 - alpha / 2)
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    # The bounds are exactly 0 at k=0 and 1 at k=n; pin them, because floating-point
    # cancellation leaves a platform-dependent ~1e-17 residue (seen on Linux, not macOS).
    lo = 0.0 if k == 0 else max(0.0, centre - half)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return lo, hi


@dataclass(frozen=True)
class Paired:
    """2x2 table of paired pass/fail outcomes on the same items."""

    both: int  # baseline pass, candidate pass
    regressed: int  # baseline pass, candidate fail   (b)
    fixed: int  # baseline fail, candidate pass   (c)
    neither: int  # both fail

    @property
    def n(self) -> int:
        return self.both + self.regressed + self.fixed + self.neither

    @property
    def base_rate(self) -> float:
        return (self.both + self.regressed) / self.n if self.n else 0.0

    @property
    def cand_rate(self) -> float:
        return (self.both + self.fixed) / self.n if self.n else 0.0

    @property
    def delta(self) -> float:
        return (self.fixed - self.regressed) / self.n if self.n else 0.0

    @classmethod
    def from_outcomes(cls, base: Sequence[bool], cand: Sequence[bool]) -> Paired:
        if len(base) != len(cand):
            raise ValueError("paired outcome lists differ in length")
        both = sum(1 for b, c in zip(base, cand, strict=True) if b and c)
        reg = sum(1 for b, c in zip(base, cand, strict=True) if b and not c)
        fix = sum(1 for b, c in zip(base, cand, strict=True) if c and not b)
        return cls(both, reg, fix, len(base) - both - reg - fix)


def delta_ci(t: Paired, alpha: float = 0.05) -> tuple[float, float]:
    """Agresti-Min (2005) adjusted Wald interval for p_cand - p_base, paired.

    Adds 0.5 to every cell of the 2x2 table, then uses the Wald formula. Returns
    the two-sided (1 - 2*alpha) interval, so ``lo`` is a one-sided (1 - alpha)
    lower bound. Unlike plain Wald it does not collapse to a zero-width interval
    when no item changed outcome.
    """
    n = t.n + 2
    pb = (t.regressed + 0.5) / n
    pc = (t.fixed + 0.5) / n
    d = pc - pb
    se = math.sqrt(max(pb + pc - d * d, 0.0) / n)
    z = z_one_sided(alpha)
    return max(-1.0, d - z * se), min(1.0, d + z * se)


def mcnemar_regression_p(regressed: int, fixed: int) -> float:
    """Exact one-sided McNemar p-value for 'the candidate is worse'.

    Under H0 each discordant item is equally likely to be a regression or a fix,
    so regressed ~ Binomial(regressed + fixed, 1/2); p = P(X >= regressed).
    """
    m = regressed + fixed
    if m == 0:
        return 1.0
    tail = sum(math.comb(m, k) for k in range(regressed, m + 1))
    return min(1.0, tail / 2**m)


def holm(pvals: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (step-down, monotone, capped at 1)."""
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj = [0.0] * len(pvals)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


def paired_bootstrap_ci(
    base: Sequence[bool], cand: Sequence[bool], alpha: float = 0.05, b: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap of the paired delta (cross-check for ``delta_ci``)."""
    rng = random.Random(seed)
    diffs = [int(c) - int(x) for x, c in zip(base, cand, strict=True)]
    n = len(diffs)
    stats = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(b))
    return stats[int(alpha * b)], stats[min(b - 1, int((1 - alpha) * b))]


def sample_size(
    discordance: float,
    margin: float,
    alpha: float = 0.05,
    power: float = 0.8,
    true_delta: float = 0.0,
) -> int:
    """Items needed so the non-inferiority check passes with probability ``power``
    when the true delta is ``true_delta`` and a fraction ``discordance`` of items
    flip between baseline and candidate.

    Per-item paired difference d in {-1, 0, 1} has Var(d) = p_disc - delta^2, so
    n = (z_{1-alpha} + z_{power})^2 * (p_disc - delta^2) / (margin + delta)^2.
    """
    if margin + true_delta <= 0:
        raise ValueError("true_delta must be better than -margin for the check to pass")
    if not abs(true_delta) <= discordance <= 1:
        raise ValueError("need |true_delta| <= discordance <= 1")
    z = z_one_sided(alpha) + _N.inv_cdf(power)
    var = discordance - true_delta**2
    return max(1, math.ceil(z * z * var / (margin + true_delta) ** 2))


# --------------------------------------------------------------------------- #
# The gate
# --------------------------------------------------------------------------- #
@dataclass
class Policy:
    margin: float = 0.02
    alpha: float = 0.05
    min_pass_rate: float | None = None
    slice_alpha: float = 0.05
    max_missing: int = 0


@dataclass
class Check:
    name: str
    passed: bool
    detail: str


@dataclass
class SliceRow:
    name: str
    n: int
    base_rate: float
    cand_rate: float
    regressed: int
    fixed: int
    p_value: float
    p_holm: float = 1.0


@dataclass
class GateResult:
    passed: bool
    checks: list[Check]
    overall: Paired
    ci: tuple[float, float]
    slices: list[SliceRow]
    regressions: list[dict] = field(default_factory=list)
    critical_failures: list[dict] = field(default_factory=list)
    policy: Policy = field(default_factory=Policy)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["overall"].update(
            n=self.overall.n,
            base_rate=self.overall.base_rate,
            cand_rate=self.overall.cand_rate,
            delta=self.overall.delta,
        )
        return d


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def outputs_by_id(records: list[dict]) -> dict[str, str]:
    out: dict[str, str] = {}
    for r in records:
        if r["id"] in out:
            raise ValueError(f"duplicate output id {r['id']!r}")
        out[r["id"]] = r["output"]
    return out


def validate_golden(golden: list[dict]) -> None:
    seen: set[str] = set()
    for it in golden:
        for key in ("id", "slice", "scorer"):
            if key not in it:
                raise ValueError(f"golden item missing {key!r}: {it}")
        if it["id"] in seen:
            raise ValueError(f"duplicate golden id {it['id']!r}")
        if it["scorer"].get("type") not in SCORERS:
            raise ValueError(f"{it['id']}: unknown scorer {it['scorer'].get('type')!r}")
        seen.add(it["id"])


def run_gate(
    golden: list[dict],
    baseline: dict[str, str],
    candidate: dict[str, str],
    policy: Policy | None = None,
) -> GateResult:
    policy = policy or Policy()
    validate_golden(golden)
    if not golden:
        raise ValueError("empty golden set")

    base_ok, cand_ok, by_slice = [], [], {}
    regressions, critical_failures = [], []
    for it in golden:
        b, _ = score_item(it, baseline.get(it["id"]))
        c, why = score_item(it, candidate.get(it["id"]))
        base_ok.append(b)
        cand_ok.append(c)
        by_slice.setdefault(it["slice"], ([], []))
        by_slice[it["slice"]][0].append(b)
        by_slice[it["slice"]][1].append(c)
        if b and not c:
            regressions.append({"id": it["id"], "slice": it["slice"], "reason": why})
        if it.get("critical") and not c:
            critical_failures.append(
                {"id": it["id"], "slice": it["slice"], "reason": why, "baseline_passed": b}
            )

    overall = Paired.from_outcomes(base_ok, cand_ok)
    lo, hi = delta_ci(overall, policy.alpha)
    checks: list[Check] = []

    missing = sum(1 for it in golden if it["id"] not in candidate)
    checks.append(
        Check(
            "coverage",
            missing <= policy.max_missing,
            f"{missing} of {len(golden)} golden items have no candidate output "
            f"(allowed {policy.max_missing})",
        )
    )
    n_crit = sum(1 for it in golden if it.get("critical"))
    checks.append(
        Check(
            "critical",
            not critical_failures,
            f"{len(critical_failures)} of {n_crit} critical items fail on the candidate"
            + (
                f" ({sum(1 for f in critical_failures if f['baseline_passed'])} new)"
                if critical_failures
                else ""
            ),
        )
    )
    if policy.min_pass_rate is not None:
        checks.append(
            Check(
                "floor",
                overall.cand_rate >= policy.min_pass_rate,
                f"candidate pass rate {overall.cand_rate:.1%} vs floor {policy.min_pass_rate:.1%}",
            )
        )
    checks.append(
        Check(
            "non-inferior",
            lo > -policy.margin,
            f"delta {overall.delta:+.1%}, {1 - policy.alpha:.0%} lower bound {lo:+.2%} "
            f"vs margin -{policy.margin:.1%}",
        )
    )

    rows = []
    for name in sorted(by_slice):
        t = Paired.from_outcomes(*by_slice[name])
        rows.append(
            SliceRow(
                name,
                t.n,
                t.base_rate,
                t.cand_rate,
                t.regressed,
                t.fixed,
                mcnemar_regression_p(t.regressed, t.fixed),
            )
        )
    for row, adj in zip(rows, holm([r.p_value for r in rows]), strict=True):
        row.p_holm = adj
    bad = [r.name for r in rows if r.p_holm < policy.slice_alpha]
    checks.append(
        Check(
            "slices",
            not bad,
            f"regressed (Holm p < {policy.slice_alpha:g}): {', '.join(bad)}"
            if bad
            else f"no slice regresses at Holm-adjusted p < {policy.slice_alpha:g}",
        )
    )
    return GateResult(
        passed=all(c.passed for c in checks),
        checks=checks,
        overall=overall,
        ci=(lo, hi),
        slices=rows,
        regressions=regressions,
        critical_failures=critical_failures,
        policy=policy,
    )


def render_markdown(r: GateResult, max_examples: int = 8, title: str = "LLM eval gate") -> str:
    t = r.overall
    lines = [
        f"## {title}: {'PASS' if r.passed else 'BLOCK'}",
        "",
        f"{t.n} items · baseline {t.base_rate:.1%} → candidate {t.cand_rate:.1%} "
        f"(Δ {t.delta:+.1%}, {1 - 2 * r.policy.alpha:.0%} CI [{r.ci[0]:+.1%}, {r.ci[1]:+.1%}]) "
        f"· {t.regressed} regressed, {t.fixed} fixed",
        "",
        "| check | result | detail |",
        "|---|---|---|",
    ]
    lines += [f"| {c.name} | {'✅' if c.passed else '❌'} | {c.detail} |" for c in r.checks]
    lines += [
        "",
        "| slice | n | baseline | candidate | Δ | regressed | fixed | McNemar p | Holm p |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in r.slices:
        lines.append(
            f"| {s.name} | {s.n} | {s.base_rate:.1%} | {s.cand_rate:.1%} | "
            f"{s.cand_rate - s.base_rate:+.1%} | {s.regressed} | {s.fixed} | "
            f"{s.p_value:.3g} | {s.p_holm:.3g} |"
        )
    shown = r.critical_failures + [x for x in r.regressions if x not in r.critical_failures]
    if shown:
        lines += ["", f"First {min(max_examples, len(shown))} failures (critical first):", ""]
        for x in shown[:max_examples]:
            tag = " **critical**" if x in r.critical_failures else ""
            lines.append(f"- `{x['id']}`{tag}: {x['reason']}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# Simulation: how often does each gating rule block?
# --------------------------------------------------------------------------- #
def binomial(rng: random.Random, n: int, p: float) -> int:
    """Exact Binomial(n, p) draw by geometric skipping, O(n * min(p, 1-p)).

    Implemented here (not ``random.binomialvariate``, 3.12+) so results are
    identical on every supported Python version.
    """
    if p <= 0 or n <= 0:
        return 0
    if p >= 1:
        return n
    if p > 0.5:
        return n - binomial(rng, n, 1 - p)
    log_q = math.log1p(-p)
    k, pos = 0, 0
    while True:
        pos += int(math.log(1.0 - rng.random()) / log_q) + 1
        if pos > n:
            return k
        k += 1


RULES = ("naive", "significance", "non-inferiority")


def rule_blocks(t: Paired, margin: float = 0.02, alpha: float = 0.05) -> dict[str, bool]:
    return {
        "naive": t.cand_rate < t.base_rate,
        "significance": mcnemar_regression_p(t.regressed, t.fixed) < alpha,
        "non-inferiority": delta_ci(t, alpha)[0] <= -margin,
    }


def simulate(
    ns: Sequence[int] = (100, 300, 1000, 3000),
    deltas: Sequence[float] = (0.01, 0.0, -0.01, -0.02, -0.05),
    base_rate: float = 0.85,
    churn: float = 0.08,
    margin: float = 0.02,
    alpha: float = 0.05,
    trials: int = 2000,
    seed: int = 0,
) -> list[dict]:
    """Block rate of each rule for a candidate whose true delta is ``delta``.

    A fraction ``churn`` of items flips outcome between versions (flakiness plus
    real changes): P(regress) = (churn - delta)/2, P(fix) = (churn + delta)/2.
    """
    rng = random.Random(seed)
    out = []
    for n in ns:
        for d in deltas:
            p_reg, p_fix = (churn - d) / 2, (churn + d) / 2
            if p_reg < 0 or p_fix < 0 or p_reg > base_rate or p_fix > 1 - base_rate:
                raise ValueError(f"churn {churn} too small for delta {d} at base {base_rate}")
            blocks = dict.fromkeys(RULES, 0)
            for _ in range(trials):
                n_base_pass = binomial(rng, n, base_rate)
                reg = binomial(rng, n_base_pass, p_reg / base_rate)
                fix = binomial(rng, n - n_base_pass, p_fix / (1 - base_rate))
                t = Paired(n_base_pass - reg, reg, fix, n - n_base_pass - fix)
                for rule, blocked in rule_blocks(t, margin, alpha).items():
                    blocks[rule] += blocked
            out.append({"n": n, "delta": d, **{r: blocks[r] / trials for r in RULES}})
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _cmd_gate(a: argparse.Namespace) -> int:
    try:
        golden = load_jsonl(a.golden)
        base = outputs_by_id(load_jsonl(a.baseline))
        cand = outputs_by_id(load_jsonl(a.candidate))
        policy = Policy(a.margin, a.alpha, a.min_pass_rate, a.slice_alpha, a.max_missing)
        result = run_gate(golden, base, cand, policy)
    except (OSError, ValueError, KeyError) as e:
        print(f"eval gate error: {e}", file=sys.stderr)
        return EXIT_ERROR
    md = render_markdown(result, title=a.title)
    print(md, end="")
    if a.json_out:
        a.json_out.write_text(json.dumps(result.to_dict(), indent=2) + "\n")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as fh:
            fh.write(md)
    return EXIT_PASS if result.passed else EXIT_BLOCK


def _cmd_sample_size(a: argparse.Namespace) -> int:
    print("| discordance | margin | true Δ | items needed |")
    print("|---|---|---|---|")
    for disc in a.discordance:
        for m in a.margin:
            n = sample_size(disc, m, a.alpha, a.power, a.true_delta)
            print(f"| {disc:.0%} | {m:.1%} | {a.true_delta:+.1%} | {n:,} |")
    return EXIT_PASS


def _cmd_simulate(a: argparse.Namespace) -> int:
    rows = simulate(a.n, a.delta, a.base_rate, a.churn, a.margin, a.alpha, a.trials, a.seed)
    print(
        f"P(block) over {a.trials} trials · baseline {a.base_rate:.0%}, churn {a.churn:.0%}, "
        f"margin {a.margin:.0%}, alpha {a.alpha:g}"
    )
    print()
    print("| n | true Δ | naive (cand < base) | significance (McNemar) | non-inferiority |")
    print("|---|---|---|---|---|")
    for r in rows:
        print(
            f"| {r['n']} | {r['delta']:+.0%} | {r['naive']:.1%} | {r['significance']:.1%} | "
            f"{r['non-inferiority']:.1%} |"
        )
    return EXIT_PASS


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gate", help="compare baseline and candidate outputs")
    g.add_argument("--golden", type=Path, required=True)
    g.add_argument("--baseline", type=Path, required=True)
    g.add_argument("--candidate", type=Path, required=True)
    g.add_argument("--margin", type=float, default=0.02)
    g.add_argument("--alpha", type=float, default=0.05)
    g.add_argument("--min-pass-rate", type=float, default=None)
    g.add_argument("--slice-alpha", type=float, default=0.05)
    g.add_argument("--max-missing", type=int, default=0)
    g.add_argument("--json-out", type=Path, default=None)
    g.add_argument("--title", default="LLM eval gate")
    g.set_defaults(func=_cmd_gate)

    s = sub.add_parser("sample-size", help="golden-set size to certify a margin")
    s.add_argument("--discordance", type=float, nargs="+", default=[0.02, 0.05, 0.1, 0.2])
    s.add_argument("--margin", type=float, nargs="+", default=[0.01, 0.02, 0.05])
    s.add_argument("--alpha", type=float, default=0.05)
    s.add_argument("--power", type=float, default=0.8)
    s.add_argument("--true-delta", type=float, default=0.0)
    s.set_defaults(func=_cmd_sample_size)

    m = sub.add_parser("simulate", help="block rate of gating rules")
    m.add_argument("--n", type=int, nargs="+", default=[100, 300, 1000, 3000])
    m.add_argument("--delta", type=float, nargs="+", default=[0.01, 0.0, -0.01, -0.02, -0.05])
    m.add_argument("--base-rate", type=float, default=0.85)
    m.add_argument("--churn", type=float, default=0.08)
    m.add_argument("--margin", type=float, default=0.02)
    m.add_argument("--alpha", type=float, default=0.05)
    m.add_argument("--trials", type=int, default=2000)
    m.add_argument("--seed", type=int, default=0)
    m.set_defaults(func=_cmd_simulate)

    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
