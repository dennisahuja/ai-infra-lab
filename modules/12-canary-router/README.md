# 12 · Canary router

**Question it answers:** *`ranker/8` is live for 5% of users. When do we promote
it, when do we roll it back, and how do we decide automatically without rolling
back one healthy release in three, or letting a bad one hurt more users than it
has to?*

Most canary pipelines do this: send 5–10% of traffic to the new version, put the
error rate of each arm on a dashboard, run a check every minute, and roll back
when the canary looks "significantly" worse. Checking a fixed-sample test over
and over like that is called *peeking*, and it is broken. Below, with **identical
versions** (an A/A test), a one-sided z-test at α = 0.05 checked at 100 looks
rolls back **33.6%** of healthy canaries. This module replaces it with a
sequential test that can be checked after every request, and wraps that test
in a progressive rollout controller.

Standard library only. Source: [`canary.py`](canary.py). Tests: [`test_canary.py`](test_canary.py).

## Approach

### Sticky, salted routing
`bucket(key) = sha256(salt ‖ key)[:8] / 2^64`. A request goes to the canary
when `bucket < weight`. Two consequences:
- **Monotone exposure.** Raising the weight from 5% to 25% only *adds* users.
  Nobody bounces between versions mid-session, which matters for chat history,
  caches and A/B hygiene. The real run below moves 0 of 100,000 users back to
  baseline.
- **A new salt for each experiment.** With a fixed salt, the same 5% of users are
  the guinea pigs for every release. With a new salt, the next 5% cohort overlaps
  the last one about as much as chance predicts (245 users against 250 expected).

### Shadow mode
`ShadowSampler` mirrors a sticky, capped fraction of requests to the candidate
and throws the responses away. `ShadowReport` tracks agreement with a Wilson
interval. Two rules that are easy to forget:
1. Mirror **idempotent requests only.** Replaying a tool call that sends an email
   or charges a card does the side effect twice.
2. Shadow traffic costs real GPU time, so cap it. It also tells you nothing about
   user-facing outcomes. Use it to catch crashes, latency and output drift
   *before* the canary goes live, not instead of a canary.

### The decision: a Wald SPRT on bad events, conditioned on traffic share
Treat every **bad event** (a 5xx, a TTFT over the SLO, a failed guardrail) as a
point in a stream. Suppose the canary gets traffic share *s* and the arms have
per-request bad rates r_c and r_b. Then each bad event came from the canary
with probability

```
P(canary | bad event) = s·r_c / (s·r_c + (1−s)·r_b)
H0 (r_c = r_b):          p0 = s
H1 (r_c = ρ·r_b):        p1 = s·ρ / (s·ρ + 1 − s)
```

**The baseline rate cancels.** The test doesn't need to know whether the normal
error rate is 0.1% or 3%, and it works the same for errors and for latency SLO
violations. This is the classical conditional test for comparing two Poisson
rates, run sequentially. Each bad event adds to the log-likelihood ratio:

```
from canary:   + log(p1/p0)
from baseline: + log((1−p1)/(1−p0))
LLR ≥ A = log((1−β)/α) → roll back      LLR ≤ B = log(β/(1−α)) → canary is fine
```

Wald's bounds keep the false-rollback rate at about α no matter how often you
look. *s* is the **realised** share in the current step (n_canary/n_total so
far), not the configured weight, so skewed traffic doesn't bias the test.
Expected sample size (Wald's ASN, ignoring overshoot):
`E[N] = ((1−α)B + αA) / E0[z]` under H0, `(βB + (1−β)A) / E1[z]` under H1.

### Progressive rollout controller
`CanaryRollout` steps 1% → 5% → 25% → 50% → promote. Each step has one SPRT
per guard (`error`, `slo_violation`):
- **Rollback** as soon as any guard crosses A, even in the middle of a step.
- **Advance** only when *every* guard is at or below B **and** the step has
  served `min_canary_requests` (a dwell, so a lucky first minute doesn't
  promote).
- **Truncation** at `max_canary_requests`: each undecided guard is decided by
  the sign of its LLR. This **fails closed**: if the LLR leans towards harm,
  roll back. A step with *no* bad events at all passes, because there is no
  evidence of harm, and a test made only of zeros would otherwise never end.
- **Error budget:** `alpha_total` is split across steps × guards (Bonferroni),
  so a healthy release is rolled back ≤ 5% of the time *over the whole rollout*,
  not 5% per check.

## Usage (real output)

```bash
uv run python modules/12-canary-router/canary.py route
```
```
weight   1%:    972 users on canary ( 0.97%)
weight   5%:   4973 users on canary ( 4.97%)
weight  25%:  24916 users on canary (24.92%)
weight  50%:  50123 users on canary (50.12%)
weight 100%: 100000 users on canary (100.00%)
users moved canary -> baseline while the weight increased: 0
overlap of 5% cohorts across two experiments (new salt): 245 users
  (independent cohorts would overlap in ~250)
shadow 10% of idempotent traffic: mirrored 9445, refused 5000 side-effecting requests
```

**Peeking vs SPRT.** Each trial runs the same simulated traffic through three
rules: a 10% canary, a 1% error rate, 100 looks × 1,000 requests.
```bash
uv run python modules/12-canary-router/canary.py peeking
```
```
share=10% baseline error rate=1.00%, 100 looks x 1000 requests, alpha=0.05, 2000 trials per row
A/A (canary == baseline):
  z-test checked at every look : rollback  33.6%
  z-test once at the end       : rollback   6.0%
  SPRT checked at every event  : rollback   5.3%  (mean canary requests at rollback 1,159)
canary 2x errors:
  z-test checked at every look : rollback 100.0%
  z-test once at the end       : rollback 100.0%
  SPRT checked at every event  : rollback 100.0%  (mean canary requests at rollback 912)
```
The SPRT gets the same control of false rollbacks as a single fixed-horizon
test, and you can act on it continuously. (The fixed-horizon test lands
slightly above 5%. With roughly 100 canary errors per trial, the normal
approximation is a bit generous in the right tail.)

**How much evidence is enough?**
```bash
uv run python modules/12-canary-router/canary.py power
```
```
share=10%, H1 ratio=2.0, alpha=0.05, beta=0.2
P(bad event is from canary): H0 0.1000  H1 0.1818
fixed-horizon test needs 100 bad events
H0 (equal)    : SPRT mean    53.8 events (Wald approx   51.6), median    39, rollback rate   4.1%  [true ratio 1.0]
H1 (canary 2x): SPRT mean    69.0 events (Wald approx   62.1), median    55, rollback rate  80.6%  [true ratio 2.0]
  fixed horizon : ~    1,000 canary requests at 1.00% baseline error rate
  SPRT, H0 true : ~      516 canary requests at 1.00% baseline error rate
  SPRT, H1 true : ~      564 canary requests at 1.00% baseline error rate
canary exposure to catch a ratio-x regression (Wald ASN under H1) vs traffic share:
  share   1%:  505.0 bad events, ~   500 canary requests
  share   5%:  110.7 bad events, ~   527 canary requests
  share  10%:   62.1 bad events, ~   564 canary requests
  share  25%:   35.2 bad events, ~   705 canary requests
  share  50%:   33.7 bad events, ~ 1,122 canary requests
```
The SPRT decides on 54–69% of the evidence the fixed test needs on average, with a median of
39–55 events against 100. The simulated
mean runs 4–11% above Wald's approximation because the LLR overshoots the
boundary. The tests assert this direction.

**Progressive vs single step: blast radius.** "Excess bad" counts the bad
requests the canary *caused*: canary requests × (r_c − r_b), summed over guards.
200 simulated rollouts per row:
```bash
uv run python modules/12-canary-router/canary.py rollout
```
```
baseline: error 1.00%, SLO violation 2.00%; H1 ratio 2.0, alpha_total 0.05, beta 0.2/step, 200 runs per row

healthy (same rates)
  progressive 1/5/25/50%  promoted  96.0% | median requests   82,300, on canary  4,294 | excess bad p50     0 p90     0
  single step at 50%      promoted  96.5% | median requests    3,000, on canary  1,528 | excess bad p50     0 p90     0
  example progressive run: 1%:ok 5%:ok 25%:ok 50%:ok -> promoted

errors 3x
  progressive 1/5/25/50%  promoted   0.0% | median requests   42,600, on canary    425 | excess bad p50     9 p90    16
  single step at 50%      promoted   0.5% | median requests    1,600, on canary    792 | excess bad p50    16 p90    26
  example progressive run: 1%:ROLLBACK -> rolled_back

latency: SLO violations 2x
  progressive 1/5/25/50%  promoted   0.0% | median requests   57,400, on canary    575 | excess bad p50    12 p90    27
  single step at 50%      promoted   6.5% | median requests    1,800, on canary    895 | excess bad p50    18 p90    37
  example progressive run: 1%:ROLLBACK -> rolled_back

slightly worse (errors 1.2x)
  progressive 1/5/25/50%  promoted  79.5% | median requests  109,800, on canary  5,624 | excess bad p50    11 p90    21
  single step at 50%      promoted  88.0% | median requests    3,800, on canary  1,898 | excess bad p50     4 p90     9
  example progressive run: 1%:ok 5%:ok 25%:ROLLBACK -> rolled_back
```

## Takeaways
- **Never peek at a fixed-sample test.** A dashboard check every minute with
  p < 0.05 rolled back a third of identical releases. People learn to ignore
  that alarm, and then the real regression gets through. Use a test designed
  for continuous monitoring (SPRT, mSPRT or always-valid p-values), or check a
  fixed test once at a pre-registered horizon.
- **Count bad events, not rates.** Conditioning on "a bad event happened" removes
  the unknown baseline rate. The same 20-line test covers 5xx errors, TTFT SLO
  violations and guardrail hits. It's also why the evidence you need is measured
  in *bad events* (around 60 at a 10% share), not in requests. At a 0.1% error
  rate the same decision takes 10× more traffic.
- **A small canary costs time, not exposure.** The share sweep shows the canary
  requests needed to catch a 2× regression fall from about 1,122 at 50% to about 500
  at 1%: as the baseline arm grows, it becomes a near-perfect reference. That's why
  the 1% start halves the harm from a 3× bad release (median 9 against 16 excess bad
  requests). The price is wall-clock time: 42,600 total requests to a decision
  instead of 1,600. With low traffic, start at 5–10%, not 1%.
- **Pick ρ deliberately, and own the indifference zone.** The test is tuned to
  catch 2×. A 1.2× regression still got promoted 80–88% of the time. That's not a
  bug: tuning for ρ = 1.2 needs about 19× more bad events per decision (Wald ASN
  1,158 vs 62 at a 10% share). Catch small
  regressions offline (module 08's eval gate) and use the canary for big,
  production-only failures.
- **Every guard and every step spends error budget.** Two guards × four steps
  means 8 tests. Without the α/8 split, healthy releases could roll back up to 8×
  more often. The healthy rows above promote 96% of the time, inside the 5% budget.
- **Fail closed at truncation.** If time runs out and the evidence leans towards
  harm, roll back. If there is no evidence at all (no errors), pass. Otherwise a
  perfect release can never finish.

### Mapping to real tooling
Argo Rollouts and Flagger already handle the traffic side: weights through a
service mesh or ingress, `setWeight`/`pause` steps, and automatic abort on a
failed analysis. Their stock analysis is threshold-based: a Prometheus query
compared with `successCondition` at each interval, with a `failureLimit`.
Thresholds are fine for "error rate > 5%" circuit breakers. They don't compare
arms, and checked every interval they inherit the same multiple-looks problem
at any tight threshold. The guard in this module fits a Rollouts
**`web` metric provider** (an AnalysisTemplate that calls an HTTP endpoint and
evaluates the JSON it returns): count bad events per arm from Prometheus, run
`Guard.observe`, and return `failed`/`passing`. Spinnaker's Kayenta compares
canary and baseline metric *distributions* (Mann-Whitney) at fixed intervals.
That is a different trade-off from the sequential approach here.

## Limitations
- **Independence.** Sticky routing makes requests from one user correlated. A
  power user hitting a canary-only bug in a retry loop produces a burst of
  dependent errors, which looks like stronger evidence than it is. Count unique
  users with errors, or cap events per key per window.
- **Stationarity within a step.** Diurnal shifts are fine, because both arms see
  them at the same moment (that's why a concurrent baseline beats "compare with
  yesterday"). A canary-only cold start (empty KV and prefix caches, JIT warm-up)
  is not. Give the canary a warm-up period before counting.
- Bonferroni across steps × guards is conservative. Alpha spending or a single
  mSPRT over the whole rollout would decide faster.
- One-sided by design: it detects *worse*, never declares *better*. Use an A/B
  test for improvement claims.
- The guards only see failures you can measure online. Quality regressions
  without an error signal (subtly worse answers) need shadow comparison, LLM-judge
  sampling or module 08's offline gate.
- The rollouts are simulations with Bernoulli traffic and fixed rates. The
  numbers show the trade-offs, not your system's actual detection times.

## Next
- Serve the guard as a small HTTP endpoint for an Argo Rollouts `web` metric
  provider, and add a `kind`-based end-to-end test.
- Read `@champion` / `@challenger` from module 11's registry, so a rollback also
  moves the registry pointer.
- Per-user event capping and a cold-start warm-up window.
