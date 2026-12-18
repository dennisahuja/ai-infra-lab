# 05 · SLO burn-rate alerting (multi-window, multi-burn-rate)

**Question it answers:** *Your LLM gateway has a 99.9% availability SLO and a
"99% of requests get a first token in under 500 ms" SLO. Which alert rules page
someone within minutes for a real outage, open a ticket for a slow leak, and stay
quiet through the brief error spikes every production service has?*

Every simple rule fails one of those three. "Error ratio > 0.1% over 5m" pages
several times a day on noise. "Error ratio > 1.44% over 1h" catches outages, but it
keeps firing for an hour after recovery and never sees a 0.25% leak that empties
the monthly budget in 12 days. This module implements the multi-window,
multi-burn-rate (MWMBR) policy from the
[Google SRE Workbook, ch. 5](https://sre.google/workbook/alerting-on-slos/). It
generates Prometheus rules for it, tests them inside Prometheus' own rule engine
with `promtool`, and measures the policy against the simpler rules in a 30-day
simulation.

Standard library only. Single file: [`burnrate.py`](burnrate.py). Generated rules:
[`examples/`](examples).

## Approach

### Burn rate
With objective `S`, the error budget is `1 − S` (0.1% of requests for 99.9%).
The **burn rate** is how fast you spend it relative to "exactly on budget":

```
burn = error_ratio / (1 − S)
```

At burn 1 the budget lasts exactly the SLO period. At burn 14.4 a 30-day budget
is gone in 50 hours. To alert when a fraction `f` of the budget has been spent
within window `W`, the threshold is `burn = f · period / W`:

| severity | budget spent | long window | short window | burn (30d) | error ratio at 99.9% |
|----------|-------------:|------------:|-------------:|-----------:|------------------:|
| page     | 2%           | 1h          | 5m           | 14.4       | 1.44%             |
| page     | 5%           | 6h          | 30m          | 6          | 0.6%              |
| ticket   | 10%          | 3d          | 6h           | 1          | 0.1%              |

`workbook_policy()` derives the burns from the budget fractions, so a 28-day
period gives 13.44 instead of a hard-coded 14.4.

### Detection time, closed form
After a step from 0 to error ratio `e`, a trailing window of length `W` averages
`e·t/W` at `t ≤ W` minutes. It crosses `burn·(1 − S)` at

```
t_detect = burn · (1 − S) · W / e          (never, if e ≤ burn · (1 − S))
```

A row needs both windows over threshold, so it fires at the later of the two
times, which is almost always the long window. Divide by the time to exhaust the
budget (`period·(1 − S)/e`) and `e` cancels: **every page from a given row fires
after the same share of the budget is spent** (2% or 5%), whatever the error
ratio. The window sets *how much* budget you are willing to lose before paging.
The burn rate only sets which incidents qualify.

### Why two windows
The long window keeps the alert from firing on noise: one bad minute is diluted
across an hour. The short window lets the alert **reset** soon after recovery.
Once errors stop, the 5m average drops below threshold within 5 minutes, even
though the 1h average stays high for another hour. Without it, the alert stays
up long after the fix, and an engineer can't confirm a mitigation by watching
the alert clear.

### Generated rules
- One recording rule per distinct window,
  `slo:sli_error:ratio_rate{5m,30m,1h,6h,3d}`, labelled `slo="<name>"`, so
  several SLOs share rule names and differ only by label.
- One `ErrorBudgetBurn` alert per severity. Rows of the same severity are joined
  with `or`, and PromQL's set matching (which ignores `__name__`) folds them into
  a single alert.
- **Availability SLI:** you pass `rate(errors)` and `rate(total)` queries with a
  `$window` placeholder.
- **Latency SLI** on a classic histogram:
  `1 − rate(bucket{le="0.5"}) / rate(count)`. The threshold must be an existing
  bucket boundary. Since Prometheus 3.0, `le` values are normalised to float form
  at ingestion (`le="1"` becomes `le="1.0"`; see the
  [migration guide](https://prometheus.io/docs/prometheus/3.0/migration/)), so the
  generator writes `1.0`. A hand-written `le="1"` silently matches nothing, and
  that alert can never fire.

## Usage

### Error budget
```bash
python burnrate.py budget --objective 0.999
```
```
objective 99.9000% over 30d: error budget 0.1000% of requests
= 43.2 minutes of full outage (0.72h) if traffic is uniform
```

### Generate rules
```bash
python burnrate.py rules --slo llm-gateway-availability --objective 0.999 \
  --error-query 'sum(rate(llm_requests_total{job="llm-gateway",code=~"5.."}[$window]))' \
  --total-query 'sum(rate(llm_requests_total{job="llm-gateway"}[$window]))'
```
```yaml
  - name: "slo-llm-gateway-availability-alerts"
    rules:
      - alert: "ErrorBudgetBurn"
        expr: |
          (
            slo:sli_error:ratio_rate1h{slo="llm-gateway-availability"} > 0.0144
            and
            slo:sli_error:ratio_rate5m{slo="llm-gateway-availability"} > 0.0144
          )
          or
          (
            slo:sli_error:ratio_rate6h{slo="llm-gateway-availability"} > 0.006
            and
            slo:sli_error:ratio_rate30m{slo="llm-gateway-availability"} > 0.006
          )
        labels:
          severity: "page"
          slo: "llm-gateway-availability"
```
(Excerpt. Full files: [`availability_slo_rules.yml`](examples/availability_slo_rules.yml)
and the TTFT latency SLO [`ttft_slo_rules.yml`](examples/ttft_slo_rules.yml),
generated with
`--latency-metric vllm:time_to_first_token_seconds --threshold 0.5 --selector 'model_name="llama-3.1-8b"'`.)

```
$ promtool check rules examples/*.yml
Checking examples/availability_slo_rules.yml
  SUCCESS: 7 rules found

Checking examples/ttft_slo_rules.yml
  SUCCESS: 7 rules found
```

### Closed-form detection times
```bash
python burnrate.py table --objective 0.999
```
```
objective 99.900%, period 30d, budget 0.100% of requests
policy: page 1h/5m > 14.4x (2% budget); page 6h/30m > 6x (5% budget); ticket 3d/6h > 1x (10% budget)

 error ratio    burn  budget gone in  page after  ticket after  budget spent at page
       0.05%     0.5         1440.0h      missed        missed                     -
       0.10%     1.0          720.0h      missed        missed                     -
       0.20%     2.0          360.0h      missed         36.0h                     -
       0.50%     5.0          144.0h      missed         14.4h                     -
       1.00%    10.0           72.0h        3.6h          7.2h                 5.00%
       2.00%    20.0           36.0h         43m          3.6h                 2.00%
       5.00%    50.0           14.4h         17m           86m                 2.00%
      10.00%   100.0            7.2h          9m           43m                 2.00%
     100.00%  1000.0             43m          1m            4m                 2.00%
```

### 30-day simulation: naive vs single window vs MWMBR
```bash
python burnrate.py simulate --seed 7
```
Minute-level traffic, 1,000 req/min on average with a ±60% daily cycle, binomial
errors on a 0.02% background, about one 1–3 minute blip per day at 25% errors, and
five incidents:
```
objective 99.900% over 30d, seed=7, 43,200,000 requests, 50,742 errors (117% of budget spent)
background 0.02% errors, ~1 blip/day of 1-3 min at 25% errors, diurnal traffic

Detection time (from incident start) / reset time (first alert still firing after
the incident ended) (+N = re-fires attributed to the same incident)
incident              budget  naive: 5m ratio > SLO      1h window > 14.4x             MWMBR page           MWMBR ticket
------------------------------------------------------------------------------------------------------------------------
full outage 8m         23.9%                0m / 4m               0m / 59m               0m / 29m         1m / 6.0h (+3)
3% errors 2h            4.1%                0m / 4m              28m / 31m              28m / 24m                 missed
0.8% errors 10h        17.5%                1m / 4m              2.3h / 0m         2.3h / 0m (+1)       3.6h / 5.6h (+1)
0.25% errors 36h       15.5%          0m / 0m (+15)                 missed                 missed            9.3h / 4.2h
0.12% errors 3d        21.9%         4m / 0m (+381)        22.3h / 0m (+1)             22.3h / 0m       30.2h / 48m (+2)

                              naive: 5m ratio > SLO      1h window > 14.4x             MWMBR page           MWMBR ticket
alert episodes                                  501                      6                      7                     10
false alarms (no incident)                      100                      1                      2                      0
total firing time                             99.3h                   5.0h                  11.0h                 119.3h
```
False alarms on seeds 1–5 (naive / 1h / MWMBR page / MWMBR ticket):
100/0/0/2, 102/0/0/2, 104/0/1/0, 97/0/0/1, 106/2/1/1.

An episode counts against an incident if it overlaps the incident or starts
within the strategy's longest window after it ends. After that, the incident's
errors have rolled out of every window the rule looks at.

### Tested in Prometheus itself
`test_burnrate.py` feeds the generated rules to `promtool test rules` with
synthetic counter series. It asserts that alerts fire at the times the formula
predicts:
- **Hard outage** after 2h healthy: no alert 1 minute before, page at +5m. With
  only 2h of history, the 6h and 3d windows see the outage as well, so the ticket
  fires alongside it.
- **0.5% leak** (5x) after 3 days healthy: nothing at +13h, ticket only at +16h
  (closed form: 14.4h). No page.
- **TTFT SLO at 99%**, with 50% of requests over 500 ms: ticket only at +14m, page
  at +20m (closed form: 0.144·60/0.5 = 17.3m).

CI installs a checksum-verified `promtool` and sets `REQUIRE_PROMTOOL=1`, so
these tests cannot pass by being skipped.

## Takeaways
- **The naive rule is unusable, and the numbers show why.** "5m error ratio >
  SLO" produced 501 alert episodes and 100 false alarms in a month (~3/day). Over
  10 seeded weeks of incident-free traffic it fired 273 times, against once for
  the MWMBR page rules. On the 0.12% leak it flapped 381 times. A rule that
  flaps like this gets muted, and after that it catches nothing.
- **The short window is what makes the alert reset.** After the 8-minute outage,
  the 1h-only rule kept paging for **59 minutes** after recovery. MWMBR cleared
  in **29 minutes**. That was the 6h/30m row, also tripped by the outage,
  waiting for its 30m window. A 1h/5m-only rule clears in ≤ 5 minutes (tested).
  Reset time is set by the short window of the slowest row that tripped.
- **Each row has a deliberate blind spot.** The 0.25% leak (burn 2.5) spent
  15.5% of the monthly budget and **never paged**, by design: at that rate a
  human has days, and the ticket arrived after 9.3h. The 3%/2h incident spent
  only 4.1%, below the ticket row's 10%-in-3-days bar, so it paged but opened no
  ticket. Pick the budget fractions first. The burn thresholds follow from them.
- **The closed form is a lower bound on how fast a window fills.** It assumes
  the window was empty before the incident. In production it never is: the
  ticket for the 0.25% leak fired at 9.3h instead of the formula's 28.8h,
  because the background errors and blips already in the 3d window covered part
  of the distance. The same effect hit the pages. The 0.8% incident paged at 2.3h
  instead of the formula's 4.5h, and the 0.12% leak (burn 1.2, which should
  never page) paged once. In both cases a routine 2–3 minute blip landed on top
  of the elevated baseline and pushed the 1h window over 1.44%.
  Background error rate is part of your alert threshold, whether you meant it or
  not.
- **Big incidents leave a ticket hangover.** After the outage, the 3d window
  stayed above 1x for days. Each later blip that pushed the 6h window over 0.1%
  re-opened the ticket (+3 re-fires). Route tickets to a queue that dedupes by
  `slo` label, or this looks like four separate problems.
- **Thresholds scale with the objective, detection times with them.** At 99% the
  page threshold is 14.4% errors, not 1.44%. A latency SLO with 50% slow requests
  takes 17 minutes to page, the same as a 99.9% availability SLO at 5% errors.

## Limitations
- `rate(...[3d])` over raw counters is expensive at high cardinality. Real
  deployments (Sloth, Pyrra) often derive the long windows from the 5m recording
  rule with `avg_over_time` or `sum_over_time`. That trades exact traffic
  weighting for cost. This module keeps the exact form.
- No-traffic periods produce `0/0 = NaN`, and comparisons with NaN are false, so
  the alert goes quiet at exactly the moment the service might be down. Pair the
  SLO with an absence or traffic-floor alert, e.g. `absent_over_time` or
  `rate(total[5m]) < X`.
- If no 5xx series exists yet, the error rate is *empty*, not 0, and so is the
  ratio. That's harmless for alerting, but dashboards show gaps. Seed the series
  with 0, or wrap the numerator in `(… or vector(0))`.
- The latency SLI needs a classic-histogram bucket at the threshold. Native
  histograms can use `histogram_fraction()` for arbitrary thresholds instead.
  That isn't generated here.
- The simulator evaluates exact per-minute window averages. Prometheus `rate()`
  extrapolates at window edges and is evaluated at scrape and rule intervals, so
  real fire times differ by a minute or two. The promtool tests use deliberately
  loose bounds for that reason.
- Budget remaining (`1 − ratio_rate30d / (1 − S)`) and error-budget policies
  (freeze deploys when it drops below X%) are not generated. Module 08
  (llm-eval-gate) is the natural place to consume them.

## Next
- Generate an error-budget-remaining recording rule and a Grafana dashboard.
- Derive the 3d and 6h windows from the 5m rule, and measure the error that
  introduces against the exact form.
