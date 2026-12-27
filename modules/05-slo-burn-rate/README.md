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

It also generates the rules that make this cheap enough to run at scale:
long windows **derived** from a 5m recording rule, plus an error-budget-remaining
series and a Grafana dashboard. It measures what the derivation costs in accuracy,
including the common shortcut (averaging 5m *ratios*) that quietly misweights
diurnal traffic.

Standard library only. Single file: [`burnrate.py`](burnrate.py). Generated rules
and dashboard: [`examples/`](examples).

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

### Derived windows: ratio of sums, not average of ratios
The exact 3d window, `rate(llm_requests_total{...}[3d])`, reads every raw sample of
every series over three days, on every evaluation. `--mode derived` records two
base-window series per SLO, `slo:sli_error:rate5m` and `slo:sli_total:rate5m`, and
builds every longer window from them:

```
ratio_W = sum_over_time(slo:sli_error:rate5m[W]) / sum_over_time(slo:sli_total:rate5m[W])
```

That is a ratio of sums. Each 5m interval counts in proportion to its traffic,
like the exact `rate()/rate()`. The tempting alternative is
`avg_over_time(slo:sli_error:ratio_rate5m[W])`, an average of ratios. That is what
Sloth's default generator emits for its 30d period window (`sum_over_time /
count_over_time` over the 5m ratio). Its alert windows stay on raw `rate()`. The
average of ratios gives a 3 a.m. interval at 40% of mean traffic the same weight as
the daily peak. Section 4 of the `derive` output shows what that does to paging.

Two things the derived form does change:
- **One base window of smear.** A sample of `rate5m` at time t covers (t−5m, t],
  so the derived window effectively spans W + 5m with ramped edges. Detection
  comes about 2 minutes later than with the exact form.
- **The base window must hold at least two scrapes.** `rate()` needs two samples
  inside its range. With a 5m scrape interval, `rate(x[5m])` is empty most of the
  time, and so is every window derived from it. (The exact 3d window would still
  work, which is how this goes unnoticed.)

### Error budget remaining
The period window is always derived, in both modes: an exact `rate(...[30d])` over
raw counters is the most expensive query an SLO can ask for. On top of it:

```
slo:objective:ratio{slo="…"}              = vector(S)
slo:error_budget:remaining_ratio{slo="…"} = 1 − slo:sli_error:ratio_rate30d / (1 − S)
```

The remaining budget is not clamped. −17% means 17% *over* budget, which is what
your error-budget policy needs to know. `ErrorBudgetExhausted` (ticket, `for: 15m`)
fires at ≤ 0. Use it as the deploy-freeze signal, not as a page.

### Dashboard
`python burnrate.py dashboard` emits [`slo_dashboard.json`](examples/slo_dashboard.json)
(Grafana, schemaVersion 39). It has a `$datasource` variable and a `$slo` variable
fed by `label_values(slo:objective:ratio, slo)`, then:
- stat panels: budget remaining, period SLI, objective, error-budget alerts firing;
- burn rate per window, with the policy burns (1, 6, 14.4) drawn as threshold lines;
- budget remaining over time, error ratio (5m, 1h) vs budget, and alert state.

Burn rate is `ratio / on(slo) (1 − slo:objective:ratio)`, so SLOs with different
objectives share one dashboard. It queries only `slo:*` records, never raw
counters, so it costs one series per panel query whatever the cardinality behind
it.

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

The derived variant ([`availability_slo_rules_derived.yml`](examples/availability_slo_rules_derived.yml))
adds `--mode derived`. Its alert rules are byte-identical to the exact ones, and
only the recording expressions change:
```yaml
      - record: "slo:sli_error:ratio_rate3d"
        expr: |
          sum_over_time(slo:sli_error:rate5m{slo="llm-gateway-availability"}[3d])
          /
          sum_over_time(slo:sli_total:rate5m{slo="llm-gateway-availability"}[3d])
```

```
$ promtool check rules examples/*.yml
Checking availability_slo_rules.yml
  SUCCESS: 13 rules found

Checking availability_slo_rules_derived.yml
  SUCCESS: 13 rules found

Checking ttft_slo_rules.yml
  SUCCESS: 13 rules found
```
(10 recording rules: 2 base rates, 5 window ratios, the 30d ratio, objective and
budget remaining. 3 alerts: page, ticket, budget exhausted.)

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

### Exact vs derived vs average of ratios
```bash
python burnrate.py derive --seed 7
```
Same demo month. Every window is computed three ways from the same minute-level
counts: exact, ratio of sums over 5m rates (this module's derived mode), and
average of 5m ratios. The 5m rates are recorded every minute.
```
objective 99.900% over 30d, seed=7, demo traffic (diurnal +-60%)
base window 5m, evaluated every minute; errors in burn-rate units (ratio / budget)

1) |window ratio - exact| / budget, every minute with a full window
  window   ratio of sums: p50     p99     max   avg of ratios: p50     p99     max
     30m               0.0161   0.596   68.43               0.0162   0.756   66.74
      1h               0.0082   0.749   35.26               0.0083   0.805   33.38
      6h               0.0017   0.146    8.43               0.0057   1.788   11.12
      3d               0.0002   0.007    0.60               0.1318   0.554    0.68

2) error budget remaining at the end of the 30d period
   exact            -17.46%
   ratio of sums    -17.46%
   avg of ratios    -13.67%

3) MWMBR on the demo incidents: detection / reset (+re-fires), per method
page                             exact     ratio of sums     avg of ratios
--------------------------------------------------------------------------
full outage 8m                0m / 29m          2m / 33m          2m / 33m
3% errors 2h                 28m / 24m         30m / 26m         29m / 26m
0.8% errors 10h         2.3h / 0m (+1)    2.4h / 0m (+1)    2.4h / 0m (+1)
0.25% errors 36h                missed            missed            missed
0.12% errors 3d             22.3h / 0m        22.4h / 0m            missed
episodes / false                 7 / 2             7 / 2             6 / 2

ticket                           exact     ratio of sums     avg of ratios
--------------------------------------------------------------------------
full outage 8m          1m / 6.0h (+3)    3m / 6.0h (+3)    1m / 6.0h (+2)
3% errors 2h                    missed            missed        82m / 5.9h
0.8% errors 10h       3.6h / 5.6h (+1)  3.7h / 5.7h (+1)  6.0h / 5.5h (+7)
0.25% errors 36h           9.3h / 4.2h       9.3h / 4.3h      10.3h / 3.7h
0.12% errors 3d       30.2h / 48m (+2)  30.3h / 50m (+2)  32.0h / 81m (+1)
episodes / false                10 / 0            10 / 0            15 / 0

4) same incident at the daily traffic peak (1.6x mean) vs trough (0.4x),
   no noise, 0.02% background: page detection time per method
incident              at   budget           exact   ratio of sums   avg of ratios
2% for 1h           peak    4.44%             43m             45m             45m
2% for 1h         trough    1.11%             43m             45m             45m
1% for 4h           peak    8.77%            3.4h            3.4h            3.6h
1% for 4h         trough    2.34%          missed          missed            3.7h

5) samples read per evaluation, assuming 500 raw counter series per SLO
   (codes x pods x models), 15s scrape, 60s rule evaluation
  window   exact (raw)  derived (2 records)   ratio
      6h       720,000                  720   1000x
      3d     8,640,000                8,640   1000x
     30d    86,400,000               86,400   1000x
```
The large maxima in section 1 are edge effects, not bias. They come from the
minutes around the 8-minute full outage (burn 1000), where the 5m smear moves up
to 5 minutes of a 1000x spike in or out of a 30m window. Both derived forms share
them. The p99 is what to compare. Section 5 is arithmetic on the stated
assumptions, not a measurement: samples = series × window / interval. The ratio
is 500 series × 4 scrapes per evaluation / 2 records.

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

The same three scenarios run against the **derived** rules. Page and ticket fire
at the same checkpoints, except the latency page, which is checked at +23m instead
of +20m to allow for the base-window smear. The slow burn uses 1m samples, since a
5m scrape would leave the 5m base rate empty.

**Budget and dashboard**, in both modes:
- Steady 0.05% errors on 99.9% for a day: every window's burn is 0.5 (to 1e-9),
  the budget remaining is exactly 50%, `ErrorBudgetExhausted` is silent, and
  *every dashboard query* (with `$slo` substituted) returns exactly one series.
- 0.2% errors: the budget remaining is −100%. `ErrorBudgetExhausted` is pending at
  10m and firing at 30m, with the rendered annotation checked. The "Alert state"
  panel query returns both firing alerts (burn ticket + exhausted).

The dashboard tests also check that panels don't overlap and fit the 24-column
grid. They check that every `slo:*` name a panel reads is produced by the
generator in all four SLI × mode combinations, and that no panel queries raw
counters. The JSON has not been loaded into a live Grafana with data behind it.
The queries are verified in Prometheus. The rendering is not.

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
- **Derive long windows as a ratio of sums, and it costs you about 2 minutes.**
  The derived 3d window is within 0.007 burn units of exact at p99, and the 30d
  budget matches to the hundredth of a percent (−17.46% both). Every demo incident
  is caught or missed exactly as with the exact rules, with identical episode and
  false-alarm counts. Detection is 1–2 minutes later. In exchange, each evaluation reads 2 series instead of all raw series:
  1000x fewer samples under the stated assumptions.
- **Averaging 5m ratios is not a cheaper version of the same thing. It answers
  a different question.** On diurnal traffic it reported **−13.67%** budget
  remaining against a true **−17.46%**, hiding about a fifth (22%) of the overspend,
  because the big incidents happened when traffic was high. It opened a ticket
  for the 3%/2h incident that exact correctly skipped (4.1% of budget, under the
  10% bar). It flapped the 0.8% ticket 7 extra times. The cleanest case: 1% errors
  for 4h **paged at the 3 a.m. trough** (2.3% of budget, below the page row's 5%),
  and at the peak, where the same incident spent 8.8% of budget, it paged 13
  minutes *later* than exact. It weighs time, not users. If you want a
  time-weighted SLO ("minutes of badness"), define one on purpose. Sloth ships a
  `denominator_corrected_rules` contrib plugin for exactly this seasonal-traffic
  problem.
- **The 1h window barely cares.** A 2%/1h incident paged at 43m (exact) at peak
  and trough alike. Within an hour, traffic is nearly flat, and both derived
  forms have the same p99 error (0.75 vs 0.81 burn units), which is smear, not
  weighting. At 6h, averaging is 12x worse than the ratio of sums (p99 1.79 vs
  0.15). At 3d it is about 80x worse (0.554 vs 0.007). The 6h/3d/30d windows,
  which drive tickets and budget policy, are where weighting matters.

## Limitations
- Derived windows read the recording rule's own history. A rule that was added,
  renamed or relabelled yesterday has only one day of 3d/30d window. After a
  Prometheus outage the gap is missing from the sum, and the window is computed
  over the traffic that was recorded. Both differ from the exact form, which
  re-reads raw counters.
- **Retention bounds the period window.** Prometheus' default TSDB retention is
  15 days. A `[30d]` range over 15 days of data silently returns a 15-day SLI and
  budget. Set `--storage.tsdb.retention.time` ≥ the SLO period, or evaluate these
  rules in long-term storage (Thanos/Mimir ruler).
- The 30d window is a rolling window, not a calendar month. Budget "resets" are
  gradual, as old errors roll out.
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
- The simulator's "derived" windows use exact minute counts for the 5m base,
  without `rate()` extrapolation. promtool covers the real engine, but only on
  synthetic step inputs.
- The dashboard's queries are tested in Prometheus. Its rendering in Grafana is
  not (schemaVersion 39; newer Grafana migrates it on load).

## Next
- Consume `slo:error_budget:remaining_ratio` from module 08's release gate (a
  deploy freeze when the budget is below X%).
- Native-histogram latency SLIs via `histogram_fraction()`, for any threshold.
- A `kind` + Prometheus + Grafana end-to-end test that renders the dashboard
  against recorded data.
