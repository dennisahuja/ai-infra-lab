# 04 · Drift detector (PSI + KS → Prometheus)

**Question it answers:** *Has the input or prediction distribution of a
production model shifted away from what it was trained or validated on, and
how do you alert on that without paging people over sampling noise?*

A model's accuracy usually degrades silently. Ground-truth labels arrive days
or weeks later, if at all, so the earliest signal you can get is a change in the
**inputs** (data drift) or in the **outputs** (prediction drift). This module
compares a sliding window of live traffic against a frozen reference sample,
feature by feature, and exposes the result on `/metrics` so Prometheus can
alert on it like any other SLI.

Standard library only. Single file: [`drift.py`](drift.py).

## Approach

### Population Stability Index (PSI)
Bin the reference into `B` **equal-mass** (quantile) bins, then compare the
share of reference (`pᵢ`) and current (`qᵢ`) values in each bin:

```
PSI = Σᵢ (qᵢ − pᵢ) · ln(qᵢ / pᵢ)          = KL(q‖p) + KL(p‖q)   (symmetrised KL)
```

- The outer bins are open, `(−∞, e₁]` and `(e_k, +∞)`, so values outside the
  training range are counted, not dropped. That is often exactly the drift you
  care about.
- Empty bins get a floor of `1e-4` so the logarithm stays finite.
- Tied cut points are de-duplicated, so a feature that is 80% zeros gets fewer,
  wider bins instead of zero-width ones.
- Categorical features use category frequencies directly. A category that never
  appeared in the reference gets the floor `p`, so a new category with real
  traffic produces a large PSI.
- Usual thresholds: `< 0.1` ok, `0.1–0.25` warn, `≥ 0.25` drift.

**What PSI 0.1 / 0.25 means.** For a normal feature whose mean moves by `δ`
standard deviations, the continuous symmetrised KL is exactly `δ²`. So
PSI ≈ 0.1 is about a **0.32σ** mean shift and PSI ≈ 0.25 is about **0.5σ**.
Decile binning loses a little: 0.242 was measured against a theoretical 0.25.

**PSI noise floor.** With no drift at all, PSI is still positive from sampling
noise. For small differences `(q−p)·ln(q/p) ≈ (q−p)²/p`, and
`Var(qᵢ − pᵢ) ≈ pᵢ(1−pᵢ)(1/n + 1/m)`, so

```
E[PSI | no drift] ≈ (B − 1) · (1/n_current + 1/n_reference)
```

This is exported as `drift_psi_noise_floor`, so an alert can check that a PSI
is well above what the window size alone would produce.

### Two-sample Kolmogorov–Smirnov
`D = supₓ |F_ref(x) − F_cur(x)|`, computed in one merge pass over the sorted
samples. The pass steps past all copies of a value before comparing, so ties
are handled correctly. The p-value uses the asymptotic Kolmogorov distribution
`Q(λ) = 2 Σ (−1)^(k−1) e^(−2k²λ²)` with Stephens' correction
`λ = (√nₑ + 0.12 + 0.11/√nₑ) · D` and `nₑ = nm/(n+m)`.
D was cross-checked against `scipy.stats.ks_2samp` on 40 random cases,
including rounded (tied) data, and matched to 1e-16. The p-values agree closely.
The Stephens correction makes them slightly more conservative at small `n`.

### Streaming monitor
`DriftMonitor` keeps a `deque(maxlen=window)` per feature. A scrape of
`/metrics` triggers an evaluation: PSI (which drives `status`), plus KS and the
noise floor for numeric features. Missing values are left out of both tests and
reported separately as `drift_null_fraction`. If they weren't, a broken
upstream join that produces 30% nulls would either hide inside the
distribution or show up as a confusing "shift". Below `min_samples` the status
is `insufficient_data`, and PSI/KS are exported as `NaN`, so threshold
alerts can't fire on them.

## Usage

### Batch: compare two CSVs (exit code = worst severity, usable as a pipeline gate)
```bash
python drift.py compare train.csv live.csv
```
```
feature         kind               n  nulls     PSI    KS D      KS p  status
prompt_tokens   numeric         5000   0.0%   0.225   0.184  3.5e-118  warn
temperature     numeric         4750   5.0%   0.000   0.005         1  ok
model           categorical     5000   0.0%   0.455       -         -  drift
exit=2
```
Synthetic data: the mean of `prompt_tokens` (exponential) moved from 400 to
650, the `model` mix flipped from 2:1 small to 2:1 large, and `temperature`
picked up 5% nulls but kept the same distribution. The null rate is reported
and doesn't affect the test.

### Streaming: `/metrics` for Prometheus
```bash
python drift.py serve --port 9108 --shift-after 3000   # prompt_tokens mean 400 → 900
curl -s localhost:9108/metrics
```
Before the shift (t≈5s):
```
drift_psi{feature="latency_ms"} 0.007605840818797823
drift_psi{feature="prompt_tokens"} 0.006775755952570689
drift_psi{feature="region"} 0.0025262790053051025
drift_ks_pvalue{feature="latency_ms"} 0.097667967936369
drift_ks_pvalue{feature="prompt_tokens"} 0.3162220574128561
drift_psi_noise_floor{feature="prompt_tokens"} 0.00571623756582797
drift_window_samples{feature="prompt_tokens"} 1709.0
drift_severity{feature="prompt_tokens"} 0
```
After the 2,000-record window has filled with shifted traffic (t≈13s):
```
drift_psi{feature="prompt_tokens"} 0.29160077487953484
drift_ks_statistic{feature="prompt_tokens"} 0.21425000000000005
drift_ks_pvalue{feature="prompt_tokens"} 2.4609429064099264e-73
drift_psi_noise_floor{feature="prompt_tokens"} 0.00495
drift_severity{feature="prompt_tokens"} 2
```

An alert rule that needs drift to be sustained **and** well above the noise floor:

```yaml
groups:
  - name: model-drift
    rules:
      - alert: ModelInputDrift
        expr: |
          drift_psi > 0.25
          and drift_psi > 5 * drift_psi_noise_floor
        for: 30m
        labels:
          severity: ticket
        annotations:
          summary: "Input drift on {{ $labels.feature }} (PSI {{ $value | printf \"%.2f\" }})"
```

### Simulation: PSI vs KS, and the false-alarm problem
```bash
python drift.py demo
```
```
reference: N(0,1), n=50,000, 10 quantile bins, seed=7

1) Real shifts: PSI vs KS by current-window size
scenario                       n=500               n=5,000              n=50,000
                     PSI        KS p       PSI        KS p       PSI        KS p
no shift          0.0109        0.51    0.0007        0.99    0.0003        0.83
mean +0.05σ       0.0241        0.75    0.0059     4.6e-05    0.0026     5.6e-08
mean +0.1σ        0.0166        0.22    0.0152     2.2e-10    0.0105     1.7e-46
mean +0.25σ       0.0889       1e-08    0.0650     1.1e-46    0.0570    6.1e-212
mean +0.5σ        0.2819     6.1e-24    0.2290    5.8e-148    0.2424           0
std x1.25         0.0619      0.0053    0.0626     5.2e-14    0.0628     2.1e-64

2) No drift at all: PSI from sampling noise (200 trials per window size)
  window  theory E[PSI]  mean PSI   p99 PSI  P(PSI>=0.1)  P(KS p<0.05)
      50         0.1809    0.2465    0.9606        88.5%          8.5%
     100         0.0909    0.0935    0.2103        38.0%          3.0%
     200         0.0459    0.0452    0.1037         1.5%          4.5%
     500         0.0189    0.0188    0.0471         0.0%          4.5%
    2000         0.0054    0.0049    0.0102         0.0%          3.5%
(reference subsample n=10,000 for part 2)
```

## Takeaways
- **KS answers "is there a difference?", not "does the difference matter?".**
  A 0.05σ mean shift, which no model will notice, gets `p = 5.6e-08` at
  n=50k. At production volume every feature is "significantly" different from
  training. Alerting on `ks_p < 0.05` turns into permanent paging. Use the effect
  size (KS D or PSI) for alerting and keep the p-value as context.
- **PSI has the opposite failure: small windows look drifted.** With 10 bins and
  a 100-sample window, the no-drift PSI averages 0.09 and crosses the 0.1 "warn"
  line 38% of the time. The `(B−1)(1/n+1/m)` formula predicts the mean well
  (0.091 predicted vs 0.094 measured). So the right window size comes from
  the formula: keep the noise floor at least ~10× below the threshold. For B=10
  that means n ≳ 1,000 per evaluation window.
- **At very small n the approximation breaks, and the eps floor is why.** At
  n=50 each bin expects only 5 samples. About 5% of windows have an empty bin,
  and each of those adds ≈ 0.1·ln(0.1/1e-4) ≈ 0.69 to the PSI. That is why the
  mean is 0.25 instead of 0.18 and the p99 is 0.96. PSI on tiny windows is
  mostly noise from the floor value.
- **Decile PSI is weak against scale changes.** A 25% increase in standard
  deviation has a continuous symmetrised KL of 0.101, but decile PSI measures
  only 0.063. The change is in the tails, and equal-mass bins put just 10% of
  the mass in each tail. If tail behaviour matters (latency, token lengths),
  add finer tail bins or watch a p99 directly.
- **Report missingness separately.** A pipeline bug that nulls a feature is the
  most common "drift" incident, and it needs a different runbook from a real
  change in population.

## Limitations
- Univariate only. A change in the *joint* distribution with unchanged
  marginals, e.g. a correlation flip, is invisible here. Catching it needs a
  multivariate test (MMD, or a domain classifier) or monitoring the model's
  prediction distribution as its own feature.
- The KS p-value assumes continuous data. On discrete features (like
  `temperature` above) it is conservative. PSI on categories is the better test
  there.
- The reference is a frozen in-memory sample. A real deployment would store
  the reference histogram with the model version (see module 11, model-registry)
  and recompute it on retrain.
- Evaluation runs on scrape, so each scrape costs O(n log n) per numeric feature
  for the KS sort. That's fine for tens of features and thousands of samples,
  but large feature sets should evaluate on a timer and cache the result.
- With many features, some will cross a threshold by chance. Use a `for:`
  duration and an alert on "≥ k features drifting" rather than paging per
  feature.

## Next
- Prediction-drift helper for classifier score distributions, plus a
  label-delay-aware performance monitor once labels arrive.
- Multivariate drift via a domain classifier (AUC of reference-vs-current).
- A Grafana dashboard JSON for these metrics.
