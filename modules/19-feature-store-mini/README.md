# 19 · feature-store-mini

**Production question:** my training set is "point-in-time correct". Why does the model
score 0.96 AUC offline and 0.92 in production, and which historical join actually
reproduces what the online store served?

"Point-in-time correct" usually means *no feature row with an event time after the
label's timestamp*. That rules out the obvious leak, but it is not the same as
*what serving saw*. A feature can be true of time `t` and still not exist anywhere
until hours (a daily batch job) or weeks (a backdated chargeback correction) later.
The online store only gets it when a materialization run or a push delivers it.
This module builds the three pieces that determine that gap and measures it:

- `fstore.py`: an offline store, a point-in-time join with every mode in one
  O((n+m) log) sweep, batch materialization (Feast `materialize-incremental` semantics
  and a fix), stream push, an online-store replay, and a row-level skew audit.
- `fs_sim.py`: a card-fraud scenario with a streaming, a daily-batch and a backdated
  feature view. It trains a model on each join and scores it on offline features and
  on what was actually served.

Standard library only.

## Approach

### One join, four definitions of "available"
Each offline row has `event_ts` (when the value is true, Feast `timestamp_field`) and
`created_ts` (when it was written, Feast `created_timestamp_column`). For an entity
query at time `t`:

```
eligible(row, t)  <=>  t >= eligible_at(row)              (or > for a strict boundary)
pick              =    argmax (event_ts, created_ts) over eligible rows
null if           pick.event_ts < t - ttl                 (TTL is relative to each query)
```

| mode | `eligible_at(row)` | what it is |
|------|--------------------|------------|
| `event` | `event_ts` | Feast `get_historical_features` default. `created_ts` only breaks ties |
| `event`, strict | `event_ts`, with `<` | a common "fix": exclude rows stamped exactly at `t` |
| `created` | `max(event_ts, created_ts)` | Feast `filter_by_created_timestamp=True` (adds `created_timestamp <= entity_timestamp`) |
| delivery log | `max(event_ts, first delivery time)` | what the online store actually had |

The argmax is taken over *visible* rows, so the TTL check only needs the winner: if the
newest visible row is older than `t - ttl`, every visible row is. That is why one sweep
per entity (rows sorted by `eligible_at`, queries sorted by `t`, running max) gives
the same answer as Feast's filter-then-max. `pit_join_bruteforce` implements the
filter-then-max definition, and the tests check the two agree on randomized views with
duplicate event times, corrections, rows created before their event time, and TTL 0.

### Serving = join on the delivery clock
The online store keeps, per entity, the delivered row with the largest
`(event_ts, created_ts)` (write-if-newer). That is the same argmax, applied to rows as
they arrive. So:

```
serve(queries, deliveries)  ==  pit_join(queries, view, available = first delivery time)
```

That holds for any delivery schedule (incremental or created-window materialization,
push with lag). The tests check it on 20 random views x 3 schedules. It breaks under
`last_write` policy, where a late, older row overwrites a newer one (also tested).
This identity turns "training/serving skew" from a vague worry into something you can
measure row by row: join with the delivery log and diff.

### Materialization
`materialize(view, runs, strategy, lookback)` simulates a schedule of batch runs:

- `event_window` follows Feast `materialize-incremental`: run *k* starts at the previous
  run's end (`most_recent_end_time` in the registry). It selects rows whose **event**
  timestamp is `BETWEEN start AND end` from the offline store as it is at `end`, and
  writes the latest row per entity (checked in Feast's `feature_store.py` and the
  Postgres offline store's `pull_latest_from_table_or_query`).
  A row written *after* the run whose window covered its event time is never selected.
  It is **lost** from the online store, even though the offline store and every training
  join can see it. `lookback` widens each window backwards (explicit `materialize START
  END` with overlap). A row is recovered only if
  `lookback >= (write delay rounded up to the next run) - run interval`.
- `created_window` selects by write time, `max(event_ts, created_ts)` in `(prev, end]`.
  It loses nothing.

Rows written after the last run are reported as `pending`, not lost.

### The scenario
400 users, 14 days, about 6 transactions/user/day. 6% of users suffer an account
takeover (ATO): 15-45 fraudulent transactions within 6 hours. 0.2% background fraud.
Each transaction is a request. Three views:

| view | computed | `event_ts` | `created_ts` | online via | TTL |
|------|----------|------------|--------------|------------|-----|
| `txn_1h` | per transaction, count in `(t-1h, t]` **including it** | txn time | +Exp(20 s) | push | 1 h |
| `txn_1d` | daily batch, yesterday's count | window end, 00:00 | 02:00-04:00 (10% of days 06:00-10:00) | hourly materialization | 2 d |
| `chargebacks` | backdated correction when a chargeback lands | **the fraud txn's time** | +3-30 days | push | 30 d |

Logistic regression (IRLS, standard library) on `log1p` of the three features. Train on
days 0-9, test on days 10-13. The training set is built after every chargeback has
landed. Each model gets two scores: test AUC on its own join's features (what offline
evaluation reports) and on what the online store served (what production gets).

## Usage

```bash
uv run python modules/19-feature-store-mini/fstore.py           # 2-row worked example
uv run python modules/19-feature-store-mini/fs_sim.py           # full experiment
uv run python modules/19-feature-store-mini/fs_sim.py --seeds 10
uv run python modules/19-feature-store-mini/fs_sim.py --materialize event_window --lookback-hours 3
```

Worked example. One user, daily batch rows stamped at 00:00, written at 02:10 and 02:40,
hourly materialization:

```
  query time               event join             created join     online (incremental)  online (created-window)
    d0 01:00                        3                        -                        -                        -
    d1 00:30                       41                        3                        -                        3
    d1 02:50                       41                       41                        -                        3
    d1 03:01                       41                       41                        -                       41
incremental materialization lost 2 of 2 rows
```

At d0 01:00 the event join returns a value nobody had until 02:10. At d1 02:50 even the
`created` join is ahead of serving, because the 02:40 row only goes online at the
03:00 run. Incremental materialization never delivers either row.

Full experiment (seed 7, created-window materialization):

```
34444 transactions (714 fraud), train 24534 / test 9910; materialization=created_window lookback=0h; txn_1d rows lost by materialization: 0 of 5600

mismatch vs what the online store served (all requests)
training join               txn_1h    txn_1d  chargebacks
event (Feast default)       100.0%     14.6%        11.3%
event, strict <               0.2%     14.6%        11.0%
created <= t                  0.0%      1.8%         0.0%
delivery log                  0.0%      0.0%         0.0%

test AUC of a model trained on each join
training join             offline eval  production     gap
event (Feast default)            0.962       0.922  +0.041
event, strict <                  0.923       0.922  +0.002
created <= t                     0.920       0.918  +0.001
delivery log                     0.918       0.918  +0.000

event join vs serving, rows where training saw a *newer* row than serving: txn_1h 8062 (median lead 0.44h), txn_1d 4621 (median lead 24.00h), chargebacks 445 (median lead 1.30h)
```

Across 10 seeds:

```
10 seeds; txn_1d rows lost per run: 0-0
training join               offline eval      production      gap (min..max)
event (Feast default)              0.965           0.931    +0.020..+0.051
event, strict <                    0.938           0.933    -0.002..+0.021
created <= t                       0.933           0.932    -0.000..+0.003
delivery log                       0.932           0.932    +0.000..+0.000
```

Incremental (event-window) materialization of the daily view, seed 7:

```
materialization=event_window lookback=0h; txn_1d rows lost by materialization: 5200 of 5600
materialization=event_window lookback=3h; txn_1d rows lost by materialization: 400 of 5600
materialization=event_window lookback=12h; txn_1d rows lost by materialization: 0 of 5600

training join               txn_1h    txn_1d  chargebacks     (lookback=0h)
event (Feast default)       100.0%     93.0%        11.3%
created <= t                  0.0%     92.1%         0.0%
delivery log                  0.0%      0.0%         0.0%
```

(5200 = all 13 due days. The 14th day's rows are written after the last run, so they
are pending, not lost.)

## Takeaways

- **The default event-time join disagrees with serving on 100% of requests for a
  per-event streaming feature.** The row computed from the request's own transaction has
  `event_ts == t`, so an inclusive as-of join picks it. Serving never can, because it is
  written about 20 s later. Training sees `count` and production sees the previous
  event's count. Every request is skewed, not just a few.
- **A strict `<` boundary fixes that case but not backdating.** With `<`, stream skew
  drops to 0.2%, but the chargeback view still leaks: corrections for *earlier*
  transactions in the same ATO burst are stamped before `t` and written days later.
  Backdated corrections and late-arriving facts need an availability filter.
  Adjusting the boundary doesn't fix them.
- **Offline evaluation overstated AUC by +0.020 to +0.051 with the default join,
  and by at most 0.003 with `created <= t`.** The leaky model puts positive weight on
  chargebacks, a feature that is almost always 0 online at the moment of fraud.
  Offline it looks excellent. In this scenario its production AUC ends up about the same
  as the honest model's (the 1h velocity feature carries both). So the damage is a
  wrong number in the launch review, and wrong feature importances, rather than a worse
  model. With a feature that matters more, the same mechanism costs real accuracy.
- **`filter_by_created_timestamp=True` is not exactly serving either.** It assumes a
  row is online the moment it is written. With hourly materialization, the daily view is
  still off for 1.8% of requests: those between the job finishing and the next run. Only
  the delivery log gives 0.0%. If you want exact replay, log deliveries (or the online
  store's write times) and join on them.
- **Incremental materialization silently dropped 13 of 13 days of the daily feature.**
  The job stamps rows at window end and finishes 2-4 h later, but each hourly run only
  looks at the last hour of event time. Training data is fine and online is empty, and
  no query on the offline store shows it. A 3 h overlap recovered every on-time day but
  still lost the one day the job ran 8 h late. Size the overlap from the
  **worst-case** write delay, or select by write time.
- **Skew audits should compare row identity, not values.** `skew()` compares which row
  each side returned. That separates "training saw a newer row" (future information,
  median lead 24 h for the daily view) from "serving had nothing" and from coincidental
  equal values.

## Limitations

- The sim is synthetic, with one feature view per behaviour and a small model. The AUC
  gaps show the mechanism. They don't predict your numbers.
- In-memory and single-process. The sweep is the algorithm a warehouse `ASOF JOIN` or
  Feast's window-function SQL implements, not a scalable engine.
- Online TTL and write policies differ between real online stores and versions. Here
  the TTL is enforced at read and the policy is explicit (`newer` / `last_write`).
- Materialization runs are instantaneous and never fail. A failed run under
  `event_window` loses its whole window unless the next run overlaps it.
- `FeatureRow` identity is `(entity, event_ts, created_ts)`. A correction must get a new
  `created_ts`.
- Labels are assumed known and correctly timestamped. Label delay (chargebacks as labels)
  is a separate problem.

## Next

- On-demand transformations computed at request time (no availability gap, but
  train/serve code skew).
- Emit the delivery log from a real online-store write path (Redis `SET` with the
  `(event_ts, created_ts)` version in a Lua compare-and-set) and audit it.
- Cross-check the join against DuckDB `ASOF JOIN` on the simulated data.
