# 11 · Model registry

**Question it answers:** *Which bytes are serving in production right now, how
did they get there, what were they trained on, and can we get back to the last
good version in one command, even when two pipelines promote at the same moment?*

A model registry looks like CRUD over a `models` table. The parts that matter
in production are the invariants:

1. **"Production" points at exactly one version per model.** It should never
   point at zero by accident, and never at two. Two pipelines finishing at the
   same moment is the usual way to break this.
2. **A version is immutable.** `ranker/7` means the same bytes forever, or
   rollback and audit mean nothing.
3. **Nothing reaches Production without evidence**, here a passing eval (for
   example module 08's gate).
4. **Lineage answers the incident question**: "this dataset was bad, which
   models in Production were built from it, including models derived from those
   models?"

This module is a small registry that enforces those invariants in SQLite,
inside the database where possible rather than in application code.

Standard library only (`sqlite3`, `hashlib`). Source: [`registry.py`](registry.py).
Tests: [`test_registry.py`](test_registry.py).

## Approach

### Content-addressed artifacts
Each file is streamed into `objects/ab/cdef…` under its SHA-256. The hash is
computed over the bytes actually copied, so there is no window where a file
could change between hashing and copying. The blob is written to a temp file,
made read-only, and published with `os.replace`, which is atomic, so readers
never see a partial blob. A version's identity is its **manifest digest**:

```
manifest_sha256 = sha256(json(sorted[(path, file_sha256, size), ...]))
```

This gives three properties for free:
- **Dedup.** A fine-tune that only changes `weights.bin` stores one new blob. The
  tokenizer and config are shared.
- **Idempotent registration.** A retried CI job that registers the same bytes gets
  `created=False` and the existing version number, instead of minting `v8`
  identical to `v7`.
- **Tamper and bit-rot detection.** `verify`/`fetch` re-hash every blob.

### Immutability and the one-Production invariant, enforced by SQLite
```sql
CREATE UNIQUE INDEX one_production_per_model ON versions(model) WHERE stage = 'Production';
CREATE TRIGGER versions_immutable BEFORE UPDATE OF model, version, manifest_sha256, ... ON versions
BEGIN SELECT RAISE(ABORT, 'model versions are immutable; register a new version'); END;
```
`stage` is the only mutable column. Versions, file lists, lineage edges and the
audit log reject `UPDATE`/`DELETE` through triggers. The tests run raw SQL
against them to check that a bug or a hand-run SQL statement cannot get around
the API.

### Promotion = one serialised transaction
```
None ──► Staging ──► Production ──► Archived ──► Staging
  └──────────────────────────────────►┘    (Archived → Production only via rollback)
```
`promote(ref, "Production")` runs inside `BEGIN IMMEDIATE`, which takes
SQLite's write lock *before* the read. In one transaction it:
1. re-reads the version's stage, so it acts on what is true now and not on what
   the caller saw a second ago,
2. checks the transition is allowed,
3. runs the **gate**: the *latest* eval of every required suite must have
   passed (a later failure overrides an earlier pass), and no dataset in the
   version's ancestry may be revoked,
4. archives the current Production version and promotes the new one,
5. appends audit events.

If the gate fails, the transaction rolls back and nothing changes, not even the
audit log. The partial unique index is the backstop if a future code path
forgets step 1.

### Rollback = "last known good", not "previous version number"
`rollback(model)` walks the audit log for versions that were Production before,
most recent first. It skips the current one and picks the first that **still**
passes the Production gate. A version whose golden eval has since been re-run
and failed, or whose training data has since been revoked, is skipped. If
nothing qualifies, it refuses and says why.

### Lineage as a DAG with recursive CTEs
Edges are `model:ranker/1 → dataset:<sha>` (`trained_on`) and
`model:ranker/1 → model:embedder/1` (`derived_from`). Datasets are identified
by content hash, not by URI: moving data from `s3://` to `gs://` doesn't create a
new dataset, and changing one row does. Ancestors and descendants come from
`WITH RECURSIVE ... UNION` with `MIN(depth)`. The graph is acyclic by
construction: a parent must exist before its child is registered, and edges are
append-only. That is why the recursion always terminates without a cycle guard.

`revoke_dataset(sha, reason)` marks the data revoked and returns every model
version downstream of it, transitively. `audit()` lists Production versions
built from revoked data. Wire it to an alert.

## Usage (real output)

```bash
uv run python modules/11-model-registry/registry.py demo
```
```
datasets: clicks-2026-11=efde2411482b  clicks-2026-12=715670b07344
register embedder/1: 2 new blob(s), 4.48 of 4.48 MiB stored
register embedder/2: 1 new blob(s), 4.00 of 4.48 MiB stored
register ranker/1: 2 new blob(s); CI retry -> ranker/1, created=False
register ranker/2: 1 new blob, 8.00 of 8.48 MiB stored (config + tokenizer deduplicated)
promote ranker/2 -> Production refused: ranker/2 cannot go to Production: missing eval 'golden'
promote ranker/2 -> Production; stages now: v1=Archived v2=Production
incident on v2 -> rollback: ranker/1
stages now: v1=Production v2=Archived
revoke clicks-2026-11 -> impacted: embedder/1[None], ranker/1[Production]
audit: ranker/1 is in Production but was built from revoked data: efde2411482b
rollback to last clean version -> ranker/2
stages now: v1=Archived v2=Production  audit problems: 0
try to restore ranker/1 -> no rollback target for ranker: ranker/1 has revoked datasets in lineage: efde2411482b
lineage of ranker/1:
  <- dataset:715670b07344
  <- model:embedder/1
    <- dataset:efde2411482b
flip one bit in a stored blob -> verify ranker/2: corrupted ['weights.bin']
store: 6 blobs, 24.48 MiB unique for 25.91 MiB across 4 versions
audit log: 20 events
```
`ranker/1` was trained only on December data, yet the November revocation
still reaches it, two hops away through `embedder/1`. A query that only looks
at a model's direct training data misses it.

The concurrency experiment: 8 threads, each with its own connection, start at a
barrier and each tries to make a different version Production.

```bash
uv run python modules/11-model-registry/registry.py race
uv run python modules/11-model-registry/registry.py race --jitter-ms 1 --trials 100
```
```
naive, forced interleaving (8 workers): 8 Production rows
naive, simultaneous start, no artificial gap: 200/200 trials ended with >1 Production row
registry (BEGIN IMMEDIATE + partial unique index): 0/20 trials violated the invariant; slowest 8-way race 86 ms
naive, random 0-1 ms gap between read and write: 100/100 trials ended with >1 Production row
```
"Naive" is the code most people write first: autocommit, `SELECT` the current
Production version, `UPDATE` it to Archived, `UPDATE` mine to Production. Each
statement is atomic on its own. The sequence isn't. With no artificial delay at
all, every trial ended with several Production rows, because all eight reads
finish before the first write commits. The registry path serialises the eight
promotions: exactly one winner, 7 archived, 8 promotion events, and an audit
log in which each promotion archived the previous winner.

CLI for real use:
```bash
R="--root .registry"
sha=$(uv run python registry.py $R dataset data/train/ s3://bucket/train/2026-12)
uv run python registry.py $R register ranker out/model/ --dataset $sha --parent embedder/2 --commit $GIT_SHA
uv run python registry.py $R promote ranker/3 staging
uv run python registry.py $R eval ranker/3 golden pass        # e.g. from module 08's exit code
uv run python registry.py $R promote ranker/3 production       # exit 1 + reason if refused
uv run python registry.py $R fetch ranker@production /models/ranker   # verified download
uv run python registry.py $R rollback ranker --reason "p99 regression"
uv run python registry.py $R audit                              # exit 1 if Production has revoked lineage
```

## Takeaways
- **Put the invariant in the database.** "At most one Production per model" is a
  one-line partial unique index. Application code that checks first and then
  writes fails every time the check races (200/200 above). The index also
  catches the future code path, or the hand-run SQL during an incident, that
  bypasses your API.
- **Take the write lock before the read, not after.** In SQLite a deferred
  `BEGIN` takes no write lock until its first write, so two transactions can
  both read "v3 is Production" and decide on that basis (in WAL mode the loser
  then gets `SQLITE_BUSY` on upgrade instead of waiting). `BEGIN IMMEDIATE` is the equivalent of `SELECT ... FOR UPDATE` on
  the model row in Postgres.
- **Rollback must re-check the gate.** "Go back to the previous version" is wrong
  once the previous version's data has been revoked or its eval no longer
  passes. Treat rollback as "last known good under today's policy".
- **Lineage must be transitive and content-addressed.** A data incident reaches
  models through embeddings, distillation teachers and fine-tune bases. Without
  content hashes you can't tell whether `s3://.../train/` today is the data the
  model saw.
- **Idempotent registration is what makes CI retries safe.** Hash the content,
  not the run ID.
- **Stages vs aliases.** MLflow deprecated fixed model stages in 2.9 in favour of
  free-form aliases (`@champion`) and tags. The mechanics here carry over
  directly: an alias is a pointer that should be unique per model, moved
  atomically and recorded in an audit log. Swap the `stage` column for an
  `aliases(model, alias, version)` table with `PRIMARY KEY(model, alias)`.

## Limitations
- **Single node.** SQLite allows one writer at a time, which is fine for a registry
  (promotions are rare) but not a shared service across regions. In
  Postgres, use the same partial unique index plus `SELECT ... FOR UPDATE`.
- Blobs live on the local filesystem. A real deployment puts them in object
  storage, where a content-addressed key makes uploads idempotent too.
  Blobs from failed registrations are never garbage-collected.
- The append-only triggers stop accidents, not a malicious admin with file
  access. Tamper evidence needs hash-chained events or an external log.
  Signing artifacts is module 27.
- No access control: anyone who can call `promote` is an `actor`. In
  practice, gate Production promotion behind CI identity plus approval.
- The race numbers come from Python threads on one machine (macOS, SQLite 3.53).
  They show the failure mode exists, not how often it happens in your system.
  In real pipelines the read-to-write gap is bigger (network, eval scripts),
  which makes the race more likely, not less.

## Next
- `aliases` table (`@champion`, `@challenger`) next to stages, feeding module 12's canary router.
- Hash-chained audit events for tamper evidence.
- Postgres backend with the same tests.
