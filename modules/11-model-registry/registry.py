#!/usr/bin/env python3
"""A minimal, SQLite-backed model registry.

- Content-addressed artifact store (sha256), deduplicated across versions.
- Immutable, monotonically numbered model versions (enforced by triggers).
- Stage state machine None -> Staging -> Production -> Archived with a
  database-enforced "at most one Production version per model" invariant.
- Promotion gates: a passing eval for every required suite and no revoked
  data in the version's lineage.
- Lineage DAG (datasets -> model versions -> derived model versions) queried
  with recursive CTEs, for impact analysis when a dataset is revoked.
- Append-only audit log and rollback to the last known-good Production version.
- A race demo: naive check-then-act promotion vs BEGIN IMMEDIATE + partial
  unique index.

Standard library only.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import random
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

STAGES = ("None", "Staging", "Production", "Archived")

# Transitions callers may request through promote(). Archived -> Production is
# only reachable through rollback(), and only for versions that were
# Production before.
ALLOWED = frozenset(
    {
        ("None", "Staging"),
        ("None", "Archived"),
        ("Staging", "Production"),
        ("Staging", "Archived"),
        ("Production", "Archived"),
        ("Archived", "Staging"),
    }
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS blobs (
    sha256     TEXT PRIMARY KEY,
    size       INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS models (
    name        TEXT PRIMARY KEY,
    created_at  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS versions (
    id               INTEGER PRIMARY KEY,
    model            TEXT NOT NULL REFERENCES models(name),
    version          INTEGER NOT NULL CHECK (version >= 1),
    manifest_sha256  TEXT NOT NULL,
    stage            TEXT NOT NULL DEFAULT 'None'
                     CHECK (stage IN ('None', 'Staging', 'Production', 'Archived')),
    code_commit      TEXT,
    created_by       TEXT NOT NULL,
    created_at       REAL NOT NULL,
    metrics_json     TEXT NOT NULL DEFAULT '{}',
    UNIQUE (model, version)
);
-- The core invariant, enforced by the database rather than by application code.
CREATE UNIQUE INDEX IF NOT EXISTS one_production_per_model
    ON versions(model) WHERE stage = 'Production';
CREATE TABLE IF NOT EXISTS version_files (
    version_id  INTEGER NOT NULL REFERENCES versions(id),
    path        TEXT NOT NULL,
    sha256      TEXT NOT NULL REFERENCES blobs(sha256),
    size        INTEGER NOT NULL,
    PRIMARY KEY (version_id, path)
);
CREATE TABLE IF NOT EXISTS datasets (
    sha256          TEXT PRIMARY KEY,
    uri             TEXT NOT NULL,
    size            INTEGER NOT NULL,
    created_at      REAL NOT NULL,
    revoked_at      REAL,
    revoked_reason  TEXT
);
-- Lineage DAG. Nodes are 'dataset:<sha256>' or 'model:<name>/<version>'.
CREATE TABLE IF NOT EXISTS edges (
    child     TEXT NOT NULL,
    parent    TEXT NOT NULL,
    relation  TEXT NOT NULL,
    PRIMARY KEY (child, parent)
);
CREATE INDEX IF NOT EXISTS edges_by_parent ON edges(parent);
CREATE TABLE IF NOT EXISTS evals (
    id            INTEGER PRIMARY KEY,
    version_id    INTEGER NOT NULL REFERENCES versions(id),
    suite         TEXT NOT NULL,
    passed        INTEGER NOT NULL CHECK (passed IN (0, 1)),
    metrics_json  TEXT NOT NULL DEFAULT '{}',
    created_at    REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY,
    at          REAL NOT NULL,
    actor       TEXT NOT NULL,
    action      TEXT NOT NULL,
    subject     TEXT NOT NULL,
    from_stage  TEXT,
    to_stage    TEXT,
    reason      TEXT NOT NULL DEFAULT ''
);
CREATE TRIGGER IF NOT EXISTS versions_immutable
    BEFORE UPDATE OF model, version, manifest_sha256, code_commit, created_by,
                     created_at, metrics_json ON versions
BEGIN SELECT RAISE(ABORT, 'model versions are immutable; register a new version'); END;
CREATE TRIGGER IF NOT EXISTS versions_no_delete BEFORE DELETE ON versions
BEGIN SELECT RAISE(ABORT, 'model versions cannot be deleted; archive them'); END;
CREATE TRIGGER IF NOT EXISTS files_no_update BEFORE UPDATE ON version_files
BEGIN SELECT RAISE(ABORT, 'version files are immutable'); END;
CREATE TRIGGER IF NOT EXISTS files_no_delete BEFORE DELETE ON version_files
BEGIN SELECT RAISE(ABORT, 'version files are immutable'); END;
CREATE TRIGGER IF NOT EXISTS edges_no_update BEFORE UPDATE ON edges
BEGIN SELECT RAISE(ABORT, 'lineage is append-only'); END;
CREATE TRIGGER IF NOT EXISTS edges_no_delete BEFORE DELETE ON edges
BEGIN SELECT RAISE(ABORT, 'lineage is append-only'); END;
CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events
BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events
BEGIN SELECT RAISE(ABORT, 'audit log is append-only'); END;
"""


class RegistryError(Exception):
    """Base class for registry policy errors."""


class TransitionError(RegistryError):
    """The requested stage transition is not allowed."""


class GateError(RegistryError):
    """A promotion gate (eval or lineage) failed."""


@dataclass(frozen=True)
class VersionRef:
    model: str
    version: int
    stage: str
    manifest_sha256: str

    @property
    def node(self) -> str:
        return model_node(self.model, self.version)

    def __str__(self) -> str:
        return f"{self.model}/{self.version}"


@dataclass(frozen=True)
class Policy:
    """What a version needs before it can become Production."""

    required_suites: tuple[str, ...] = ("golden",)
    block_revoked_lineage: bool = True


@dataclass
class RegisterResult:
    ref: VersionRef
    created: bool
    new_blobs: int
    new_bytes: int
    total_bytes: int
    files: dict[str, str] = field(default_factory=dict)


def model_node(model: str, version: int) -> str:
    return f"model:{model}/{version}"


def dataset_node(sha: str) -> str:
    return f"dataset:{sha}"


def parse_ref(ref: str) -> tuple[str, str]:
    """'ranker/3' or 'ranker@production' -> (model, selector)."""
    for sep in ("@", "/"):
        if sep in ref:
            model, sel = ref.rsplit(sep, 1)
            if model and sel:
                return model, sel
    raise ValueError(f"expected <model>/<version> or <model>@<stage|latest>, got {ref!r}")


def sha256_file(path: Path, chunk: int = 1 << 20) -> tuple[str, int]:
    h, size = hashlib.sha256(), 0
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
            size += len(block)
    return h.hexdigest(), size


def manifest_digest(entries: Iterable[tuple[str, str, int]]) -> str:
    """Hash of the sorted (path, sha256, size) list: the identity of an artifact."""
    canon = json.dumps(sorted(entries), separators=(",", ":"))
    return hashlib.sha256(canon.encode()).hexdigest()


def collect_files(src: Path | dict[str, Path]) -> dict[str, Path]:
    """A directory (walked recursively) or an explicit {relative_path: file} map."""
    if isinstance(src, dict):
        out = {}
        for rel, p in src.items():
            rel_path = Path(rel)
            if rel_path.is_absolute() or ".." in rel_path.parts:
                raise ValueError(f"artifact paths must be relative and inside the artifact: {rel}")
            out[rel_path.as_posix()] = Path(p)
        return out
    src = Path(src)
    if src.is_file():
        return {src.name: src}
    files = {p.relative_to(src).as_posix(): p for p in sorted(src.rglob("*")) if p.is_file()}
    if not files:
        raise ValueError(f"no files under {src}")
    return files


class Registry:
    def __init__(self, root: str | Path, clock: Callable[[], float] = time.time):
        self.root = Path(root)
        self.objects = self.root / "objects"
        self.objects.mkdir(parents=True, exist_ok=True)
        self.clock = clock
        # isolation_level=None: we issue BEGIN IMMEDIATE ourselves so that the
        # read-check-write of a promotion holds the write lock from the start.
        self.db = sqlite3.connect(self.root / "registry.db", isolation_level=None, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> Registry:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @contextlib.contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield self.db
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        self.db.execute("COMMIT")

    def _event(self, actor, action, subject, from_stage=None, to_stage=None, reason=""):
        self.db.execute(
            "INSERT INTO events(at, actor, action, subject, from_stage, to_stage, reason)"
            " VALUES (?,?,?,?,?,?,?)",
            (self.clock(), actor, action, subject, from_stage, to_stage, reason),
        )

    # ------------------------------------------------------------ blobs

    def blob_path(self, sha: str) -> Path:
        return self.objects / sha[:2] / sha[2:]

    def _store_blob(self, src: Path) -> tuple[str, int, bool]:
        """Copy src into the store, hashing the bytes actually copied (no TOCTOU)."""
        tmp_dir = self.objects / "tmp"
        tmp_dir.mkdir(exist_ok=True)
        h, size = hashlib.sha256(), 0
        fd, tmp_name = tempfile.mkstemp(dir=tmp_dir)
        try:
            with os.fdopen(fd, "wb") as out, open(src, "rb") as f:
                while block := f.read(1 << 20):
                    h.update(block)
                    size += len(block)
                    out.write(block)
            sha = h.hexdigest()
            dest = self.blob_path(sha)
            if dest.exists():
                os.unlink(tmp_name)
                return sha, size, False
            dest.parent.mkdir(exist_ok=True)
            os.chmod(tmp_name, 0o444)
            os.replace(tmp_name, dest)  # atomic: readers never see a partial blob
            return sha, size, True
        except BaseException:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp_name)
            raise

    # ------------------------------------------------------------ datasets

    def register_dataset(self, src: Path | dict[str, Path], uri: str, actor: str = "ci") -> str:
        """Record a dataset by content hash. The data itself is not copied."""
        files = collect_files(src)
        entries = [(rel, *sha256_file(p)) for rel, p in files.items()]
        sha = manifest_digest(entries)
        size = sum(e[2] for e in entries)
        with self._tx() as db:
            cur = db.execute(
                "INSERT OR IGNORE INTO datasets(sha256, uri, size, created_at) VALUES (?,?,?,?)",
                (sha, uri, size, self.clock()),
            )
            if cur.rowcount:
                self._event(actor, "register_dataset", dataset_node(sha), reason=uri)
        return sha

    def revoke_dataset(self, sha: str, reason: str, actor: str = "ci") -> list[VersionRef]:
        """Mark a dataset revoked (bad labels, deletion request, licence) and return
        every model version downstream of it, transitively."""
        with self._tx() as db:
            row = db.execute("SELECT revoked_at FROM datasets WHERE sha256=?", (sha,)).fetchone()
            if row is None:
                raise KeyError(f"unknown dataset {sha[:12]}")
            if row["revoked_at"] is None:
                db.execute(
                    "UPDATE datasets SET revoked_at=?, revoked_reason=? WHERE sha256=?",
                    (self.clock(), reason, sha),
                )
                self._event(actor, "revoke_dataset", dataset_node(sha), reason=reason)
        return self.impacted_by(dataset_node(sha))

    # ------------------------------------------------------------ versions

    def register_version(
        self,
        model: str,
        src: Path | dict[str, Path],
        *,
        datasets: Iterable[str] = (),
        parents: Iterable[str] = (),
        code_commit: str | None = None,
        metrics: dict | None = None,
        actor: str = "ci",
    ) -> RegisterResult:
        """Store the artifact and create the next version of `model`.

        Registering byte-identical content again returns the existing version
        (created=False), so retried CI jobs don't mint duplicate versions.
        """
        if not model or "/" in model or "@" in model:
            raise ValueError(f"invalid model name {model!r}")
        files = collect_files(src)
        entries, new_blobs, new_bytes = [], 0, 0
        for rel, path in files.items():
            sha, size, new = self._store_blob(path)
            entries.append((rel, sha, size))
            new_blobs += new
            new_bytes += size if new else 0
        digest = manifest_digest(entries)
        total = sum(e[2] for e in entries)
        file_map = {rel: sha for rel, sha, _ in entries}
        datasets, parents = list(datasets), list(parents)

        with self._tx() as db:
            existing = db.execute(
                "SELECT version, stage FROM versions WHERE model=? AND manifest_sha256=?",
                (model, digest),
            ).fetchone()
            if existing:
                ref = VersionRef(model, existing["version"], existing["stage"], digest)
                return RegisterResult(ref, False, new_blobs, new_bytes, total, file_map)

            for ds in datasets:
                if not db.execute("SELECT 1 FROM datasets WHERE sha256=?", (ds,)).fetchone():
                    raise KeyError(f"unknown dataset {ds[:12]}; register it first")
            parent_nodes = []
            for p in parents:
                pm, pv = parse_ref(p)
                pref = self._resolve(pm, pv)
                parent_nodes.append(pref.node)

            now = self.clock()
            db.execute("INSERT OR IGNORE INTO models(name, created_at) VALUES (?,?)", (model, now))
            version = db.execute(
                "SELECT COALESCE(MAX(version), 0) + 1 FROM versions WHERE model=?", (model,)
            ).fetchone()[0]
            cur = db.execute(
                "INSERT INTO versions(model, version, manifest_sha256, code_commit, created_by,"
                " created_at, metrics_json) VALUES (?,?,?,?,?,?,?)",
                (model, version, digest, code_commit, actor, now, json.dumps(metrics or {})),
            )
            vid = cur.lastrowid
            for rel, sha, size in entries:
                db.execute("INSERT OR IGNORE INTO blobs(sha256, size) VALUES (?,?)", (sha, size))
                db.execute(
                    "INSERT INTO version_files(version_id, path, sha256, size) VALUES (?,?,?,?)",
                    (vid, rel, sha, size),
                )
            node = model_node(model, version)
            for ds in datasets:
                db.execute(
                    "INSERT INTO edges(child, parent, relation) VALUES (?,?,'trained_on')",
                    (node, dataset_node(ds)),
                )
            for pn in parent_nodes:
                db.execute(
                    "INSERT INTO edges(child, parent, relation) VALUES (?,?,'derived_from')",
                    (node, pn),
                )
            self._event(actor, "register", node, None, "None", code_commit or "")
        ref = VersionRef(model, version, "None", digest)
        return RegisterResult(ref, True, new_blobs, new_bytes, total, file_map)

    def _resolve(self, model: str, selector: str | int) -> VersionRef:
        sel = str(selector).lower()
        if sel.isdigit():
            row = self.db.execute(
                "SELECT * FROM versions WHERE model=? AND version=?", (model, int(sel))
            ).fetchone()
        elif sel == "latest":
            row = self.db.execute(
                "SELECT * FROM versions WHERE model=? ORDER BY version DESC LIMIT 1", (model,)
            ).fetchone()
        elif sel.capitalize() in STAGES:
            row = self.db.execute(
                "SELECT * FROM versions WHERE model=? AND stage=? ORDER BY version DESC LIMIT 1",
                (model, sel.capitalize()),
            ).fetchone()
        else:
            raise ValueError(f"bad selector {selector!r}")
        if row is None:
            raise KeyError(f"no version {model}@{selector}")
        return VersionRef(row["model"], row["version"], row["stage"], row["manifest_sha256"])

    def resolve(self, ref: str) -> VersionRef:
        return self._resolve(*parse_ref(ref))

    def _vid(self, model: str, version: int) -> int:
        row = self.db.execute(
            "SELECT id FROM versions WHERE model=? AND version=?", (model, version)
        ).fetchone()
        if row is None:
            raise KeyError(f"no version {model}/{version}")
        return row["id"]

    def files(self, ref: str) -> list[tuple[str, str, int]]:
        r = self.resolve(ref)
        rows = self.db.execute(
            "SELECT path, sha256, size FROM version_files WHERE version_id=? ORDER BY path",
            (self._vid(r.model, r.version),),
        ).fetchall()
        return [(x["path"], x["sha256"], x["size"]) for x in rows]

    def verify(self, ref: str) -> list[str]:
        """Re-hash every stored blob of a version; return the paths that don't match."""
        bad = []
        for path, sha, size in self.files(ref):
            blob = self.blob_path(sha)
            if not blob.exists() or sha256_file(blob) != (sha, size):
                bad.append(path)
        return bad

    def fetch(self, ref: str, dest: str | Path) -> VersionRef:
        """Materialise a version into dest, verifying every file on the way out."""
        r = self.resolve(ref)
        dest = Path(dest)
        for path, sha, size in self.files(ref):
            out = dest / path
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.blob_path(sha), out)
            if sha256_file(out) != (sha, size):
                raise RegistryError(f"integrity check failed for {r}:{path}")
        return r

    # ------------------------------------------------------------ evals

    def record_eval(
        self, ref: str, suite: str, passed: bool, metrics: dict | None = None, actor: str = "ci"
    ) -> None:
        with self._tx() as db:
            r = self.resolve(ref)
            db.execute(
                "INSERT INTO evals(version_id, suite, passed, metrics_json, created_at)"
                " VALUES (?,?,?,?,?)",
                (
                    self._vid(r.model, r.version),
                    suite,
                    int(passed),
                    json.dumps(metrics or {}),
                    self.clock(),
                ),
            )
            self._event(actor, "eval", r.node, reason=f"{suite}={'pass' if passed else 'fail'}")

    def _latest_evals(self, vid: int) -> dict[str, bool]:
        rows = self.db.execute(
            "SELECT suite, passed FROM evals WHERE id IN"
            " (SELECT MAX(id) FROM evals WHERE version_id=? GROUP BY suite)",
            (vid,),
        ).fetchall()
        return {r["suite"]: bool(r["passed"]) for r in rows}

    # ------------------------------------------------------------ lineage

    def ancestors(self, node: str) -> list[tuple[str, int]]:
        """Every upstream node with its shortest distance. The graph is a DAG by
        construction: parents must exist before a child, and edges are immutable."""
        rows = self.db.execute(
            """
            WITH RECURSIVE anc(node, depth) AS (
                SELECT parent, 1 FROM edges WHERE child = ?
                UNION
                SELECT e.parent, a.depth + 1 FROM edges e JOIN anc a ON e.child = a.node
            )
            SELECT node, MIN(depth) AS depth FROM anc GROUP BY node ORDER BY depth, node
            """,
            (node,),
        ).fetchall()
        return [(r["node"], r["depth"]) for r in rows]

    def descendants(self, node: str) -> list[tuple[str, int]]:
        rows = self.db.execute(
            """
            WITH RECURSIVE des(node, depth) AS (
                SELECT child, 1 FROM edges WHERE parent = ?
                UNION
                SELECT e.child, d.depth + 1 FROM edges e JOIN des d ON e.parent = d.node
            )
            SELECT node, MIN(depth) AS depth FROM des GROUP BY node ORDER BY depth, node
            """,
            (node,),
        ).fetchall()
        return [(r["node"], r["depth"]) for r in rows]

    def impacted_by(self, node: str) -> list[VersionRef]:
        out = []
        for n, _ in self.descendants(node):
            if n.startswith("model:"):
                m, v = n[len("model:") :].rsplit("/", 1)
                out.append(self._resolve(m, v))
        return out

    def revoked_ancestry(self, model: str, version: int) -> list[str]:
        shas = [
            n[len("dataset:") :]
            for n, _ in self.ancestors(model_node(model, version))
            if n.startswith("dataset:")
        ]
        if not shas:
            return []
        q = ",".join("?" * len(shas))
        rows = self.db.execute(
            f"SELECT sha256 FROM datasets WHERE revoked_at IS NOT NULL AND sha256 IN ({q})"
            " ORDER BY sha256",
            shas,
        ).fetchall()
        return [r["sha256"] for r in rows]

    # ------------------------------------------------------------ stages

    def _gate(self, model: str, version: int, policy: Policy) -> None:
        latest = self._latest_evals(self._vid(model, version))
        missing = [s for s in policy.required_suites if s not in latest]
        failed = [s for s in policy.required_suites if latest.get(s) is False]
        if missing or failed:
            raise GateError(
                f"{model}/{version} cannot go to Production: "
                + ", ".join(
                    [f"missing eval '{s}'" for s in missing]
                    + [f"latest '{s}' eval failed" for s in failed]
                )
            )
        if policy.block_revoked_lineage:
            revoked = self.revoked_ancestry(model, version)
            if revoked:
                short = ", ".join(s[:12] for s in revoked)
                raise GateError(f"{model}/{version} has revoked datasets in lineage: {short}")

    def _set_stage(self, model, version, frm, to, actor, action, reason):
        self.db.execute(
            "UPDATE versions SET stage=? WHERE model=? AND version=?", (to, model, version)
        )
        self._event(actor, action, model_node(model, version), frm, to, reason)

    def _archive_current_production(self, model, keep, actor, reason) -> int | None:
        cur = self.db.execute(
            "SELECT version FROM versions WHERE model=? AND stage='Production'", (model,)
        ).fetchone()
        if cur is None or cur["version"] == keep:
            return None
        self._set_stage(model, cur["version"], "Production", "Archived", actor, "archive", reason)
        return cur["version"]

    def promote(
        self,
        ref: str,
        to: str,
        actor: str = "ci",
        reason: str = "",
        policy: Policy | None = None,
    ) -> VersionRef:
        """Move a version to a new stage. Promoting to Production archives the
        current Production version in the same transaction."""
        policy = policy or Policy()
        to = to.capitalize()
        if to not in STAGES:
            raise ValueError(f"unknown stage {to!r}")
        model, sel = parse_ref(ref)
        with self._tx():
            r = self._resolve(model, sel)  # re-read inside the write lock
            if (r.stage, to) not in ALLOWED:
                raise TransitionError(f"{r}: {r.stage} -> {to} is not allowed")
            if to == "Production":
                self._gate(r.model, r.version, policy)
                self._archive_current_production(
                    r.model, r.version, actor, f"superseded by v{r.version}"
                )
            self._set_stage(r.model, r.version, r.stage, to, actor, "promote", reason)
        return VersionRef(r.model, r.version, to, r.manifest_sha256)

    def rollback(
        self, model: str, actor: str = "ci", reason: str = "", policy: Policy | None = None
    ) -> VersionRef:
        """Restore the most recent previously-Production version that still passes
        the Production gate (evals and lineage). Archives the current one."""
        policy = policy or Policy()
        with self._tx():
            cur = self.db.execute(
                "SELECT version FROM versions WHERE model=? AND stage='Production'", (model,)
            ).fetchone()
            current = cur["version"] if cur else None
            rows = self.db.execute(
                "SELECT subject, MAX(id) AS last FROM events"
                " WHERE to_stage='Production' AND subject LIKE ? GROUP BY subject"
                " ORDER BY last DESC",
                (f"model:{model}/%",),
            ).fetchall()
            skipped = []
            for row in rows:
                v = int(row["subject"].rsplit("/", 1)[1])
                if v == current:
                    continue
                try:
                    self._gate(model, v, policy)
                except GateError as e:
                    skipped.append(str(e))
                    continue
                self._archive_current_production(model, v, actor, f"rolled back to v{v}")
                r = self._resolve(model, v)
                self._set_stage(model, v, r.stage, "Production", actor, "rollback", reason)
                return VersionRef(model, v, "Production", r.manifest_sha256)
            detail = ("; ".join(skipped)) if skipped else "no earlier Production version"
            raise RegistryError(f"no rollback target for {model}: {detail}")

    # ------------------------------------------------------------ reporting

    def history(self, subject_prefix: str = "") -> list[sqlite3.Row]:
        return self.db.execute(
            "SELECT * FROM events WHERE subject LIKE ? ORDER BY id", (subject_prefix + "%",)
        ).fetchall()

    def versions(self, model: str) -> list[VersionRef]:
        rows = self.db.execute(
            "SELECT * FROM versions WHERE model=? ORDER BY version", (model,)
        ).fetchall()
        return [
            VersionRef(r["model"], r["version"], r["stage"], r["manifest_sha256"]) for r in rows
        ]

    def audit(self) -> list[str]:
        """Problems that need a human: Production versions with revoked lineage."""
        problems = []
        for r in self.db.execute(
            "SELECT model, version FROM versions WHERE stage='Production' ORDER BY model"
        ).fetchall():
            revoked = self.revoked_ancestry(r["model"], r["version"])
            if revoked:
                problems.append(
                    f"{r['model']}/{r['version']} is in Production but was built from revoked "
                    f"data: {', '.join(s[:12] for s in revoked)}"
                )
        return problems

    def store_stats(self) -> tuple[int, int, int]:
        """(blobs, unique bytes stored, logical bytes across all versions)."""
        n, unique = self.db.execute("SELECT COUNT(*), COALESCE(SUM(size),0) FROM blobs").fetchone()
        logical = self.db.execute("SELECT COALESCE(SUM(size),0) FROM version_files").fetchone()[0]
        return n, unique, logical


# ---------------------------------------------------------------- race demo


def _naive_schema(path: Path, n: int) -> None:
    db = sqlite3.connect(path, isolation_level=None)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE versions(version INTEGER PRIMARY KEY, stage TEXT NOT NULL)")
    db.executemany("INSERT INTO versions VALUES (?, 'Staging')", [(i,) for i in range(1, n + 1)])
    db.close()


def race_naive(root: Path, n: int, jitter_s: float = 0.0, force: bool = False, seed=0) -> int:
    """Check-then-act promotion in autocommit mode with no unique index.

    Each worker reads the current Production version, then archives it and
    promotes its own. With force=True a barrier between the read and the
    writes produces the worst-case interleaving deterministically. Returns the
    number of Production rows at the end (correct answer: 1).
    """
    path = root / "naive.db"
    with contextlib.suppress(FileNotFoundError):
        path.unlink()
    _naive_schema(path, n)
    start, after_read = threading.Barrier(n), threading.Barrier(n)
    rng = random.Random(seed)
    sleeps = [rng.uniform(0, jitter_s) for _ in range(n)]

    def worker(i: int) -> None:
        db = sqlite3.connect(path, isolation_level=None, timeout=30)
        start.wait()
        row = db.execute("SELECT version FROM versions WHERE stage='Production'").fetchone()
        if force:
            after_read.wait()
        elif sleeps[i]:
            time.sleep(sleeps[i])
        if row:
            db.execute("UPDATE versions SET stage='Archived' WHERE version=?", (row[0],))
        db.execute("UPDATE versions SET stage='Production' WHERE version=?", (i + 1,))
        db.close()

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    db = sqlite3.connect(path)
    count = db.execute("SELECT COUNT(*) FROM versions WHERE stage='Production'").fetchone()[0]
    db.close()
    return count


def race_safe(root: Path, n: int) -> dict:
    """n workers, each with its own connection, promote n different Staging
    versions to Production at the same instant through Registry.promote()."""
    reg = Registry(root)
    src = root / "src"
    src.mkdir(exist_ok=True)
    for i in range(n):
        f = src / f"w{i}.bin"
        f.write_bytes(f"weights-{i}".encode())
        r = reg.register_version("racer", {"model.bin": f}).ref
        reg.promote(str(r), "Staging")
        reg.record_eval(str(r), "golden", True)
    reg.close()
    start = threading.Barrier(n)
    errors: list[str] = []

    def worker(i: int) -> None:
        with Registry(root) as r:
            start.wait()
            try:
                r.promote(f"racer/{i + 1}", "Production", actor=f"worker-{i}")
            except Exception as e:  # pragma: no cover - reported, asserted in tests
                errors.append(repr(e))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.perf_counter() - t0
    with Registry(root) as reg:
        stages = [v.stage for v in reg.versions("racer")]
        promos = [e for e in reg.history("model:racer/") if e["to_stage"] == "Production"]
        archives = [e for e in reg.history("model:racer/") if e["action"] == "archive"]
        # Serial history check: each promotion archived exactly the previous winner.
        chain_ok = all(
            int(archives[k]["subject"].rsplit("/", 1)[1])
            == int(promos[k]["subject"].rsplit("/", 1)[1])
            for k in range(len(archives))
        )
    return {
        "production": stages.count("Production"),
        "archived": stages.count("Archived"),
        "promotions": len(promos),
        "errors": errors,
        "serial_history": chain_ok,
        "elapsed_s": elapsed,
    }


# ---------------------------------------------------------------- demo


def _write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def demo(root: Path, out=sys.stdout) -> None:
    def p(*a):
        print(*a, file=out)

    rng = random.Random(11)
    reg = Registry(root / "registry")
    work = root / "work"

    d1 = reg.register_dataset(
        {"train.jsonl": _write(work / "d1/train.jsonl", rng.randbytes(50_000))},
        "s3://data/clicks/2026-11",
    )
    d2 = reg.register_dataset(
        {"train.jsonl": _write(work / "d2/train.jsonl", rng.randbytes(50_000))},
        "s3://data/clicks/2026-12",
    )
    p(f"datasets: clicks-2026-11={d1[:12]}  clicks-2026-12={d2[:12]}")

    tok = _write(work / "tokenizer.json", rng.randbytes(500_000))
    e1 = reg.register_version(
        "embedder",
        {"weights.bin": _write(work / "e1.bin", rng.randbytes(4 << 20)), "tokenizer.json": tok},
        datasets=[d1],
        code_commit="a1b2c3d",
    )
    e2 = reg.register_version(
        "embedder",
        {"weights.bin": _write(work / "e2.bin", rng.randbytes(4 << 20)), "tokenizer.json": tok},
        datasets=[d2],
        code_commit="b2c3d4e",
    )
    for r in (e1, e2):
        p(
            f"register {r.ref}: {r.new_blobs} new blob(s), "
            f"{r.new_bytes / 2**20:.2f} of {r.total_bytes / 2**20:.2f} MiB stored"
        )

    cfg = _write(work / "config.json", b'{"layers": 4, "hidden": 256}')
    w1 = _write(work / "r1.bin", rng.randbytes(8 << 20))
    r1 = reg.register_version(
        "ranker",
        {"weights.bin": w1, "config.json": cfg, "tokenizer.json": tok},
        datasets=[d2],
        parents=["embedder/1"],
    )
    again = reg.register_version(
        "ranker",
        {"weights.bin": w1, "config.json": cfg, "tokenizer.json": tok},
        datasets=[d2],
        parents=["embedder/1"],
    )
    p(
        f"register {r1.ref}: {r1.new_blobs} new blob(s); "
        f"CI retry -> {again.ref}, created={again.created}"
    )
    reg.record_eval("ranker/1", "golden", True, {"ndcg@10": 0.412})
    reg.promote("ranker/1", "Staging")
    reg.promote("ranker/1", "Production", reason="first release")

    r2 = reg.register_version(
        "ranker",
        {
            "weights.bin": _write(work / "r2.bin", rng.randbytes(8 << 20)),
            "config.json": cfg,
            "tokenizer.json": tok,
        },
        datasets=[d2],
        parents=["embedder/2"],
    )
    p(
        f"register {r2.ref}: {r2.new_blobs} new blob, {r2.new_bytes / 2**20:.2f} of "
        f"{r2.total_bytes / 2**20:.2f} MiB stored (config + tokenizer deduplicated)"
    )
    reg.promote("ranker/2", "Staging")
    try:
        reg.promote("ranker/2", "Production")
    except GateError as e:
        p(f"promote ranker/2 -> Production refused: {e}")
    reg.record_eval("ranker/2", "golden", True, {"ndcg@10": 0.431})
    reg.promote("ranker/2", "Production", reason="ndcg +0.019")
    p(f"promote ranker/2 -> Production; stages now: {_stages(reg, 'ranker')}")

    p(f"incident on v2 -> rollback: {reg.rollback('ranker', reason='p99 regression')}")
    p(f"stages now: {_stages(reg, 'ranker')}")

    impacted = reg.revoke_dataset(d1, "labels leaked from the test split")
    p(f"revoke clicks-2026-11 -> impacted: {', '.join(f'{v}[{v.stage}]' for v in impacted)}")
    for problem in reg.audit():
        p(f"audit: {problem}")
    p(f"rollback to last clean version -> {reg.rollback('ranker', reason='revoked data')}")
    p(f"stages now: {_stages(reg, 'ranker')}  audit problems: {len(reg.audit())}")
    try:
        reg.promote("ranker/1", "Staging")
        reg.record_eval("ranker/1", "golden", True)
        reg.rollback("ranker")
    except RegistryError as e:
        p(f"try to restore ranker/1 -> {e}")

    p("lineage of ranker/1:")
    for node, depth in reg.ancestors("model:ranker/1"):
        p(f"  {'  ' * (depth - 1)}<- {node if node.startswith('model') else node[:20]}")

    blob = reg.blob_path(reg.files("ranker/2")[-1][1])
    os.chmod(blob, 0o644)
    with open(blob, "r+b") as f:
        f.seek(12345)
        b = f.read(1)
        f.seek(12345)
        f.write(bytes([b[0] ^ 1]))
    p(f"flip one bit in a stored blob -> verify ranker/2: corrupted {reg.verify('ranker/2')}")

    n, unique, logical = reg.store_stats()
    p(
        f"store: {n} blobs, {unique / 2**20:.2f} MiB unique for {logical / 2**20:.2f} MiB "
        f"across {len(reg.versions('ranker')) + len(reg.versions('embedder'))} versions"
    )
    p(f"audit log: {len(reg.history())} events")
    reg.close()


def _stages(reg: Registry, model: str) -> str:
    return " ".join(f"v{v.version}={v.stage}" for v in reg.versions(model))


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=".registry", help="registry directory")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("register", help="register a model version from a file or directory")
    s.add_argument("model")
    s.add_argument("path")
    s.add_argument("--dataset", action="append", default=[], help="dataset sha256 (repeatable)")
    s.add_argument("--parent", action="append", default=[], help="model/version (repeatable)")
    s.add_argument("--commit")
    s = sub.add_parser("dataset", help="register a dataset by content hash")
    s.add_argument("path")
    s.add_argument("uri")
    s = sub.add_parser("revoke", help="revoke a dataset and list impacted versions")
    s.add_argument("sha")
    s.add_argument("reason")
    s = sub.add_parser("eval", help="record an eval result")
    s.add_argument("ref")
    s.add_argument("suite")
    s.add_argument("result", choices=["pass", "fail"])
    s = sub.add_parser("promote", help="move a version to a stage")
    s.add_argument("ref")
    s.add_argument("stage", choices=[x.lower() for x in STAGES])
    s.add_argument("--reason", default="")
    s = sub.add_parser("rollback", help="restore the last good Production version")
    s.add_argument("model")
    s.add_argument("--reason", default="")
    s = sub.add_parser("show", help="list versions and stages")
    s.add_argument("model")
    s = sub.add_parser("lineage", help="ancestors of a version")
    s.add_argument("ref")
    s = sub.add_parser("verify", help="re-hash a version's blobs")
    s.add_argument("ref")
    s = sub.add_parser("fetch", help="materialise a version, verifying hashes")
    s.add_argument("ref")
    s.add_argument("dest")
    sub.add_parser("audit", help="Production versions with revoked lineage")
    sub.add_parser("demo", help="end-to-end scenario in a temp directory")
    s = sub.add_parser("race", help="concurrent promotion: naive vs registry")
    s.add_argument("--workers", type=int, default=8)
    s.add_argument("--trials", type=int, default=200)
    s.add_argument("--jitter-ms", type=float, default=0.0)
    a = ap.parse_args(argv)

    if a.cmd == "demo":
        with tempfile.TemporaryDirectory() as d:
            demo(Path(d))
        return 0
    if a.cmd == "race":
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            forced = race_naive(root, a.workers, force=True)
            print(f"naive, forced interleaving ({a.workers} workers): {forced} Production rows")
            gap = (
                f"random 0-{a.jitter_ms:g} ms gap between read and write"
                if a.jitter_ms
                else "simultaneous start, no artificial gap"
            )
            bad = sum(
                race_naive(root, a.workers, jitter_s=a.jitter_ms / 1000, seed=t) > 1
                for t in range(a.trials)
            )
            print(f"naive, {gap}: {bad}/{a.trials} trials ended with >1 Production row")
            safe_bad, worst = 0, 0.0
            for t in range(a.trials // 10 or 1):
                res = race_safe(root / f"safe{t}", a.workers)
                worst = max(worst, res["elapsed_s"])
                ok = (
                    res["production"] == 1
                    and res["promotions"] == a.workers
                    and res["serial_history"]
                    and not res["errors"]
                )
                safe_bad += not ok
            print(
                f"registry (BEGIN IMMEDIATE + partial unique index): {safe_bad}/"
                f"{a.trials // 10 or 1} trials violated the invariant; "
                f"slowest {a.workers}-way race {worst * 1000:.0f} ms"
            )
        return 0

    with Registry(a.root) as reg:
        if a.cmd == "register":
            res = reg.register_version(
                a.model, Path(a.path), datasets=a.dataset, parents=a.parent, code_commit=a.commit
            )
            verb = "registered" if res.created else "unchanged, existing"
            print(f"{verb} {res.ref} ({res.new_blobs} new blobs, {res.new_bytes} new bytes)")
        elif a.cmd == "dataset":
            print(reg.register_dataset(Path(a.path), a.uri))
        elif a.cmd == "revoke":
            for v in reg.revoke_dataset(a.sha, a.reason):
                print(f"impacted: {v} [{v.stage}]")
        elif a.cmd == "eval":
            reg.record_eval(a.ref, a.suite, a.result == "pass")
        elif a.cmd == "promote":
            try:
                print(reg.promote(a.ref, a.stage, actor=os.environ.get("USER", "cli")))
            except RegistryError as e:
                print(f"refused: {e}", file=sys.stderr)
                return 1
        elif a.cmd == "rollback":
            try:
                print(reg.rollback(a.model, reason=a.reason))
            except RegistryError as e:
                print(f"refused: {e}", file=sys.stderr)
                return 1
        elif a.cmd == "show":
            for v in reg.versions(a.model):
                print(f"{v}\t{v.stage}\t{v.manifest_sha256[:12]}")
        elif a.cmd == "lineage":
            for node, depth in reg.ancestors(reg.resolve(a.ref).node):
                print(f"{'  ' * (depth - 1)}<- {node}")
        elif a.cmd == "verify":
            bad = reg.verify(a.ref)
            print("ok" if not bad else f"corrupted: {bad}")
            return 1 if bad else 0
        elif a.cmd == "fetch":
            print(reg.fetch(a.ref, a.dest))
        elif a.cmd == "audit":
            problems = reg.audit()
            for x in problems:
                print(x)
            return 1 if problems else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
