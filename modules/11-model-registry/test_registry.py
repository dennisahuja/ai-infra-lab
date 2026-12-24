import hashlib
import io
import sqlite3
from pathlib import Path

import pytest
from registry import (
    GateError,
    Policy,
    Registry,
    RegistryError,
    TransitionError,
    collect_files,
    demo,
    main,
    manifest_digest,
    parse_ref,
    race_naive,
    race_safe,
)


class Clock:
    def __init__(self):
        self.t = 1_000.0

    def __call__(self):
        self.t += 1
        return self.t


@pytest.fixture
def reg(tmp_path):
    r = Registry(tmp_path / "reg", clock=Clock())
    yield r
    r.close()


def art(tmp_path: Path, name: str, **files: bytes) -> dict[str, Path]:
    out = {}
    for rel, data in files.items():
        p = tmp_path / "src" / name / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        out[rel.replace("__", ".")] = p
    return out


def ds(reg, tmp_path, tag: str) -> str:
    p = tmp_path / "data" / f"{tag}.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(f"rows for {tag}".encode())
    return reg.register_dataset({"d.jsonl": p}, f"s3://bucket/{tag}")


def ready(reg, ref: str, passed=True):
    reg.promote(ref, "Staging")
    reg.record_eval(ref, "golden", passed)


# ------------------------------------------------------------ hashing / store


def test_manifest_digest_is_order_independent():
    a = [("b.bin", "22", 2), ("a.bin", "11", 1)]
    assert manifest_digest(a) == manifest_digest(list(reversed(a)))
    assert manifest_digest(a) != manifest_digest([("a.bin", "11", 1)])


def test_blob_is_sha256_addressed_and_read_only(reg, tmp_path):
    res = reg.register_version("m", art(tmp_path, "a", w__bin=b"hello"))
    sha = res.files["w.bin"]
    assert sha == hashlib.sha256(b"hello").hexdigest()
    blob = reg.blob_path(sha)
    assert blob.read_bytes() == b"hello"
    assert blob.stat().st_mode & 0o222 == 0
    assert not any((reg.objects / "tmp").iterdir())


def test_versions_are_monotonic_and_dedupe_shared_files(reg, tmp_path):
    shared = b"T" * 10_000
    r1 = reg.register_version("m", art(tmp_path, "1", w__bin=b"A" * 5000, tok__json=shared))
    r2 = reg.register_version("m", art(tmp_path, "2", w__bin=b"B" * 5000, tok__json=shared))
    assert (r1.ref.version, r2.ref.version) == (1, 2)
    assert (r1.new_blobs, r1.new_bytes) == (2, 15_000)
    assert (r2.new_blobs, r2.new_bytes) == (1, 5_000)
    assert reg.store_stats() == (3, 20_000, 30_000)


def test_reregistering_identical_content_is_idempotent(reg, tmp_path):
    files = art(tmp_path, "a", w__bin=b"weights")
    r1 = reg.register_version("m", files)
    r2 = reg.register_version("m", files)
    assert r1.created and not r2.created
    assert r2.ref.version == 1
    assert len(reg.versions("m")) == 1
    # Same bytes under another model name is a different model.
    assert reg.register_version("other", files).ref.version == 1


def test_directory_registration_uses_relative_posix_paths(reg, tmp_path):
    d = tmp_path / "artifact"
    (d / "sub").mkdir(parents=True)
    (d / "config.json").write_text("{}")
    (d / "sub" / "w.bin").write_bytes(b"x")
    res = reg.register_version("m", d)
    assert sorted(res.files) == ["config.json", "sub/w.bin"]
    assert [f[0] for f in reg.files("m/1")] == ["config.json", "sub/w.bin"]


def test_collect_files_rejects_escaping_paths(tmp_path):
    p = tmp_path / "x"
    p.write_text("x")
    with pytest.raises(ValueError):
        collect_files({"../etc/passwd": p})
    with pytest.raises(ValueError):
        collect_files({"/abs": p})
    with pytest.raises(ValueError, match="no files"):
        collect_files(_empty(tmp_path))


def _empty(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    return d


def test_invalid_model_names(reg, tmp_path):
    for bad in ("", "a/b", "a@b"):
        with pytest.raises(ValueError):
            reg.register_version(bad, art(tmp_path, "a", w__bin=b"x"))


def test_verify_and_fetch_detect_corruption(reg, tmp_path):
    reg.register_version("m", art(tmp_path, "a", w__bin=b"0123456789", c__json=b"{}"))
    assert reg.verify("m/1") == []
    out = tmp_path / "out"
    reg.fetch("m@latest", out)
    assert (out / "w.bin").read_bytes() == b"0123456789"

    blob = reg.blob_path(reg.files("m/1")[1][1])  # w.bin
    blob.chmod(0o644)
    blob.write_bytes(b"0123456780")
    assert reg.verify("m/1") == ["w.bin"]
    with pytest.raises(RegistryError, match="integrity"):
        reg.fetch("m/1", tmp_path / "out2")
    blob.unlink()
    assert reg.verify("m/1") == ["w.bin"]


# ------------------------------------------------------------ immutability


def test_versions_files_edges_and_events_are_immutable(reg, tmp_path):
    d = ds(reg, tmp_path, "d")
    reg.register_version("m", art(tmp_path, "a", w__bin=b"x"), datasets=[d])
    db = reg.db
    for sql in (
        "UPDATE versions SET manifest_sha256='evil'",
        "UPDATE versions SET version=9",
        "DELETE FROM versions",
        "UPDATE version_files SET sha256='evil'",
        "DELETE FROM version_files",
        "DELETE FROM edges",
        "UPDATE edges SET parent='x'",
        "UPDATE events SET actor='someone-else'",
        "DELETE FROM events",
    ):
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(sql)
    db.execute("UPDATE versions SET stage='Staging'")  # stage is the only mutable column


def test_unique_index_blocks_second_production_even_bypassing_the_api(reg, tmp_path):
    reg.register_version("m", art(tmp_path, "1", w__bin=b"1"))
    reg.register_version("m", art(tmp_path, "2", w__bin=b"2"))
    reg.db.execute("UPDATE versions SET stage='Production' WHERE version=1")
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        reg.db.execute("UPDATE versions SET stage='Production' WHERE version=2")
    # ...but other models are independent.
    reg.register_version("n", art(tmp_path, "3", w__bin=b"3"))
    reg.db.execute("UPDATE versions SET stage='Production' WHERE model='n'")


# ------------------------------------------------------------ stages & gates


def test_promotion_archives_previous_production_atomically(reg, tmp_path):
    for i in (1, 2):
        reg.register_version("m", art(tmp_path, str(i), w__bin=str(i).encode()))
        ready(reg, f"m/{i}")
    reg.promote("m/1", "Production")
    reg.promote("m/2", "Production")
    assert [v.stage for v in reg.versions("m")] == ["Archived", "Production"]
    assert reg.resolve("m@production").version == 2
    ev = [(e["action"], e["subject"], e["to_stage"]) for e in reg.history("model:m/")][-2:]
    assert ev == [("archive", "model:m/1", "Archived"), ("promote", "model:m/2", "Production")]


@pytest.mark.parametrize(
    "path,bad",
    [
        (["Production"], "None -> Production"),
        (["Staging", "Production", "Staging"], "Production -> Staging"),
        (["Archived", "Production"], "Archived -> Production"),
        (["Staging", "None"], "Staging -> None"),
    ],
)
def test_disallowed_transitions(reg, tmp_path, path, bad):
    reg.register_version("m", art(tmp_path, "a", w__bin=b"x"))
    reg.record_eval("m/1", "golden", True)
    with pytest.raises(TransitionError, match=bad):
        for stage in path:
            reg.promote("m/1", stage)


def test_production_requires_latest_eval_to_pass_for_every_suite(reg, tmp_path):
    reg.register_version("m", art(tmp_path, "a", w__bin=b"x"))
    reg.promote("m/1", "Staging")
    with pytest.raises(GateError, match="missing eval 'golden'"):
        reg.promote("m/1", "Production")
    reg.record_eval("m/1", "golden", True)
    reg.record_eval("m/1", "golden", False)  # a later failure wins
    with pytest.raises(GateError, match="latest 'golden' eval failed"):
        reg.promote("m/1", "Production")
    strict = Policy(required_suites=("golden", "safety"))
    reg.record_eval("m/1", "golden", True)
    with pytest.raises(GateError, match="missing eval 'safety'"):
        reg.promote("m/1", "Production", policy=strict)
    reg.record_eval("m/1", "safety", True)
    assert reg.promote("m/1", "Production", policy=strict).stage == "Production"


def test_failed_gate_leaves_state_untouched(reg, tmp_path):
    reg.register_version("m", art(tmp_path, "1", w__bin=b"1"))
    ready(reg, "m/1")
    reg.promote("m/1", "Production")
    reg.register_version("m", art(tmp_path, "2", w__bin=b"2"))
    ready(reg, "m/2", passed=False)
    n_events = len(reg.history())
    with pytest.raises(GateError):
        reg.promote("m/2", "Production")
    assert [v.stage for v in reg.versions("m")] == ["Production", "Staging"]
    assert len(reg.history()) == n_events


def test_resolve_selectors(reg, tmp_path):
    for i in (1, 2, 3):
        reg.register_version("m", art(tmp_path, str(i), w__bin=str(i).encode()))
    reg.promote("m/2", "Staging")
    assert reg.resolve("m@latest").version == 3
    assert reg.resolve("m@staging").version == 2
    assert reg.resolve("m/1").version == 1
    with pytest.raises(KeyError):
        reg.resolve("m@production")
    with pytest.raises(KeyError):
        reg.resolve("m/9")
    with pytest.raises(ValueError):
        reg.resolve("m@champion")
    assert parse_ref("org-ranker@production") == ("org-ranker", "production")
    with pytest.raises(ValueError):
        parse_ref("nover")


# ------------------------------------------------------------ rollback


def test_rollback_restores_last_production_and_records_it(reg, tmp_path):
    for i in (1, 2, 3):
        reg.register_version("m", art(tmp_path, str(i), w__bin=str(i).encode()))
        ready(reg, f"m/{i}")
        reg.promote(f"m/{i}", "Production")
    r = reg.rollback("m", reason="p99")
    assert r.version == 2
    assert [v.stage for v in reg.versions("m")] == ["Archived", "Production", "Archived"]
    assert reg.history("model:m/2")[-1]["action"] == "rollback"
    # Rolling back again goes to the most recently Production version that isn't
    # current: v3, which was Production more recently than v1.
    assert reg.rollback("m").version == 3


def test_rollback_skips_versions_whose_eval_now_fails(reg, tmp_path):
    for i in (1, 2, 3):
        reg.register_version("m", art(tmp_path, str(i), w__bin=str(i).encode()))
        ready(reg, f"m/{i}")
        reg.promote(f"m/{i}", "Production")
    reg.record_eval("m/2", "golden", False)  # re-run on a new golden set
    assert reg.rollback("m").version == 1


def test_rollback_without_target_raises(reg, tmp_path):
    reg.register_version("m", art(tmp_path, "1", w__bin=b"1"))
    ready(reg, "m/1")
    reg.promote("m/1", "Production")
    with pytest.raises(RegistryError, match="no earlier Production"):
        reg.rollback("m")
    assert reg.resolve("m@production").version == 1


def test_rollback_works_when_nothing_is_in_production(reg, tmp_path):
    reg.register_version("m", art(tmp_path, "1", w__bin=b"1"))
    ready(reg, "m/1")
    reg.promote("m/1", "Production")
    reg.promote("m/1", "Archived")  # emergency kill switch
    assert reg.rollback("m").version == 1


# ------------------------------------------------------------ lineage


def _graph(reg, tmp_path):
    d1, d2 = ds(reg, tmp_path, "d1"), ds(reg, tmp_path, "d2")
    reg.register_version("emb", art(tmp_path, "e1", w__bin=b"e1"), datasets=[d1])
    reg.register_version("emb", art(tmp_path, "e2", w__bin=b"e2"), datasets=[d2])
    reg.register_version(
        "rank", art(tmp_path, "r1", w__bin=b"r1"), datasets=[d2], parents=["emb/1"]
    )
    reg.register_version(
        "rank", art(tmp_path, "r2", w__bin=b"r2"), datasets=[d2], parents=["emb/2"]
    )
    reg.register_version("rerank", art(tmp_path, "x1", w__bin=b"x1"), parents=["rank/1"])
    return d1, d2


def test_ancestors_and_descendants(reg, tmp_path):
    d1, d2 = _graph(reg, tmp_path)
    assert reg.ancestors("model:rerank/1") == sorted(
        [
            ("model:rank/1", 1),
            (f"dataset:{d2}", 2),
            ("model:emb/1", 2),
            (f"dataset:{d1}", 3),
        ],
        key=lambda x: (x[1], x[0]),
    )
    assert [str(v) for v in reg.impacted_by(f"dataset:{d1}")] == ["emb/1", "rank/1", "rerank/1"]
    # d2 reaches rank/1 both directly and through nothing else; min depth is kept.
    des = dict(reg.descendants(f"dataset:{d2}"))
    assert des["model:rank/1"] == 1 and des["model:rerank/1"] == 2


def test_register_rejects_unknown_lineage(reg, tmp_path):
    with pytest.raises(KeyError, match="unknown dataset"):
        reg.register_version("m", art(tmp_path, "a", w__bin=b"x"), datasets=["ab" * 32])
    with pytest.raises(KeyError):
        reg.register_version("m", art(tmp_path, "a", w__bin=b"x"), parents=["ghost/1"])
    assert reg.versions("m") == []  # nothing half-registered


def test_dataset_identity_is_content_not_uri(reg, tmp_path):
    a = ds(reg, tmp_path, "same")
    p = tmp_path / "data" / "same.jsonl"
    assert reg.register_dataset({"d.jsonl": p}, "gs://moved/elsewhere") == a
    n = reg.db.execute("SELECT COUNT(*) FROM datasets").fetchone()[0]
    assert n == 1


def test_revocation_blocks_promotion_rollback_and_flags_audit(reg, tmp_path):
    d1, _ = _graph(reg, tmp_path)
    for ref in ("rank/1", "rank/2"):
        ready(reg, ref)
        reg.promote(ref, "Production")
    reg.rollback("rank")  # rank/1 back in Production
    assert reg.audit() == []

    impacted = reg.revoke_dataset(d1, "test-set leakage")
    assert {str(v): v.stage for v in impacted} == {
        "emb/1": "None",
        "rank/1": "Production",
        "rerank/1": "None",
    }
    assert len(reg.audit()) == 1 and "rank/1" in reg.audit()[0]
    assert reg.revoked_ancestry("rank", 1) == [d1]
    assert reg.revoked_ancestry("rank", 2) == []

    assert reg.rollback("rank").version == 2  # skips nothing: rank/2 is clean
    assert reg.audit() == []
    with pytest.raises(RegistryError, match="revoked datasets"):
        reg.rollback("rank")  # only candidate left is tainted
    ready(reg, "rerank/1")
    with pytest.raises(GateError, match="revoked"):
        reg.promote("rerank/1", "Production")
    lax = Policy(block_revoked_lineage=False)
    assert reg.promote("rerank/1", "Production", policy=lax).stage == "Production"


def test_revoke_is_idempotent_and_validates(reg, tmp_path):
    d1, _ = _graph(reg, tmp_path)
    reg.revoke_dataset(d1, "first")
    reg.revoke_dataset(d1, "second")
    reason = reg.db.execute("SELECT revoked_reason FROM datasets WHERE sha256=?", (d1,)).fetchone()
    assert reason[0] == "first"
    assert sum(e["action"] == "revoke_dataset" for e in reg.history()) == 1
    with pytest.raises(KeyError):
        reg.revoke_dataset("00" * 32, "x")


# ------------------------------------------------------------ concurrency


def test_naive_check_then_act_double_promotes_under_forced_interleaving(tmp_path):
    assert race_naive(tmp_path, 6, force=True) == 6


def test_naive_is_correct_when_serial(tmp_path):
    assert race_naive(tmp_path, 1) == 1


@pytest.mark.parametrize("workers", [2, 8])
def test_registry_promotions_serialise_under_contention(tmp_path, workers):
    res = race_safe(tmp_path, workers)
    assert res["errors"] == []
    assert res["production"] == 1
    assert res["archived"] == workers - 1
    assert res["promotions"] == workers
    assert res["serial_history"]


def test_registration_race_yields_distinct_version_numbers(tmp_path):
    import threading

    root = tmp_path / "reg"
    Registry(root).close()
    n = 8
    start = threading.Barrier(n)
    got = []

    def worker(i):
        f = tmp_path / f"w{i}"
        f.write_bytes(f"w{i}".encode())
        with Registry(root) as r:
            start.wait()
            got.append(r.register_version("m", {"w.bin": f}).ref.version)

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert sorted(got) == list(range(1, n + 1))


# ------------------------------------------------------------ demo & CLI


def test_demo_runs_end_to_end(tmp_path):
    buf = io.StringIO()
    demo(tmp_path, out=buf)
    out = buf.getvalue()
    assert "CI retry -> ranker/1, created=False" in out
    assert "missing eval 'golden'" in out
    assert "impacted: embedder/1[None], ranker/1[Production]" in out
    assert "corrupted ['weights.bin']" in out
    assert "audit problems: 0" in out


def test_cli_roundtrip(tmp_path, capsys):
    root = ["--root", str(tmp_path / "r")]
    d = tmp_path / "model"
    d.mkdir()
    (d / "w.bin").write_bytes(b"w")
    data = tmp_path / "train.csv"
    data.write_text("a,b\n")
    assert main([*root, "dataset", str(data), "s3://x/train.csv"]) == 0
    sha = capsys.readouterr().out.strip()
    assert main([*root, "register", "m", str(d), "--dataset", sha, "--commit", "abc"]) == 0
    assert main([*root, "promote", "m/1", "production"]) == 1  # None -> Production
    assert main([*root, "promote", "m/1", "staging"]) == 0
    assert main([*root, "promote", "m/1", "production"]) == 1  # no eval
    assert main([*root, "eval", "m/1", "golden", "pass"]) == 0
    assert main([*root, "promote", "m/1", "production"]) == 0
    assert main([*root, "verify", "m@production"]) == 0
    assert main([*root, "fetch", "m@production", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "w.bin").read_bytes() == b"w"
    capsys.readouterr()
    assert main([*root, "lineage", "m/1"]) == 0
    assert f"dataset:{sha}" in capsys.readouterr().out
    assert main([*root, "revoke", sha, "pii"]) == 0
    assert "impacted: m/1 [Production]" in capsys.readouterr().out
    assert main([*root, "audit"]) == 1
    assert main([*root, "show", "m"]) == 0
    assert "Production" in capsys.readouterr().out
