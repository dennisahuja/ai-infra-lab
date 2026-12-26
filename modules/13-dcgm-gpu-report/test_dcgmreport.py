import json
import os
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).parent))

import dcgmreport as d  # noqa: E402

HERE = Path(__file__).parent
T0 = 1_800_000_000.0
UUID = "GPU-11111111-2222-3333-4444-555555555555"


def s(name, value, ts, **labels):
    base = {"UUID": UUID, "gpu": "0"}
    return d.Sample(name, {**base, **labels}, float(value), float(ts))


def series(minutes, step=60, start=T0, **kw):
    """One GPU for `minutes` samples. kw: canonical -> constant or callable(minute)."""
    out = []
    labels = kw.pop("labels", {})
    for m in range(minutes):
        for canon, v in kw.items():
            val = v(m) if callable(v) else v
            if val is None:
                continue
            out.append(s(d.FIELD_BY_CANON[canon].new, val, start + m * step, **labels))
    return out


POD = {"namespace": "ml", "pod": "trainer-0", "container": "trainer"}


# ----------------------------------------------------------------------------- parsing


def test_parse_exposition_comments_labels_timestamps():
    text = """
# HELP DCGM_FI_DEV_GPU_UTIL GPU utilization (in %).
# TYPE DCGM_FI_DEV_GPU_UTIL gauge
DCGM_FI_DEV_GPU_UTIL{gpu="0",UUID="GPU-x",modelName="NVIDIA H100 80GB HBM3"} 87 1800000000000
DCGM_FI_DEV_FB_USED{gpu="0",UUID="GPU-x",} 1024
"""
    out = d.parse_exposition(text, default_ts=T0 + 5)
    assert out[0] == d.Sample(
        "DCGM_FI_DEV_GPU_UTIL",
        {"gpu": "0", "UUID": "GPU-x", "modelName": "NVIDIA H100 80GB HBM3"},
        87.0,
        T0,
    )
    assert out[1].ts == T0 + 5 and out[1].labels == {"gpu": "0", "UUID": "GPU-x"}


def test_parse_exposition_escapes_and_special_values():
    text = 'm{a="say \\"hi\\"",b="c:\\\\tmp",c="x\\ny"} NaN 1000\nm{} +Inf 2000\nm -1.5e-3 3000\n'
    out = d.parse_exposition(text)
    assert out[0].labels == {"a": 'say "hi"', "b": "c:\\tmp", "c": "x\ny"}
    assert out[0].value != out[0].value  # NaN
    assert out[1].value == float("inf") and out[1].labels == {}
    assert out[2].value == -1.5e-3 and out[2].ts == 3.0


@pytest.mark.parametrize(
    "line,msg",
    [
        ("m 1", "no timestamp"),
        ('m{a="x} 1 1', "unterminated"),
        ("m{a=x} 1 1", "must be quoted"),
        ("m{a} 1 1", "without '='"),
        ("m 1 2 3", "expected"),
        ("m abc 1", "could not convert"),
    ],
)
def test_parse_exposition_errors_name_the_line(line, msg):
    with pytest.raises(ValueError, match=msg) as e:
        d.parse_exposition("# ok\n" + line)
    assert "line 2" in str(e.value)


def test_render_parse_round_trip_on_synthetic_scrape():
    snap = [x for x in d.synthetic_fleet(hours=0.05) if x.ts == d.DEMO_START]
    assert len(snap) > 100
    back = d.parse_exposition(d.render_exposition(snap))
    assert back == snap


def test_parse_query_range_and_errors():
    doc = {
        "status": "success",
        "data": {
            "resultType": "matrix",
            "result": [
                {
                    "metric": {"__name__": "DCGM_FI_DEV_GPU_UTIL_RATIO", "UUID": "GPU-x"},
                    "values": [[T0, "0.5"], [T0 + 60, "0.25"]],
                }
            ],
        },
    }
    out = d.parse_query_range(doc)
    assert [(x.value, x.ts) for x in out] == [(0.5, T0), (0.25, T0 + 60)]
    assert out[0].labels == {"UUID": "GPU-x"}
    with pytest.raises(ValueError, match="bad_data"):
        d.parse_query_range({"status": "error", "errorType": "bad_data", "error": "parse"})
    with pytest.raises(ValueError, match="matrix"):
        d.parse_query_range({"status": "success", "data": {"resultType": "vector", "result": []}})
    doc["data"]["result"][0]["metric"].pop("__name__")
    with pytest.raises(ValueError, match="__name__"):
        d.parse_query_range(doc)


def test_fetch_prometheus_against_stub_server():
    seen = {}

    class H(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            u = urlparse(self.path)
            seen["path"], seen["q"] = u.path, parse_qs(u.query)
            body = json.dumps(
                {
                    "status": "success",
                    "data": {
                        "resultType": "matrix",
                        "result": [
                            {
                                "metric": {"__name__": "DCGM_FI_DEV_GPU_UTIL", "UUID": "GPU-z"},
                                "values": [[T0, "40"]],
                            }
                        ],
                    },
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        out = d.fetch_prometheus(f"http://127.0.0.1:{srv.server_port}/", T0, T0 + 3600, 60)
    finally:
        srv.shutdown()
    assert seen["path"] == "/api/v1/query_range"
    q = seen["q"]["query"][0]
    # one query pulls both schemas
    assert "DCGM_FI_DEV_GPU_UTIL_RATIO" in q and "DCGM_FI_DEV_GPU_UTIL|" in q
    assert seen["q"]["step"] == ["60"]
    assert out[0].name == "DCGM_FI_DEV_GPU_UTIL" and out[0].value == 40.0


def test_fetch_prometheus_refuses_oversized_range_locally():
    with pytest.raises(ValueError, match="11000"):
        d.fetch_prometheus("http://unused", T0, T0 + 86400 * 2, 15)
    with pytest.raises(ValueError, match="start < end"):
        d.fetch_prometheus("http://unused", T0, T0, 15)


# ----------------------------------------------------------------------------- schema


def test_legacy_units_normalise_to_new_units_exactly():
    legacy = [
        s("DCGM_FI_DEV_GPU_UTIL", 80, T0),
        s("DCGM_FI_DEV_FB_USED", 1024, T0),
        s("DCGM_FI_DEV_POWER_USAGE", 312.5, T0),
    ]
    new = [
        s("DCGM_FI_DEV_GPU_UTIL_RATIO", 0.8, T0 + 60),
        s("DCGM_FI_DEV_FB_USED_BYTES", 1024 * d.MIB, T0 + 60),
        s("DCGM_FI_DEV_BOARD_POWER_WATTS", 312.5, T0 + 60),
    ]
    g = d.normalise(legacy + new)[UUID]
    assert g.rows[T0][None] == g.rows[T0 + 60][None]  # bit-exact, 80/100 == 0.8
    assert g.schemas == {"legacy", "new"}


def test_new_schema_wins_over_legacy_in_any_order():
    a = s("DCGM_FI_DEV_GPU_UTIL", 30, T0)
    b = s("DCGM_FI_DEV_GPU_UTIL_RATIO", 0.9, T0)
    for order in ([a, b], [b, a]):
        assert d.normalise(order)[UUID].rows[T0][None]["gpu_util"] == 0.9


def test_unknown_metrics_and_nan_are_ignored():
    fleet = d.normalise(
        [
            s("DCGM_FI_DEV_GPU_TEMP_CELSIUS", 50, T0),
            s("DCGM_FI_DEV_GPU_UTIL_RATIO", float("nan"), T0),
        ]
    )
    assert fleet == {}


def test_owner_labels_exported_and_exporter_pod():
    assert d.owner_of({"namespace": "ml", "pod": "a"}) == "ml/a"
    # Prometheus without honor_labels: workload labels move to exported_*
    lab = {"namespace": "gpu-operator", "pod": "nvidia-dcgm-exporter-x7", "exported_pod": "a"}
    assert d.owner_of({**lab, "exported_namespace": "ml"}) == "ml/a"
    # target labels of the exporter itself on a GPU nobody holds
    assert d.owner_of({"namespace": "gpu-operator", "pod": "nvidia-dcgm-exporter-x7"}) is None
    assert d.owner_of({"gpu": "0"}) is None


def test_gpu_key_mig_and_fallback():
    assert d.gpu_key({"UUID": "GPU-a", "GPU_I_ID": "3"}) == "GPU-a/mig3"
    assert d.gpu_key({"UUID": "GPU-a", "GPU_I_ID": ""}) == "GPU-a"
    assert d.gpu_key({"Hostname": "n1", "gpu": "2"}) == "n1:gpu2"


# ----------------------------------------------------------------------------- integrate


def _gap_fleet():
    # 10 busy minutes, a 30-minute hole, 10 busy minutes
    pts = series(10, gr_active=0.9, labels=POD) + series(
        10, start=T0 + 40 * 60, gr_active=0.9, labels=POD
    )
    return d.normalise(pts)[UUID]


def test_gap_unknown_is_no_data_not_idle():
    ivs, no_data = d.intervals(_gap_fleet(), max_gap=300)
    assert no_data == 30 * 60
    assert sum(iv.dt for iv in ivs) == 20 * 60


def test_gap_hold_and_idle_policies():
    ivs, no_data = d.intervals(_gap_fleet(), max_gap=300, gap_policy="hold")
    assert no_data == 0 and sum(iv.dt for iv in ivs) == 50 * 60
    ivs, no_data = d.intervals(_gap_fleet(), max_gap=300, gap_policy="idle")
    fake = [iv for iv in ivs if iv.v["gr_active"] == 0.0]
    assert no_data == 0 and sum(iv.dt for iv in fake) == 30 * 60
    with pytest.raises(ValueError):
        d.intervals(_gap_fleet(), gap_policy="zero")


def test_time_slicing_splits_allocation_and_merges_gpu_wide_fields():
    pts = []
    for m in range(60):
        t = T0 + m * 60
        pts += [
            s("DCGM_FI_DEV_GPU_UTIL_RATIO", 0.3, t, namespace="a", pod="p1"),
            s("DCGM_FI_DEV_GPU_UTIL_RATIO", 0.0, t, namespace="b", pod="p2"),
            s("DCGM_FI_DEV_BOARD_POWER_WATTS", 200, t),  # GPU-wide, no pod labels
        ]
    rep = d.build_report(d.normalise(pts))
    assert rep.owners["a/p1"].alloc_h == pytest.approx(0.5)
    assert rep.owners["b/p2"].alloc_h == pytest.approx(0.5)
    assert rep.owners["b/p2"].idle_h == pytest.approx(0.5)
    assert rep.owners["a/p1"].energy_kwh == pytest.approx(0.1)  # 200 W * 0.5 h
    assert rep.unallocated.alloc_h == 0


# ----------------------------------------------------------------------------- report


def _day(busy, minutes=180, **extra):
    return d.normalise(series(minutes, gr_active=busy, labels=POD, **extra))


def test_idle_allocated_hours_run_and_cost():
    busy = lambda m: 0.8 if m < 60 else 0.01  # noqa: E731 - 1 h busy, 2 h idle
    rep = d.build_report(_day(busy), d.Config(gpu_hour_price=3.0))
    u = rep.owners["ml/trainer-0"]
    assert u.alloc_h == pytest.approx(3.0)
    assert u.idle_h == pytest.approx(2.0)
    assert u.longest_idle_h == pytest.approx(2.0)
    f = next(f for f in rep.findings if f.kind == "IDLE_ALLOCATED")
    assert f.cost == pytest.approx(6.0) and f.severity == "high"


def test_idle_run_resets_across_gap_and_activity():
    pts = series(50, gr_active=0.0, labels=POD)  # 50 idle min
    pts += series(50, start=T0 + 60 * 60, gr_active=0.0, labels=POD)  # gap, 50 more
    rep = d.build_report(d.normalise(pts), d.Config(max_gap=300))
    u = rep.owners["ml/trainer-0"]
    assert u.idle_h == pytest.approx(100 / 60)
    assert u.longest_idle_h == pytest.approx(50 / 60)
    assert not [f for f in rep.findings if f.kind == "IDLE_ALLOCATED"]  # no 1 h run


def test_hoarding_needs_idle_and_memory_with_capacity_fallback():
    gib = 1024**3
    fb = {"fb_used": 60 * gib, "fb_free": 19 * gib, "fb_reserved": gib}  # 75% of 80 GiB
    rep = d.build_report(_day(0.0, **fb))
    assert rep.owners["ml/trainer-0"].hoard_h == pytest.approx(3.0)
    assert any(f.kind == "MEMORY_HOARD" for f in rep.findings)
    # same memory, busy: not hoarding
    assert d.build_report(_day(0.9, **fb)).owners["ml/trainer-0"].hoard_h == 0
    # idle, but 75% < a 0.8 threshold
    rep = d.build_report(_day(0.0, **fb), d.Config(hoard_fraction=0.8))
    assert rep.owners["ml/trainer-0"].hoard_h == 0
    assert d.capacity_of({"fb_capacity": 5.0, "fb_used": 1.0, "fb_free": 1.0}) == 5.0
    assert d.capacity_of({"fb_used": 1.0}) is None


def test_util_inflated_needs_sm_coverage():
    rep = d.build_report(_day(0.95, sm_active=0.06, gpu_util=0.97))
    assert any(f.kind == "UTIL_INFLATED" for f in rep.findings)
    assert not any(f.kind == "NO_SM_METRIC" for f in rep.findings)
    rep = d.build_report(_day(0.95, gpu_util=0.97))
    assert not any(f.kind == "UTIL_INFLATED" for f in rep.findings)
    assert any(f.kind == "NO_SM_METRIC" for f in rep.findings)
    rep = d.build_report(_day(0.95, sm_active=0.6))
    assert not any(f.kind == "UTIL_INFLATED" for f in rep.findings)


def test_busy_falls_back_to_gpu_util_and_clamps():
    assert d.busy_of({"gpu_util": 1.7}) == 1.0  # time-sliced pod sums can exceed 1
    assert d.busy_of({"gr_active": 0.2, "gpu_util": 0.9}) == 0.2
    assert d.busy_of({"power": 70}) is None


def test_xid_counts_code_changes_not_samples():
    codes = lambda m: 0 if m < 10 else (79 if m < 20 else 79)  # noqa: E731
    rep = d.build_report(_day(0.5, minutes=30, xid=codes))
    xids = [f for f in rep.findings if f.kind == "XID"]
    assert len(xids) == 1 and "XID 79" in xids[0].message and "ml/trainer-0" in xids[0].message
    codes2 = lambda m: [0, 13, 13, 0, 48][m // 6]  # noqa: E731
    rep = d.build_report(_day(0.5, minutes=30, xid=codes2))
    assert [f.message.split()[1] for f in rep.findings if f.kind == "XID"] == ["13", "48"]


def test_unallocated_and_conservation():
    pts = series(120, gr_active=0.0) + series(60, gr_active=0.5, labels={**POD, "UUID": "GPU-2"})
    rep = d.build_report(d.normalise(pts), d.Config(gpu_hour_price=2.0))
    assert rep.unallocated.alloc_h == pytest.approx(2.0)
    f = next(f for f in rep.findings if f.kind == "UNALLOCATED")
    assert f.cost == pytest.approx(4.0)
    assert rep.allocated.alloc_h + rep.unallocated.alloc_h == pytest.approx(rep.observed_h)


def test_empty_fleet_report_renders():
    rep = d.build_report({})
    assert rep.gpus == 0 and "0 GPUs" in d.render(rep)


# ----------------------------------------------------------------------------- demo


@pytest.fixture(scope="module")
def demo():
    samples = d.synthetic_fleet()
    return samples, d.build_report(d.normalise(samples), d.Config(gpu_hour_price=2.5))


def test_demo_findings_match_the_planted_problems(demo):
    _, rep = demo
    kinds = {(f.kind, f.subject) for f in rep.findings}
    assert ("IDLE_ALLOCATED", "research/vscode-bob") in kinds
    assert ("IDLE_ALLOCATED", "research/jupyter-alice") in kinds
    assert ("MEMORY_HOARD", "train/llm-pretrain-7b-0") in kinds
    assert ("MEMORY_HOARD", "serving/vllm-llama-8b-0") in kinds
    assert ("UTIL_INFLATED", "batch/embedder-0") in kinds
    assert ("DATA_GAP", "GPU-b0000000-0000-4000-8000-000000000000") in kinds
    assert any(k == "XID" for k, _ in kinds)
    assert ("NO_SM_METRIC", "fleet") in kinds and ("SCHEMA_MIX", "fleet") in kinds
    # healthy workloads stay quiet
    assert not any(subj.startswith("train/finetune") for _, subj in kinds)
    assert rep.schemas == {"new": 8, "legacy": 0, "mixed": 8}


def test_demo_gpu_hours_are_conserved(demo):
    _, rep = demo
    total = rep.allocated.alloc_h + rep.unallocated.alloc_h + rep.no_data_h
    assert total == pytest.approx(16 * 24)
    assert rep.no_data_h == pytest.approx(40 / 60)
    assert rep.owners["train/llm-pretrain-7b-0"].idle_h == pytest.approx(12.0)
    assert len(rep.owners["train/llm-pretrain-7b-0"].gpus) == 4


def test_demo_gpu_util_overstates_sm_activity(demo):
    _, rep = demo
    a = rep.allocated
    assert a.mean("gpu_util") > 2 * a.mean("sm_active")


def test_reading_legacy_as_new_units_is_absurd(demo):
    samples, rep = demo
    raw = d.build_report(d.normalise(samples, convert_units=False))
    assert raw.allocated.mean("gpu_util") > 10  # "2000% utilised"
    assert rep.allocated.mean("gpu_util") <= 1


def test_idle_threshold_sweep_is_monotone(demo):
    samples, _ = demo
    fleet = d.normalise(samples)
    idle = [
        d.build_report(fleet, d.Config(idle_threshold=t)).allocated.idle_h
        for t in (0.01, 0.05, 0.1, 0.2)
    ]
    assert idle == sorted(idle)


def test_experiments_text(demo):
    samples, _ = demo
    txt = d.experiments(samples, 2.5)
    assert "Gap policy" in txt and "Idle threshold sweep" in txt and "Schema mix" in txt


# ----------------------------------------------------------------------------- rules


def test_committed_rules_match_generator_and_parse():
    committed = (HERE / "examples" / "dcgm_rules.yml").read_text()
    assert committed == d.to_yaml(d.rule_groups())
    doc = yaml.safe_load(committed)
    assert doc == d.rule_groups()
    for f in (d.FIELD_BY_CANON[c] for c, _ in d.RECORDED):
        assert f.new in committed and f.old in committed


def test_to_yaml_round_trip_nested():
    obj = {"a": [{"b": 1, "c": ["x", 'q"uote', {"d": 2.5}]}, "s"], "e": {}, "f": [], "g": True}
    assert yaml.safe_load(d.to_yaml(obj)) == obj


def test_unify_expr_uses_exact_division():
    e = d.unify_expr(d.FIELD_BY_CANON["gpu_util"])
    assert e.endswith("(DCGM_FI_DEV_GPU_UTIL) / 100")
    assert e.startswith("max by (UUID, GPU_I_ID, namespace, pod, container)")


PROMTOOL = shutil.which("promtool")
needs_promtool = pytest.mark.skipif(
    PROMTOOL is None and not os.environ.get("REQUIRE_PROMTOOL"),
    reason="promtool not on PATH (CI installs it and sets REQUIRE_PROMTOOL=1)",
)


def _expected_alert(name, labels):
    """exp_labels + exp_annotations with {{ $labels.x }} templates rendered."""
    rule = next(r for g in d.rule_groups()["groups"] for r in g["rules"] if r.get("alert") == name)
    ann = {}
    for k, v in rule["annotations"].items():
        for lk, lv in labels.items():
            v = v.replace("{{ $labels." + lk + " }}", lv)
        ann[k] = v
    return {
        "exp_labels": {"alertname": name, **rule["labels"], **labels},
        "exp_annotations": ann,
    }


def _promtool(*args, cwd):
    assert PROMTOOL, "REQUIRE_PROMTOOL is set but promtool is not on PATH"
    return subprocess.run([PROMTOOL, *args], cwd=cwd, capture_output=True, text=True, timeout=300)


@needs_promtool
def test_promtool_check_rules():
    res = _promtool("check", "rules", "dcgm_rules.yml", cwd=HERE / "examples")
    assert res.returncode == 0, res.stdout + res.stderr


@needs_promtool
def test_promtool_unit_tests(tmp_path):
    """Inside Prometheus' rule engine:

    1) exporter upgrade at 30m: legacy series (Hostname, DCGM_FI_DRIVER_VERSION,
       percent) go stale, 4.9 series (hostname, DCGM_FI_SYSTEM_DRIVER_VERSION,
       ratio) start. The unified series is one continuous series, value 0.8.
    2) GPUAllocatedButIdle: a pod idle from the start fires at 90m (not at 85m);
       a pod busy until 60m fires at 60 + 30 + 90 = 180m (not at 175m); a busy
       pod never fires.
    3) DCGMMetricsMissing fires when neither schema has a utilisation series.
    """
    (tmp_path / "dcgm_rules.yml").write_text(d.to_yaml(d.rule_groups()))
    k8s = 'UUID="GPU-a",gpu="0",namespace="serving",pod="vllm-0",container="vllm"'
    old = f'{{{k8s},Hostname="node-a",DCGM_FI_DRIVER_VERSION="580.95.05"}}'
    new = f'{{{k8s},hostname="node-a",DCGM_FI_SYSTEM_DRIVER_VERSION="580.95.05"}}'
    unified = {"UUID": "GPU-a", "namespace": "serving", "pod": "vllm-0", "container": "vllm"}
    lab = ",".join(f'{k}="{v}"' for k, v in unified.items())

    def gr(uuid, pod, values):
        return {
            "series": f'DCGM_FI_PROF_GR_ENGINE_UTIL_RATIO{{UUID="{uuid}",namespace="ml",'
            f'pod="{pod}",container="c"}}',
            "values": values,
        }

    def idle_alert(uuid, pod):
        labels = {"UUID": uuid, "namespace": "ml", "pod": pod, "container": "c"}
        return _expected_alert("GPUAllocatedButIdle", labels)

    doc = {
        "rule_files": ["dcgm_rules.yml"],
        "evaluation_interval": "1m",
        "tests": [
            {
                "interval": "1m",
                "input_series": [
                    {"series": f"DCGM_FI_DEV_GPU_UTIL{old}", "values": "80x29 stale"},
                    {"series": f"DCGM_FI_DEV_GPU_UTIL_RATIO{new}", "values": "_x30 0.8x29"},
                    {"series": f"DCGM_FI_DEV_FB_USED{old}", "values": "1024x29 stale"},
                    {"series": f"DCGM_FI_DEV_FB_USED_BYTES{new}", "values": "_x30 1073741824x29"},
                ],
                "promql_expr_test": [
                    *[
                        {
                            "expr": f"gpu:gpu_util:ratio{{{lab}}}",
                            "eval_time": t,
                            "exp_samples": [
                                {"labels": f"gpu:gpu_util:ratio{{{lab}}}", "value": 0.8}
                            ],
                        }
                        for t in ("10m", "29m", "30m", "45m")
                    ],
                    *[
                        {
                            "expr": "count(gpu:fb_used:bytes == 1073741824)",
                            "eval_time": t,
                            "exp_samples": [{"labels": "{}", "value": 1}],
                        }
                        for t in ("10m", "45m")
                    ],
                    {
                        "expr": 'namespace:gpu_allocated:count{namespace="serving"}',
                        "eval_time": "45m",
                        "exp_samples": [
                            {
                                "labels": 'namespace:gpu_allocated:count{namespace="serving"}',
                                "value": 1,
                            }
                        ],
                    },
                ],
            },
            {
                "interval": "1m",
                "input_series": [
                    gr("GPU-idle", "notebook", "0x240"),
                    gr("GPU-late", "server", "0.7x60 0x180"),
                    gr("GPU-busy", "trainer", "0.9x240"),
                ],
                "alert_rule_test": [
                    {"eval_time": "85m", "alertname": "GPUAllocatedButIdle", "exp_alerts": []},
                    {
                        "eval_time": "95m",
                        "alertname": "GPUAllocatedButIdle",
                        "exp_alerts": [idle_alert("GPU-idle", "notebook")],
                    },
                    {
                        "eval_time": "175m",
                        "alertname": "GPUAllocatedButIdle",
                        "exp_alerts": [idle_alert("GPU-idle", "notebook")],
                    },
                    {
                        "eval_time": "185m",
                        "alertname": "GPUAllocatedButIdle",
                        "exp_alerts": [
                            idle_alert("GPU-idle", "notebook"),
                            idle_alert("GPU-late", "server"),
                        ],
                    },
                ],
            },
            {
                "interval": "1m",
                "input_series": [{"series": 'up{job="node"}', "values": "1x30"}],
                "alert_rule_test": [
                    {"eval_time": "5m", "alertname": "DCGMMetricsMissing", "exp_alerts": []},
                    {
                        "eval_time": "15m",
                        "alertname": "DCGMMetricsMissing",
                        "exp_alerts": [_expected_alert("DCGMMetricsMissing", {})],
                    },
                ],
            },
        ],
    }
    (tmp_path / "dcgm_test.yml").write_text(d.to_yaml(doc))
    res = _promtool("test", "rules", "dcgm_test.yml", cwd=tmp_path)
    assert res.returncode == 0, res.stdout + res.stderr


# ----------------------------------------------------------------------------- CLI


def test_cli_demo_json(capsys):
    assert d.main(["--demo", "--json", "--price", "2"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["gpus"] == 16 and "research/vscode-bob" in out["owners"]
    assert any(f["kind"] == "UTIL_INFLATED" for f in out["findings"])


def test_cli_emit_rules_and_exposition(capsys, tmp_path):
    assert d.main(["--emit-rules"]) == 0
    assert capsys.readouterr().out == d.to_yaml(d.rule_groups())
    p = tmp_path / "scrape.prom"
    p.write_text('DCGM_FI_DEV_GPU_UTIL_RATIO{UUID="GPU-q",pod="p",namespace="n"} 0.5\n')
    assert d.main(["--exposition", str(p)]) == 0
    assert "n/p" in capsys.readouterr().out
