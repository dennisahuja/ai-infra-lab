import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from burnrate import (
    DEMO_INCIDENTS,
    BurnWindow,
    Incident,
    SLOSpec,
    Traffic,
    budget_spent,
    burn_for_budget,
    burn_rate,
    dashboard,
    derived_report,
    detection_time,
    episodes,
    evaluate,
    fmt_num,
    latency_slo,
    le_label,
    main,
    make_traffic,
    mwmbr,
    prom_duration,
    rule_groups,
    run_simulation,
    samples_read,
    single_window,
    time_to_exhaustion,
    to_yaml,
    window_trip_time,
    workbook_policy,
)

HERE = Path(__file__).parent
AVAIL_ERR = 'sum(rate(llm_requests_total{job="llm-gateway",code=~"5.."}[$window]))'
AVAIL_TOT = 'sum(rate(llm_requests_total{job="llm-gateway"}[$window]))'


def avail_spec(mode: str = "exact") -> SLOSpec:
    return SLOSpec("llm-gateway-availability", 0.999, AVAIL_ERR, AVAIL_TOT, mode=mode)


def ttft_spec(mode: str = "exact") -> SLOSpec:
    return latency_slo(
        "ttft-500ms",
        0.99,
        "vllm:time_to_first_token_seconds",
        0.5,
        'model_name="llama-3.1-8b"',
        mode=mode,
    )


# ---------------------------------------------------------------- math


def test_workbook_policy_matches_published_burn_rates():
    p = workbook_policy(30)
    assert [(r.severity, r.long_minutes, r.short_minutes) for r in p] == [
        ("page", 60, 5),
        ("page", 360, 30),
        ("ticket", 4320, 360),
    ]
    assert [round(r.burn, 9) for r in p] == [14.4, 6.0, 1.0]
    assert [round(r.budget_fraction(30 * 1440), 9) for r in p] == [0.02, 0.05, 0.10]


def test_burn_scales_with_period():
    # Same 2%-in-1h intent on a 28-day period gives a smaller burn threshold.
    assert burn_for_budget(0.02, 60, 28 * 1440) == pytest.approx(13.44)
    with pytest.raises(ValueError):
        burn_for_budget(0, 60, 1440)


def test_burn_rate_and_exhaustion():
    assert burn_rate(0.01, 0.999) == pytest.approx(10)
    # 100% errors on a 99.9% / 30d SLO exhausts the budget in 43.2 minutes.
    assert time_to_exhaustion(1.0, 0.999, 30 * 1440) == pytest.approx(43.2)
    assert time_to_exhaustion(0, 0.999, 1440) == math.inf
    with pytest.raises(ValueError):
        burn_rate(0.1, 1.0)


def test_detection_time_formula():
    row = workbook_policy()[0]  # 1h/5m @ 14.4
    # Workbook: 100% errors trips the 1h window after 0.864 minutes.
    assert window_trip_time(1.0, 0.999, 60, 14.4) == pytest.approx(0.864)
    # At 5% errors the long window dominates: 14.4 * 0.001 * 60 / 0.05 = 17.28 min.
    assert detection_time(0.05, 0.999, row) == pytest.approx(17.28)
    # At or below the threshold ratio it never fires.
    assert detection_time(0.0144, 0.999, row) == math.inf


def test_page_always_spends_the_rows_budget_fraction():
    """Detection time / exhaustion time is constant per row: burn*W/period."""
    p = workbook_policy()
    for e in (0.02, 0.05, 0.3, 1.0):
        t = detection_time(e, 0.999, p[0])
        assert t / time_to_exhaustion(e, 0.999, 30 * 1440) == pytest.approx(0.02)


# ---------------------------------------------------------------- rules


def test_prom_duration_and_formatting():
    assert [prom_duration(m) for m in (5, 30, 60, 90, 360, 4320)] == [
        "5m",
        "30m",
        "1h",
        "90m",
        "6h",
        "3d",
    ]
    assert fmt_num(14.4 * 0.001) == "0.0144"
    # Prometheus 3 normalises le to float form: "1" would match nothing.
    assert le_label(1) == "1.0"
    assert le_label(0.5) == "0.5"
    assert le_label(2.5) == "2.5"


def test_rule_groups_structure():
    doc = rule_groups(avail_spec())
    rec, alerts = doc["groups"]
    assert [r["record"] for r in rec["rules"]] == [
        "slo:sli_error:rate5m",
        "slo:sli_total:rate5m",
        "slo:sli_error:ratio_rate5m",
        "slo:sli_error:ratio_rate30m",
        "slo:sli_error:ratio_rate1h",
        "slo:sli_error:ratio_rate6h",
        "slo:sli_error:ratio_rate3d",
        "slo:sli_error:ratio_rate30d",
        "slo:objective:ratio",
        "slo:error_budget:remaining_ratio",
    ]
    assert all(r["labels"] == {"slo": "llm-gateway-availability"} for r in rec["rules"])
    r3d = rec["rules"][6]["expr"]
    assert "rate(llm_requests_total" in r3d and "[3d]" in r3d and "$window" not in r3d
    page, ticket, exhausted = alerts["rules"]
    assert exhausted["alert"] == "ErrorBudgetExhausted" and exhausted["for"] == "15m"
    assert "remaining_ratio" in exhausted["expr"] and "<= 0" in exhausted["expr"]
    assert page["labels"]["severity"] == "page" and ticket["labels"]["severity"] == "ticket"
    assert "> 0.0144" in page["expr"] and "> 0.006" in page["expr"]
    assert page["expr"].count("\nor\n") == 1
    assert "ratio_rate3d" in ticket["expr"] and "> 0.001" in ticket["expr"]


def test_latency_rules_use_bucket_and_count():
    expr = _records(ttft_spec())["slo:sli_error:ratio_rate5m"]
    assert 'vllm:time_to_first_token_seconds_bucket{model_name="llama-3.1-8b",le="0.5"}[5m]' in expr
    assert 'vllm:time_to_first_token_seconds_count{model_name="llama-3.1-8b"}[5m]' in expr
    assert expr.startswith("1 - (")


def test_query_without_window_placeholder_rejected():
    with pytest.raises(ValueError):
        SLOSpec("x", 0.999, "sum(rate(errors[5m]))", AVAIL_TOT)


def test_spec_rejects_bad_mode_and_base():
    with pytest.raises(ValueError):
        SLOSpec("x", 0.999, AVAIL_ERR, AVAIL_TOT, mode="fast")
    with pytest.raises(ValueError):  # base longer than the 5m short window
        SLOSpec("x", 0.999, AVAIL_ERR, AVAIL_TOT, base_minutes=10)


def _records(spec: SLOSpec) -> dict[str, str]:
    return {r["record"]: r["expr"] for r in rule_groups(spec)["groups"][0]["rules"]}


def test_derived_mode_reads_base_records_not_raw_counters():
    exact, derived = _records(avail_spec()), _records(avail_spec("derived"))
    assert exact.keys() == derived.keys()  # same names: alerts and dashboard unchanged
    # The base window stays exact in both modes.
    assert derived["slo:sli_error:ratio_rate5m"] == exact["slo:sli_error:ratio_rate5m"]
    for w in ("30m", "1h", "6h", "3d", "30d"):
        expr = derived[f"slo:sli_error:ratio_rate{w}"]
        assert "llm_requests_total" not in expr
        sel = '{slo="llm-gateway-availability"}'
        assert expr == (
            f"sum_over_time(slo:sli_error:rate5m{sel}[{w}])\n/\n"
            f"sum_over_time(slo:sli_total:rate5m{sel}[{w}])\n"
        )
    # The period window is derived even in exact mode: rate(raw[30d]) is the
    # most expensive query an SLO could ask for.
    assert exact["slo:sli_error:ratio_rate30d"] == derived["slo:sli_error:ratio_rate30d"]
    # Alerts are identical text in both modes: only the records change.
    assert rule_groups(avail_spec())["groups"][1] == rule_groups(avail_spec("derived"))["groups"][1]


def test_budget_records_use_objective():
    rec = _records(ttft_spec())
    assert rec["slo:objective:ratio"] == "vector(0.99)\n"
    assert rec["slo:error_budget:remaining_ratio"] == (
        '1 - slo:sli_error:ratio_rate30d{slo="ttft-500ms"} / 0.01\n'
    )
    # Latency base error rate = total - good, so the derived ratio matches 1 - good/total.
    assert rec["slo:sli_error:rate5m"].startswith("sum(rate(vllm:time_to_first_token_seconds_count")
    assert (
        ' - sum(rate(vllm:time_to_first_token_seconds_bucket{model_name="llama-3.1-8b",le="0.5"}'
        in (rec["slo:sli_error:rate5m"])
    )


# ---------------------------------------------------------------- dashboard

RECORD_RE = re.compile(r"slo:[a-z_]+:[a-z_0-9]+")


def _targets(dash: dict) -> list[tuple[dict, dict]]:
    return [(p, t) for p in dash["panels"] for t in p["targets"]]


def test_dashboard_layout_is_valid():
    dash = dashboard()
    ids = [p["id"] for p in dash["panels"]]
    assert len(ids) == len(set(ids))
    cells = set()
    for p in dash["panels"]:
        g = p["gridPos"]
        assert g["x"] >= 0 and g["x"] + g["w"] <= 24 and g["h"] > 0
        mine = {
            (x, y) for x in range(g["x"], g["x"] + g["w"]) for y in range(g["y"], g["y"] + g["h"])
        }
        assert not cells & mine, f"panel {p['id']} overlaps another"
        cells |= mine
        assert p["datasource"] == {"type": "prometheus", "uid": "${datasource}"}
        refs = [t["refId"] for t in p["targets"]]
        assert len(refs) == len(set(refs)) and refs
    names = [v["name"] for v in dash["templating"]["list"]]
    assert names == ["datasource", "slo"]
    assert json.loads(json.dumps(dash)) == dash


def test_dashboard_reads_only_generated_records_and_scopes_every_query():
    """Every slo:* series a panel queries must be produced by rule_groups, in both
    modes and for both SLI kinds, and every query must be scoped to $slo."""
    produced = set()
    for spec in (avail_spec(), avail_spec("derived"), ttft_spec(), ttft_spec("derived")):
        names = set(_records(spec))
        produced = names if not produced else produced & names
    for _, t in _targets(dashboard()):
        used = set(RECORD_RE.findall(t["expr"]))
        assert used <= produced, used - produced
        assert '$slo"' in t["expr"]
        assert "rate(" not in t["expr"]  # no raw-counter queries on the dashboard
    burn = next(p for p in dashboard()["panels"] if p["title"] == "Burn rate by window")
    assert [t["legendFormat"] for t in burn["targets"]] == ["5m", "30m", "1h", "6h", "3d"]
    steps = burn["fieldConfig"]["defaults"]["thresholds"]["steps"]
    assert [s["value"] for s in steps] == [None, 1, 6, 14.4]


def test_dashboard_follows_policy_without_1h_window():
    pol = [BurnWindow("page", 120, 10, 7.2), BurnWindow("ticket", 1440, 120, 1.5)]
    dash = dashboard(28, pol)
    ratio = next(p for p in dash["panels"] if p["title"] == "Error ratio vs budget")
    assert "ratio_rate2h" in ratio["targets"][1]["expr"]
    assert "28d" in dash["panels"][0]["title"]


def test_yaml_emitter_shapes():
    out = to_yaml({"a": [{"b": "x\ny\n", "c": 1.5}, "s"], "e": {}, "t": True})
    assert out == 'a:\n  - b: |\n      x\n      y\n    c: 1.5\n  - "s"\ne: {}\nt: true\n'


def test_committed_examples_are_up_to_date():
    """The rule files in examples/ must be exactly what the generator produces."""
    assert (HERE / "examples/availability_slo_rules.yml").read_text() == to_yaml(
        rule_groups(avail_spec())
    )
    assert (HERE / "examples/ttft_slo_rules.yml").read_text() == to_yaml(rule_groups(ttft_spec()))
    assert (HERE / "examples/availability_slo_rules_derived.yml").read_text() == to_yaml(
        rule_groups(avail_spec("derived"))
    )
    committed = json.loads((HERE / "examples/slo_dashboard.json").read_text())
    assert committed == dashboard()


# ---------------------------------------------------------------- promtool

PROMTOOL = shutil.which("promtool")
needs_promtool = pytest.mark.skipif(
    PROMTOOL is None and not os.environ.get("REQUIRE_PROMTOOL"),
    reason="promtool not on PATH (CI installs it and sets REQUIRE_PROMTOOL=1)",
)


def _promtool(*args: str, cwd: Path) -> subprocess.CompletedProcess:
    assert PROMTOOL, "REQUIRE_PROMTOOL is set but promtool is not on PATH"
    return subprocess.run([PROMTOOL, *args], cwd=cwd, capture_output=True, text=True, timeout=300)


def _alert(spec: SLOSpec, severity: str) -> dict:
    rule = next(
        r
        for r in rule_groups(spec)["groups"][1]["rules"]
        if r["labels"]["severity"] == severity and r["alert"] == "ErrorBudgetBurn"
    )
    return {"exp_labels": rule["labels"], "exp_annotations": rule["annotations"]}


@needs_promtool
def test_promtool_check_rules():
    files = [
        "availability_slo_rules.yml",
        "availability_slo_rules_derived.yml",
        "ttft_slo_rules.yml",
    ]
    res = _promtool("check", "rules", *files, cwd=HERE / "examples")
    assert res.returncode == 0, res.stdout + res.stderr


OK = 'llm_requests_total{job="llm-gateway",code="200"}'
BAD = 'llm_requests_total{job="llm-gateway",code="500"}'


def _run_promtool_tests(tmp_path: Path, specs: list[SLOSpec], tests: list[dict]) -> None:
    files = []
    for i, spec in enumerate(specs):
        (tmp_path / f"r{i}.yml").write_text(to_yaml(rule_groups(spec)))
        files.append(f"r{i}.yml")
    doc = {"rule_files": files, "evaluation_interval": "1m", "tests": tests}
    (tmp_path / "t.yml").write_text(to_yaml(doc))
    res = _promtool("test", "rules", "t.yml", cwd=tmp_path)
    assert res.returncode == 0, res.stdout + res.stderr


@needs_promtool
def test_promtool_derived_mode_fires_like_exact(tmp_path):
    """The three exact-mode scenarios, against derived rules.

    Derived windows are smeared by one 5m base window, so detection is ~2 minutes
    later (the simulator measures +2m for the 1h/5m row). The latency page that exact
    mode raises by +20m is checked at +23m. The slow burn uses 1m samples: the 5m
    base rate needs at least two samples inside its window, so a 5m scrape would
    leave every derived window empty (the base window must be >= 2 scrape intervals).
    """
    spec, lat = avail_spec("derived"), ttft_spec("derived")
    b = 'vllm:time_to_first_token_seconds_bucket{model_name="llama-3.1-8b",le="0.5"}'
    c = 'vllm:time_to_first_token_seconds_count{model_name="llama-3.1-8b"}'
    page, ticket = _alert(spec, "page"), _alert(spec, "ticket")
    lpage, lticket = _alert(lat, "page"), _alert(lat, "ticket")
    burn = "ErrorBudgetBurn"
    tests = [
        {
            "interval": "1m",
            "input_series": [
                {"series": OK, "values": "0+1000x120 120000+0x60"},
                {"series": BAD, "values": "0+0x120 1000+1000x59"},
            ],
            "alert_rule_test": [
                {"eval_time": "119m", "alertname": burn, "exp_alerts": []},
                {"eval_time": "125m", "alertname": burn, "exp_alerts": [page, ticket]},
            ],
        },
        {
            "interval": "1m",
            "input_series": [
                {"series": OK, "values": "0+1000x4320 4320000+995x1440"},
                {"series": BAD, "values": "0+0x4320 5+5x1439"},
            ],
            "alert_rule_test": [
                {"eval_time": "3d13h", "alertname": burn, "exp_alerts": []},
                {"eval_time": "3d16h", "alertname": burn, "exp_alerts": [ticket]},
            ],
        },
        {
            "interval": "1m",
            "input_series": [
                {"series": c, "values": "0+1000x180"},
                {"series": b, "values": "0+1000x120 120500+500x59"},
            ],
            "alert_rule_test": [
                {"eval_time": "119m", "alertname": burn, "exp_alerts": []},
                {"eval_time": "134m", "alertname": burn, "exp_alerts": [lticket]},
                {"eval_time": "143m", "alertname": burn, "exp_alerts": [lpage, lticket]},
            ],
        },
    ]
    _run_promtool_tests(tmp_path, [spec, lat], tests)


def _dashboard_exprs(slo: str) -> list[str]:
    return [t["expr"].replace("$slo", slo) for _, t in _targets(dashboard())]


@needs_promtool
@pytest.mark.parametrize("mode", ["exact", "derived"])
def test_promtool_budget_and_dashboard_queries(tmp_path, mode):
    """Steady 0.05% errors on a 99.9% SLO (2000 req/min, 1 error/min) for a day.

    Every window's burn rate is exactly 0.5 and half the budget remains. Every
    dashboard query runs in Prometheus' engine and returns exactly one series.
    Then 0.2% errors (burn 2): budget remaining goes negative and
    ErrorBudgetExhausted fires only after its 15m ``for``.
    """
    spec = avail_spec(mode)
    slo = spec.name
    sel = f'{{slo="{slo}"}}'
    near = "abs(({expr}) - {v}) < bool 1e-9"
    exprs = [
        {"expr": f"count({e})", "eval_time": "1d", "exp_samples": [{"labels": "{}", "value": 1}]}
        for e in _dashboard_exprs(slo)
        if "ALERTS" not in e or "vector(0)" in e
    ]
    checks = [(f"slo:error_budget:remaining_ratio{sel}", 0.5)] + [
        (f"slo:sli_error:ratio_rate{w}{sel} / on(slo) (1 - slo:objective:ratio{sel})", 0.5)
        for w in ("5m", "30m", "1h", "6h", "3d", "30d")
    ]
    exprs += [
        {
            "expr": near.format(expr=e, v=v),
            "eval_time": "1d",
            "exp_samples": [{"labels": sel, "value": 1}],
        }
        for e, v in checks
    ]
    exhausted = next(
        r for r in rule_groups(spec)["groups"][1]["rules"] if r["alert"] == "ErrorBudgetExhausted"
    )
    fired = {
        "exp_labels": exhausted["labels"],
        "exp_annotations": {
            "summary": exhausted["annotations"]["summary"],
            "description": exhausted["annotations"]["description"].replace(
                "{{ $value | humanizePercentage }}", "-100%"
            ),
        },
    }
    tests = [
        {
            "interval": "1m",
            "input_series": [
                {"series": OK, "values": "0+1999x1440"},
                {"series": BAD, "values": "0+1x1440"},
            ],
            "promql_expr_test": exprs,
            "alert_rule_test": [
                {"eval_time": "1d", "alertname": "ErrorBudgetExhausted", "exp_alerts": []}
            ],
        },
        {
            "interval": "1m",
            "input_series": [
                {"series": OK, "values": "0+1996x120"},
                {"series": BAD, "values": "0+4x120"},
            ],
            "promql_expr_test": [
                {
                    "expr": near.format(expr=f"slo:error_budget:remaining_ratio{sel}", v=-1),
                    "eval_time": "30m",
                    "exp_samples": [{"labels": sel, "value": 1}],
                },
                # The "Alert state" panel query sees both alerts: the burn ticket
                # (burn 2 > 1x on 3d/6h) and the budget-exhausted alert.
                *[
                    {
                        "expr": f"count({e})",
                        "eval_time": "30m",
                        "exp_samples": [{"labels": "{}", "value": 2}],
                    }
                    for e in _dashboard_exprs(slo)
                    if e.startswith("ALERTS")
                ],
            ],
            "alert_rule_test": [
                {"eval_time": "10m", "alertname": "ErrorBudgetExhausted", "exp_alerts": []},
                {"eval_time": "30m", "alertname": "ErrorBudgetExhausted", "exp_alerts": [fired]},
            ],
        },
    ]
    _run_promtool_tests(tmp_path, [spec], tests)


@needs_promtool
def test_promtool_unit_tests_fire_at_predicted_times(tmp_path):
    """Run the generated rules inside Prometheus' own rule engine.

    1) Fast burn: 2h healthy at 1000 req/min, then 100% errors. The 1h/5m row
       trips after ~0.9 min (theory), so it must not fire 1m before the outage and
       must fire 5m into it.
    2) Slow burn: 3d healthy, then 0.5% errors (5x, below both page burns). The
       ticket long window trips at 0.001*72h/0.005 = 14.4h, so no alert at 13h and
       a ticket (and no page) at 16h.
    3) Latency: 2h with every request under 0.5s, then 50% of requests slower
       (50x burn on a 99% SLO): page after ~17.3 minutes, not before.
    """
    spec, lat = avail_spec(), ttft_spec()
    (tmp_path / "a.yml").write_text(to_yaml(rule_groups(spec)))
    (tmp_path / "l.yml").write_text(to_yaml(rule_groups(lat)))
    ok = 'llm_requests_total{job="llm-gateway",code="200"}'
    bad = 'llm_requests_total{job="llm-gateway",code="500"}'
    b = 'vllm:time_to_first_token_seconds_bucket{model_name="llama-3.1-8b",le="0.5"}'
    c = 'vllm:time_to_first_token_seconds_count{model_name="llama-3.1-8b"}'
    page, ticket = _alert(spec, "page"), _alert(spec, "ticket")
    lpage, lticket = _alert(lat, "page"), _alert(lat, "ticket")
    doc = {
        "rule_files": ["a.yml", "l.yml"],
        "evaluation_interval": "1m",
        "tests": [
            {
                "interval": "1m",
                "input_series": [
                    {"series": ok, "values": "0+1000x120 120000+0x60"},
                    {"series": bad, "values": "0+0x120 1000+1000x59"},
                ],
                "alert_rule_test": [
                    {"eval_time": "119m", "alertname": "ErrorBudgetBurn", "exp_alerts": []},
                    # Only 2h of history, so the 6h and 3d windows see the outage
                    # too: a hard outage pages *and* opens a ticket.
                    {
                        "eval_time": "125m",
                        "alertname": "ErrorBudgetBurn",
                        "exp_alerts": [page, ticket],
                    },
                ],
            },
            {
                "interval": "5m",
                # 3d = 864 samples at 5m, then 0.5% errors for 1 day (288 samples).
                "input_series": [
                    {"series": ok, "values": "0+5000x864 4320000+4975x288"},
                    {"series": bad, "values": "0+0x864 25+25x287"},
                ],
                "alert_rule_test": [
                    {"eval_time": "3d13h", "alertname": "ErrorBudgetBurn", "exp_alerts": []},
                    {"eval_time": "3d16h", "alertname": "ErrorBudgetBurn", "exp_alerts": [ticket]},
                ],
            },
            {
                "interval": "1m",
                "input_series": [
                    {"series": c, "values": "0+1000x180"},
                    {"series": b, "values": "0+1000x120 120500+500x59"},
                ],
                "alert_rule_test": [
                    {"eval_time": "119m", "alertname": "ErrorBudgetBurn", "exp_alerts": []},
                    # 99% SLO: page threshold is 14.4% errors, so 50% slow trips the
                    # 1h window after 0.144 * 60 / 0.5 = 17.3 min. The ticket (1%) is
                    # already firing at 14m; the page is not, yet.
                    {"eval_time": "134m", "alertname": "ErrorBudgetBurn", "exp_alerts": [lticket]},
                    {
                        "eval_time": "140m",
                        "alertname": "ErrorBudgetBurn",
                        "exp_alerts": [lpage, lticket],
                    },
                ],
            },
        ],
    }
    (tmp_path / "burnrate_test.yml").write_text(to_yaml(doc))
    res = _promtool("test", "rules", "burnrate_test.yml", cwd=tmp_path)
    assert res.returncode == 0, res.stdout + res.stderr


# ---------------------------------------------------------------- simulation


def test_traffic_ratio_is_traffic_weighted():
    tr = Traffic(total=[100, 900, 1000], errors=[100, 0, 10])
    assert tr.ratio(1, 2) == pytest.approx(100 / 1000)
    assert tr.ratio(2, 1) == pytest.approx(0.01)
    assert tr.ratio(2, 10) == pytest.approx(110 / 2000)  # window longer than history


def test_simulated_detection_matches_closed_form():
    """No noise, no background: a step to 5% must page at ceil(17.28) minutes."""
    inc = Incident("step", 600, 300, 0.05)
    tr = make_traffic(1440, [inc], diurnal=0, background=0, blips_per_day=0, noise=False)
    rep = evaluate(tr, mwmbr(workbook_policy()[:2], 0.999), "page", [inc], 360)
    expected = detection_time(0.05, 0.999, workbook_policy()[0])
    # Minute t covers (t-1, t], so the first firing minute index is ceil(expected) - 1.
    assert rep.outcomes["step"].detect_min == math.ceil(expected) - 1
    assert rep.false_episodes == 0


def test_mwmbr_resets_with_short_window_while_long_window_lingers():
    inc = Incident("outage", 600, 10, 1.0)
    tr = make_traffic(1440, [inc], diurnal=0, background=0, blips_per_day=0, noise=False)
    long_only = evaluate(tr, single_window(60, 14.4, 0.999), "1h", [inc], 60)
    fast_row = BurnWindow("page", 60, 5, 14.4)
    multi = evaluate(tr, mwmbr([fast_row], 0.999), "mw", [inc], 60)
    assert long_only.outcomes["outage"].reset_min >= 55  # stays up ~1h after recovery
    assert multi.outcomes["outage"].reset_min <= 5  # clears with the 5m window


def test_blips_page_naive_but_rarely_mwmbr():
    """10 seeded weeks of background noise + ~1 blip/day, no incidents."""
    naive = page = 0
    for seed in range(10):
        tr = make_traffic(7 * 1440, [], seed=seed)
        naive += len(episodes(tr, single_window(5, 1, 0.999)))
        page += len(episodes(tr, mwmbr(workbook_policy()[:2], 0.999)))
    assert naive >= 150  # measured 273: the naive rule fires several times a day
    assert page <= 3  # measured 1: two blips in the same hour


def test_budget_spent_of_full_outage():
    inc = Incident("o", 0, 43, 1.0)
    tr = make_traffic(30 * 1440, [inc], diurnal=0, background=0, blips_per_day=0, noise=False)
    # 43 minutes of 100% errors on 99.9%/30d with uniform traffic: 43/43.2 of budget.
    assert budget_spent(tr, 0, 43, 0.999, 30 * 1440) == pytest.approx(43 / 43.2)


def test_demo_simulation_is_deterministic_and_sane():
    out = run_simulation(seed=7)
    assert out == run_simulation(seed=7)
    for inc in DEMO_INCIDENTS:
        assert inc.name in out


def test_traffic_derived_and_avg_ratios():
    # Two base intervals: 900 req with 9 errors (1%), then 100 req with 10 errors (10%).
    tr = Traffic(total=[900, 100], errors=[9, 10])
    # base=1 makes each minute its own base interval.
    assert tr.derived_ratio(1, 2, base=1) == pytest.approx(19 / 1000)  # traffic-weighted
    assert tr.avg_ratio(1, 2, base=1) == pytest.approx((0.01 + 0.10) / 2)  # unweighted
    assert tr.derived_ratio(1, 1, base=1) == tr.ratio(1, 1)  # window <= base is exact
    with pytest.raises(ValueError):
        tr.window_ratio("median", 1, 2)


def test_ratio_of_sums_tracks_exact_and_avg_of_ratios_does_not():
    """On the diurnal demo month the derived 3d window stays within a few hundredths
    of a burn unit of exact. The mean of 5m ratios drifts by tenths, because it gives a
    quiet night interval the same weight as the daily peak."""
    tr = make_traffic(30 * 1440, DEMO_INCIDENTS, seed=7)
    ts = range(4320, 30 * 1440, 13)

    def p99(method: str) -> float:
        d = sorted(abs(tr.window_ratio(method, t, 4320) - tr.ratio(t, 4320)) for t in ts)
        return d[int(0.99 * len(d))] / 0.001

    # Measured p99 (every minute): 0.007 vs 0.554 burn units. The maxima are close
    # (0.60 vs 0.68): both come from the 5m smear at the edge of the full outage.
    assert p99("sum") < 0.05 * p99("avg")
    end = 30 * 1440 - 1
    rem = {m: 1 - tr.window_ratio(m, end, 30 * 1440) / 0.001 for m in ("exact", "sum", "avg")}
    assert rem["sum"] == pytest.approx(rem["exact"], abs=0.001)
    assert rem["avg"] - rem["exact"] > 0.02  # avg of ratios hides budget spent at peak


def test_avg_of_ratios_pages_for_night_incident_exact_ignores():
    """1% errors for 4h at the traffic trough spends 2.3% of the budget, under the
    5%-in-6h page row: exact and ratio-of-sums stay quiet, avg-of-ratios pages."""
    inc = Incident("night", 2 * 1440 + 1080 - 120, 240, 0.01)
    tr = make_traffic(7 * 1440, [inc], blips_per_day=0, noise=False)
    page = workbook_policy()[:2]
    out = {
        m: evaluate(tr, mwmbr(page, 0.999, m), m, [inc], 360).outcomes["night"].detect_min
        for m in ("exact", "sum", "avg")
    }
    assert math.isinf(out["exact"]) and math.isinf(out["sum"])
    assert not math.isinf(out["avg"])


def test_derived_detection_lags_exact_by_about_half_a_base_window():
    inc = Incident("step", 600, 300, 0.05)
    tr = make_traffic(1440, [inc], diurnal=0, background=0, blips_per_day=0, noise=False)
    page = workbook_policy()[:1]
    exact = evaluate(tr, mwmbr(page, 0.999, "exact"), "e", [inc], 60).outcomes["step"]
    der = evaluate(tr, mwmbr(page, 0.999, "sum"), "d", [inc], 60).outcomes["step"]
    assert 1 <= der.detect_min - exact.detect_min <= 3


def test_samples_read_and_report():
    assert samples_read(4320, 500, 15) == 8_640_000
    assert samples_read(4320, 2, 60) == 8_640
    out = derived_report(seed=7)
    assert out == derived_report(seed=7)
    assert "ratio of sums" in out and "avg of ratios" in out


def test_cli(capsys):
    assert main(["budget", "--objective", "0.999"]) == 0
    assert "43.2 minutes" in capsys.readouterr().out
    assert main(["table", "--objective", "0.999"]) == 0
    assert "14.4x" in capsys.readouterr().out
    assert main(["rules", "--slo", "x", "--objective", "0.99"]) == 2
    args = ["rules", "--slo", "x", "--objective", "0.99", "--latency-metric", "m"]
    assert main([*args, "--threshold", "1"]) == 0
    assert 'le="1.0"' in capsys.readouterr().out
    assert main([*args, "--threshold", "1", "--mode", "derived"]) == 0
    assert "sum_over_time(slo:sli_error:rate5m" in capsys.readouterr().out
    assert main(["dashboard"]) == 0
    assert json.loads(capsys.readouterr().out)["uid"] == "slo-burn-rate"
