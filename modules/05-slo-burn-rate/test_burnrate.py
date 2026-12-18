import math
import os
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
    single_window,
    time_to_exhaustion,
    to_yaml,
    window_trip_time,
    workbook_policy,
)

HERE = Path(__file__).parent
AVAIL_ERR = 'sum(rate(llm_requests_total{job="llm-gateway",code=~"5.."}[$window]))'
AVAIL_TOT = 'sum(rate(llm_requests_total{job="llm-gateway"}[$window]))'


def avail_spec() -> SLOSpec:
    return SLOSpec("llm-gateway-availability", 0.999, AVAIL_ERR, AVAIL_TOT)


def ttft_spec() -> SLOSpec:
    return latency_slo(
        "ttft-500ms", 0.99, "vllm:time_to_first_token_seconds", 0.5, 'model_name="llama-3.1-8b"'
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
        "slo:sli_error:ratio_rate5m",
        "slo:sli_error:ratio_rate30m",
        "slo:sli_error:ratio_rate1h",
        "slo:sli_error:ratio_rate6h",
        "slo:sli_error:ratio_rate3d",
    ]
    assert all(r["labels"] == {"slo": "llm-gateway-availability"} for r in rec["rules"])
    assert "[3d]" in rec["rules"][-1]["expr"] and "$window" not in rec["rules"][-1]["expr"]
    page, ticket = alerts["rules"]
    assert page["labels"]["severity"] == "page" and ticket["labels"]["severity"] == "ticket"
    assert "> 0.0144" in page["expr"] and "> 0.006" in page["expr"]
    assert page["expr"].count("\nor\n") == 1
    assert "ratio_rate3d" in ticket["expr"] and "> 0.001" in ticket["expr"]


def test_latency_rules_use_bucket_and_count():
    rec = rule_groups(ttft_spec())["groups"][0]["rules"]
    expr = rec[0]["expr"]
    assert 'vllm:time_to_first_token_seconds_bucket{model_name="llama-3.1-8b",le="0.5"}[5m]' in expr
    assert 'vllm:time_to_first_token_seconds_count{model_name="llama-3.1-8b"}[5m]' in expr
    assert expr.startswith("1 - (")


def test_query_without_window_placeholder_rejected():
    with pytest.raises(ValueError):
        SLOSpec("x", 0.999, "sum(rate(errors[5m]))", AVAIL_TOT)


def test_yaml_emitter_shapes():
    out = to_yaml({"a": [{"b": "x\ny\n", "c": 1.5}, "s"], "e": {}, "t": True})
    assert out == 'a:\n  - b: |\n      x\n      y\n    c: 1.5\n  - "s"\ne: {}\nt: true\n'


def test_committed_examples_are_up_to_date():
    """The rule files in examples/ must be exactly what the generator produces."""
    assert (HERE / "examples/availability_slo_rules.yml").read_text() == to_yaml(
        rule_groups(avail_spec())
    )
    assert (HERE / "examples/ttft_slo_rules.yml").read_text() == to_yaml(rule_groups(ttft_spec()))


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
        r for r in rule_groups(spec)["groups"][1]["rules"] if r["labels"]["severity"] == severity
    )
    return {"exp_labels": rule["labels"], "exp_annotations": rule["annotations"]}


@needs_promtool
def test_promtool_check_rules():
    res = _promtool(
        "check", "rules", "availability_slo_rules.yml", "ttft_slo_rules.yml", cwd=HERE / "examples"
    )
    assert res.returncode == 0, res.stdout + res.stderr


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


def test_cli(capsys):
    assert main(["budget", "--objective", "0.999"]) == 0
    assert "43.2 minutes" in capsys.readouterr().out
    assert main(["table", "--objective", "0.999"]) == 0
    assert "14.4x" in capsys.readouterr().out
    assert main(["rules", "--slo", "x", "--objective", "0.99"]) == 2
    args = ["rules", "--slo", "x", "--objective", "0.99", "--latency-metric", "m"]
    assert main([*args, "--threshold", "1"]) == 0
    assert 'le="1.0"' in capsys.readouterr().out
