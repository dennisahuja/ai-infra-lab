import math
import os
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest
import vllmk8s as v
import yaml

HERE = Path(__file__).parent
MANIFEST = HERE / "manifests" / "vllm-llama-3-1-8b.yaml"


def _docs():
    plan = v.plan_capacity("llama-3.1-8b", "h100-80gb")
    cfg = v.DeployConfig()
    return plan, cfg, v.render(plan, cfg)


def _by_kind(docs):
    return {d["kind"]: d for d in docs}


# ----------------------------------------------------------------------------- capacity


def test_kv_bytes_per_token_llama_8b_is_128_kib():
    # 2 (K,V) * 32 layers * 8 KV heads * 128 dims * 2 bytes
    assert v.kv_bytes_per_token(v.MODELS["llama-3.1-8b"]) == 131072


def test_plan_budget_adds_up():
    p = v.plan_capacity("llama-3.1-8b", "h100-80gb", gpu_mem_util=0.9, overhead_gib=3.0)
    budget = 81559 * v.MIB * 0.9 / v.GIB
    assert p.weights_gib_per_gpu + p.kv_gib_per_gpu + 3.0 == pytest.approx(budget, abs=0.02)
    assert p.kv_tokens == pytest.approx(p.kv_gib_per_gpu * v.GIB / 131072, rel=1e-3)
    assert p.max_num_seqs % 8 == 0
    assert p.max_num_seqs * p.avg_ctx_tokens <= p.kv_tokens


def test_tensor_parallel_shards_weights_but_pools_kv():
    p1 = v.plan_capacity("llama-3.1-70b", "h100-80gb", tp=4)
    p2 = v.plan_capacity("llama-3.1-70b", "h100-80gb", tp=8)
    assert p2.weights_gib_per_gpu == pytest.approx(p1.weights_gib_per_gpu / 2, rel=1e-3)
    assert p2.kv_tokens > 2 * p1.kv_tokens  # freed weight memory goes to KV on every rank


def test_plan_rejects_impossible_configs():
    with pytest.raises(ValueError, match="KV cache holds"):
        v.plan_capacity("llama-3.1-70b", "h100-80gb", tp=1)
    with pytest.raises(ValueError, match="must divide"):
        v.plan_capacity("qwen2.5-7b", "h100-80gb", tp=8)  # 4 KV heads
    with pytest.raises(ValueError, match="model context"):
        v.plan_capacity("qwen2.5-7b", "h100-80gb", max_model_len=65536)


# ----------------------------------------------------------------------------- autoscaling math


def test_queue_threshold_is_littles_law():
    # mu = 144/12 = 12 req/s; a 2 s wait corresponds to 24 waiting requests
    assert v.queue_threshold(144, 12.0, 2.0) == pytest.approx(24.0)


@pytest.mark.parametrize("lam,lead,w", [(30, 180, 2), (50, 60, 5), (12, 600, 1), (100, 30, 10)])
def test_min_warm_replicas_is_tight(lam, lead, w):
    mu = v.per_replica_rate(64, 12.0)
    n = v.min_warm_replicas(lam, mu, lead, w)
    assert v.wait_after_step(lam, mu, n, lead) <= w + 1e-9
    if n > 1:
        assert v.wait_after_step(lam, mu, n - 1, lead) > w


def test_wait_after_step_matches_fluid_sim():
    """Closed form vs simulation: N saturated replicas, no autoscaling, step to lam."""
    cfg = v.SimConfig(seqs=64, service_s=12.0, base_rps=16.0, peak_rps=24.0, step_at_s=0)
    # base load == capacity, so after the step the backlog neither grows nor drains and the
    # request that arrived at T=300 s is admitted at T + wait; run long enough to observe it.
    cfg = replace(cfg, step_len_s=300, duration_s=500)
    n = 3  # 3 * 64/12 = 16 req/s capacity, already saturated by the base load
    r = v.simulate(cfg, "concurrency", 1.0, fixed_replicas=n)
    mu = v.per_replica_rate(64, 12.0)
    assert r.max_wait_s == pytest.approx(v.wait_after_step(24.0, mu, n, 300), rel=0.03)


def test_startup_failure_threshold_covers_p99():
    f = v.startup_failure_threshold(300, 10, 1.5)
    assert f == 45 and f * 10 >= 300 * 1.5


# ----------------------------------------------------------------------------- simulation


def test_queue_depth_only_flaps_under_flat_load():
    """Waiting==0 reads as 'no demand': the HPA drains to minReplicas, a queue builds while new
    pods start, and the next decision overshoots. Concurrency tracks lambda*S and holds."""
    cfg = replace(v.SimConfig(), peak_rps=10.0)
    q = v.simulate(cfg, "waiting", v.queue_threshold(64, 12.0, 2.0))
    c = v.simulate(cfg, "concurrency", v.concurrency_threshold(64))
    assert q.scale_events > 10 and q.pct_over_slo > 5
    assert c.scale_events <= 2 and c.pct_over_slo == 0
    assert c.peak_replicas == math.ceil(10 * 12 / v.concurrency_threshold(64))
    assert c.replica_seconds < q.replica_seconds / 2


def test_reactive_scaling_cannot_absorb_a_step_but_warm_floor_can():
    cfg = v.SimConfig()  # 10 -> 30 rps step, 180 s lead time
    rows = {label.split("=")[0]: r for label, _, r in v.policy_rows(cfg, 2.0)}
    assert rows["concurrency"].max_wait_s > 60
    assert rows["conc+warm"].max_wait_s == 0
    # overshoot from backlog during lead time costs more than holding the warm floor
    assert rows["conc+warm"].replica_seconds < rows["concurrency"].replica_seconds


def test_reactive_scaling_keeps_up_with_slow_ramp_and_short_lead():
    cfg = replace(v.SimConfig(), ramp_s=900, lead_s=60)
    r = v.simulate(cfg, "concurrency", v.concurrency_threshold(64))
    assert r.pct_over_slo == 0
    # 360 in flight / 51.2 = 7.03: within the HPA's 10% tolerance of 7 replicas, so it stays at 7
    thr = v.concurrency_threshold(64)
    assert r.peak_replicas * thr * (1 + cfg.tolerance) >= 30 * 12 > (r.peak_replicas - 1) * thr


def test_sim_respects_bounds():
    cfg = replace(v.SimConfig(), max_replicas=5)
    r = v.simulate(cfg, "waiting", 1.0)
    assert r.peak_replicas <= 5
    with pytest.raises(ValueError):
        v.simulate(cfg, "gpu_util", 1.0)


# ----------------------------------------------------------------------------- manifests


def test_checked_in_manifest_matches_renderer():
    """Regenerate with: python vllmk8s.py render --out manifests"""
    _, _, docs = _docs()
    assert MANIFEST.read_text() == v.to_yaml(docs)


def test_yaml_emitter_round_trips_through_pyyaml():
    _, _, docs = _docs()
    assert list(yaml.safe_load_all(v.to_yaml(docs))) == docs


@pytest.mark.parametrize("s", ["on", "yes", "No", "null", "1e3", "0.90", "8000", "a: b", "-x", ""])
def test_yaml_emitter_quotes_ambiguous_scalars(s):
    doc = {"k": s, "l": [s]}
    assert yaml.safe_load(v.to_yaml([doc]).removeprefix("---\n")) == doc


def test_deployment_wiring():
    plan, cfg, docs = _docs()
    k = _by_kind(docs)
    dep = k["Deployment"]
    pod = dep["spec"]["template"]["spec"]
    c = pod["containers"][0]
    labels = dep["spec"]["template"]["metadata"]["labels"]
    assert dep["spec"]["selector"]["matchLabels"] == labels
    assert "replicas" not in dep["spec"]  # owned by KEDA's HPA
    assert c["resources"]["limits"]["nvidia.com/gpu"] == plan.tp
    args = c["args"]
    flag = dict(zip(args[1::2], args[2::2], strict=True))
    assert args[0] == v.MODELS[plan.model].hf_id
    assert flag["--max-num-seqs"] == str(plan.max_num_seqs)
    assert flag["--tensor-parallel-size"] == str(plan.tp)
    assert flag["--port"] == str(c["ports"][0]["containerPort"])
    assert pod["nodeSelector"]["nvidia.com/gpu.product"] == "NVIDIA-H100-80GB-HBM3"
    mounts = {m["name"]: m["mountPath"] for m in c["volumeMounts"]}
    vols = {vol["name"]: vol for vol in pod["volumes"]}
    assert mounts["shm"] == "/dev/shm" and vols["shm"]["emptyDir"]["medium"] == "Memory"
    assert (
        vols["models"]["persistentVolumeClaim"]["claimName"]
        == k["PersistentVolumeClaim"]["metadata"]["name"]
    )
    assert k["PersistentVolumeClaim"]["spec"]["accessModes"] == ["ReadWriteMany"]
    env = {e["name"]: e for e in c["env"]}
    assert env["HF_HOME"]["value"].startswith(mounts["models"])
    assert dep["spec"]["strategy"]["rollingUpdate"]["maxUnavailable"] == 0


def test_probes():
    _, cfg, docs = _docs()
    c = _by_kind(docs)["Deployment"]["spec"]["template"]["spec"]["containers"][0]
    assert c["livenessProbe"]["httpGet"]["path"] == "/health"
    ready = c["readinessProbe"]
    assert ready["httpGet"]["path"] == f"/health_generate?timeout_s={cfg.readiness_timeout_s}"
    # Kubernetes' 1 s default would cut off an idle-GPU dummy forward pass
    assert ready["timeoutSeconds"] > cfg.readiness_timeout_s
    s = c["startupProbe"]
    assert s["periodSeconds"] * s["failureThreshold"] >= cfg.startup_p99_s
    grace = _by_kind(docs)["Deployment"]["spec"]["template"]["spec"]
    assert grace["terminationGracePeriodSeconds"] > 15  # longer than the preStop sleep


def test_service_pdb_podmonitor_select_the_pods():
    _, _, docs = _docs()
    k = _by_kind(docs)
    labels = k["Deployment"]["spec"]["template"]["metadata"]["labels"]
    assert k["Service"]["spec"]["selector"] == labels
    assert k["Service"]["spec"]["ports"][0]["targetPort"] == "http"
    assert k["PodDisruptionBudget"]["spec"]["selector"]["matchLabels"] == labels
    assert k["PodMonitor"]["spec"]["selector"]["matchLabels"] == labels
    assert k["PodMonitor"]["spec"]["podMetricsEndpoints"][0]["path"] == "/metrics"


def test_scaledobject():
    plan, cfg, docs = _docs()
    k = _by_kind(docs)
    so = k["ScaledObject"]["spec"]
    assert so["scaleTargetRef"]["name"] == k["Deployment"]["metadata"]["name"]
    trig = so["triggers"][0]
    assert trig["type"] == "prometheus" and trig["metricType"] == "AverageValue"
    md = trig["metadata"]
    assert all(isinstance(val, str) for val in md.values())  # KEDA metadata is map[string]string
    assert float(md["threshold"]) == pytest.approx(0.8 * plan.max_num_seqs)
    assert "vllm:num_requests_(running|waiting)" in md["query"]
    assert f'model_name="{cfg.served_model_name}"' in md["query"]
    assert md["ignoreNullValues"] == "false"  # a lost target must error -> fallback, not 0
    mu = v.per_replica_rate(plan.max_num_seqs, cfg.mean_service_s)
    assert so["minReplicaCount"] == v.min_warm_replicas(
        cfg.peak_rps, mu, cfg.lead_s, cfg.max_queue_wait_s
    )
    assert so["minReplicaCount"] <= so["fallback"]["replicas"] <= so["maxReplicaCount"]
    sd = so["advanced"]["horizontalPodAutoscalerConfig"]["behavior"]["scaleDown"]
    assert sd["stabilizationWindowSeconds"] >= cfg.lead_s


def test_render_rejects_unreachable_warm_floor():
    plan = v.plan_capacity("llama-3.1-8b", "l4", max_model_len=4096, avg_ctx_tokens=2000)
    with pytest.raises(ValueError, match="warm replicas"):
        v.render(plan, v.DeployConfig())


def test_cli_plan_and_render(tmp_path, capsys):
    assert v.main(["plan"]) == 0
    assert "--max-num-seqs" in capsys.readouterr().out
    assert v.main(["render", "--out", str(tmp_path)]) == 0
    assert (tmp_path / MANIFEST.name).read_text() == MANIFEST.read_text()


# ----------------------------------------------------------------------------- kubeconform

KUBECONFORM = shutil.which("kubeconform")
needs_kubeconform = pytest.mark.skipif(
    KUBECONFORM is None and not os.environ.get("REQUIRE_KUBECONFORM"),
    reason="kubeconform not on PATH (CI installs it and sets REQUIRE_KUBECONFORM=1)",
)
CRDS = (
    "https://raw.githubusercontent.com/datreeio/CRDs-catalog/main/"
    "{{.Group}}/{{.ResourceKind}}_{{.ResourceAPIVersion}}.json"
)


def _kubeconform(path: Path) -> subprocess.CompletedProcess:
    assert KUBECONFORM, "REQUIRE_KUBECONFORM is set but kubeconform is not on PATH"
    cmd = [KUBECONFORM, "-strict", "-summary", "-kubernetes-version", "1.35.0"]
    cmd += ["-schema-location", "default", "-schema-location", CRDS, str(path)]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=300)


@needs_kubeconform
def test_kubeconform_strict_validates_all_resources():
    res = _kubeconform(MANIFEST)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "Valid: 6" in res.stdout and "Skipped: 0" in res.stdout


@needs_kubeconform
def test_kubeconform_catches_a_typo(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(MANIFEST.read_text().replace("maxUnavailable: 0", "maxUnavailble: 0"))
    res = _kubeconform(bad)
    assert res.returncode != 0 and "maxUnavailble" in res.stdout
