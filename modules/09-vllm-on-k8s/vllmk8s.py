#!/usr/bin/env python3
"""vLLM on Kubernetes: capacity-derived manifests and queue-aware KEDA autoscaling.

Three pieces, all standard library:

* ``plan``      - per-GPU memory budget -> KV-cache tokens -> a defensible ``--max-num-seqs``,
                  probe budgets, KEDA thresholds and the minimum warm replica count.
* ``render``    - Deployment / Service / PDB / PVC / PodMonitor / KEDA ScaledObject as YAML,
                  every number derived from the plan (no hand-tuned magic values).
* ``simulate``  - a fluid simulation of the HPA control loop (as driven by KEDA) against a
                  traffic step, comparing a pure queue-depth signal with a concurrency signal
                  (running + waiting).

Usage:
    python vllmk8s.py plan --model llama-3.1-8b --gpu h100-80gb
    python vllmk8s.py render --model llama-3.1-8b --gpu h100-80gb --out manifests/
    python vllmk8s.py simulate
    python vllmk8s.py sweep-lead
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path

GIB = 1024**3
MIB = 1024**2

# ----------------------------------------------------------------------------- hardware/model


@dataclass(frozen=True)
class Model:
    hf_id: str
    params_b: float  # parameters, billions
    layers: int
    kv_heads: int
    head_dim: int
    max_ctx: int


@dataclass(frozen=True)
class GPU:
    product_label: str  # value of the GPU Feature Discovery label nvidia.com/gpu.product
    mem_mib: int  # total memory as reported by nvidia-smi


# Architecture numbers are from each model's config.json on the Hugging Face Hub.
MODELS = {
    "llama-3.1-8b": Model("meta-llama/Llama-3.1-8B-Instruct", 8.03, 32, 8, 128, 131072),
    "llama-3.1-70b": Model("meta-llama/Llama-3.1-70B-Instruct", 70.6, 80, 8, 128, 131072),
    "qwen2.5-7b": Model("Qwen/Qwen2.5-7B-Instruct", 7.62, 28, 4, 128, 32768),
}

GPUS = {
    "h100-80gb": GPU("NVIDIA-H100-80GB-HBM3", 81559),
    "a100-80gb": GPU("NVIDIA-A100-SXM4-80GB", 81920),
    "l4": GPU("NVIDIA-L4", 23034),
}


@dataclass(frozen=True)
class Plan:
    model: str
    gpu: str
    tp: int
    gpu_mem_util: float
    max_model_len: int
    avg_ctx_tokens: int
    weights_gib_per_gpu: float
    kv_gib_per_gpu: float
    kv_bytes_per_token: int
    kv_tokens: int
    max_num_seqs: int


def kv_bytes_per_token(m: Model, dtype_bytes: int = 2) -> int:
    """K and V, every layer, every KV head: 2 * L * H_kv * d * bytes. Sharded across TP ranks."""
    return 2 * m.layers * m.kv_heads * m.head_dim * dtype_bytes


def plan_capacity(
    model: str,
    gpu: str,
    tp: int = 1,
    gpu_mem_util: float = 0.90,
    max_model_len: int = 8192,
    avg_ctx_tokens: int = 3000,
    overhead_gib: float = 3.0,
    dtype_bytes: int = 2,
    seq_cap: int = 256,
) -> Plan:
    """Memory budget per GPU: util * total - weights/TP - (activations + CUDA graphs + NCCL).

    ``overhead_gib`` is an explicit assumption for the non-weight, non-KV share; vLLM measures the
    real value with a profiling run at startup. ``max_num_seqs`` is sized so the *average* request
    fits in KV cache (``kv_tokens // avg_ctx``), rounded down to a multiple of 8 and capped.
    """
    m, g = MODELS[model], GPUS[gpu]
    if tp < 1 or m.kv_heads % tp:
        raise ValueError(f"tp={tp} must divide kv_heads={m.kv_heads}")
    if not 0 < gpu_mem_util <= 1:
        raise ValueError("gpu_mem_util must be in (0, 1]")
    if max_model_len > m.max_ctx:
        raise ValueError(f"max_model_len {max_model_len} > model context {m.max_ctx}")
    weights = m.params_b * 1e9 * dtype_bytes / tp
    budget = g.mem_mib * MIB * gpu_mem_util
    kv_bytes = budget - weights - overhead_gib * GIB
    per_tok = kv_bytes_per_token(m, dtype_bytes)
    kv_tokens = int(kv_bytes * tp // per_tok) if kv_bytes > 0 else 0
    if kv_tokens < max_model_len:
        raise ValueError(
            f"{model} on {tp}x {gpu}: KV cache holds {kv_tokens} tokens, "
            f"less than one max_model_len={max_model_len} sequence"
        )
    seqs = min(seq_cap, kv_tokens // avg_ctx_tokens) // 8 * 8
    return Plan(
        model,
        gpu,
        tp,
        gpu_mem_util,
        max_model_len,
        avg_ctx_tokens,
        round(weights / GIB, 2),
        round(kv_bytes / GIB, 2),
        per_tok,
        kv_tokens,
        max(seqs, 1),
    )


# ----------------------------------------------------------------------------- autoscaling math


def per_replica_rate(max_num_seqs: int, mean_service_s: float) -> float:
    """Little's law at saturation: mu = B / S completions per second per replica."""
    return max_num_seqs / mean_service_s


def queue_threshold(max_num_seqs: int, mean_service_s: float, max_queue_wait_s: float) -> float:
    """Waiting requests per replica that correspond to a queue wait of ``max_queue_wait_s``.

    A FIFO queue of length q drained at mu req/s makes the newest request wait q / mu, so the
    per-replica target is mu * W.
    """
    return per_replica_rate(max_num_seqs, mean_service_s) * max_queue_wait_s


def concurrency_threshold(max_num_seqs: int, target_util: float = 0.8) -> float:
    """Running+waiting per replica. Equals lambda*S/N in steady state, so it tracks demand."""
    return max_num_seqs * target_util


def wait_after_step(lam: float, mu: float, n: int, lead_s: float) -> float:
    """Queue wait of the request arriving ``lead_s`` after a step to ``lam`` with ``n`` saturated
    replicas and no new capacity yet: backlog (lam - n*mu) * T drained at n*mu."""
    return max(0.0, (lam / (n * mu) - 1.0) * lead_s)


def min_warm_replicas(lam_peak: float, mu: float, lead_s: float, max_wait_s: float) -> int:
    """Smallest n with wait_after_step(lam_peak, mu, n, T) <= W:  n >= lam*T / (mu*(T+W))."""
    return max(1, math.ceil(lam_peak * lead_s / (mu * (lead_s + max_wait_s)) - 1e-9))


def startup_failure_threshold(startup_p99_s: float, period_s: int = 10, safety: float = 1.5) -> int:
    """startupProbe failureThreshold so that period * threshold >= safety * p99 startup time."""
    return math.ceil(startup_p99_s * safety / period_s)


# ----------------------------------------------------------------------------- manifests


@dataclass(frozen=True)
class DeployConfig:
    name: str = "vllm-llama-3-1-8b"
    namespace: str = "llm"
    image: str = "vllm/vllm-openai:v0.35.0"
    served_model_name: str = "llama-3.1-8b"
    storage_class: str = "rwx-fast"
    cache_size: str = "100Gi"
    prometheus: str = "http://prometheus-operated.monitoring.svc:9090"
    mean_service_s: float = 12.0  # assumption: mean end-to-end time of one request at load
    max_queue_wait_s: float = 2.0
    target_util: float = 0.8
    startup_p99_s: float = 300.0  # assumption: weights from shared cache + CUDA graph capture
    lead_s: float = 180.0  # assumption: HPA decision -> new pod Ready, GPU node already present
    peak_rps: float = 30.0
    max_replicas: int = 8
    readiness_timeout_s: int = 20


def _labels(cfg: DeployConfig) -> dict:
    return {"app.kubernetes.io/name": "vllm", "app.kubernetes.io/instance": cfg.name}


def render(plan: Plan, cfg: DeployConfig) -> list[dict]:
    m, g = MODELS[plan.model], GPUS[plan.gpu]
    labels = _labels(cfg)
    meta = {"name": cfg.name, "namespace": cfg.namespace, "labels": labels}
    mu = per_replica_rate(plan.max_num_seqs, cfg.mean_service_s)
    warm = min_warm_replicas(cfg.peak_rps, mu, cfg.lead_s, cfg.max_queue_wait_s)
    if warm > cfg.max_replicas:
        raise ValueError(f"need {warm} warm replicas but max_replicas={cfg.max_replicas}")
    # Shared memory for NCCL / multiprocessing: 1Gi per TP rank, at least 2Gi.
    shm = f"{max(2, plan.tp)}Gi"
    args = [
        m.hf_id,
        "--served-model-name",
        cfg.served_model_name,
        "--port",
        "8000",
        "--tensor-parallel-size",
        str(plan.tp),
        "--max-model-len",
        str(plan.max_model_len),
        "--gpu-memory-utilization",
        f"{plan.gpu_mem_util:.2f}",
        "--max-num-seqs",
        str(plan.max_num_seqs),
    ]
    container = {
        "name": "vllm",
        "image": cfg.image,
        "args": args,
        "ports": [{"name": "http", "containerPort": 8000, "protocol": "TCP"}],
        "env": [
            {
                "name": "HF_TOKEN",
                "valueFrom": {
                    "secretKeyRef": {"name": "hf-token", "key": "token", "optional": True}
                },
            },
            {"name": "HF_HOME", "value": "/models/hf"},
        ],
        "resources": {
            "requests": {"cpu": str(4 * plan.tp), "memory": f"{32 * plan.tp}Gi"},
            "limits": {"nvidia.com/gpu": plan.tp, "memory": f"{48 * plan.tp}Gi"},
        },
        "startupProbe": {
            "httpGet": {"path": "/health", "port": "http"},
            "periodSeconds": 10,
            "failureThreshold": startup_failure_threshold(cfg.startup_p99_s, 10),
        },
        "livenessProbe": {
            "httpGet": {"path": "/health", "port": "http"},
            "periodSeconds": 10,
            "timeoutSeconds": 5,
            "failureThreshold": 3,
        },
        "readinessProbe": {
            "httpGet": {
                "path": f"/health_generate?timeout_s={cfg.readiness_timeout_s}",
                "port": "http",
            },
            "periodSeconds": 10,
            "timeoutSeconds": cfg.readiness_timeout_s + 10,
            "failureThreshold": 3,
        },
        "lifecycle": {"preStop": {"exec": {"command": ["sleep", "15"]}}},
        "volumeMounts": [
            {"name": "models", "mountPath": "/models"},
            {"name": "shm", "mountPath": "/dev/shm"},
        ],
    }
    deployment = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": meta,
        "spec": {
            # No replicas field: KEDA's HPA owns the count; a GitOps sync must not reset it.
            "revisionHistoryLimit": 3,
            "selector": {"matchLabels": labels},
            "strategy": {
                "type": "RollingUpdate",
                "rollingUpdate": {"maxSurge": 1, "maxUnavailable": 0},
            },
            "template": {
                "metadata": {"labels": labels},
                "spec": {
                    "terminationGracePeriodSeconds": 120,
                    "nodeSelector": {"nvidia.com/gpu.product": g.product_label},
                    "tolerations": [
                        {"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}
                    ],
                    "containers": [container],
                    "volumes": [
                        {
                            "name": "models",
                            "persistentVolumeClaim": {"claimName": f"{cfg.name}-cache"},
                        },
                        {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": shm}},
                    ],
                },
            },
        },
    }
    service = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": meta,
        "spec": {
            "selector": labels,
            "ports": [{"name": "http", "port": 80, "targetPort": "http", "protocol": "TCP"}],
        },
    }
    pdb = {
        "apiVersion": "policy/v1",
        "kind": "PodDisruptionBudget",
        "metadata": meta,
        "spec": {"maxUnavailable": 1, "selector": {"matchLabels": labels}},
    }
    pvc = {
        "apiVersion": "v1",
        "kind": "PersistentVolumeClaim",
        "metadata": {**meta, "name": f"{cfg.name}-cache"},
        "spec": {
            # RWX so every replica (and every scale-up) reads the same downloaded weights.
            "accessModes": ["ReadWriteMany"],
            "storageClassName": cfg.storage_class,
            "resources": {"requests": {"storage": cfg.cache_size}},
        },
    }
    podmonitor = {
        "apiVersion": "monitoring.coreos.com/v1",
        "kind": "PodMonitor",
        "metadata": meta,
        "spec": {
            "selector": {"matchLabels": labels},
            "podMetricsEndpoints": [{"port": "http", "path": "/metrics", "interval": "15s"}],
        },
    }
    sel = f'namespace="{cfg.namespace}",model_name="{cfg.served_model_name}"'
    conc_target = concurrency_threshold(plan.max_num_seqs, cfg.target_util)
    query = f'sum({{__name__=~"vllm:num_requests_(running|waiting)",{sel}}})'
    scaled = {
        "apiVersion": "keda.sh/v1alpha1",
        "kind": "ScaledObject",
        "metadata": meta,
        "spec": {
            "scaleTargetRef": {"apiVersion": "apps/v1", "kind": "Deployment", "name": cfg.name},
            "minReplicaCount": warm,
            "maxReplicaCount": cfg.max_replicas,
            "pollingInterval": 15,
            # If Prometheus is unreachable, hold a safe floor instead of freezing the HPA.
            "fallback": {"failureThreshold": 3, "replicas": max(warm, cfg.max_replicas // 2)},
            "advanced": {
                "horizontalPodAutoscalerConfig": {
                    "behavior": {
                        "scaleUp": {
                            "stabilizationWindowSeconds": 0,
                            "selectPolicy": "Max",
                            "policies": [
                                {"type": "Percent", "value": 100, "periodSeconds": 15},
                                {"type": "Pods", "value": 4, "periodSeconds": 15},
                            ],
                        },
                        "scaleDown": {
                            "stabilizationWindowSeconds": 600,
                            "policies": [{"type": "Pods", "value": 1, "periodSeconds": 120}],
                        },
                    }
                }
            },
            "triggers": [
                {
                    "type": "prometheus",
                    "metricType": "AverageValue",
                    "metadata": {
                        "serverAddress": cfg.prometheus,
                        "query": query,
                        "threshold": f"{conc_target:g}",
                        "ignoreNullValues": "false",
                    },
                }
            ],
        },
    }
    return [pvc, deployment, service, pdb, podmonitor, scaled]


# ----------------------------------------------------------------------------- tiny YAML emitter

_PLAIN = re.compile(r"^[A-Za-z_/][A-Za-z0-9_./-]*$")
_YAML11_WORDS = {"y", "n", "yes", "no", "on", "off", "true", "false", "null", "~"}


def _scalar(v) -> str:
    if v is True or v is False:
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, int | float):
        return repr(v)
    s = str(v)
    if _PLAIN.match(s) and s.lower() not in _YAML11_WORDS:
        return s
    return json.dumps(s)  # a JSON string is a valid YAML double-quoted scalar


def _emit(v, indent: int, out: list[str]) -> None:
    pad = "  " * indent
    if isinstance(v, dict):
        for k, val in v.items():
            if isinstance(val, dict | list) and val:
                out.append(f"{pad}{_scalar(k)}:")
                _emit(val, indent + (0 if isinstance(val, list) else 1), out)
            else:
                out.append(f"{pad}{_scalar(k)}: {_inline_empty(val)}")
    elif isinstance(v, list):
        for item in v:
            if isinstance(item, dict | list) and item:
                sub: list[str] = []
                _emit(item, indent + 1, sub)
                first = sub[0][len(pad) + 2 :]
                out.append(f"{pad}- {first}")
                out.extend(sub[1:])
            else:
                out.append(f"{pad}- {_inline_empty(item)}")
    else:  # pragma: no cover - top level is always a mapping
        out.append(pad + _scalar(v))


def _inline_empty(v) -> str:
    if v == {} and isinstance(v, dict):
        return "{}"
    if v == [] and isinstance(v, list):
        return "[]"
    return _scalar(v)


def to_yaml(docs: list[dict]) -> str:
    parts = []
    for d in docs:
        out: list[str] = []
        _emit(d, 0, out)
        parts.append("\n".join(out) + "\n")
    return "---\n" + "---\n".join(parts)


# ----------------------------------------------------------------------------- fluid simulation


@dataclass(frozen=True)
class SimConfig:
    seqs: int = 64  # max_num_seqs per replica
    service_s: float = 12.0
    lead_s: float = 180.0
    sync_s: int = 15  # HPA sync period
    metric_lag_s: int = 15  # scrape interval: the HPA sees metrics this old
    min_replicas: int = 1
    max_replicas: int = 16
    tolerance: float = 0.1  # HPA default
    scale_down_window_s: int = 600
    scale_down_pods_per_120s: int = 1
    base_rps: float = 10.0
    peak_rps: float = 30.0
    step_at_s: int = 600
    step_len_s: int = 1800
    ramp_s: int = 0  # 0 = instantaneous step; otherwise linear ramp up (and down) over ramp_s
    duration_s: int = 4200


@dataclass
class SimResult:
    policy: str
    p99_wait_s: float
    max_wait_s: float
    pct_over_slo: float
    replica_seconds: int
    scale_events: int
    peak_replicas: int


def _rps(cfg: SimConfig, t: int) -> float:
    up, down = cfg.step_at_s, cfg.step_at_s + cfg.step_len_s
    if t < up or t >= down + cfg.ramp_s:
        return cfg.base_rps
    if cfg.ramp_s and t < up + cfg.ramp_s:
        return cfg.base_rps + (cfg.peak_rps - cfg.base_rps) * (t - up) / cfg.ramp_s
    if cfg.ramp_s and t >= down:
        return cfg.peak_rps - (cfg.peak_rps - cfg.base_rps) * (t - down) / cfg.ramp_s
    return cfg.peak_rps


def simulate(
    cfg: SimConfig,
    policy: str,
    threshold: float,
    slo_wait_s: float = 2.0,
    fixed_replicas: int | None = None,
) -> SimResult:
    """Fluid model, 1 s steps. Each Ready replica runs at most ``seqs`` requests; a running
    request completes at rate 1/service_s. The HPA (as KEDA configures it) sees the metric
    ``metric_lag_s`` late, computes desired = ceil(total / threshold) with the 10% tolerance,
    scales up at most max(+100%, +4) per sync, and scales down through a stabilization window
    and a 1-pod-per-120s policy. New pods become Ready ``lead_s`` after the decision.

    ``policy`` is "waiting" (metric = queue length) or "concurrency" (running + waiting).
    Queue wait is computed exactly for the fluid FIFO from the cumulative arrival/admission
    curves: a request admitted at t waited t - A^-1(D(t)).
    """
    if policy not in ("waiting", "concurrency"):
        raise ValueError(policy)
    mu_slot = 1.0 / cfg.service_s
    start = fixed_replicas or max(
        cfg.min_replicas, math.ceil(cfg.base_rps * cfg.service_s / cfg.seqs)
    )
    ready = start
    pending: list[int] = []  # ready-at times
    desired_hist: list[tuple[int, int]] = []
    last_down = -(10**9)
    running = min(cfg.base_rps * cfg.service_s, ready * cfg.seqs)
    queue = 0.0
    cum_arr, cum_adm = [0.0], [0.0]
    hist_metric: list[float] = []
    waits: list[float] = []
    replica_seconds = 0
    events = 0
    peak = ready
    for t in range(cfg.duration_s):
        while pending and pending[0] <= t:
            pending.pop(0)
            ready += 1
        lam = _rps(cfg, t)
        queue += lam
        cum_arr.append(cum_arr[-1] + lam)
        done = running * mu_slot
        running -= done
        admit = min(queue, max(0.0, ready * cfg.seqs - running))
        running += admit
        queue -= admit
        cum_adm.append(cum_adm[-1] + admit)
        # wait of the most recently admitted fluid
        target = cum_adm[-1]
        i = bisect.bisect_left(cum_arr, target - 1e-9)
        if admit > 1e-9:
            waits.append((max(0.0, (t + 1) - i), admit))
        hist_metric.append(queue if policy == "waiting" else queue + running)
        current = ready + len(pending)
        replica_seconds += ready
        if fixed_replicas is None and t % cfg.sync_s == 0 and t >= cfg.metric_lag_s:
            metric = hist_metric[t - cfg.metric_lag_s]
            ratio = metric / (threshold * current)
            raw = current if abs(ratio - 1.0) <= cfg.tolerance else math.ceil(metric / threshold)
            raw = min(max(raw, cfg.min_replicas), cfg.max_replicas)
            desired_hist.append((t, raw))
            desired_hist = [(ts, d) for ts, d in desired_hist if t - ts < cfg.scale_down_window_s]
            if raw > current:
                new = min(raw, max(2 * current, current + 4), cfg.max_replicas)
                pending.extend([t + int(cfg.lead_s)] * (new - current))
                pending.sort()
                events += 1
            else:
                stable = max(d for _, d in desired_hist)
                if stable < current and t - last_down >= 120:
                    drop = min(current - stable, cfg.scale_down_pods_per_120s)
                    for _ in range(drop):  # cancel not-yet-ready pods first
                        if pending:
                            pending.pop()
                        else:
                            ready -= 1
                    last_down = t
                    events += 1
        peak = max(peak, ready + len(pending))
    # request-weighted statistics: each step's admitted volume carries its wait
    waits.sort()
    total = sum(v for _, v in waits) or 1.0
    acc, p99 = 0.0, 0.0
    for w, v in waits:
        acc += v
        if acc >= 0.99 * total:
            p99 = w
            break
    over = sum(v for w, v in waits if w > slo_wait_s) / total
    return SimResult(
        policy,
        round(float(p99), 1),
        round(max((w for w, _ in waits), default=0.0), 1),
        round(100 * over, 1),
        replica_seconds,
        events,
        peak,
    )


# ----------------------------------------------------------------------------- CLI


def _fmt_plan(p: Plan, cfg: DeployConfig) -> str:
    mu = per_replica_rate(p.max_num_seqs, cfg.mean_service_s)
    qt = queue_threshold(p.max_num_seqs, cfg.mean_service_s, cfg.max_queue_wait_s)
    ct = concurrency_threshold(p.max_num_seqs, cfg.target_util)
    fthr = startup_failure_threshold(cfg.startup_p99_s)
    warm = min_warm_replicas(cfg.peak_rps, mu, cfg.lead_s, cfg.max_queue_wait_s)
    kib = p.kv_bytes_per_token // 1024
    rows = [
        ("weights/GPU", f"{p.weights_gib_per_gpu:8.2f} GiB", ""),
        ("KV cache/GPU", f"{p.kv_gib_per_gpu:8.2f} GiB", f"{kib} KiB/token"),
        ("KV tokens (replica)", f"{p.kv_tokens:8d}", ""),
        ("--max-num-seqs", f"{p.max_num_seqs:8d}", f"avg ctx {p.avg_ctx_tokens} tokens"),
        ("mu per replica", f"{mu:8.2f} req/s", f"S={cfg.mean_service_s}s"),
        ("queue threshold", f"{qt:8.1f}", f"waiting/replica, W={cfg.max_queue_wait_s}s"),
        ("concurrency target", f"{ct:8g}", "running+waiting/replica"),
        ("startup failureThr", f"{fthr:8d}", f"p99 {cfg.startup_p99_s:.0f}s x1.5 / 10s"),
        ("min warm replicas", f"{warm:8d}", f"peak {cfg.peak_rps} rps, lead {cfg.lead_s:.0f}s"),
    ]
    head = (
        f"model={p.model} gpu={p.gpu} tp={p.tp} util={p.gpu_mem_util} "
        f"max_model_len={p.max_model_len}"
    )
    body = [f"{k:20} {v:14} {('(' + n + ')') if n else ''}".rstrip() for k, v, n in rows]
    return "\n".join([head, *body])


def policy_rows(cfg: SimConfig, slo: float) -> list[tuple[str, float, SimResult]]:
    """Queue-depth vs concurrency signal, plus concurrency with the analytic warm floor."""
    qt = queue_threshold(cfg.seqs, cfg.service_s, slo)
    ct = concurrency_threshold(cfg.seqs)
    mu = per_replica_rate(cfg.seqs, cfg.service_s)
    warm = min_warm_replicas(cfg.peak_rps, mu, cfg.lead_s, slo)
    warm_cfg = replace(cfg, min_replicas=max(cfg.min_replicas, warm))
    return [
        ("waiting", qt, simulate(cfg, "waiting", qt, slo)),
        ("concurrency", ct, simulate(cfg, "concurrency", ct, slo)),
        (f"conc+warm={warm}", ct, simulate(warm_cfg, "concurrency", ct, slo)),
    ]


def _sim_table(cfg: SimConfig, slo: float) -> str:
    head = (
        f"{'policy':14} {'thr':>6} {'p99 wait':>9} {'max wait':>9} {'>SLO':>6} "
        f"{'GPU-h':>6} {'events':>6} {'peak':>5}"
    )
    out = [head]
    for label, thr, r in policy_rows(cfg, slo):
        out.append(
            f"{label:14} {thr:6.1f} {r.p99_wait_s:8.1f}s {r.max_wait_s:8.1f}s "
            f"{r.pct_over_slo:5.1f}% {r.replica_seconds / 3600:6.2f} {r.scale_events:6d} "
            f"{r.peak_replicas:5d}"
        )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "render"):
        p = sub.add_parser(name)
        p.add_argument("--model", default="llama-3.1-8b", choices=sorted(MODELS))
        p.add_argument("--gpu", default="h100-80gb", choices=sorted(GPUS))
        p.add_argument("--tp", type=int, default=1)
        p.add_argument("--max-model-len", type=int, default=8192)
        p.add_argument("--avg-ctx", type=int, default=3000)
        p.add_argument("--peak-rps", type=float, default=30.0)
        if name == "render":
            p.add_argument("--out", type=Path, help="directory; prints to stdout if omitted")
    s = sub.add_parser("simulate")
    s.add_argument("--lead", type=float, default=180.0)
    s.add_argument("--slo", type=float, default=2.0)
    s.add_argument("--ramp", type=int, default=0, help="ramp seconds (0 = step)")
    s.add_argument("--peak", type=float, default=30.0, help="peak rps (10 = flat traffic)")
    sub.add_parser("sweep-lead")
    a = ap.parse_args(argv)

    if a.cmd in ("plan", "render"):
        plan = plan_capacity(
            a.model, a.gpu, a.tp, max_model_len=a.max_model_len, avg_ctx_tokens=a.avg_ctx
        )
        name = "vllm-" + re.sub(r"[^a-z0-9]+", "-", a.model)
        cfg = DeployConfig(name=name, served_model_name=a.model, peak_rps=a.peak_rps)
        if a.cmd == "plan":
            print(_fmt_plan(plan, cfg))
        else:
            text = to_yaml(render(plan, cfg))
            if a.out:
                a.out.mkdir(parents=True, exist_ok=True)
                path = a.out / f"{name}.yaml"
                path.write_text(text)
                print(f"wrote {path}")
            else:
                sys.stdout.write(text)
    elif a.cmd == "simulate":
        cfg = replace(SimConfig(), lead_s=a.lead, ramp_s=a.ramp, peak_rps=a.peak)
        shape = "flat" if a.peak == cfg.base_rps else (f"ramp {a.ramp}s" if a.ramp else "step")
        print(
            f"{shape} {cfg.base_rps}->{cfg.peak_rps} rps, held {cfg.step_len_s}s, "
            f"lead {cfg.lead_s:.0f}s, SLO wait {a.slo}s"
        )
        print(_sim_table(cfg, a.slo))
    else:
        for ramp in (0, 900):
            for lead in (60, 180, 600):
                cfg = replace(SimConfig(), lead_s=lead, ramp_s=ramp)
                print(f"\n{'ramp ' + str(ramp) + 's' if ramp else 'step'}, lead {lead}s")
                print(_sim_table(cfg, 2.0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
