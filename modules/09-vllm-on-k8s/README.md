# 09 · vLLM on Kubernetes

**Production question:** what should the manifests for a vLLM deployment on Kubernetes actually
contain (GPU scheduling, probes, shared memory, the model cache, KEDA autoscaling), and which
metric should the autoscaler use so a GPU service holds its latency SLO without burning GPUs?

Most vLLM-on-k8s examples hard-code `--max-num-seqs`, scale on GPU utilisation, and use a
liveness probe that kills the pod during a 5-minute model load. Here every number in the manifest
comes from a capacity plan, the YAML is checked against the real Kubernetes 1.35 schemas and the
KEDA/Prometheus-Operator CRD schemas in CI, and the autoscaling policy is chosen by simulating
the HPA control loop rather than by habit.

## Approach

### 1. Capacity plan → engine flags

Per GPU: `budget = util × total_memory`, then

```
weights/GPU = params × bytes / TP
KV/GPU      = budget − weights/GPU − overhead          (overhead: activations, CUDA graphs, NCCL)
KV bytes/token = 2 × layers × kv_heads × head_dim × bytes      (128 KiB for Llama-3.1-8B, bf16)
KV tokens   = KV/GPU × TP / (KV bytes/token)
--max-num-seqs = floor(KV tokens / avg context) rounded down to a multiple of 8
```

`--max-num-seqs` is sized for the *average* request, not `max_model_len`. vLLM preempts
(recomputes) when the cache fills, so sizing for the average gives full batches without constant
preemption. Sizing for the worst case wastes most of the cache. Configurations that cannot hold even one
`max_model_len` sequence fail at plan time (e.g. Llama-3.1-70B on one H100) and don't surface as a CrashLoop.
The `overhead_gib=3` term is an explicit assumption. vLLM measures the real value in its startup
profiling run.

### 2. What goes into the manifests and why

| Concern | Choice | Why |
|---|---|---|
| Replica count | no `spec.replicas` on the Deployment | KEDA's HPA owns it. A GitOps sync must not reset it on every reconcile. |
| GPU placement | `nvidia.com/gpu: TP` limit, `nodeSelector nvidia.com/gpu.product`, `nvidia.com/gpu` toleration | GPU Feature Discovery label pins the GPU model the plan was computed for. |
| Startup | `startupProbe /health`, `failureThreshold = ceil(1.5 × p99 startup / period)` | Liveness is disabled until the model is loaded. 300 s p99 → 45 × 10 s. |
| Liveness | `/health` | Process/engine alive. Never `/health_generate`: it returns 503 while the engine sleeps (weight sync), which would restart the pod. |
| Readiness | `/health_generate?timeout_s=20`, `timeoutSeconds: 30` | Runs a dummy forward pass on idle ranks, so a hung collective or GPU fault takes the pod out of the Service. The default 1 s probe timeout is shorter than that pass. (Endpoint and advice from the vLLM v0.35 k8s docs.) |
| `/dev/shm` | `emptyDir{medium: Memory}` | The container runtime's 64 MiB default breaks NCCL / multiprocessing with TP > 1. |
| Model cache | RWX PVC at `HF_HOME` | Every replica and every scale-up reads the same downloaded weights. Downloading 16-140 GB per pod start would add minutes to every scale-up. |
| Rollout | `maxSurge 1, maxUnavailable 0` + PDB `maxUnavailable 1` | A rollout never drops serving capacity (the cost: it needs one spare GPU). A node drain evicts at most one replica at a time. |
| Shutdown | `preStop sleep 15`, `terminationGracePeriodSeconds 120` | Lets endpoints deregister before SIGTERM, then in-flight streams finish. |
| Metrics | `PodMonitor` on `/metrics` every 15 s | Feeds the KEDA query below. |
| Autoscaling | KEDA `prometheus` trigger, `AverageValue`, `ignoreNullValues: "false"` + `fallback` | A lost scrape target is an *error* (→ fallback replicas). Without this it would read as 0, the safe-looking value that scales you down. |

### 3. Which metric to scale on

vLLM exports `vllm:num_requests_running` and `vllm:num_requests_waiting` per engine. With
`metricType: AverageValue` the HPA computes `desired = ceil(Σ metric / threshold)` (skipping
changes within its 10% tolerance).

* **GPU utilisation:** rejected up front. nvidia-smi/DCGM `GPU_UTIL` is the fraction of time *any*
  kernel is executing, not how much of the GPU it uses. A vLLM engine decoding a single stream
  launches kernels back-to-back and already reads close to 100%, so the metric can't separate 1
  request from 100.
* **Queue depth (`waiting`):** the obvious choice. By Little's law the per-replica threshold for a queue
  wait of `W` is `μ × W`, with `μ = max_num_seqs / S`. Its flaw: **waiting is a saturation
  signal, not a demand signal.** It reads 0 whenever the service is healthy, so the HPA concludes
  "no demand" and drains to `minReplicas`.
* **Concurrency (`running + waiting`):** in steady state `running ≈ λ·S` (Little's law again), so
  `ceil((λ·S) / (u·max_num_seqs))` is the replica count for target slot utilisation `u` (0.8). The
  query sums both series with one selector:
  `sum({__name__=~"vllm:num_requests_(running|waiting)",namespace="llm",model_name="llama-3.1-8b"})`.

### 4. Warm floor: when reactive scaling can't help

A new GPU replica takes `T` seconds from HPA decision to Ready (schedule, pull, load weights, CUDA
graph capture; more if Karpenter/cluster-autoscaler must add a node). With `n` saturated replicas and a
step to `λ`, the request arriving `T` later waits

```
wait(T) = (λ / (n·μ) − 1) · T       →   keep  n ≥ λ·T / (μ·(T + W))  replicas warm
```

so that the backlog built during the lead time still drains within the queue-wait budget `W`. When `T ≫ W` this is
essentially `λ/μ`: **with multi-minute GPU cold starts, a step in traffic has to be covered by
capacity that is already warm.** The generator sets `minReplicaCount` from this formula.

### 5. Fluid simulation of the control loop

1 s steps. Each Ready replica runs ≤ `seqs` requests, each completing at rate `1/S`. The HPA syncs every 15 s and sees
metrics one scrape (15 s) late. It applies the 10% tolerance, scales up at most `max(+100%, +4)` per
sync (the ScaledObject's scaleUp policies), and scales down through a 600 s stabilisation window at
1 pod / 120 s. New pods are Ready `lead` s after the decision. Queue wait is exact for the fluid FIFO,
read off the cumulative arrival/admission curves, and request-weighted. Generic replica for the
simulation: `seqs=64, S=12 s` → μ = 5.33 req/s.

## Usage

```bash
python vllmk8s.py plan   --model llama-3.1-8b --gpu h100-80gb [--tp N --max-model-len --avg-ctx --peak-rps]
python vllmk8s.py render --model llama-3.1-8b --gpu h100-80gb --out manifests/
python vllmk8s.py simulate [--peak 30 --ramp 0 --lead 180 --slo 2]
python vllmk8s.py sweep-lead
```

### Capacity plans (real output)

```
$ python vllmk8s.py plan
model=llama-3.1-8b gpu=h100-80gb tp=1 util=0.9 max_model_len=8192
weights/GPU             14.96 GiB
KV cache/GPU            53.73 GiB   (128 KiB/token)
KV tokens (replica)    440120
--max-num-seqs            144       (avg ctx 3000 tokens)
mu per replica          12.00 req/s (S=12.0s)
queue threshold          24.0       (waiting/replica, W=2.0s)
concurrency target      115.2       (running+waiting/replica)
startup failureThr         45       (p99 300s x1.5 / 10s)
min warm replicas           3       (peak 30.0 rps, lead 180s)

$ python vllmk8s.py plan --model llama-3.1-70b --tp 4
weights/GPU             32.88 GiB
KV cache/GPU            35.81 GiB   (320 KiB/token)
KV tokens (replica)    469329
--max-num-seqs            152       (avg ctx 3000 tokens)

$ python vllmk8s.py plan --gpu l4 --max-model-len 4096 --avg-ctx 2000
weights/GPU             14.96 GiB
KV cache/GPU             2.29 GiB   (128 KiB/token)
KV tokens (replica)     18740
--max-num-seqs              8       (avg ctx 2000 tokens)
min warm replicas          45       (peak 30.0 rps, lead 180s)
```

An 8B model in bf16 on a 24 GB L4 leaves only 2.3 GiB for KV, i.e. 8 concurrent sequences. That is
45 warm GPUs for the same 30 req/s that 3 H100s serve. `render` refuses this config because
the warm floor exceeds `maxReplicaCount`. The fix is FP8/AWQ weights or a bigger GPU, not more pods.

The rendered manifest is in [`manifests/vllm-llama-3-1-8b.yaml`](manifests/vllm-llama-3-1-8b.yaml)
(PVC, Deployment, Service, PDB, PodMonitor, ScaledObject). A test fails if it drifts from the
renderer.

### Validation against real schemas and a real API server

```
$ kubeconform -strict -summary -kubernetes-version 1.35.0 \
    -schema-location default \
    -schema-location 'https://raw.githubusercontent.com/datreeio/CRDs-catalog/main/{{.Group}}/{{.ResourceKind}}_{{.ResourceAPIVersion}}.json' \
    manifests/vllm-llama-3-1-8b.yaml
Summary: 6 resources found in 1 file - Valid: 6, Invalid: 0, Errors: 0, Skipped: 0
```

CI installs kubeconform 0.8.0 (checksum-verified) and runs this, plus a negative test that a
misspelled field is rejected. Once, locally, I also ran a server-side dry run against a kind
cluster (kindest/node v1.35.8) with the KEDA 2.21.2 and Prometheus-Operator v0.96.0 CRDs installed:

```
$ kubectl apply --dry-run=server -f manifests/vllm-llama-3-1-8b.yaml
persistentvolumeclaim/vllm-llama-3-1-8b-cache created (server dry run)
deployment.apps/vllm-llama-3-1-8b created (server dry run)
service/vllm-llama-3-1-8b created (server dry run)
poddisruptionbudget.policy/vllm-llama-3-1-8b created (server dry run)
podmonitor.monitoring.coreos.com/vllm-llama-3-1-8b created (server dry run)
scaledobject.keda.sh/vllm-llama-3-1-8b created (server dry run)

$ sed 's/maxUnavailable: 0/maxUnavailble: 0/' manifests/vllm-llama-3-1-8b.yaml | kubectl apply --dry-run=server -f -
Error from server (BadRequest): ... strict decoding error: unknown field "spec.strategy.rollingUpdate.maxUnavailble"
```

### Simulation (real output)

Flat traffic at 10 req/s (120 requests in flight, about 1.9 replicas at 64 slots each), no step at all:

```
$ python vllmk8s.py simulate --peak 10
flat 10.0->10.0 rps, held 1800s, lead 180s, SLO wait 2.0s
policy            thr  p99 wait  max wait   >SLO  GPU-h events  peak
waiting          10.7     83.0s    101.0s  10.6%  12.32     29    16
concurrency      51.2      0.0s      0.0s   0.0%   3.45      1     3
conc+warm=2      51.2      0.0s      0.0s   0.0%   3.45      1     3
```

Queue-depth scaling oscillates on *constant* load: queue empty → drain to 1 replica → queue builds
for the 180 s lead time → the backlog says "16 replicas" → drain again. 29 scaling events, 10.6%
of requests over the 2 s budget and 3.6× the GPU-hours of the concurrency policy.

A step from 10 to 30 req/s held for 30 min:

```
$ python vllmk8s.py simulate
step 10.0->30.0 rps, held 1800s, lead 180s, SLO wait 2.0s
policy            thr  p99 wait  max wait   >SLO  GPU-h events  peak
waiting          10.7     67.0s    101.0s  10.7%  12.95     29    16
concurrency      51.2     86.0s     96.0s   9.8%   9.20     17    16
conc+warm=6      51.2      0.0s      0.0s   0.0%   7.61      2     7
```

The same step as a 15-minute ramp:

```
$ python vllmk8s.py sweep-lead      (excerpt)
ramp 900s, lead 60s
concurrency      51.2      0.0s      0.0s   0.0%   6.04      9     7
ramp 900s, lead 180s
concurrency      51.2      4.0s      8.0s   1.5%   6.10      8     7
ramp 900s, lead 600s
concurrency      51.2    144.0s    145.0s  25.9%   8.48     22    16
conc+warm=6      51.2      0.0s      0.0s   0.0%   7.32      2     7
step, lead 600s
concurrency      51.2    285.0s    294.0s  30.2%   8.74     17    16
```

## Takeaways

* **Queue depth isn't a demand signal.** `waiting` is 0 exactly when things are fine, so an HPA
  driven by it alone drains to `minReplicas` and oscillates even on flat traffic. Scale on `running + waiting`
  (≈ λ·S by Little's law). Use queue depth for alerting, where saturation is what you want to see.
* **Reactive autoscaling only covers what changes slower than your cold start.** With a 60 s
  lead time the concurrency policy follows a 15-minute ramp with zero SLO misses. With 180 s it
  misses 1.5%, and with 600 s (a new GPU node) 26%. No setting of the threshold fixes a step.
  Only warm capacity does: `n ≥ λT/(μ(T+W))`.
* **The warm floor was cheaper than reacting.** On the step, reactive scaling overshot to 16
  replicas (the backlog built during the lead time inflates the metric while new pods are still loading) and
  used 9.20 GPU-h. Holding 6 warm used 7.61 GPU-h with zero misses. Overshoot from a lagging control
  loop is expensive on GPUs.
* **Scale-down needs a stabilisation window longer than the cold start** (600 s here). Otherwise the HPA
  releases a replica it will want back before a new one could even load.
* **`ignoreNullValues: "false"` + `fallback`.** KEDA's default treats an empty Prometheus result as
  0, so a broken scrape (relabel change, Prometheus outage) quietly scales a GPU service down.
* **Probes are about the model-load timeline.** Use a startupProbe sized from measured p99 load time,
  `/health` for liveness and `/health_generate` for readiness, with a probe timeout above its own
  `timeout_s`.

## Limitations

* No GPU in the loop. The manifests are schema-validated and accepted by a real 1.35 API server
  (dry run), but have not served traffic on GPU nodes here. KEDA's admission webhook (it rejects, e.g., two
  ScaledObjects targeting one Deployment) was not installed, so only the CRD schema was checked.
* `S = 12 s`, `lead = 180 s`, `startup p99 = 300 s` and `overhead = 3 GiB` are stated assumptions,
  not measurements. Measure them: `vllm:request_inference_time_seconds` for S, pod `Ready` minus HPA event time for lead.
  The conclusions are about shape, and they are why the CLI takes these values as inputs.
* The simulation is a fluid model. It has no request-size variance, no prefix-cache effects, and constant per-request
  service time regardless of batch size (module 07 models that). The HPA model covers tolerance, scale-up/down policies and
  the stabilisation window, but not readiness-based pod exclusion or KEDA's `pollingInterval`
  for 0↔1 activation (minReplicas ≥ 1 here, so it doesn't apply).
* The concurrency query ignores request length. A tenant sending 32k-token prompts consumes far
  more KV per "running" request. `vllm:kv_cache_usage_perc` as a second trigger would cover that.
* Model architecture numbers are from the models' `config.json` files. KV math assumes bf16 KV and no
  sliding-window or MLA compression.

## Next

* Add `vllm:kv_cache_usage_perc` as a second trigger and simulate mixed prompt lengths.
* A Grafana dashboard JSON for these queries, plus an alert for `waiting > 0` sustained beyond the lead time.
* Measure the real lead time on a GPU node pool and feed it back into `min_warm_replicas`
  (pairs with module 26, Karpenter GPU NodePools).
