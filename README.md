# ai-infra-lab

[![ci](https://github.com/dennisahuja/ai-infra-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/dennisahuja/ai-infra-lab/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

A hands-on lab for **MLOps and AI infrastructure**: the work between
"the model works in a notebook" and "the model serves production traffic within
SLO at a sane cost".

Each module is small, runnable and tested, and answers one concrete production
question about GPU capacity, LLM serving, observability, evaluation, or
Kubernetes-native ML platforms.

## Modules

<!-- MODULES:START -->
| #  | Module | Question it answers |
|----|--------|---------------------|
| 01 | [llm-memory-estimator](modules/01-llm-memory-estimator) | Will this model fit on this GPU, and how many concurrent sequences can it serve? |
| 02 | [token-rate-limiter](modules/02-token-rate-limiter) | How do you rate-limit an LLM gateway by tokens per minute, per tenant, fairly? |
| 03 | [inference-load-tester](modules/03-inference-load-tester) | What are TTFT, TPOT and p99 latency under load for an OpenAI-compatible endpoint? |
| 04 | [drift-detector](modules/04-drift-detector) | Has the input or prediction distribution shifted (PSI, KS test), exposed as Prometheus metrics? |
| 05 | [slo-burn-rate](modules/05-slo-burn-rate) | How do you alert on an inference SLO with multi-window, multi-burn-rate rules, and track its error budget cheaply? |
| 06 | [semantic-cache](modules/06-semantic-cache) | When can a cached LLM answer be reused for a similar prompt, and what is the hit-rate/quality trade-off? |
| 07 | [continuous-batching-sim](modules/07-continuous-batching-sim) | How do batch size and scheduling policy trade throughput for latency? |
| 08 | [llm-eval-gate](modules/08-llm-eval-gate) | How do you block a model/prompt release in CI when a golden-set eval regresses? |
| 09 | [vllm-on-k8s](modules/09-vllm-on-k8s) | Production manifests for vLLM on Kubernetes: GPU scheduling, probes, KEDA autoscaling (and why not on queue depth alone) |
| 10 | [cost-per-million-tokens](modules/10-cost-per-million-tokens) | Self-hosted vs API: what does 1M tokens really cost at a given utilization? |
| 11 | [model-registry](modules/11-model-registry) | Versioning, stage promotion and lineage for model artifacts (SQLite-backed) |
| 12 | [canary-router](modules/12-canary-router) | Shadow/canary routing between model versions with a statistical promote/rollback decision |
| 13 | [dcgm-gpu-report](modules/13-dcgm-gpu-report) | Turn DCGM exporter metrics into a GPU utilization and waste report |
| 14 | [otel-genai-tracing](modules/14-otel-genai-tracing) | Trace LLM calls with OpenTelemetry GenAI semantic conventions |
| 15 | [pii-redaction-middleware](modules/15-pii-redaction-middleware) | Redact PII from prompts and completions before they reach logs or vendors |
| 16 | [rag-retrieval-metrics](modules/16-rag-retrieval-metrics) | Measure retrieval quality: recall@k, MRR, nDCG |
| 17 | [multi-lora-planner](modules/17-multi-lora-planner) | How many LoRA adapters can be served on one base model, and at what cost? |
| 18 | [gpu-binpacking-sim](modules/18-gpu-binpacking-sim) | Scheduling inference pods onto GPUs: whole-GPU vs MIG vs time-slicing |
| 19 | [feature-store-mini](modules/19-feature-store-mini) | Point-in-time-correct joins between an offline and an online store |
<!-- MODULES:END -->

See [ROADMAP.md](ROADMAP.md) for what's next.

## Quickstart

```bash
git clone https://github.com/dennisahuja/ai-infra-lab && cd ai-infra-lab
uv sync --all-groups
uv run pytest

uv run python modules/01-llm-memory-estimator/memest.py --model llama-3.1-70b --sweep
```

## Conventions
- One directory per module: `modules/NN-name/` with a `README.md`, source, and tests.
- Every file name is unique across the repo, so pytest can collect all modules together.
- Prefer the standard library. Any dependency a module needs goes in `pyproject.toml`.
- Each README covers the problem, the approach, how to run it, what the results
  show, and the limitations.

## About
Built by [Dennis Ahuja](https://github.com/dennisahuja), Senior SRE working on
AI/ML infrastructure: Kubernetes, GPU platforms, LLM serving and GitOps.

## License
MIT
