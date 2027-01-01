"""Pack inference pods onto GPUs: whole-GPU vs MIG vs time-slicing.

MIG is modelled at the level the driver enforces it: a GPU has 8 memory slices
and each GPU-instance profile occupies a contiguous run of them starting only at
the offsets `nvidia-smi mig -lgipp` reports (e.g. 3g: {0,4}:4, 4g: {0}:4).
"A GPU is 7 slices" is therefore wrong: 3g + 3g + 1g is 7/7 compute slices but
needs 9/8 memory slices. Counting *both* axes equals real placement on an empty
GPU (checked exhaustively), but not on a live GPU whose instances sit at
awkward offsets, which is what the online simulation measures.

Time-slicing is modelled at the level Kubernetes sees it: the device plugin
advertises `replicas` copies of nvidia.com/gpu and the scheduler fills them with
no knowledge of memory or compute, so the outcome is a distribution over pod
co-locations, evaluated by Monte Carlo.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import random
import statistics
import sys
from collections import Counter
from dataclasses import dataclass

MEM_SLICES = 8
COMPUTE_SLICES = 7


@dataclass(frozen=True)
class Profile:
    name: str
    g: int  # compute slices (of 7)
    width: int  # memory slices (of 8)
    starts: tuple[int, ...]  # legal start offsets (nvidia-smi mig -lgipp)
    mem_gb: float  # nominal, from the profile name


@dataclass(frozen=True)
class GPU:
    name: str
    mem_gb: float
    profiles: tuple[Profile, ...]  # ordered small -> large


def _profiles(m1: str, m1x2: str, m2: str, m3: str, m4: str, m7: str) -> tuple[Profile, ...]:
    def gb(n: str) -> float:
        return float(n.split(".")[1].removesuffix("gb"))

    return (
        Profile(m1, 1, 1, (0, 1, 2, 3, 4, 5, 6), gb(m1)),
        Profile(m1x2, 1, 2, (0, 2, 4, 6), gb(m1x2)),
        Profile(m2, 2, 2, (0, 2, 4), gb(m2)),
        Profile(m3, 3, 4, (0, 4), gb(m3)),
        Profile(m4, 4, 4, (0,), gb(m4)),
        Profile(m7, 7, 8, (0,), gb(m7)),
    )


# Profile names per NVIDIA MIG user guide, "Supported MIG Profiles"; media-extension
# (+me) variants omitted. Placement grids are identical across A100/H100/H200.
GPUS: dict[str, GPU] = {
    "a100-40gb": GPU(
        "a100-40gb", 40, _profiles("1g.5gb", "1g.10gb", "2g.10gb", "3g.20gb", "4g.20gb", "7g.40gb")
    ),
    "a100-80gb": GPU(
        "a100-80gb", 80, _profiles("1g.10gb", "1g.20gb", "2g.20gb", "3g.40gb", "4g.40gb", "7g.80gb")
    ),
    "h100-80gb": GPU(
        "h100-80gb", 80, _profiles("1g.10gb", "1g.20gb", "2g.20gb", "3g.40gb", "4g.40gb", "7g.80gb")
    ),
    "h200-141gb": GPU(
        "h200-141gb",
        141,
        _profiles("1g.18gb", "1g.35gb", "2g.35gb", "3g.71gb", "4g.71gb", "7g.141gb"),
    ),
}

# nvidia-smi -lgip on A100-SXM4-40GB reports 4.75/9.75/19.62/39.50 GiB for the
# 5/10/20/40 GB profiles (ratios 0.95..0.99). Default to the worst ratio.
DEFAULT_USABLE = 0.95


@dataclass(frozen=True)
class PodClass:
    name: str
    mem_gb: float  # weights + KV/activations the pod needs resident
    sm: float  # fraction of a full GPU's compute needed to hold its latency SLO
    count: int


def profile_by_name(gpu: GPU, name: str) -> Profile:
    for p in gpu.profiles:
        if p.name == name:
            return p
    raise KeyError(f"{name!r} is not a MIG profile on {gpu.name}")


# ---------------------------------------------------------------- MIG placement


def _span(p: Profile, start: int) -> int:
    return ((1 << p.width) - 1) << start


def place(gpu: GPU, names: list[str]) -> list[tuple[str, int]] | None:
    """Legal (profile, start) assignment for this multiset, or None.

    Backtracking over start offsets; placing wide profiles first keeps the
    search tiny (at most 7 instances on 8 slices).
    """
    profs = sorted((profile_by_name(gpu, n) for n in names), key=lambda p: (-p.width, -p.g))
    if sum(p.g for p in profs) > COMPUTE_SLICES:
        return None
    out: list[tuple[str, int]] = []

    def rec(i: int, mask: int) -> bool:
        if i == len(profs):
            return True
        p = profs[i]
        for s in p.starts:
            span = _span(p, s)
            if not mask & span:
                out.append((p.name, s))
                if rec(i + 1, mask | span):
                    return True
                out.pop()
        return False

    return out if rec(0, 0) else None


def naive_fits(gpu: GPU, names: list[str]) -> bool:
    """Slice counting on both axes: sum(g) <= 7 and sum(width) <= 8.

    For an *empty* GPU this is exactly equivalent to `place()` on the
    A100/H100/H200 grids (verified exhaustively in the tests). It stops being
    sufficient once instances already sit at awkward offsets (see `online_sim`).
    """
    profs = [profile_by_name(gpu, n) for n in names]
    return sum(p.g for p in profs) <= COMPUTE_SLICES and sum(p.width for p in profs) <= MEM_SLICES


def compute_only_fits(gpu: GPU, names: list[str]) -> bool:
    """The common mental model "a GPU is 7 slices": ignores the memory axis."""
    return sum(profile_by_name(gpu, n).g for n in names) <= COMPUTE_SLICES


@functools.cache
def layouts(gpu_name: str) -> tuple[tuple[int, ...], ...]:
    """Every placeable profile multiset, as count vectors over gpu.profiles."""
    gpu = GPUS[gpu_name]
    n = len(gpu.profiles)
    seen: set[tuple[int, ...]] = set()

    def rec(mask: int, counts: list[int], min_idx: int) -> None:
        seen.add(tuple(counts))
        for i in range(min_idx, n):
            p = gpu.profiles[i]
            if sum(c * q.g for c, q in zip(counts, gpu.profiles, strict=True)) + p.g > 7:
                continue
            for s in p.starts:
                span = _span(p, s)
                if not mask & span:
                    counts[i] += 1
                    rec(mask | span, counts, i)
                    counts[i] -= 1
        return

    rec(0, [0] * n, 0)
    seen.discard(tuple([0] * n))
    return tuple(sorted(seen))


def maximal_layouts(gpu_name: str) -> tuple[tuple[int, ...], ...]:
    """Layouts to which no further profile can be added."""
    all_l = set(layouts(gpu_name))
    n = len(GPUS[gpu_name].profiles)
    out = []
    for lay in sorted(all_l):
        grow = any(tuple(c + (j == i) for j, c in enumerate(lay)) in all_l for i in range(n))
        if not grow:
            out.append(lay)
    return tuple(out)


def layout_names(gpu: GPU, counts: tuple[int, ...]) -> list[str]:
    return [p.name for p, c in zip(gpu.profiles, counts, strict=True) for _ in range(c)]


# ---------------------------------------------------------------- sizing pods


def pick_profile(gpu: GPU, pod: PodClass, usable: float = DEFAULT_USABLE) -> Profile | None:
    """Smallest profile (compute first, then memory) that fits mem and SM need."""
    ok = [
        p
        for p in gpu.profiles
        if p.mem_gb * usable >= pod.mem_gb and p.g / COMPUTE_SLICES >= pod.sm - 1e-12
    ]
    return min(ok, key=lambda p: (p.g, p.width)) if ok else None


def mig_demand(
    gpu: GPU, pods: list[PodClass], usable: float = DEFAULT_USABLE
) -> tuple[tuple[int, ...], dict[str, str]]:
    demand = [0] * len(gpu.profiles)
    chosen: dict[str, str] = {}
    for pod in pods:
        p = pick_profile(gpu, pod, usable)
        if p is None:
            raise ValueError(f"{pod.name}: no MIG profile on {gpu.name} fits")
        demand[gpu.profiles.index(p)] += pod.count
        chosen[pod.name] = p.name
    return tuple(demand), chosen


# ---------------------------------------------------------------- MIG packing


def mig_exact(gpu_name: str, demand: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Minimum number of GPUs (one layout each) covering `demand`; exact.

    f(d) = 0 if d == 0 else 1 + min_L f(max(d - L, 0)) over maximal layouts L.
    Symmetry break: some GPU must host the largest outstanding profile, so only
    layouts containing it are branched on. Pods request a specific MIG resource
    (mixed strategy), so a 1g pod is never silently upgraded into a 2g slot.
    """
    lays = maximal_layouts(gpu_name)

    @functools.cache
    def f(d: tuple[int, ...]) -> tuple[int, tuple[int, ...] | None]:
        if not any(d):
            return 0, None
        top = max(i for i, c in enumerate(d) if c)
        best: tuple[int, tuple[int, ...] | None] = (math.inf, None)  # type: ignore[assignment]
        for lay in lays:
            if not lay[top]:
                continue
            nd = tuple(max(0, a - b) for a, b in zip(d, lay, strict=True))
            k = f(nd)[0] + 1
            if k < best[0]:
                best = (k, lay)
        return best

    old = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old, 10 * sum(demand) + 1000))
    try:
        plan: list[tuple[int, ...]] = []
        d = demand
        while any(d):
            _, lay = f(d)
            assert lay is not None
            used = tuple(min(a, b) for a, b in zip(d, lay, strict=True))
            plan.append(used)
            d = tuple(a - b for a, b in zip(d, used, strict=True))
        return plan
    finally:
        sys.setrecursionlimit(old)
        f.cache_clear()


def mig_first_fit(gpu: GPU, demand: tuple[int, ...]) -> list[list[tuple[str, int]]]:
    """First-fit decreasing with real placement: widest profile first, lowest
    legal start on the first GPU where it fits (what a simple operator does)."""
    items = sorted(
        (p for p, c in zip(gpu.profiles, demand, strict=True) for _ in range(c)),
        key=lambda p: (-p.width, -p.g),
    )
    gpus: list[tuple[int, int, list[tuple[str, int]]]] = []  # mask, g_used, placements
    for p in items:
        for gi, (mask, gu, pl) in enumerate(gpus):
            if gu + p.g > COMPUTE_SLICES:
                continue
            s = next((s for s in p.starts if not mask & _span(p, s)), None)
            if s is not None:
                gpus[gi] = (mask | _span(p, s), gu + p.g, pl + [(p.name, s)])
                break
        else:
            s = p.starts[0]
            gpus.append((_span(p, s), p.g, [(p.name, s)]))
    return [pl for _, _, pl in gpus]


def mig_compute_only_count(gpu: GPU, demand: tuple[int, ...]) -> int:
    """GPUs a "7 slices per GPU" planner would buy: exact bin packing of the
    compute-slice sizes alone (the memory axis ignored). Sizes are 1,2,3,4,7 in
    a capacity of 7, so a short DP gives the optimum."""
    sizes = [p.g for p, c in zip(gpu.profiles, demand, strict=True) for _ in range(c)]
    cnt = Counter(sizes)
    keys = sorted(cnt)
    fills = set()

    def rec(i: int, left: int, taken: tuple[int, ...]) -> None:
        if i == len(keys):
            if any(taken):
                fills.add(taken)
            return
        for k in range(0, min(cnt[keys[i]], left // keys[i]) + 1):
            rec(i + 1, left - k * keys[i], taken + (k,))

    rec(0, COMPUTE_SLICES, ())

    @functools.cache
    def f(d: tuple[int, ...]) -> int:
        if not any(d):
            return 0
        return 1 + min(
            f(tuple(max(0, a - b) for a, b in zip(d, fill, strict=True)))
            for fill in fills
            if any(b and a for a, b in zip(d, fill, strict=True))
        )

    return f(tuple(cnt[k] for k in keys))


def _copies_needed(demand: tuple[int, ...], lay: tuple[int, ...]) -> float:
    need = 0
    for d, c in zip(demand, lay, strict=True):
        if d > 0:
            if not c:
                return math.inf
            need = max(need, math.ceil(d / c))
    return need


def mig_pools(
    gpu_name: str, demand: tuple[int, ...], max_pools: int = 2
) -> tuple[float, list[tuple[int, tuple[int, ...]]]]:
    """Best fleet using at most `max_pools` distinct layouts (1 or 2).

    Operationally a layout is a `nvidia.com/mig.config` label applied to a node
    pool, so "one layout everywhere" (e.g. all-balanced) or two pools is what
    most clusters actually run. Returns (gpus, [(count, layout), ...]).
    """
    # Pods that need a 7g instance get MIG-disabled whole GPUs in their own pool.
    full = demand[-1]
    demand = demand[:-1] + (0,)
    lays = tuple(lay for lay in maximal_layouts(gpu_name) if not lay[-1])
    best: tuple[float, list[tuple[int, tuple[int, ...]]]] = (math.inf, [])
    if not any(demand):
        best = (0, [])
    for a in lays:
        k = _copies_needed(demand, a)
        if k < best[0]:
            best = (k, [(int(k), a)])
    if max_pools >= 2:
        best = _two_pools(lays, demand, best)
    if full and math.isfinite(best[0]):
        n_full = tuple(int(i == len(demand) - 1) for i in range(len(demand)))
        best = (best[0] + full, best[1] + [(full, n_full)])
    return best


def _two_pools(lays, demand, best):
    cap = sum(demand)
    for a in lays:
        for b in lays:
            if a == b:
                continue
            for na in range(1, cap + 1):
                if na >= best[0]:
                    break
                rest = tuple(max(0, d - na * c) for d, c in zip(demand, a, strict=True))
                nb = _copies_needed(rest, b)
                if nb == 0:
                    continue  # single pool of `a` already covered above
                if na + nb < best[0]:
                    best = (na + nb, [(na, a), (int(nb), b)])
    return best


def mig_lower_bound(gpu: GPU, demand: tuple[int, ...]) -> int:
    g = sum(p.g * c for p, c in zip(gpu.profiles, demand, strict=True))
    w = sum(p.width * c for p, c in zip(gpu.profiles, demand, strict=True))
    # 4g and 7g can only start at 0: at most one per GPU, and never together.
    only0 = sum(c for p, c in zip(gpu.profiles, demand, strict=True) if p.starts == (0,))
    return max(math.ceil(g / COMPUTE_SLICES), math.ceil(w / MEM_SLICES), only0)


# ---------------------------------------------------------------- online MIG


POLICIES = ("first-fit", "first-fit-offset", "pack", "best-fit")


@dataclass
class OnlineResult:
    policy: str
    arrivals: int
    rejected: int
    # rejected although slice counts fit on some GPU; since counting == placement
    # on an empty GPU, these are exactly the ones repacking one GPU would admit
    frag_rejected: int
    mean_busy_g: float  # time-averaged compute slices in use across the fleet

    @property
    def reject_rate(self) -> float:
        return self.rejected / self.arrivals if self.arrivals else 0.0


def _future(gpu: GPU, mask: int) -> int:
    """Capacity still reachable on a GPU: sum of g over each profile's legal
    free starts, wide profiles counting for more (they are the hard ones)."""
    return sum(p.g * p.width for p in gpu.profiles for s in p.starts if not mask & _span(p, s))


def online_sim(
    gpu: GPU,
    n_gpus: int,
    mix: dict[str, float],
    load: float,
    policy: str = "first-fit",
    arrivals: int = 20000,
    seed: int = 0,
) -> OnlineResult:
    """Dynamic MIG: instances are created and destroyed per pod (the pattern of
    dynamic-MIG schedulers) on a fixed fleet; no live migration/repacking.

    Poisson arrivals, exponential lifetimes (mean 1). `load` is offered compute
    slices / fleet compute slices. Policies (GPU choice x offset choice):
      first-fit         first GPU, lowest legal start (naive allocator)
      first-fit-offset  first GPU, start that keeps most wide placements open
      pack              fullest GPU, lowest legal start
      best-fit          fullest GPU, start that keeps most wide placements open
    Choosing the offset needs an API that takes one (NVML
    nvmlDeviceCreateGpuInstanceWithPlacement).
    """
    import heapq

    rng = random.Random(seed)
    profs = [profile_by_name(gpu, n) for n in mix]
    weights = list(mix.values())
    mean_g = sum(p.g * w for p, w in zip(profs, weights, strict=True)) / sum(weights)
    rate = load * n_gpus * COMPUTE_SLICES / mean_g  # arrivals per unit time, lifetime 1
    masks = [0] * n_gpus
    gused = [0] * n_gpus
    wused = [0] * n_gpus
    departures: list[tuple[float, int, int, int]] = []  # t, gpu, span, g
    t = 0.0
    busy_area = 0.0
    rejected = frag = 0
    for _ in range(arrivals):
        dt = rng.expovariate(rate)
        t_next = t + dt
        while departures and departures[0][0] <= t_next:
            td, gi, span, g = heapq.heappop(departures)
            busy_area += sum(gused) * (td - t)
            t = td
            masks[gi] &= ~span
            gused[gi] -= g
            wused[gi] -= span.bit_count()
        busy_area += sum(gused) * (t_next - t)
        t = t_next
        p = rng.choices(profs, weights)[0]
        cands = [
            (gi, s)
            for gi in range(n_gpus)
            if gused[gi] + p.g <= COMPUTE_SLICES
            for s in p.starts
            if not masks[gi] & _span(p, s)
        ]
        if not cands:
            rejected += 1
            if any(
                gused[gi] + p.g <= COMPUTE_SLICES and wused[gi] + p.width <= MEM_SLICES
                for gi in range(n_gpus)
            ):
                frag += 1
            continue
        if policy == "first-fit":
            gi, s = cands[0]
        elif policy == "first-fit-offset":
            g0 = cands[0][0]
            gi, s = min(
                (c for c in cands if c[0] == g0),
                key=lambda c: (-_future(gpu, masks[g0] | _span(p, c[1])), c[1]),
            )
        elif policy == "pack":
            gi, s = min(cands, key=lambda c: (-(gused[c[0]] + wused[c[0]]), c))
        elif policy == "best-fit":
            gi, s = min(
                cands,
                key=lambda c: (
                    -(gused[c[0]] + wused[c[0]]),
                    -_future(gpu, masks[c[0]] | _span(p, c[1])),
                    c,
                ),
            )
        else:
            raise ValueError(policy)
        span = _span(p, s)
        masks[gi] |= span
        gused[gi] += p.g
        wused[gi] += p.width
        heapq.heappush(departures, (t + rng.expovariate(1.0), gi, span, p.g))
    return OnlineResult(policy, arrivals, rejected, frag, busy_area / t if t else 0.0)


# ---------------------------------------------------------------- time-slicing


@dataclass
class TimeSliceResult:
    replicas: int
    gpus: int
    p_any_oom: float  # P(at least one GPU's co-located pods exceed memory)
    mean_oom_gpus: float
    p_any_overcommit: float  # P(some GPU has sum(sm) > 1 -> SLO at risk)
    mean_pods_slowed: float  # pods on an overcommitted GPU
    worst_case_oom: bool  # an adversarial (but legal) placement OOMs


def expand(pods: list[PodClass]) -> list[PodClass]:
    return [p for p in pods for _ in range(p.count)]


def timeslice_blind(
    gpu: GPU,
    pods: list[PodClass],
    replicas: int,
    trials: int = 2000,
    seed: int = 0,
    usable: float = DEFAULT_USABLE,
) -> TimeSliceResult:
    """Scheduler sees `replicas` interchangeable slots per GPU and nothing else.

    Each trial is a uniformly random assignment of pods to slots on the minimum
    number of GPUs. Latency stretch from sharing is idealised as sum(sm) (no
    context-switch cost), so overcommit figures are a lower bound on harm.
    """
    items = expand(pods)
    n = len(items)
    ngpu = math.ceil(n / replicas)
    cap = gpu.mem_gb * usable
    rng = random.Random(seed)
    any_oom = any_over = 0
    oom_gpus = slowed = 0
    for _ in range(trials):
        order = items[:]
        rng.shuffle(order)
        t_oom = t_over = False
        for k in range(ngpu):
            grp = order[k * replicas : (k + 1) * replicas]
            if sum(p.mem_gb for p in grp) > cap + 1e-9:
                t_oom = True
                oom_gpus += 1
            if sum(p.sm for p in grp) > 1 + 1e-9:
                t_over = True
                slowed += len(grp)
        any_oom += t_oom
        any_over += t_over
    mems = sorted((p.mem_gb for p in items), reverse=True)
    return TimeSliceResult(
        replicas=replicas,
        gpus=ngpu,
        p_any_oom=any_oom / trials,
        mean_oom_gpus=oom_gpus / trials,
        p_any_overcommit=any_over / trials,
        mean_pods_slowed=slowed / trials,
        worst_case_oom=sum(mems[:replicas]) > cap + 1e-9,
    )


def timeslice_aware(gpu: GPU, pods: list[PodClass], usable: float = DEFAULT_USABLE) -> int:
    """Best case for sharing without isolation: a memory- and compute-aware
    packer (vector FFD on (mem, sm), caps (usable mem, 1.0))."""
    cap = gpu.mem_gb * usable
    items = sorted(expand(pods), key=lambda p: p.mem_gb / cap + p.sm, reverse=True)
    bins: list[list[float]] = []
    for p in items:
        if p.mem_gb > cap:
            raise ValueError(f"{p.name} does not fit on a whole {gpu.name}")
        for b in bins:
            if b[0] + p.mem_gb <= cap + 1e-9 and b[1] + p.sm <= 1 + 1e-9:
                b[0] += p.mem_gb
                b[1] += p.sm
                break
        else:
            bins.append([p.mem_gb, p.sm])
    return len(bins)


def sharing_lower_bound(gpu: GPU, pods: list[PodClass], usable: float = DEFAULT_USABLE) -> int:
    items = expand(pods)
    return max(
        math.ceil(sum(p.mem_gb for p in items) / (gpu.mem_gb * usable) - 1e-9),
        math.ceil(sum(p.sm for p in items) - 1e-9),
    )


# ---------------------------------------------------------------- emit configs


def mig_parted_yaml(gpu: GPU, plan: list[tuple[int, ...]], gpus_per_node: int = 8) -> str:
    """nvidia-mig-parted config: one named config per distinct node layout.

    Apply with the GPU Operator by labelling each node
    `nvidia.com/mig.config=<name>`.
    """
    ordered = sorted(plan, reverse=True)
    nodes = [ordered[i : i + gpus_per_node] for i in range(0, len(ordered), gpus_per_node)]
    configs: dict[tuple, str] = {}
    node_cfg: list[str] = []
    lines = ["version: v1", "mig-configs:"]
    for node in nodes:
        key = tuple(node)
        if key not in configs:
            name = f"plan-{len(configs)}"
            configs[key] = name
            lines.append(f"  {name}:")
            groups: dict[tuple[int, ...], list[int]] = {}
            for idx, lay in enumerate(node):
                groups.setdefault(lay, []).append(idx)
            for lay, devs in groups.items():
                lines.append(f"    - devices: [{', '.join(map(str, devs))}]")
                lines.append("      mig-enabled: true")
                lines.append("      mig-devices:")
                for p, c in zip(gpu.profiles, lay, strict=True):
                    if c:
                        lines.append(f'        "{p.name}": {c}')
            if len(node) < gpus_per_node:
                spare = ", ".join(map(str, range(len(node), gpus_per_node)))
                lines.append(f"    - devices: [{spare}]")
                lines.append("      mig-enabled: false")
        node_cfg.append(configs[key])
    summary = Counter(node_cfg)
    lines.insert(0, "# nodes per config: " + ", ".join(f"{k}={v}" for k, v in summary.items()))
    return "\n".join(lines) + "\n"


def timeslicing_yaml(replicas: int) -> str:
    """NVIDIA k8s-device-plugin sharing config (time-slicing)."""
    return (
        "version: v1\n"
        "sharing:\n"
        "  timeSlicing:\n"
        "    renameByDefault: false\n"
        "    failRequestsGreaterThanOne: true\n"
        "    resources:\n"
        "      - name: nvidia.com/gpu\n"
        f"        replicas: {replicas}\n"
    )


# ---------------------------------------------------------------- report

# Synthetic fleet used for the README; sizes are assumptions, not measurements.
DEMO: list[PodClass] = [
    PodClass("embedder", 7, 0.10, 14),
    PodClass("reranker", 14, 0.12, 6),
    PodClass("asr", 9, 0.25, 4),
    PodClass("llm-8b", 30, 0.40, 6),
    PodClass("llm-8b-longctx", 36, 0.50, 2),
    PodClass("llm-70b-awq", 60, 0.90, 2),
]


def load_workload(path: str) -> list[PodClass]:
    with open(path) as f:
        raw = json.load(f)
    return [PodClass(r["name"], float(r["mem_gb"]), float(r["sm"]), int(r["count"])) for r in raw]


def report(
    gpu: GPU,
    pods: list[PodClass],
    replicas: list[int],
    trials: int,
    seed: int,
    usable: float = DEFAULT_USABLE,
) -> tuple[str, dict]:
    items = expand(pods)
    n = len(items)
    total_mem = sum(p.mem_gb for p in items)
    cap = gpu.mem_gb * usable
    for p in items:
        if p.mem_gb > cap:
            raise ValueError(f"{p.name} needs {p.mem_gb} GB > usable {cap:.1f} GB on {gpu.name}")
    out = [f"gpu={gpu.name} usable={usable:.2f} pods={n} resident_mem={total_mem:.0f}GB"]
    demand, chosen = mig_demand(gpu, pods, usable)
    out.append("MIG profile per pod class (smallest with mem*usable >= need and g/7 >= sm):")
    for pod in pods:
        out.append(
            f"  {pod.name:<16} {pod.mem_gb:>5.0f}GB sm={pod.sm:.2f} x{pod.count:<3} -> "
            f"{chosen[pod.name]}"
        )
    exact = mig_exact(gpu.name, demand)
    ffd = mig_first_fit(gpu, demand)
    naive = mig_compute_only_count(gpu, demand)
    one_n, one = mig_pools(gpu.name, demand, 1)
    two_n, two = mig_pools(gpu.name, demand, 2)
    lb = mig_lower_bound(gpu, demand)
    share_lb = sharing_lower_bound(gpu, pods, usable)
    aware = timeslice_aware(gpu, pods, usable)

    def util(k: float) -> str:
        return f"{100 * total_mem / (k * gpu.mem_gb):5.1f}%" if math.isfinite(k) else "   - "

    out.append("")
    out.append(f"{'strategy':<40} {'GPUs':>5} {'mem util':>9}  isolation")
    rows = [
        ("whole GPU (1 pod / GPU)", n, "full"),
        ('MIG, "7 slices per GPU" (not placeable)', naive, "-"),
        ("MIG, first-fit decreasing w/ placement", len(ffd), "HW (SM, L2, HBM)"),
        ("MIG, exact optimum per-GPU layouts", len(exact), "HW (SM, L2, HBM)"),
        ("MIG, 1 layout + whole-GPU pool for 7g", one_n, "HW (SM, L2, HBM)"),
        ("MIG, 2 layouts + whole-GPU pool for 7g", two_n, "HW (SM, L2, HBM)"),
        ("time-slicing, memory-aware packer", aware, "none"),
    ]
    for label, k, iso in rows:
        out.append(f"{label:<40} {k:>5} {util(k):>9}  {iso}")
    for label, (_, pools) in (("one layout", (one_n, one)), ("two pools", (two_n, two))):
        if not pools and any(demand):
            out.append(f"  {label}: infeasible (no layout holds every profile class)")
        for k, lay in pools:
            desc = (
                "MIG disabled (whole GPU)"
                if lay[-1] and sum(lay) == 1
                else " + ".join(layout_names(gpu, lay))
            )
            out.append(f"  {label}: {k} x [{desc}]")
    out.append(f"lower bounds: MIG slices {lb}, any sharing scheme {share_lb}")
    out.append("")
    out.append(
        f"time-slicing, scheduler-blind ({trials} random placements; stretch = sum(sm), no "
        "switch cost):"
    )
    out.append(
        f"{'replicas':>8} {'GPUs':>5} {'P(any OOM)':>11} {'OOM GPUs':>9} "
        f"{'P(overcommit)':>14} {'pods slowed':>12} {'worst-case OOM':>15}"
    )
    ts = []
    for r in replicas:
        t = timeslice_blind(gpu, pods, r, trials, seed, usable)
        ts.append(t)
        out.append(
            f"{t.replicas:>8} {t.gpus:>5} {t.p_any_oom:>11.3f} {t.mean_oom_gpus:>9.2f} "
            f"{t.p_any_overcommit:>14.3f} {t.mean_pods_slowed:>12.1f} {str(t.worst_case_oom):>15}"
        )
    data = {
        "demand": demand,
        "exact": exact,
        "ffd": ffd,
        "naive": naive,
        "one_pool": (one_n, one),
        "two_pools": (two_n, two),
        "aware": aware,
        "timeslice": ts,
    }
    return "\n".join(out), data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpu", default="a100-80gb", choices=sorted(GPUS))
    ap.add_argument("--workload", help="JSON list of {name, mem_gb, sm, count}; default: demo")
    ap.add_argument("--usable", type=float, default=DEFAULT_USABLE)
    ap.add_argument("--replicas", default="2,3,4,6")
    ap.add_argument("--trials", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layouts", action="store_true", help="list maximal MIG layouts and exit")
    ap.add_argument("--check", help="comma-separated profiles: is this a legal single-GPU layout?")
    ap.add_argument("--emit-mig-parted", metavar="FILE", help="write mig-parted config for plan")
    ap.add_argument("--emit-timeslicing", type=int, metavar="R", help="print device-plugin config")
    ap.add_argument("--online", action="store_true", help="dynamic MIG churn simulation")
    ap.add_argument(
        "--mix", help="online: profile=weight,... (default 1g:4 1g-wide:1 2g:2 3g:2 4g:1)"
    )
    ap.add_argument("--fleet", type=int, default=16, help="online: number of GPUs")
    ap.add_argument("--loads", default="0.6,0.75,0.9", help="online: offered compute loads")
    ap.add_argument("--arrivals", type=int, default=20000)
    ap.add_argument("--seeds", type=int, default=5, help="online: independent runs")
    a = ap.parse_args(argv)
    gpu = GPUS[a.gpu]

    if a.online:
        if a.mix:
            mix = {k: float(v) for k, v in (kv.split("=") for kv in a.mix.split(","))}
        else:
            mix = dict(zip((p.name for p in gpu.profiles[:5]), (4, 1, 2, 2, 1), strict=True))
        seeds = range(a.seed, a.seed + a.seeds)
        print(
            f"gpu={gpu.name} fleet={a.fleet} mix={mix} arrivals={a.arrivals} "
            f"seeds={a.seed}..{a.seed + a.seeds - 1}"
        )
        print(
            f"{'load':>5} {'policy':<16} {'reject (mean +- sd)':>20} {'frag-reject':>12} "
            f"{'frag share':>11} {'busy g/GPU':>11}"
        )
        for load in (float(x) for x in a.loads.split(",")):
            for pol in POLICIES:
                rs = [online_sim(gpu, a.fleet, mix, load, pol, a.arrivals, s) for s in seeds]
                rej = [r.reject_rate for r in rs]
                sd = statistics.stdev(rej) if len(rej) > 1 else 0.0
                n_rej = sum(r.rejected for r in rs)
                n_frag = sum(r.frag_rejected for r in rs)
                n_arr = sum(r.arrivals for r in rs)
                busy = statistics.mean(r.mean_busy_g for r in rs) / a.fleet
                share = n_frag / n_rej if n_rej else 0.0
                print(
                    f"{load:>5.2f} {pol:<16} {statistics.mean(rej):>11.2%} +- {sd:.2%} "
                    f"{n_frag / n_arr:>12.2%} {share:>11.1%} {busy:>11.2f}"
                )
        return 0

    if a.layouts:
        ml = maximal_layouts(gpu.name)
        print(f"{gpu.name}: {len(layouts(gpu.name))} placeable layouts, {len(ml)} maximal")
        for lay in ml:
            print("  " + " + ".join(layout_names(gpu, lay)))
        return 0
    if a.check:
        names = [s.strip() for s in a.check.split(",") if s.strip()]
        pl = place(gpu, names)
        print(f"slice counting says: {'fits' if naive_fits(gpu, names) else 'does not fit'}")
        if pl is None:
            print("placement: NONE (no legal start offsets)")
            return 1
        print("placement: " + ", ".join(f"{n}@{s}" for n, s in sorted(pl, key=lambda x: x[1])))
        return 0
    if a.emit_timeslicing:
        print(timeslicing_yaml(a.emit_timeslicing), end="")
        return 0

    pods = load_workload(a.workload) if a.workload else DEMO
    reps = [int(x) for x in a.replicas.split(",") if x]
    text, data = report(gpu, pods, reps, a.trials, a.seed, a.usable)
    print(text)
    if a.emit_mig_parted:
        with open(a.emit_mig_parted, "w") as f:
            f.write(mig_parted_yaml(gpu, data["exact"]))
        print(f"\nwrote {a.emit_mig_parted}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
