import itertools
import math
import random

import pytest
import yaml
from gpupack import (
    DEMO,
    GPUS,
    POLICIES,
    PodClass,
    _span,
    compute_only_fits,
    layout_names,
    layouts,
    main,
    maximal_layouts,
    mig_compute_only_count,
    mig_demand,
    mig_exact,
    mig_first_fit,
    mig_lower_bound,
    mig_parted_yaml,
    mig_pools,
    naive_fits,
    online_sim,
    pick_profile,
    place,
    profile_by_name,
    sharing_lower_bound,
    timeslice_aware,
    timeslice_blind,
    timeslicing_yaml,
)

A40 = GPUS["a100-40gb"]
A80 = GPUS["a100-80gb"]
H80 = GPUS["h100-80gb"]


def starts(gpu, name):
    p = profile_by_name(gpu, name)
    return p.starts, p.width


def test_placement_grid_matches_nvidia_smi_lgipp():
    # `nvidia-smi mig -lgipp` on A100-40GB: {0..6}:1, {0,2,4}:2, {0,4}:4, {0}:4, {0}:8
    assert starts(A40, "1g.5gb") == ((0, 1, 2, 3, 4, 5, 6), 1)
    assert starts(A40, "2g.10gb") == ((0, 2, 4), 2)
    assert starts(A40, "3g.20gb") == ((0, 4), 4)
    assert starts(A40, "4g.20gb") == ((0,), 4)
    assert starts(A40, "7g.40gb") == ((0,), 8)
    # H100 80GB profile 15 (1g.20gb): {0,2,4,6}:2
    assert starts(H80, "1g.20gb") == ((0, 2, 4, 6), 2)


def test_profile_names_follow_memory_fraction():
    assert [p.name for p in A80.profiles] == [
        "1g.10gb",
        "1g.20gb",
        "2g.20gb",
        "3g.40gb",
        "4g.40gb",
        "7g.80gb",
    ]
    assert [p.name for p in GPUS["h200-141gb"].profiles][-1] == "7g.141gb"
    with pytest.raises(KeyError):
        profile_by_name(A80, "1g.5gb")


# NVIDIA/mig-parted examples/config.yaml (A100-40GB profile names)
MIG_PARTED_EXAMPLES = {
    "all-1g.5gb": {"1g.5gb": 7},
    "all-1g.10gb": {"1g.10gb": 4},
    "all-2g.10gb": {"2g.10gb": 3},
    "all-3g.20gb": {"3g.20gb": 2},
    "all-balanced": {"1g.5gb": 2, "2g.10gb": 1, "3g.20gb": 1},
}


@pytest.mark.parametrize("name", sorted(MIG_PARTED_EXAMPLES))
def test_upstream_mig_parted_configs_are_placeable(name):
    names = [p for p, c in MIG_PARTED_EXAMPLES[name].items() for _ in range(c)]
    assert place(A40, names) is not None


@pytest.mark.parametrize(
    "gpu,names",
    [
        (A80, ["3g.40gb", "3g.40gb", "1g.10gb"]),  # 7 compute slices, but memory full
        (A80, ["4g.40gb", "4g.40gb"]),
        (A80, ["4g.40gb", "7g.80gb"]),
        (A80, ["1g.10gb"] * 8),
        (H80, ["1g.20gb"] * 4 + ["1g.10gb"]),
        (A80, ["4g.40gb", "3g.40gb", "1g.10gb"]),
        (A80, ["3g.40gb", "1g.20gb", "1g.20gb", "1g.10gb"]),
    ],
)
def test_illegal_layouts_rejected(gpu, names):
    assert place(gpu, names) is None


def test_3g_at_offset_4_leaves_room_for_four_1g():
    pl = place(A80, ["3g.40gb"] + ["1g.10gb"] * 4)
    assert pl is not None and ("3g.40gb", 4) in pl
    # a fifth 1g would exceed 7 compute slices
    assert place(A80, ["3g.40gb"] + ["1g.10gb"] * 5) is None


def test_compute_only_model_overpromises():
    names = ["3g.40gb", "3g.40gb", "1g.10gb"]
    assert compute_only_fits(A80, names)
    assert not naive_fits(A80, names)


def test_backtracking_finds_non_greedy_offset():
    # greedy 3g@0 leaves {4,5,6,7}: 2g@4, 1g@6 and then no legal 1g start.
    pl = place(A80, ["3g.40gb", "2g.20gb", "1g.10gb", "1g.10gb"])
    assert pl is not None
    assert ("3g.40gb", 4) in pl
    occupied = []
    for name, s in pl:
        w = profile_by_name(A80, name).width
        occupied += range(s, s + w)
    assert sorted(occupied) == list(range(8))


@pytest.mark.parametrize("gpu", list(GPUS.values()), ids=list(GPUS))
def test_slice_counting_equals_placement_on_empty_gpu(gpu):
    names = [p.name for p in gpu.profiles]
    checked = 0
    for n in range(1, 9):
        for combo in itertools.combinations_with_replacement(names, n):
            assert naive_fits(gpu, list(combo)) == (place(gpu, list(combo)) is not None), combo
            checked += 1
    assert checked > 1000


def test_live_gpu_offsets_break_slice_counting():
    one = profile_by_name(A80, "1g.10gb")
    three = profile_by_name(A80, "3g.40gb")
    mask = _span(one, 1) | _span(one, 5)
    assert naive_fits(A80, ["1g.10gb", "1g.10gb", "3g.40gb"])  # counts say yes
    assert all(mask & _span(three, s) for s in three.starts)  # both 3g starts blocked


def test_layout_enumeration():
    lays = layouts("a100-80gb")
    maxl = maximal_layouts("a100-80gb")
    assert (len(lays), len(maxl)) == (77, 28)
    assert layouts("h100-80gb") == lays  # same grid
    for lay in lays:
        assert place(A80, layout_names(A80, lay)) is not None
    for lay in maxl:
        for p in A80.profiles:
            assert place(A80, layout_names(A80, lay) + [p.name]) is None


def test_pick_profile_uses_usable_memory_and_sm():
    pod = PodClass("x", 9.5, 0.1, 1)
    assert pick_profile(A80, pod).name == "1g.10gb"  # 10 * 0.95 = 9.5
    assert pick_profile(A80, PodClass("x", 9.6, 0.1, 1)).name == "1g.20gb"
    assert pick_profile(A80, PodClass("x", 5, 0.15, 1)).name == "2g.20gb"
    assert pick_profile(A80, PodClass("x", 5, 0.5, 1)).name == "4g.40gb"
    assert pick_profile(A80, PodClass("x", 77, 0.1, 1)) is None
    with pytest.raises(ValueError):
        mig_demand(A80, [PodClass("big", 77, 0.1, 1)])


def brute_min_gpus(gpu, demand):
    items = [p.name for p, c in zip(gpu.profiles, demand, strict=True) for _ in range(c)]
    for k in range(1, len(items) + 1):
        for assign in itertools.product(range(k), repeat=len(items)):
            if assign[0] != 0:
                continue
            groups = [[it for it, a in zip(items, assign, strict=True) if a == b] for b in range(k)]
            if all(g and place(gpu, g) is not None for g in groups):
                return k
    return 0


def test_exact_matches_brute_force_on_random_small_instances():
    rng = random.Random(7)
    for _ in range(40):
        demand = [0] * 6
        for _ in range(rng.randint(1, 6)):
            demand[rng.choice(range(6))] += 1
        demand = tuple(demand)
        plan = mig_exact("a100-80gb", demand)
        assert len(plan) == brute_min_gpus(A80, demand), demand


@pytest.mark.parametrize("seed", range(10))
def test_exact_plan_is_valid_and_bounded(seed):
    rng = random.Random(seed)
    demand = tuple(rng.randint(0, 9) for _ in range(5)) + (rng.randint(0, 2),)
    if not any(demand):
        demand = (1, 0, 0, 0, 0, 0)
    plan = mig_exact("a100-80gb", demand)
    assert tuple(map(sum, zip(*plan, strict=True))) == demand
    for lay in plan:
        assert place(A80, layout_names(A80, lay)) is not None
    ffd = mig_first_fit(A80, demand)
    assert mig_lower_bound(A80, demand) <= len(plan) <= len(ffd)
    assert mig_compute_only_count(A80, demand) <= len(plan)
    two, _ = mig_pools("a100-80gb", demand, 2)
    one, _ = mig_pools("a100-80gb", demand, 1)
    assert len(plan) <= two <= one


def test_memory_axis_costs_gpus_compute_counting_hides():
    # 4 x 3g + 2 x 1g: 14 compute slices -> "2 GPUs", but 3g+3g fills all 8
    # memory slices, so the 1g pair needs a third GPU.
    demand = (2, 0, 0, 4, 0, 0)
    assert mig_compute_only_count(A80, demand) == 2
    assert len(mig_exact("a100-80gb", demand)) == 3


def test_pools():
    # all-balanced demand fits exactly one layout repeated
    n, pools = mig_pools("a100-40gb", (2 * 5, 0, 5, 5, 0, 0), 1)
    assert n == 5 and pools[0][1] == (2, 0, 1, 1, 0, 0)
    demand, _ = mig_demand(A80, DEMO)
    one, pools1 = mig_pools("a100-80gb", demand, 1)
    assert math.isinf(one) and pools1 == []  # 4g and 1g.20gb/2g/3g never coexist
    two, pools2 = mig_pools("a100-80gb", demand, 2)
    assert two == 12
    assert pools2[-1] == (2, (0, 0, 0, 0, 0, 1))  # 70B pods on MIG-disabled GPUs
    covered = [0] * 6
    for k, lay in pools2:
        for i, c in enumerate(lay):
            covered[i] += k * c
    assert all(c >= d for c, d in zip(covered, demand, strict=True))


def test_timeslice_homogeneous_closed_form():
    pods = [PodClass("m", 30, 0.3, 12)]  # cap 76
    r2 = timeslice_blind(A80, pods, 2, trials=50)
    assert (r2.gpus, r2.p_any_oom, r2.worst_case_oom) == (6, 0.0, False)
    assert r2.p_any_overcommit == 0.0
    r3 = timeslice_blind(A80, pods, 3, trials=50)
    assert (r3.gpus, r3.p_any_oom, r3.mean_oom_gpus) == (4, 1.0, 4.0)
    r4 = timeslice_blind(A80, [PodClass("s", 10, 0.3, 8)], 4, trials=50)
    assert r4.p_any_oom == 0.0 and r4.p_any_overcommit == 1.0 and r4.mean_pods_slowed == 8


def test_timeslice_replicas_one_is_whole_gpu_and_seeded():
    r1 = timeslice_blind(A80, DEMO, 1, trials=20)
    assert r1.p_any_oom == 0 and r1.p_any_overcommit == 0 and r1.gpus == 34
    a = timeslice_blind(A80, DEMO, 3, trials=300, seed=3)
    b = timeslice_blind(A80, DEMO, 3, trials=300, seed=3)
    assert a == b
    assert 0 < a.p_any_oom <= 1 and a.worst_case_oom


def test_timeslice_aware_bounds():
    lb = sharing_lower_bound(A80, DEMO)
    aware = timeslice_aware(A80, DEMO)
    assert lb <= aware <= sum(p.count for p in DEMO)
    with pytest.raises(ValueError):
        timeslice_aware(A80, [PodClass("big", 79, 0.1, 1)])


def test_mig_parted_yaml_roundtrip():
    demand, _ = mig_demand(A80, DEMO)
    plan = mig_exact("a100-80gb", demand)
    text = mig_parted_yaml(A80, plan)
    header = text.splitlines()[0]
    doc = yaml.safe_load(text)
    assert doc["version"] == "v1"
    nodes = dict(kv.split("=") for kv in header.removeprefix("# nodes per config: ").split(", "))
    total = [0] * 6
    for name, entries in doc["mig-configs"].items():
        devs = sorted(d for e in entries for d in e["devices"])
        assert devs == list(range(8))
        for e in entries:
            if not e["mig-enabled"]:
                continue
            names = [p for p, c in e["mig-devices"].items() for _ in range(c)]
            assert place(A80, names) is not None
            for p, c in e["mig-devices"].items():
                idx = A80.profiles.index(profile_by_name(A80, p))
                total[idx] += c * len(e["devices"]) * int(nodes[name])
    assert tuple(total) == demand


def test_timeslicing_yaml():
    doc = yaml.safe_load(timeslicing_yaml(4))
    res = doc["sharing"]["timeSlicing"]["resources"]
    assert res == [{"name": "nvidia.com/gpu", "replicas": 4}]
    assert doc["sharing"]["timeSlicing"]["failRequestsGreaterThanOne"] is True


MIX = {"1g.10gb": 4, "1g.20gb": 1, "2g.20gb": 2, "3g.40gb": 2, "4g.40gb": 1}


@pytest.mark.parametrize("policy", POLICIES)
def test_online_sim_invariants(policy):
    r = online_sim(A80, 8, MIX, 0.9, policy, arrivals=3000, seed=1)
    assert r == online_sim(A80, 8, MIX, 0.9, policy, arrivals=3000, seed=1)
    assert 0 < r.frag_rejected <= r.rejected < r.arrivals
    assert 0 < r.mean_busy_g <= 8 * 7
    low = online_sim(A80, 8, MIX, 0.05, policy, arrivals=2000, seed=1)
    assert low.rejected == 0


def test_online_sim_unknown_policy():
    with pytest.raises(ValueError):
        online_sim(A80, 2, MIX, 0.5, "random", arrivals=10)


def test_cli(tmp_path, capsys):
    assert main(["--layouts", "--gpu", "h100-80gb"]) == 0
    assert "28 maximal" in capsys.readouterr().out
    assert main(["--check", "3g.40gb,3g.40gb,1g.10gb"]) == 1
    assert main(["--check", "3g.40gb,2g.20gb,1g.10gb,1g.10gb"]) == 0
    assert "3g.40gb@4" in capsys.readouterr().out
    out = tmp_path / "plan.yaml"
    assert main(["--trials", "50", "--emit-mig-parted", str(out)]) == 0
    text = capsys.readouterr().out
    assert "exact optimum" in text and "infeasible" in text
    assert yaml.safe_load(out.read_text())["version"] == "v1"
    wl = tmp_path / "wl.json"
    wl.write_text('[{"name": "a", "mem_gb": 18, "sm": 0.2, "count": 7}]')
    assert main(["--workload", str(wl), "--trials", "20", "--replicas", "2"]) == 0
    assert "2g.20gb" in capsys.readouterr().out
    assert main(["--online", "--arrivals", "500", "--seeds", "2", "--loads", "0.5"]) == 0
    assert "best-fit" in capsys.readouterr().out
    assert main(["--emit-timeslicing", "3"]) == 0
    assert "replicas: 3" in capsys.readouterr().out
