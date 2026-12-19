"""Semantic cache for LLM responses, with an evaluation harness.

Two-tier lookup:
  1. exact tier: hash of the *normalised* prompt within a namespace (O(1)).
  2. semantic tier: cosine similarity between prompt embeddings, accepted only
     above a threshold AND when cheap "guards" agree (same numbers, same
     negation polarity).

The namespace is a hash of everything besides the user prompt that changes the
answer: model, system prompt, tenant, decoding params. Sampled (temperature >
0) responses are not cached by default.

The default embedder is a dependency-free hashed bag of word unigrams, word
bigrams and character n-grams. It handles casing, punctuation, word order,
inflection and typos, but not synonyms; any callable ``str -> dict[int, float]``
(e.g. a wrapped sentence-embedding model) can replace it.

CLI:
  python semcache.py sweep            # threshold sweep on the labelled dataset
  python semcache.py economics        # cost-optimal threshold per false-hit cost
  python semcache.py simulate         # Zipf traffic: exact vs normalised vs semantic
  python semcache.py query "prompt"   # look up one prompt against the dataset cache
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
import unicodedata
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

Vector = dict[int, float]
Embedder = Callable[[str], Vector]

DATASET = Path(__file__).with_name("semcache_dataset.json")

# Function words carry almost no intent. Negations are deliberately NOT here.
STOPWORDS = frozenset(
    """a an the is are was were be been am do does did i me my we our you your it its
    of in on at to for from by with into about as and or but if then so this that
    these those what whats which who whom how can could should would will shall may
    might must there here s please give tell show want need some any just""".split()  # noqa: SIM905
)
NEGATIONS = frozenset({"not", "no", "never", "without", "nor"})
# A tiny domain glossary. Lexical matching cannot learn synonyms; real systems
# either keep a list like this or use a learned embedding model.
ALIASES = {
    "k8s": "kubernetes",
    "postgres": "postgresql",
    "promql": "prometheus",
    "kilometers": "km",
    "kilometres": "km",
    "dict": "dictionary",
}

_WORD = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_NUM = re.compile(r"^[0-9]+(?:\.[0-9]+)?$")


# --------------------------------------------------------------------- text


def normalize(text: str) -> str:
    """Canonical form used for the exact tier: NFKC, lowercase, expanded
    "n't", punctuation dropped, whitespace collapsed."""
    t = unicodedata.normalize("NFKC", text).lower().replace("’", "'")
    t = t.replace("can't", "can not").replace("won't", "will not").replace("n't", " not")
    return " ".join(_WORD.findall(t))


def tokens(text: str) -> list[str]:
    return [ALIASES.get(w, w) for w in normalize(text).split()]


def content_tokens(text: str) -> list[str]:
    return [w for w in tokens(text) if w not in STOPWORDS]


def numbers(text: str) -> tuple[str, ...]:
    """Sorted multiset of numeric literals, canonicalised ("5.0" == "5")."""
    out = []
    for w in tokens(text):
        if _NUM.match(w):
            v = float(w)
            out.append(str(int(v)) if v.is_integer() else repr(v))
    return tuple(sorted(out))


def negation_count(text: str) -> int:
    return sum(1 for w in tokens(text) if w in NEGATIONS)


_CASED_WORD = re.compile(r"[A-Za-z0-9]+")


def entities(text: str) -> set[str]:
    """Entity-like words: Title-case words that are not sentence-initial
    (France, Delhi, Docker) and letter+digit model names (A100, L4).
    All-caps acronyms (GPU, LLM) are skipped: users write them interchangeably
    with the full name. Lowercased input yields nothing, so this guard fails
    open rather than blocking hits."""
    words = _CASED_WORD.findall(unicodedata.normalize("NFKC", text))
    out = set()
    for i, w in enumerate(words):
        has_digit = any(ch.isdigit() for ch in w)
        has_alpha = any(ch.isalpha() for ch in w)
        title = w[0].isupper() and not w.isupper() and not has_digit
        if (has_digit and has_alpha) or (title and i > 0):
            lw = w.lower()
            out.add(ALIASES.get(lw, lw))
    return out


def _mentions(entity: str, words: set[str]) -> bool:
    # prefix match tolerates inflection: "Postgres" ~ "postgresql"
    return any(
        w == entity
        or (min(len(w), len(entity)) >= 5 and (w.startswith(entity) or entity.startswith(w)))
        for w in words
    )


# ---------------------------------------------------------------- embedding


def _hash(feature: str, dim: int) -> tuple[int, float]:
    h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "big")
    return h % dim, (1.0 if (h >> 63) & 1 else -1.0)


@dataclass(frozen=True)
class HashingEmbedder:
    """Signed feature hashing of word uni/bigrams + char n-grams, L2-normalised.

    Python's built-in ``hash`` is salted per process, so blake2b is used to keep
    vectors stable across restarts (a cache that outlives a deploy needs this).
    """

    dim: int = 1 << 18
    char_ngrams: tuple[int, ...] = (3, 4)
    w_unigram: float = 1.0
    w_bigram: float = 0.5
    w_char: float = 1.0

    def features(self, text: str) -> dict[str, float]:
        words = content_tokens(text)
        feats: dict[str, float] = {}

        def add(f: str, w: float) -> None:
            feats[f] = feats.get(f, 0.0) + w

        for w in words:
            add("u:" + w, self.w_unigram)
            padded = f"#{w}#"
            grams = [
                padded[i : i + n] for n in self.char_ngrams for i in range(len(padded) - n + 1)
            ]
            for g in grams:  # each word contributes w_char in total
                add("c:" + g, self.w_char / len(grams))
        for a, b in zip(words, words[1:], strict=False):
            add(f"b:{a}_{b}", self.w_bigram)
        return feats

    def __call__(self, text: str) -> Vector:
        vec: Vector = {}
        for f, w in self.features(text).items():
            i, s = _hash(f, self.dim)
            vec[i] = vec.get(i, 0.0) + s * w
        norm = math.sqrt(sum(v * v for v in vec.values()))
        return {i: v / norm for i, v in vec.items() if v} if norm else {}


def cosine(a: Vector, b: Vector) -> float:
    """Dot product of two L2-normalised sparse vectors."""
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(i, 0.0) for i, v in a.items())


# -------------------------------------------------------------------- guards


def guard_failures(query: str, candidate: str) -> list[str]:
    """Cheap symbolic checks that catch the classic semantic-cache false hits:
    "convert 10 km" vs "convert 42 km", "with eggs" vs "without eggs",
    "capital of France" vs "capital of Germany"."""
    failed = []
    if numbers(query) != numbers(candidate):
        failed.append("numbers")
    if negation_count(query) % 2 != negation_count(candidate) % 2:
        failed.append("negation")
    # substitution: each side names an entity the other side never mentions
    qw, cw = set(tokens(query)), set(tokens(candidate))
    q_only = [e for e in entities(query) if not _mentions(e, cw)]
    c_only = [e for e in entities(candidate) if not _mentions(e, qw)]
    if q_only and c_only:
        failed.append("entity")
    return failed


# --------------------------------------------------------------------- cache


def namespace_key(model: str, system_prompt: str = "", tenant: str = "", **params: object) -> str:
    """Everything except the user prompt that changes the answer. Two requests
    may only share a cache entry if this key is identical."""
    blob = json.dumps(
        {"model": model, "system": system_prompt, "tenant": tenant, "params": params},
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


@dataclass
class Entry:
    id: int
    ns: str
    prompt: str
    norm: str
    vec: Vector
    response: str
    created: float
    hits: int = 0


@dataclass
class Lookup:
    kind: str  # "exact" | "semantic" | "miss"
    entry: Entry | None = None
    score: float = 0.0
    rejected: list[tuple[str, float, list[str]]] = field(default_factory=list)

    @property
    def hit(self) -> bool:
        return self.entry is not None


@dataclass
class Stats:
    exact_hits: int = 0
    semantic_hits: int = 0
    misses: int = 0
    guard_rejections: int = 0
    stores: int = 0
    skipped_sampled: int = 0
    evictions: int = 0
    expirations: int = 0

    @property
    def lookups(self) -> int:
        return self.exact_hits + self.semantic_hits + self.misses

    @property
    def hit_rate(self) -> float:
        return (self.exact_hits + self.semantic_hits) / self.lookups if self.lookups else 0.0


class SemanticCache:
    def __init__(
        self,
        embedder: Embedder | None = None,
        threshold: float = 0.8,
        capacity: int = 10_000,
        ttl_s: float | None = None,
        guards: bool = True,
        semantic: bool = True,
        cache_sampled: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.embed = embedder or HashingEmbedder()
        self.threshold = threshold
        self.capacity = capacity
        self.ttl_s = ttl_s
        self.guards = guards
        self.semantic = semantic
        self.cache_sampled = cache_sampled
        self.clock = clock
        self.stats = Stats()
        self._entries: OrderedDict[int, Entry] = OrderedDict()  # LRU order
        self._exact: dict[tuple[str, str], int] = {}
        self._by_ns: dict[str, set[int]] = {}
        self._next_id = 0

    def __len__(self) -> int:
        return len(self._entries)

    # -- internals
    def _remove(self, eid: int) -> None:
        e = self._entries.pop(eid)
        self._exact.pop((e.ns, e.norm), None)
        ids = self._by_ns.get(e.ns)
        if ids is not None:
            ids.discard(eid)
            if not ids:
                del self._by_ns[e.ns]

    def _expired(self, e: Entry, now: float) -> bool:
        return self.ttl_s is not None and now - e.created >= self.ttl_s

    def _touch(self, e: Entry) -> None:
        e.hits += 1
        self._entries.move_to_end(e.id)

    # -- API
    def lookup(self, prompt: str, ns: str = "default") -> Lookup:
        now = self.clock()
        norm = normalize(prompt)
        eid = self._exact.get((ns, norm))
        if eid is not None:
            e = self._entries[eid]
            if self._expired(e, now):
                self._remove(eid)
                self.stats.expirations += 1
            else:
                self._touch(e)
                self.stats.exact_hits += 1
                return Lookup("exact", e, 1.0)

        result = Lookup("miss")
        if self.semantic:
            q = self.embed(prompt)
            scored = []
            for cid in list(self._by_ns.get(ns, ())):
                e = self._entries[cid]
                if self._expired(e, now):
                    self._remove(cid)
                    self.stats.expirations += 1
                    continue
                s = cosine(q, e.vec)
                if s >= self.threshold:
                    scored.append((s, e))
            scored.sort(key=lambda t: (-t[0], t[1].id))
            for s, e in scored:  # best candidate that also passes the guards
                failed = guard_failures(prompt, e.prompt) if self.guards else []
                if failed:
                    result.rejected.append((e.prompt, s, failed))
                    continue
                self._touch(e)
                self.stats.semantic_hits += 1
                result.kind, result.entry, result.score = "semantic", e, s
                break
        if result.rejected:
            self.stats.guard_rejections += 1
        if not result.hit:
            self.stats.misses += 1
        return result

    def store(
        self, prompt: str, response: str, ns: str = "default", temperature: float = 0.0
    ) -> Entry | None:
        if temperature > 0 and not self.cache_sampled:
            self.stats.skipped_sampled += 1
            return None
        norm = normalize(prompt)
        old = self._exact.get((ns, norm))
        if old is not None:
            self._remove(old)
        while len(self._entries) >= self.capacity:
            self._remove(next(iter(self._entries)))
            self.stats.evictions += 1
        e = Entry(self._next_id, ns, prompt, norm, self.embed(prompt), response, self.clock())
        self._next_id += 1
        self._entries[e.id] = e
        self._exact[(ns, norm)] = e.id
        self._by_ns.setdefault(ns, set()).add(e.id)
        self.stats.stores += 1
        return e

    def get_or_call(
        self,
        prompt: str,
        call: Callable[[str], str],
        ns: str = "default",
        temperature: float = 0.0,
    ) -> tuple[str, Lookup]:
        """Read-through helper: serve from cache or call the model and store."""
        if temperature > 0 and not self.cache_sampled:
            self.stats.skipped_sampled += 1
            return call(prompt), Lookup("miss")
        res = self.lookup(prompt, ns)
        if res.entry is not None:
            return res.entry.response, res
        out = call(prompt)
        self.store(prompt, out, ns, temperature)
        return out, res


# --------------------------------------------------------------- evaluation


@dataclass(frozen=True)
class Query:
    text: str
    expected: str | None  # group id, or None if nothing in the cache should match


@dataclass(frozen=True)
class Candidate:
    group: str
    score: float
    guards_ok: bool


def load_dataset(path: Path = DATASET) -> dict:
    return json.loads(Path(path).read_text())


def dataset_queries(ds: dict) -> tuple[list[tuple[str, str]], list[Query]]:
    cached = [(g["id"], g["canonical"]) for g in ds["groups"]]
    queries = [Query(p, g["id"]) for g in ds["groups"] for p in g["paraphrases"]]
    queries += [Query(p, None) for p in ds["novel"]]
    return cached, queries


def rank_candidates(
    cached: Sequence[tuple[str, str]], queries: Sequence[Query], embed: Embedder
) -> list[list[Candidate]]:
    """Score every query against every cached prompt once; thresholds are then
    applied without re-embedding."""
    cvecs = [(gid, text, embed(text)) for gid, text in cached]
    out = []
    for q in queries:
        qv = embed(q.text)
        cands = [
            Candidate(gid, cosine(qv, v), not guard_failures(q.text, text))
            for gid, text, v in cvecs
        ]
        cands.sort(key=lambda c: -c.score)
        out.append(cands)
    return out


def decide(cands: Sequence[Candidate], threshold: float, guards: bool) -> Candidate | None:
    for c in cands:
        if c.score < threshold:
            return None
        if not guards or c.guards_ok:
            return c
    return None


@dataclass(frozen=True)
class OperatingPoint:
    threshold: float
    guards: bool
    correct: int
    wrong: int  # answerable query served another intent's answer
    novel_hits: int  # unanswerable query served any cached answer
    positives: int
    novels: int

    @property
    def recall(self) -> float:
        return self.correct / self.positives if self.positives else 0.0

    @property
    def false_hits(self) -> int:
        return self.wrong + self.novel_hits

    @property
    def precision(self) -> float:
        served = self.correct + self.false_hits
        return self.correct / served if served else 1.0

    @property
    def wrong_rate(self) -> float:
        return self.wrong / self.positives if self.positives else 0.0

    @property
    def novel_hit_rate(self) -> float:
        return self.novel_hits / self.novels if self.novels else 0.0


def evaluate(
    queries: Sequence[Query], ranked: Sequence[Sequence[Candidate]], threshold: float, guards: bool
) -> OperatingPoint:
    correct = wrong = novel_hits = 0
    for q, cands in zip(queries, ranked, strict=True):
        c = decide(cands, threshold, guards)
        if c is None:
            continue
        if q.expected is None:
            novel_hits += 1
        elif c.group == q.expected:
            correct += 1
        else:
            wrong += 1
    pos = sum(1 for q in queries if q.expected is not None)
    return OperatingPoint(threshold, guards, correct, wrong, novel_hits, pos, len(queries) - pos)


def exact_baseline(cached: Sequence[tuple[str, str]], queries: Sequence[Query]) -> OperatingPoint:
    index = {normalize(t): gid for gid, t in cached}
    correct = wrong = novel = 0
    for q in queries:
        gid = index.get(normalize(q.text))
        if gid is None:
            continue
        if q.expected is None:
            novel += 1
        elif gid == q.expected:
            correct += 1
        else:
            wrong += 1
    pos = sum(1 for q in queries if q.expected is not None)
    return OperatingPoint(1.0, False, correct, wrong, novel, pos, len(queries) - pos)


THRESHOLDS = (0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)


def sweep(
    thresholds: Iterable[float] = THRESHOLDS, embed: Embedder | None = None, path: Path = DATASET
) -> tuple[OperatingPoint, list[OperatingPoint]]:
    cached, queries = dataset_queries(load_dataset(path))
    ranked = rank_candidates(cached, queries, embed or HashingEmbedder())
    points = [evaluate(queries, ranked, t, g) for t in thresholds for g in (False, True)]
    return exact_baseline(cached, queries), points


def sweep_report(path: Path = DATASET) -> str:
    base, points = sweep(path=path)
    lines = [
        f"dataset: {base.positives} answerable paraphrases, {base.novels} novel near-misses",
        "",
        "                      ---- no guards ----        ---- with guards ----",
        "threshold   recall  wrong  novel  prec.    recall  wrong  novel  prec.",
    ]

    def cols(p: OperatingPoint) -> str:
        return f"{p.recall:6.1%}  {p.wrong:5d}  {p.novel_hits:5d}  {p.precision:5.1%}"

    by_t: dict[float, dict[bool, OperatingPoint]] = {}
    for p in points:
        by_t.setdefault(p.threshold, {})[p.guards] = p
    for t, d in by_t.items():
        lines.append(f"{t:9.2f}   {cols(d[False])}    {cols(d[True])}")
    lines += ["", f"normalised exact match: {cols(base)}"]
    return "\n".join(lines)


# ---------------------------------------------------------------- economics


def saving_per_request(
    p_correct: float, p_false: float, c_llm: float, c_false: float, c_lookup: float = 0.0
) -> float:
    """Expected saving vs. no cache, per request.

    A hit (right or wrong) avoids the model call (c_llm); a wrong hit also costs
    c_false (bad answer: support ticket, churn, a retry). Every request pays the
    lookup (embedding + search). Positive = the cache pays for itself."""
    return (p_correct + p_false) * c_llm - p_false * c_false - c_lookup


def required_precision(c_llm: float, c_false: float) -> float:
    """Minimum precision for a semantic hit to be worth serving.

    A served hit saves c_llm if right and costs (c_false - c_llm) net if wrong,
    so it pays off when  prec * c_llm > (1 - prec) * (c_false - c_llm),
    i.e.  prec > 1 - c_llm / c_false  (for c_false > c_llm; else any hit pays)."""
    if c_llm <= 0:
        raise ValueError("c_llm must be > 0")
    return max(0.0, 1.0 - c_llm / c_false) if c_false > 0 else 0.0


def per_request_rates(
    p: OperatingPoint, repeat_share: float, near_miss_share: float
) -> tuple[float, float]:
    """Turn the dataset's per-query rates into per-request probabilities.

    repeat_share: traffic whose intent already has a cached answer.
    near_miss_share: traffic that is lexically close to a cached prompt but needs
    a different answer (the dataset's "novel" set measures this population).
    The remainder is assumed unrelated to anything cached, i.e. a clean miss."""
    if repeat_share < 0 or near_miss_share < 0 or repeat_share + near_miss_share > 1:
        raise ValueError("shares must be >= 0 and sum to <= 1")
    p_correct = repeat_share * p.recall
    p_false = repeat_share * p.wrong_rate + near_miss_share * p.novel_hit_rate
    return p_correct, p_false


def best_threshold(
    points: Sequence[OperatingPoint],
    cost_ratio: float,
    repeat_share: float,
    near_miss_share: float,
    lookup_ratio: float,
) -> tuple[OperatingPoint, float, float, float]:
    """Operating point maximising saving per request (c_llm = 1). Ties go to
    the higher threshold, then to guards on."""
    best = None
    for p in points:
        pc, pf = per_request_rates(p, repeat_share, near_miss_share)
        s = saving_per_request(pc, pf, 1.0, cost_ratio, lookup_ratio)
        key = (round(s, 12), p.threshold, p.guards)
        if best is None or key > best[0]:
            best = (key, p, pc, pf, s)
    if best is None:
        raise ValueError("no operating points")
    return best[1], best[2], best[3], best[4]


def economics_report(
    repeat_share: float = 0.3,
    near_miss_share: float = 0.1,
    lookup_ratio: float = 0.01,
    path: Path = DATASET,
) -> str:
    _, points = sweep(path=path)
    lines = [
        f"traffic mix: {repeat_share:.0%} repeats of a cached intent, "
        f"{near_miss_share:.0%} near-misses, rest unrelated",
        f"lookup cost {lookup_ratio:.0%} of an LLM call; saving as % of no-cache spend",
        "",
        "c_false/c_llm  needs prec.  best threshold  guards   prec.  hit/req  false/req   saving",
    ]
    for ratio in (0, 1, 3, 10, 30, 100):
        p, pc, pf, s = best_threshold(
            points, float(ratio), repeat_share, near_miss_share, lookup_ratio
        )
        need = required_precision(1.0, float(ratio))
        lines.append(
            f"{ratio:13d}  {need:11.1%}  {p.threshold:14.2f}  {'yes' if p.guards else 'no':>6}"
            f"  {pc / (pc + pf) if pc + pf else 1.0:6.1%}  {pc + pf:7.1%}  {pf:9.2%}  {s:7.1%}"
        )
    return "\n".join(lines)


# --------------------------------------------------------------- simulation


def _surface_noise(text: str, rng: random.Random) -> str:
    """What real users do to the same question: casing, punctuation, spacing."""
    t = text
    r = rng.random()
    if r < 0.3:
        t = t.lower()
    elif r < 0.4:
        t = t.upper()
    if t.endswith("?") and rng.random() < 0.5:
        t = t[:-1]
    elif not t.endswith("?") and rng.random() < 0.2:
        t += "?"
    if rng.random() < 0.2:
        t = "  " + t.replace(" ", "  ", 1)
    return t


def simulate(
    n_requests: int = 5_000,
    zipf_s: float = 1.0,
    thresholds: Sequence[float] = (0.6, 0.8),
    seed: int = 7,
    path: Path = DATASET,
) -> list[tuple[str, Stats, int]]:
    """Zipf-distributed traffic over every intent in the dataset (each novel
    prompt is its own intent). Start cold; every miss is answered and stored.
    Returns (config, stats, false_hits) per cache configuration."""
    ds = load_dataset(path)
    intents: list[tuple[str, list[str]]] = [
        (g["id"], [g["canonical"], *g["paraphrases"]]) for g in ds["groups"]
    ]
    intents += [(f"novel-{i}", [p]) for i, p in enumerate(ds["novel"])]
    rng = random.Random(seed)
    order = list(range(len(intents)))
    rng.shuffle(order)  # popularity rank independent of file order
    weights = [0.0] * len(intents)
    for rank, idx in enumerate(order, start=1):
        weights[idx] = 1.0 / rank**zipf_s
    stream = []
    for idx in rng.choices(range(len(intents)), weights=weights, k=n_requests):
        gid, variants = intents[idx]
        stream.append((gid, _surface_noise(rng.choice(variants), rng)))

    configs: dict[str, SemanticCache | None] = {
        "raw exact (string == string)": None,
        "normalised exact": SemanticCache(semantic=False),
    }
    for t in thresholds:
        configs[f"semantic t={t}, no guards"] = SemanticCache(threshold=t, guards=False)
        configs[f"semantic t={t}, guards"] = SemanticCache(threshold=t, guards=True)
    results = []
    for name, cache in configs.items():
        false_hits = 0
        if cache is None:  # baseline: dict keyed on the raw prompt
            raw: dict[str, str] = {}
            st = Stats()
            for gid, text in stream:
                if text in raw:
                    st.exact_hits += 1
                else:
                    st.misses += 1
                    raw[text] = gid
            results.append((name, st, 0))
            continue
        for gid, text in stream:
            res = cache.lookup(text)
            if res.entry is None:
                cache.store(text, gid)
            elif res.entry.response != gid:
                false_hits += 1
        results.append((name, cache.stats, false_hits))
    return results


def simulate_report(**kw) -> str:
    n = kw.get("n_requests", 5_000)
    lines = [
        f"{n:,} requests, Zipf(s={kw.get('zipf_s', 1.0)}) over intents, cold start",
        "",
        f"{'config':34} {'hit rate':>8} {'exact':>7} {'semantic':>9} {'false hits':>11}",
    ]
    for name, st, fh in simulate(**kw):
        lines.append(
            f"{name:34} {st.hit_rate:8.1%} {st.exact_hits / st.lookups:7.1%}"
            f" {st.semantic_hits / st.lookups:9.1%} {fh:6d} ({fh / st.lookups:.2%})"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sweep", help="threshold sweep on the labelled dataset")
    e = sub.add_parser("economics", help="cost-optimal threshold per false-hit cost")
    e.add_argument("--repeat-share", type=float, default=0.3)
    e.add_argument("--near-miss-share", type=float, default=0.1)
    e.add_argument("--lookup-cost", type=float, default=0.01, help="as a fraction of c_llm")
    s = sub.add_parser("simulate", help="Zipf traffic: exact vs normalised vs semantic")
    s.add_argument("--requests", type=int, default=5_000)
    s.add_argument("--zipf", type=float, default=1.0)
    s.add_argument("--thresholds", type=float, nargs="+", default=[0.6, 0.8])
    s.add_argument("--seed", type=int, default=7)
    q = sub.add_parser("query", help="look up a prompt against the dataset's cached prompts")
    q.add_argument("prompt")
    q.add_argument("--threshold", type=float, default=0.8)
    q.add_argument("--no-guards", action="store_true")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "sweep":
        print(sweep_report())
    elif args.cmd == "economics":
        print(economics_report(args.repeat_share, args.near_miss_share, args.lookup_cost))
    elif args.cmd == "simulate":
        print(
            simulate_report(
                n_requests=args.requests,
                zipf_s=args.zipf,
                thresholds=args.thresholds,
                seed=args.seed,
            )
        )
    elif args.cmd == "query":
        cache = SemanticCache(threshold=args.threshold, guards=not args.no_guards)
        for g in load_dataset()["groups"]:
            cache.store(g["canonical"], g["id"])
        res = cache.lookup(args.prompt)
        for prompt, score, failed in res.rejected:
            print(f"rejected  {score:.3f}  {prompt!r}  (guard: {', '.join(failed)})")
        if res.entry is None:
            print("MISS")
            return 1
        print(f"{res.kind.upper()} {res.score:.3f}  {res.entry.prompt!r} -> {res.entry.response}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
