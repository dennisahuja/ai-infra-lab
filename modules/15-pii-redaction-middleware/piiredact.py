#!/usr/bin/env python3
"""PII redaction middleware for an LLM gateway.

Three sinks see a request: the model vendor, your logs/traces, and the user.
This module redacts PII on the way to the first two and, for the vendor path,
restores it on the way back to the user, including over streaming responses.

Pieces:
- Validated detectors: bounded regexes plus checksums/structure rules
  (Luhn, Verhoeff for Aadhaar, ISO 13616 mod-97 for IBAN, SSA rules for SSNs,
  PAN entity codes, NANP digits, IPv4 octets).
- Overlap resolution: one span per region, leftmost then longest.
- Per-sink actions: ``placeholder`` (reversible, request-scoped ``[EMAIL_1]``),
  ``hash`` (keyed HMAC, joinable across logs), ``mask`` and ``allow``.
- ``StreamTransformer``: applies a transform to a chunked stream so that the
  output equals the batch transform of the full text for every chunking,
  with a holdback that is provably sufficient and usually only one word long.

Run ``python piiredact.py demo | eval | stream`` for the experiments.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import os
import random
import re
import string
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

# --------------------------------------------------------------------------- validators


def digits_of(value: str) -> str:
    return "".join(ch for ch in value if ch.isdigit())


def luhn_ok(value: str) -> bool:
    ds = digits_of(value)
    if not ds:
        return False
    total = 0
    for i, ch in enumerate(reversed(ds)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def luhn_check_digit(partial: str) -> str:
    return next(c for c in string.digits if luhn_ok(partial + c))


# Verhoeff (dihedral group D5) tables. UIDAI uses Verhoeff for the last Aadhaar digit.
_VD = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VP = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)
_VINV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)


def verhoeff_ok(value: str) -> bool:
    ds = digits_of(value)
    c = 0
    for i, ch in enumerate(reversed(ds)):
        c = _VD[c][_VP[i % 8][int(ch)]]
    return bool(ds) and c == 0


def verhoeff_check_digit(partial: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(partial)):
        c = _VD[c][_VP[(i + 1) % 8][int(ch)]]
    return str(_VINV[c])


def _iban_int(s: str) -> int:
    return int("".join(str(int(ch, 36)) for ch in s))


def iban_ok(value: str) -> bool:
    s = value.replace(" ", "").upper()
    if not 15 <= len(s) <= 34 or not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]+", s):
        return False
    return _iban_int(s[4:] + s[:4]) % 97 == 1


def iban_check_digits(country: str, bban: str) -> str:
    return f"{98 - _iban_int(bban + country + '00') % 97:02d}"


def ssn_ok(value: str) -> bool:
    area, group, serial = value.split("-")
    return area not in ("000", "666") and area[0] != "9" and group != "00" and serial != "0000"


PAN_ENTITY_CODES = "PCHFATBLJG"  # 4th character: person, company, HUF, firm, AOP, trust, ...


def pan_ok(value: str) -> bool:
    return value[3] in PAN_ENTITY_CODES


def aadhaar_ok(value: str) -> bool:
    ds = digits_of(value)
    return ds[0] not in "01" and verhoeff_ok(ds)


def card_ok(value: str) -> bool:
    ds = digits_of(value)
    return len(set(ds)) > 1 and luhn_ok(ds)


def ipv4_ok(value: str) -> bool:
    octets = value.split(".")
    return all(int(o) <= 255 and (o == "0" or not o.startswith("0")) for o in octets)


def nanp_ok(value: str) -> bool:
    ds = digits_of(value)
    if len(ds) == 11:
        ds = ds[1:]
    return ds[0] in "23456789" and ds[3] in "23456789"


# --------------------------------------------------------------------------- detectors


@dataclass
class Detector:
    """A bounded regex for one PII shape.

    ``max_len`` must be >= the longest string the pattern can consume, and
    ``run_class`` must contain every character it can consume. The streaming
    holdback relies on both; ``test_piiredact.py`` checks them against the
    compiled regex.
    """

    name: str
    kind: str
    pattern: str
    run_class: str
    max_len: int
    validator: Callable[[str], bool] | None = None
    regex: re.Pattern[str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # Zero-width lookahead: a candidate at *every* start position, so results do
        # not depend on where scanning began (needed for stream == batch).
        self.regex = re.compile(f"(?=(?P<m>{self.pattern}))")


DETECTORS: tuple[Detector, ...] = (
    Detector(
        "email",
        "EMAIL",
        r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9](?:[A-Za-z0-9._%+-]{0,38}[A-Za-z0-9])?@"
        r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,28}[A-Za-z0-9])?\.){1,3}[A-Za-z]{2,12}"
        r"(?![A-Za-z0-9-])",
        r"[A-Za-z0-9._%+@-]",
        146,
    ),
    Detector(
        "card",
        "CREDIT_CARD",
        r"(?<!\w)\d(?:[ -]?\d){12,18}(?!\w)",
        r"[\d -]",
        37,
        card_ok,
    ),
    Detector(
        "aadhaar",
        "AADHAAR",
        r"(?<![\w-])(?<!\d )[2-9]\d{3}(?P<sep> ?)\d{4}(?P=sep)\d{4}(?![\w-])(?! \d)",
        r"[\d ]",
        14,
        aadhaar_ok,
    ),
    Detector(
        "pan",
        "PAN",
        r"(?<![A-Za-z0-9])[A-Z]{5}\d{4}[A-Z](?![A-Za-z0-9])",
        r"[A-Z0-9]",
        10,
        pan_ok,
    ),
    Detector(
        "iban",
        "IBAN",
        r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?"
        r"(?![A-Za-z0-9])",
        r"[A-Z0-9 ]",
        44,
        iban_ok,
    ),
    Detector(
        "ssn",
        "US_SSN",
        r"(?<![\w-])\d{3}-\d{2}-\d{4}(?![\w-])",
        r"[\d-]",
        11,
        ssn_ok,
    ),
    Detector(
        "phone_in",
        "PHONE",
        r"(?<![\w+])(?:\+91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}(?!\w)",
        r"[\d +-]",
        15,
    ),
    Detector(
        "phone_nanp",
        "PHONE",
        r"(?<![\w+])(?:\+1[ .-]?)?(?:\(\d{3}\) ?|\d{3}[ .-])\d{3}[ .-]\d{4}(?!\w)",
        r"[\d +().-]",
        17,
        nanp_ok,
    ),
    Detector(
        "phone_intl",
        "PHONE",
        r"(?<![\w+])\+[2-9]\d{0,2}(?:[ -]?\d){7,12}(?!\w)",
        r"[\d +-]",
        28,
    ),
    Detector(
        "ipv4",
        "IP_ADDRESS",
        r"(?<![\w.])\d{1,3}(?:\.\d{1,3}){3}(?!\w|\.\d)",
        r"[\d.]",
        15,
        ipv4_ok,
    ),
    Detector(
        "secret",
        "SECRET",
        r"(?<![A-Za-z0-9_-])(?:(?:AKIA|ASIA)[A-Z0-9]{16}|ghp_[A-Za-z0-9]{36}"
        r"|sk-(?:proj-)?[A-Za-z0-9_-]{20,80})(?![A-Za-z0-9_-])",
        r"[A-Za-z0-9_-]",
        88,
    ),
)

KINDS = tuple(dict.fromkeys(d.kind for d in DETECTORS))


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    kind: str
    text: str

    def shifted(self, by: int) -> Span:
        return Span(self.start + by, self.end + by, self.kind, self.text)


def resolve(cands: Iterable[Span], start: int = 0) -> list[Span]:
    """Greedy non-overlapping selection: leftmost first, then longest."""
    chosen: list[Span] = []
    last_end = start
    for sp in sorted(cands, key=lambda s: (s.start, s.start - s.end, s.kind)):
        if sp.start >= last_end:
            chosen.append(sp)
            last_end = sp.end
    return chosen


def find_spans(
    text: str,
    detectors: Sequence[Detector] = DETECTORS,
    start: int = 0,
    stop: int | None = None,
    validate: bool = True,
) -> list[Span]:
    """Resolved PII spans that start in [start, stop). Lookarounds see the whole string."""
    stop = len(text) if stop is None else stop
    cands = []
    for det in detectors:
        for m in det.regex.finditer(text, start):
            s = m.start("m")
            if s >= stop:
                break
            value = m.group("m")
            if validate and det.validator is not None and not det.validator(value):
                continue
            cands.append(Span(s, m.end("m"), det.kind, value))
    return resolve(cands, start)


# --------------------------------------------------------------------------- actions

ACTIONS = ("placeholder", "hash", "mask", "allow")


def normalize(kind: str, value: str) -> str:
    if kind in ("CREDIT_CARD", "AADHAAR", "US_SSN", "PHONE"):
        return digits_of(value)
    if kind == "EMAIL":
        return value.lower()
    if kind in ("IBAN", "PAN"):
        return value.replace(" ", "").upper()
    return value


class Vault:
    """Request-scoped, reversible mapping between PII values and placeholders.

    It lives only for one request and is never logged. The same value gets the
    same placeholder within a request, so the model can still reason about
    "the same card twice".
    """

    def __init__(self) -> None:
        self.by_key: dict[tuple[str, str], str] = {}
        self.by_token: dict[str, str] = {}
        self.counts: dict[str, int] = {}

    def token_for(self, kind: str, value: str) -> str:
        key = (kind, normalize(kind, value))
        tok = self.by_key.get(key)
        if tok is None:
            self.counts[kind] = self.counts.get(kind, 0) + 1
            tok = f"[{kind}_{self.counts[kind]}]"
            self.by_key[key] = tok
            self.by_token[tok] = value
        return tok


class Transform(Protocol):
    max_len: int
    lookahead: int
    run_classes: tuple[str, ...]

    def spans(self, text: str, start: int = 0, stop: int | None = None) -> list[Span]: ...

    def render(self, span: Span) -> str: ...


def apply(t: Transform, text: str) -> str:
    out, pos = [], 0
    for sp in t.spans(text):
        out.append(text[pos : sp.start])
        out.append(t.render(sp))
        pos = sp.end
    out.append(text[pos:])
    return "".join(out)


@dataclass
class Redactor:
    """Detect and rewrite PII according to a per-kind policy for one sink."""

    policy: dict[str, str] = field(default_factory=dict)
    default: str = "mask"
    vault: Vault = field(default_factory=Vault)
    hmac_key: bytes | None = None
    detectors: tuple[Detector, ...] = DETECTORS
    validate: bool = True
    lookahead: int = 2  # longest lookahead in DETECTORS: Aadhaar's (?! \d)

    def __post_init__(self) -> None:
        for action in (*self.policy.values(), self.default):
            if action not in ACTIONS:
                raise ValueError(f"unknown action {action!r}; expected one of {ACTIONS}")
        self.max_len = max(d.max_len for d in self.detectors)
        self.run_classes = tuple(dict.fromkeys(d.run_class for d in self.detectors))

    def spans(self, text: str, start: int = 0, stop: int | None = None) -> list[Span]:
        return find_spans(text, self.detectors, start, stop, self.validate)

    def render(self, span: Span) -> str:
        action = self.policy.get(span.kind, self.default)
        if action == "allow":
            return span.text
        if action == "placeholder":
            return self.vault.token_for(span.kind, span.text)
        if action == "hash":
            if not self.hmac_key:
                raise ValueError(
                    "hash action needs an HMAC key (unkeyed hashes of phone "
                    "numbers or cards are trivially brute-forced)"
                )
            msg = f"{span.kind}:{normalize(span.kind, span.text)}".encode()
            digest = hmac.new(self.hmac_key, msg, hashlib.sha256).hexdigest()[:12]
            return f"<{span.kind}:{digest}>"
        return f"[{span.kind}]"

    def redact(self, text: str) -> str:
        return apply(self, text)


PLACEHOLDER_RE = r"\[[A-Z]{2,8}(?:_[A-Z]{2,8}){0,2}_\d{1,4}\]"


@dataclass
class Rehydrator:
    """Restore request-scoped placeholders in the vendor's response for the user.

    Unknown placeholders (the model inventing ``[EMAIL_7]``) are left as-is.
    """

    vault: Vault
    max_len: int = 33
    lookahead: int = 1
    run_classes: tuple[str, ...] = (r"[\[\]A-Z0-9_]",)
    _regex: re.Pattern[str] = field(
        default=re.compile(f"(?=(?P<m>{PLACEHOLDER_RE}))"), init=False, repr=False
    )

    def spans(self, text: str, start: int = 0, stop: int | None = None) -> list[Span]:
        stop = len(text) if stop is None else stop
        cands = []
        for m in self._regex.finditer(text, start):
            if m.start("m") >= stop:
                break
            if m.group("m") in self.vault.by_token:
                cands.append(Span(m.start("m"), m.end("m"), "PLACEHOLDER", m.group("m")))
        return resolve(cands, start)

    def render(self, span: Span) -> str:
        return self.vault.by_token[span.text]


# --------------------------------------------------------------------------- streaming


class StreamTransformer:
    """Apply a Transform to a chunked stream; output == apply(t, "".join(chunks)).

    Each feed emits text up to a *safe cut*: every span that starts before the
    cut is fully decided by the text already received. Two safe cuts:

    - fixed:  n - (max_len + lookahead). Any match starting earlier ends, with
      its lookahead, inside the buffer.
    - run:    for each detector, the start of the longest buffer suffix made only
      of characters the detector can consume. A match starting before it must
      stop at the non-consumable character just before it.

    The max of two safe cuts is safe, so ``mode="run"`` uses max(fixed, min(run)).
    A chosen span that straddles the cut is complete (it ends inside the buffer),
    so the cut moves to its end. Left context is kept for lookbehinds.
    """

    CTX = 8

    def __init__(self, t: Transform, mode: str = "run") -> None:
        if mode not in ("run", "fixed"):
            raise ValueError("mode must be 'run' or 'fixed'")
        self.t = t
        self.mode = mode
        self.hold = t.max_len + t.lookahead
        self._class_res = [re.compile(c) for c in t.run_classes]
        self.ctx = ""
        self.buf = ""
        self.offset = 0  # global index of buf[0]
        self.committed: list[Span] = []  # spans in global input coordinates
        self.closed = False

    @property
    def pending(self) -> int:
        return len(self.buf)

    def _run_start(self, text: str, char_re: re.Pattern[str]) -> int:
        i = len(text)
        while i > 0 and char_re.match(text, i - 1):
            i -= 1
        return i

    def feed(self, chunk: str) -> str:
        if self.closed:
            raise RuntimeError("stream already closed")
        self.buf += chunk
        return self._drain(final=False)

    def close(self) -> str:
        out = self._drain(final=True)
        self.closed = True
        return out

    def _drain(self, final: bool) -> str:
        text = self.ctx + self.buf
        base, n = len(self.ctx), len(text)
        if final:
            cut = n
        else:
            cut = n - self.hold
            if self.mode == "run":
                cut = max(cut, min(self._run_start(text, r) for r in self._class_res))
        if cut <= base:
            return ""
        spans = self.t.spans(text, base, cut)
        if spans and spans[-1].end > cut:
            cut = spans[-1].end
        out, pos = [], base
        for sp in spans:
            out.append(text[pos : sp.start])
            out.append(self.t.render(sp))
            pos = sp.end
            self.committed.append(sp.shifted(self.offset - base))
        out.append(text[pos:cut])
        self.offset += cut - base
        self.ctx = text[max(0, cut - self.CTX) : cut]
        self.buf = text[cut:]
        return "".join(out)


def stream_apply(t: Transform, chunks: Iterable[str], mode: str = "run") -> str:
    st = StreamTransformer(t, mode)
    out = [st.feed(c) for c in chunks]
    out.append(st.close())
    return "".join(out)


def naive_apply(t: Transform, chunks: Iterable[str]) -> str:
    """What most middleware does: transform each SSE delta on its own."""
    return "".join(apply(t, c) for c in chunks)


# --------------------------------------------------------------------------- gateway glue


@dataclass
class RequestScope:
    """One request through the gateway: vendor, log and user views of the same text."""

    log_key: bytes
    vendor_policy: dict[str, str] = field(default_factory=dict)
    vault: Vault = field(default_factory=Vault)

    def __post_init__(self) -> None:
        self.vendor = Redactor(self.vendor_policy, default="placeholder", vault=self.vault)
        self.log = Redactor({}, default="hash", hmac_key=self.log_key)

    def to_vendor(self, text: str) -> str:
        return self.vendor.redact(text)

    def to_log(self, text: str) -> str:
        return self.log.redact(text)

    def response_streams(self) -> tuple[StreamTransformer, StreamTransformer]:
        """(user stream that restores placeholders, log stream that hashes raw PII)."""
        return (
            StreamTransformer(Rehydrator(self.vault)),
            StreamTransformer(Redactor({}, default="hash", hmac_key=self.log_key)),
        )


# --------------------------------------------------------------------------- synthetic data

_FIRST = ["dennis", "priya", "arjun", "meera", "john", "sara", "wei", "fatima", "li", "omar"]
_LAST = ["ahuja", "sharma", "iyer", "nair", "smith", "garcia", "chen", "khan", "patel", "das"]
_DOMAINS = ["example.com", "mail.example.org", "corp.example.co.in", "example.net"]


def _digits(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(string.digits) for _ in range(n))


def _group(s: str, sizes: Sequence[int], sep: str) -> str:
    out, i = [], 0
    for k in sizes:
        out.append(s[i : i + k])
        i += k
    if i < len(s):
        out.append(s[i:])
    return sep.join(p for p in out if p)


def gen_email(rng: random.Random) -> str:
    f, last, d = rng.choice(_FIRST), rng.choice(_LAST), rng.choice(_DOMAINS)
    return rng.choice([f"{f}.{last}@{d}", f"{f}{rng.randint(1, 99)}@{d}", f"{f[0]}{last}+bill@{d}"])


def gen_card(rng: random.Random) -> str:
    prefix, n = rng.choice([("4", 16), (str(rng.randint(51, 55)), 16), (rng.choice("47"), 0)])
    if n == 0:  # Amex: 34/37, 15 digits, grouped 4-6-5
        body = "3" + prefix + _digits(rng, 12)
        num = body + luhn_check_digit(body)
        return rng.choice([num, _group(num, (4, 6, 5), " ")])
    body = prefix + _digits(rng, n - len(prefix) - 1)
    num = body + luhn_check_digit(body)
    return rng.choice([num, _group(num, (4, 4, 4, 4), " "), _group(num, (4, 4, 4, 4), "-")])


def gen_aadhaar(rng: random.Random) -> str:
    body = str(rng.randint(2, 9)) + _digits(rng, 10)
    num = body + verhoeff_check_digit(body)
    return rng.choice([num, _group(num, (4, 4, 4), " ")])


def gen_pan(rng: random.Random) -> str:
    up = string.ascii_uppercase
    return (
        "".join(rng.choice(up) for _ in range(3))
        + rng.choice(PAN_ENTITY_CODES)
        + rng.choice(up)
        + _digits(rng, 4)
        + rng.choice(up)
    )


def gen_iban(rng: random.Random, valid: bool = True) -> str:
    if rng.random() < 0.5:
        country, bban = "DE", _digits(rng, 18)
    else:
        country, bban = "GB", "".join(rng.choice("ABCDLMNW") for _ in range(4)) + _digits(rng, 14)
    check = iban_check_digits(country, bban)
    if not valid:
        check = f"{(int(check) + rng.randint(1, 96)) % 97 + 2:02d}"
        while iban_ok(country + check + bban):
            check = f"{(int(check) + 1) % 98 + 2:02d}"
    iban = country + check + bban
    return rng.choice([iban, _group(iban, (4,) * 8, " ")])


def gen_ssn(rng: random.Random) -> str:
    area = rng.choice([a for a in range(1, 900) if a != 666])
    return f"{area:03d}-{rng.randint(1, 99):02d}-{rng.randint(1, 9999):04d}"


def gen_phone(rng: random.Random) -> str:
    m = str(rng.randint(6, 9)) + _digits(rng, 9)
    us = f"{rng.randint(2, 9)}{_digits(rng, 2)}", f"{rng.randint(2, 9)}{_digits(rng, 2)}"
    tail = _digits(rng, 4)
    return rng.choice(
        [
            f"+91 {m[:5]} {m[5:]}",
            f"+91-{m}",
            f"0{m}",
            m,
            f"{m[:5]} {m[5:]}",
            f"({us[0]}) {us[1]}-{tail}",
            f"{us[0]}-{us[1]}-{tail}",
            f"+1 {us[0]} {us[1]} {tail}",
            f"+44 20 {_digits(rng, 4)} {_digits(rng, 4)}",
        ]
    )


def gen_ip(rng: random.Random) -> str:
    return ".".join(str(x) for x in (rng.randint(11, 223), *(rng.randint(0, 255) for _ in "123")))


def gen_secret(rng: random.Random) -> str:
    an = string.ascii_letters + string.digits
    return rng.choice(
        [
            "AKIA" + "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(16)),
            "ghp_" + "".join(rng.choice(an) for _ in range(36)),
            "sk-proj-" + "".join(rng.choice(an) for _ in range(48)),
        ]
    )


GENERATORS: dict[str, Callable[[random.Random], str]] = {
    "EMAIL": gen_email,
    "CREDIT_CARD": gen_card,
    "AADHAAR": gen_aadhaar,
    "PAN": gen_pan,
    "IBAN": gen_iban,
    "US_SSN": gen_ssn,
    "PHONE": gen_phone,
    "IP_ADDRESS": gen_ip,
    "SECRET": gen_secret,
}

_LEADS = {
    "EMAIL": "Send the invoice to ",
    "CREDIT_CARD": "Charge card ",
    "AADHAAR": "My Aadhaar is ",
    "PAN": "PAN on file: ",
    "IBAN": "Refund to IBAN ",
    "US_SSN": "SSN ",
    "PHONE": "Call me on ",
    "IP_ADDRESS": "Login came from ",
    "SECRET": "Here is my key ",
}


def _isbn13(rng: random.Random) -> str:
    body = "978" + _digits(rng, 9)
    s = sum(int(c) * (1 if i % 2 == 0 else 3) for i, c in enumerate(body))
    num = body + str((10 - s % 10) % 10)
    return f"{num[:3]}-{num[3]}-{num[4:7]}-{num[7:12]}-{num[12]}"


def _hex(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("0123456789abcdef") for _ in range(n))


def _bad_pan(rng: random.Random) -> str:
    up = string.ascii_uppercase
    not_entity = [c for c in up if c not in PAN_ENTITY_CODES]
    return (
        "".join(rng.choice(up) for _ in range(3))
        + rng.choice(not_entity)
        + rng.choice(up)
        + _digits(rng, 4)
        + rng.choice(up)
    )


HARD_NEGATIVES: dict[str, Callable[[random.Random], str]] = {
    "order id (16 digits)": lambda r: f"Order #{_digits(r, 16)} shipped.",
    "invoice no (12 digits)": lambda r: f"Invoice {r.randint(2, 9)}{_digits(r, 11)} is due.",
    "epoch ms timestamp": lambda r: f"ts={r.randint(1_700_000_000_000, 1_899_999_999_999)}",
    "ISBN-13": lambda r: f"See ISBN {_isbn13(r)} for details.",
    "SKU shaped like PAN": lambda r: f"SKU {_bad_pan(r)} restocked.",
    "IBAN, bad check digits": lambda r: f"Ref {gen_iban(r, valid=False)}.",
    "SSN-shaped, never issued": lambda r: (
        f"Case {r.choice(['000', '666', str(r.randint(900, 999))])}-"
        f"{r.randint(10, 99)}-{r.randint(1000, 9999)}"
    ),
    "version, octet > 255": lambda r: (
        f"build {r.randint(1, 20)}.{r.randint(256, 999)}.0.{r.randint(1, 9)}"
    ),
    "version, valid octets": lambda r: (
        f"release {r.randint(1, 20)}.{r.randint(0, 30)}.{r.randint(0, 9)}.{r.randint(1, 99)}"
    ),
    "courier AWB (10 digits)": lambda r: f"AWB {r.randint(6, 9)}{_digits(r, 9)} in transit.",
    "UUID / git SHA": lambda r: r.choice(
        [f"{_hex(r, 8)}-{_hex(r, 4)}-{_hex(r, 4)}-{_hex(r, 4)}-{_hex(r, 12)}", _hex(r, 40)]
    ),
    "date / amount": lambda r: (
        f"On 2026-{r.randint(1, 12):02d}-{r.randint(1, 28):02d} "
        f"we paid INR 1,24,{r.randint(100, 999)}."
    ),
}


def _hard_positive(rng: random.Random) -> tuple[str, str]:
    """Real PII in shapes the detectors do not cover (counted as misses)."""
    if rng.random() < 0.5:
        return "EMAIL", f"{rng.choice(_FIRST)} at example dot com"
    body = "4" + _digits(rng, 14)
    num = body + luhn_check_digit(body)
    return "CREDIT_CARD", f"{num[:8]}\n{num[8:]}"


@dataclass
class Doc:
    text: str
    gold: list[Span]
    negatives: list[tuple[str, int, int]]  # (category, start, end)


UNSUPPORTED = "(unsupported shape)"


def make_corpus(n: int, seed: int = 15, hard_positive_rate: float = 0.04) -> list[Doc]:
    """Labelled docs. Hard positives get gold kind ``UNSUPPORTED`` + real kind in text."""
    rng = random.Random(seed)
    docs = []
    for _ in range(n):
        text, gold, negs = "", [], []
        for _ in range(rng.randint(2, 4)):
            if text:
                text += " "
            if rng.random() < 0.5:
                label = None
                if rng.random() < hard_positive_rate:
                    kind, value = _hard_positive(rng)
                    label = UNSUPPORTED
                else:
                    kind = rng.choice(KINDS)
                    value = GENERATORS[kind](rng)
                text += _LEADS[kind]
                gold.append(Span(len(text), len(text) + len(value), label or kind, value))
                text += value + "."
            else:
                cat = rng.choice(list(HARD_NEGATIVES))
                value = HARD_NEGATIVES[cat](rng)
                negs.append((cat, len(text), len(text) + len(value)))
                text += value
        docs.append(Doc(text, gold, negs))
    return docs


def _overlaps(a: Span, s: int, e: int) -> bool:
    return a.start < e and s < a.end


def evaluate(docs: Sequence[Doc], validate: bool) -> dict:
    per = {k: {"tp": 0, "fp": 0, "fn": 0} for k in (*KINDS, UNSUPPORTED)}
    neg_hit = {c: [0, 0] for c in HARD_NEGATIVES}
    for d in docs:
        pred = find_spans(d.text, validate=validate)
        matched = set()
        for g in d.gold:
            hit = next(
                (
                    i
                    for i, p in enumerate(pred)
                    if g.kind in (p.kind, UNSUPPORTED) and _overlaps(p, g.start, g.end)
                ),
                None,
            )
            if hit is None:
                per[g.kind]["fn"] += 1
            else:
                per[g.kind]["tp"] += 1
                matched.add(hit)
        for i, p in enumerate(pred):
            if i not in matched:
                per[p.kind]["fp"] += 1
        for cat, s, e in d.negatives:
            neg_hit[cat][1] += 1
            neg_hit[cat][0] += any(_overlaps(p, s, e) for p in pred)
    return {"per_kind": per, "negatives": neg_hit}


def _pr(c: dict) -> tuple[float, float]:
    p = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 1.0
    r = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 1.0
    return p, r


def _totals(per: dict) -> dict:
    rows = [c for k, c in per.items() if k != UNSUPPORTED]
    return {k: sum(c[k] for c in rows) for k in ("tp", "fp", "fn")}


# --------------------------------------------------------------------------- stream experiment

_REPLY_BITS = [
    "Sure, I have updated your profile.",
    "Here is a summary of the account.",
    "Let me know if anything else looks wrong.",
    "The refund should arrive in three to five working days.",
    "I could not find any open tickets.",
]


def make_replies(n: int, seed: int = 29) -> list[tuple[str, list[Span]]]:
    """Model replies that echo PII back (supported shapes only)."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        text, gold = "", []
        for _ in range(rng.randint(2, 4)):
            if text:
                text += " "
            if rng.random() < 0.6:
                kind = rng.choice(KINDS)
                value = GENERATORS[kind](rng)
                text += f"For reference, your {kind.lower().replace('_', ' ')} is "
                gold.append(Span(len(text), len(text) + len(value), kind, value))
                text += value + "."
            else:
                text += rng.choice(_REPLY_BITS)
        out.append((text, gold))
    return out


def chunk_text(text: str, rng: random.Random, lo: int = 1, hi: int = 6) -> list[str]:
    """Split like SSE deltas: 1-6 characters (BPE tokenizers emit 1-3 digit pieces)."""
    out, i = [], 0
    while i < len(text):
        k = rng.randint(lo, hi)
        out.append(text[i : i + k])
        i += k
    return out


def _leaked(gold: Sequence[Span], covered: Sequence[Span]) -> int:
    """Gold entities with at least one character emitted outside a redaction."""
    n = 0
    for g in gold:
        cov = [False] * (g.end - g.start)
        for c in covered:
            for i in range(max(c.start, g.start), min(c.end, g.end)):
                cov[i - g.start] = True
        n += not all(cov)
    return n


def _pct(xs: Sequence[int], q: float) -> int:
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))]


def run_stream_experiment(n: int = 1000, seed: int = 29) -> dict:
    rng = random.Random(seed + 1)
    replies = make_replies(n, seed)
    res = {
        "replies": n,
        "entities": sum(len(g) for _, g in replies),
        "chunks": 0,
        "naive_leaked": 0,
        "naive_replies_leaking": 0,
        "naive_leaked_coarse": 0,
        "batch_leaked": 0,
        "mismatch": {"run": 0, "fixed": 0},
        "delays": {"run": [], "fixed": []},
        "max_pending": {"run": 0, "fixed": 0},
        "rehydrate": {"placeholders": 0, "naive_broken": 0, "stream_mismatch": 0},
    }
    mask = Redactor()
    for text, gold in replies:
        chunks = chunk_text(text, rng)
        res["chunks"] += len(chunks)
        # naive: per-chunk spans, shifted into global coordinates
        covered, off = [], 0
        for c in chunks:
            covered += [s.shifted(off) for s in find_spans(c)]
            off += len(c)
        k = _leaked(gold, covered)
        res["naive_leaked"] += k
        res["naive_replies_leaking"] += k > 0
        # coalesced deltas (a proxy or provider that batches tokens): 8-32 chars
        covered, off = [], 0
        for c in chunk_text(text, rng, 8, 32):
            covered += [s.shifted(off) for s in find_spans(c)]
            off += len(c)
        res["naive_leaked_coarse"] += _leaked(gold, covered)
        batch = mask.redact(text)
        res["batch_leaked"] += _leaked(gold, find_spans(text))
        for mode in ("run", "fixed"):
            st = StreamTransformer(Redactor(), mode)
            outs, emitted_at, arrived, pos = [], [], [], 0
            for step, c in enumerate(chunks):
                arrived += [step] * len(c)
                outs.append(st.feed(c))
                emitted_at += [step] * (st.offset - pos)
                pos = st.offset
                res["max_pending"][mode] = max(res["max_pending"][mode], st.pending)
            outs.append(st.close())
            emitted_at += [len(chunks) - 1] * (st.offset - pos)
            res["mismatch"][mode] += "".join(outs) != batch
            res["delays"][mode] += [e - a for e, a in zip(emitted_at, arrived, strict=True)]
        # vendor round trip: placeholders in the reply, restored for the user
        vault = Vault()
        vendor_text = Redactor(default="placeholder", vault=vault).redact(text)
        rh = Rehydrator(vault)
        vchunks = chunk_text(vendor_text, rng)
        want = apply(rh, vendor_text)
        res["rehydrate"]["placeholders"] += len(rh.spans(vendor_text))
        res["rehydrate"]["naive_broken"] += len(rh.spans(naive_apply(rh, vchunks)))
        res["rehydrate"]["stream_mismatch"] += stream_apply(rh, vchunks) != want
    return res


# --------------------------------------------------------------------------- CLI

DEMO_PROMPT = (
    "Hi, I'm Priya. My card 4111 1111 1111 1111 was charged twice. Refund to "
    "IBAN GB82 WEST 1234 5698 7654 32 and mail priya.sharma@example.com, or call "
    "+91 98765 43210. Order #4024007198643712 (not a card)."
)


def cmd_demo(_: argparse.Namespace) -> int:
    scope = RequestScope(log_key=b"demo-key-rotate-me")
    print("user prompt:\n  " + DEMO_PROMPT)
    vendor = scope.to_vendor(DEMO_PROMPT)
    print("\nto vendor (placeholders, vault stays in the gateway):\n  " + vendor)
    print(
        "\nto logs (keyed HMAC, joinable across requests, not reversible):\n  "
        + scope.to_log(DEMO_PROMPT)
    )
    reply = (
        "I've opened a refund to [IBAN_1] for the duplicate charge on [CREDIT_CARD_1]. "
        "A confirmation goes to [EMAIL_1]."
    )
    chunks = chunk_text(reply, random.Random(7), 2, 5)
    print("\nvendor streams (|-separated deltas):\n  " + "|".join(chunks))
    rh = Rehydrator(scope.vault)
    print("\nuser sees, naive per-delta rehydration:\n  " + naive_apply(rh, chunks))
    user, _ = scope.response_streams()
    print("\nuser sees, StreamTransformer:\n  " + "".join([*map(user.feed, chunks), user.close()]))
    leak = "Your card 4111 1111 1111 1111 is now blocked."
    lchunks = ["Your card 4111", " 1111 11", "11 1111 is", " now blocked."]
    print("\nlog path, model echoes the card across deltas: " + "|".join(lchunks))
    print("  naive per-delta mask: " + naive_apply(Redactor(), lchunks))
    print("  StreamTransformer:    " + stream_apply(Redactor(), lchunks))
    assert stream_apply(Redactor(), lchunks) == Redactor().redact(leak)
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    docs = make_corpus(args.docs, args.seed)
    naive, valid = evaluate(docs, validate=False), evaluate(docs, validate=True)
    gold = sum(len(d.gold) for d in docs)
    negs = sum(len(d.negatives) for d in docs)
    print(
        f"corpus: {len(docs)} docs, {gold} PII entities, {negs} hard negatives (seed {args.seed})"
    )
    print("\nper kind            naive regex          validated")
    print("                    prec    rec   FP     prec    rec   FP")
    for k in KINDS:
        a, b = naive["per_kind"][k], valid["per_kind"][k]
        (pa, ra), (pb, rb) = _pr(a), _pr(b)
        print(f"  {k:<16} {pa:6.1%} {ra:6.1%} {a['fp']:4d}   {pb:6.1%} {rb:6.1%} {b['fp']:4d}")
    ta, tb = _totals(naive["per_kind"]), _totals(valid["per_kind"])
    (pa, ra), (pb, rb) = _pr(ta), _pr(tb)
    print(f"  {'ALL':<16} {pa:6.1%} {ra:6.1%} {ta['fp']:4d}   {pb:6.1%} {rb:6.1%} {tb['fp']:4d}")
    u = valid["per_kind"][UNSUPPORTED]
    print(
        f"  unsupported shapes (spelled-out email, card split by a newline): "
        f"{u['tp']}/{u['tp'] + u['fn']} caught"
    )
    print("\nhard negatives flagged as PII   naive   validated")
    for cat in HARD_NEGATIVES:
        (ha, n), (hb, _) = naive["negatives"][cat], valid["negatives"][cat]
        print(f"  {cat:<28} {ha / n:7.1%} {hb / n:9.1%}   (n={n})")
    return 0


def cmd_stream(args: argparse.Namespace) -> int:
    r = run_stream_experiment(args.replies, args.seed)
    n_ent = r["entities"]
    print(f"{r['replies']} replies, {n_ent} PII entities, {r['chunks']} deltas of 1-6 chars")
    print("\nleaks to the log sink (entity has >=1 raw char emitted):")
    print(f"  batch redaction of the full text  {r['batch_leaked']:5d}")
    print(
        f"  naive per-delta redaction         {r['naive_leaked']:5d}  "
        f"({r['naive_leaked'] / n_ent:.1%} of entities, "
        f"{r['naive_replies_leaking'] / r['replies']:.1%} of replies)"
    )
    print(
        f"  naive, coalesced 8-32 char deltas {r['naive_leaked_coarse']:5d}  "
        f"({r['naive_leaked_coarse'] / n_ent:.1%} of entities)"
    )
    for mode in ("run", "fixed"):
        print(
            f"  StreamTransformer mode={mode:<6}     "
            f"output != batch in {r['mismatch'][mode]} replies"
        )
    print("\nholdback cost (delay in deltas between a char arriving and leaving):")
    for mode in ("run", "fixed"):
        d = r["delays"][mode]
        delayed = sum(x > 0 for x in d) / len(d)
        print(
            f"  mode={mode:<6} p50 {_pct(d, 0.5):3d}  p90 {_pct(d, 0.9):3d}  p99 {_pct(d, 0.99):3d}"
            f"  max {max(d):3d}  chars delayed {delayed:6.1%}"
            f"  max buffered {r['max_pending'][mode]}"
        )
    rh = r["rehydrate"]
    print("\nvendor round trip (placeholders restored for the user):")
    print(
        f"  placeholders {rh['placeholders']}, left broken by naive per-delta rehydration "
        f"{rh['naive_broken']} ({rh['naive_broken'] / rh['placeholders']:.1%}), "
        f"stream mismatches {rh['stream_mismatch']}"
    )
    return 0


def cmd_redact(args: argparse.Namespace) -> int:
    key = os.environ.get("PII_HMAC_KEY", "").encode() or None
    if args.action == "hash" and not key:
        print("set PII_HMAC_KEY for --action hash", file=sys.stderr)
        return 2
    st = StreamTransformer(Redactor(default=args.action, hmac_key=key))
    while block := sys.stdin.read(4096):
        sys.stdout.write(st.feed(block))
    sys.stdout.write(st.close())
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="one request through vendor, log and user paths")
    e = sub.add_parser("eval", help="naive vs validated detectors on a labelled corpus")
    e.add_argument("--docs", type=int, default=3000)
    e.add_argument("--seed", type=int, default=15)
    s = sub.add_parser("stream", help="naive per-delta vs StreamTransformer on chunked replies")
    s.add_argument("--replies", type=int, default=2000)
    s.add_argument("--seed", type=int, default=29)
    r = sub.add_parser("redact", help="stream stdin to stdout with redaction")
    r.add_argument("--action", choices=["mask", "hash"], default="mask")
    args = ap.parse_args(argv)
    return {"demo": cmd_demo, "eval": cmd_eval, "stream": cmd_stream, "redact": cmd_redact}[
        args.cmd
    ](args)


if __name__ == "__main__":
    raise SystemExit(main())
