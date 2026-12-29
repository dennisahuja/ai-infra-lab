import random
import re
import re._parser as sre_parse
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

import piiredact as pr  # noqa: E402

HERE = Path(__file__).parent

# ---------------------------------------------------------------- validators


def test_luhn_known_vectors():
    assert pr.luhn_ok("79927398713")
    assert not pr.luhn_ok("79927398710")
    assert pr.luhn_ok("4111 1111 1111 1111")
    assert pr.luhn_check_digit("7992739871") == "3"
    assert not pr.luhn_ok("")


def test_verhoeff_known_vectors():
    # Wikipedia's worked example: check digit of 236 is 3.
    assert pr.verhoeff_check_digit("236") == "3"
    assert pr.verhoeff_ok("2363")
    assert not pr.verhoeff_ok("2364")
    rng = random.Random(1)
    for _ in range(200):
        body = pr._digits(rng, 11)
        num = body + pr.verhoeff_check_digit(body)
        assert pr.verhoeff_ok(num)
        # Verhoeff catches every single-digit substitution
        i = rng.randrange(12)
        bad = num[:i] + str((int(num[i]) + rng.randint(1, 9)) % 10) + num[i + 1 :]
        assert not pr.verhoeff_ok(bad)


def test_verhoeff_catches_adjacent_transpositions_luhn_misses_09():
    # Luhn's known blind spot: swapping 09 <-> 90 keeps the sum.
    body = "401234567890123"
    num = body + pr.luhn_check_digit(body)
    swapped = num.replace("90", "09", 1)
    assert swapped != num and pr.luhn_ok(swapped)
    base = "23456789012"
    v = base + pr.verhoeff_check_digit(base)
    for i in range(len(v) - 1):
        if v[i] != v[i + 1]:
            t = v[:i] + v[i + 1] + v[i] + v[i + 2 :]
            assert not pr.verhoeff_ok(t)


def test_iban_known_vectors():
    assert pr.iban_ok("GB82 WEST 1234 5698 7654 32")
    assert pr.iban_ok("DE89370400440532013000")
    assert not pr.iban_ok("GB83 WEST 1234 5698 7654 32")
    assert not pr.iban_ok("GB82")
    assert pr.iban_check_digits("GB", "WEST12345698765432") == "82"
    assert pr.iban_check_digits("DE", "370400440532013000") == "89"


def test_ssn_pan_ip_nanp_rules():
    assert pr.ssn_ok("123-45-6789")
    for bad in ("000-12-3456", "666-12-3456", "912-12-3456", "123-00-4567", "123-45-0000"):
        assert not pr.ssn_ok(bad)
    assert pr.pan_ok("ABCPE1234F") and not pr.pan_ok("ABCXE1234F")
    assert pr.ipv4_ok("10.0.0.1") and not pr.ipv4_ok("10.300.0.1")
    assert not pr.ipv4_ok("10.01.0.1")
    assert pr.nanp_ok("(415) 555-0132") and not pr.nanp_ok("(115) 555-0132")
    assert not pr.nanp_ok("+1 415 155 0132")
    assert pr.aadhaar_ok("2345 6789 0124") is pr.verhoeff_ok("234567890124")
    assert not pr.card_ok("0000 0000 0000 0000")  # Luhn-valid but not a card


# ---------------------------------------------------------------- detector contracts


@pytest.mark.parametrize("det", pr.DETECTORS, ids=lambda d: d.name)
def test_declared_max_len_covers_regex_width(det):
    lo, hi = sre_parse.parse(det.pattern).getwidth()
    assert hi < sre_parse.MAXREPEAT, "patterns must be bounded for streaming"
    assert hi <= det.max_len


def test_placeholder_width_matches_rehydrator():
    _, hi = sre_parse.parse(pr.PLACEHOLDER_RE).getwidth()
    assert hi <= pr.Rehydrator(pr.Vault()).max_len


def _fuzz_text(rng: random.Random, n: int) -> str:
    alphabet = "0123456789" * 6 + " -+.()@_[]" + "ABGDEPKISW" + "abcxyz" + "\n"
    return "".join(rng.choice(alphabet) for _ in range(n))


@pytest.mark.parametrize("det", pr.DETECTORS, ids=lambda d: d.name)
def test_run_class_contains_every_consumed_char(det):
    rng = random.Random(det.name)
    cls = re.compile(det.run_class + "+")
    samples = [_fuzz_text(rng, 300) for _ in range(200)]
    samples += [f"x {pr.GENERATORS[det.kind](rng)} y" for _ in range(300)]
    seen = 0
    for s in samples:
        for m in det.regex.finditer(s):
            seen += 1
            assert cls.fullmatch(m.group("m")), (det.name, m.group("m"))
    assert seen > 0


@pytest.mark.parametrize("kind", pr.KINDS)
def test_generated_values_are_detected_as_their_kind(kind):
    rng = random.Random(kind)
    for _ in range(300):
        v = pr.GENERATORS[kind](rng)
        spans = pr.find_spans(f"value: {v}.")
        assert [(s.kind, s.text) for s in spans] == [(kind, v)], v


def test_lookbehind_sees_text_before_start():
    assert pr.find_spans("x4111111111111111", start=1) == []
    assert len(pr.find_spans(" 4111111111111111", start=1)) == 1


def test_overlap_resolution_prefers_leftmost_then_longest():
    text = "IBAN DE89 3704 0044 0532 0130 00 ok"
    assert [s.kind for s in pr.find_spans(text)] == ["IBAN"]
    card = "4111 1111 1111 1111"
    assert [s.kind for s in pr.find_spans(f"card {card} ok")] == ["CREDIT_CARD"]
    # a 4-4-4 prefix of a 16-digit group sequence is not read as an Aadhaar
    body = "234567890124"
    assert pr.find_spans(f"n {body[:4]} {body[4:8]} {body[8:]} 9999 x") == []


def test_spans_start_window_respected():
    text = "a@example.com b@example.com"
    spans = pr.find_spans(text, start=0, stop=5)
    assert [s.text for s in spans] == ["a@example.com"]


def test_validation_cuts_false_positives_on_random_order_ids():
    rng = random.Random(3)
    ids = [f"Order #{pr._digits(rng, 16)}" for _ in range(4000)]
    naive = sum(bool(pr.find_spans(t, validate=False)) for t in ids) / len(ids)
    valid = sum(bool(pr.find_spans(t)) for t in ids) / len(ids)
    assert naive == 1.0
    assert 0.08 < valid < 0.12  # Luhn passes 1 in 10 random numbers


# ---------------------------------------------------------------- actions


def test_vault_reuses_tokens_for_normalized_values():
    v = pr.Vault()
    r = pr.Redactor(default="placeholder", vault=v)
    out = r.redact("4111 1111 1111 1111 then 4111111111111111 and a@x.com, A@X.com, b@x.com")
    assert out == "[CREDIT_CARD_1] then [CREDIT_CARD_1] and [EMAIL_1], [EMAIL_1], [EMAIL_2]"
    assert v.by_token["[CREDIT_CARD_1]"] == "4111 1111 1111 1111"


def test_hash_is_keyed_normalized_and_requires_key():
    a = pr.Redactor(default="hash", hmac_key=b"k1")
    b = pr.Redactor(default="hash", hmac_key=b"k1")
    c = pr.Redactor(default="hash", hmac_key=b"k2")
    t1, t2 = "call +91 98765 43210", "call +91-9876543210"
    assert a.redact(t1) == b.redact(t2)
    assert a.redact(t1) != c.redact(t1)
    assert re.fullmatch(r"call <PHONE:[0-9a-f]{12}>", a.redact(t1))
    with pytest.raises(ValueError, match="HMAC key"):
        pr.Redactor(default="hash").redact(t1)


def test_policy_actions_and_validation():
    r = pr.Redactor({"IP_ADDRESS": "allow", "EMAIL": "placeholder"}, default="mask")
    assert r.redact("from 10.1.2.3 by a@x.com ssn 123-45-6789") == (
        "from 10.1.2.3 by [EMAIL_1] ssn [US_SSN]"
    )
    with pytest.raises(ValueError, match="unknown action"):
        pr.Redactor({"EMAIL": "drop"})


def test_rehydrator_restores_known_and_leaves_invented_placeholders():
    v = pr.Vault()
    v.token_for("EMAIL", "a@x.com")
    rh = pr.Rehydrator(v)
    assert pr.apply(rh, "to [EMAIL_1], not [EMAIL_7] or [email_1]") == (
        "to a@x.com, not [EMAIL_7] or [email_1]"
    )


def test_request_scope_round_trip():
    scope = pr.RequestScope(log_key=b"k")
    vendor = scope.to_vendor(pr.DEMO_PROMPT)
    assert "4111" not in vendor and "priya.sharma" not in vendor
    assert "#4024007198643712" in vendor  # Luhn-invalid order id passes through
    log = scope.to_log(pr.DEMO_PROMPT)
    assert "<CREDIT_CARD:" in log and "[CREDIT_CARD_1]" not in log
    user, logs = scope.response_streams()
    reply = "Refund to [IBAN_1] for [CREDIT_CARD_1]."
    rng = random.Random(0)
    chunks = pr.chunk_text(reply, rng)
    restored = "".join([*map(user.feed, chunks), user.close()])
    assert restored == "Refund to GB82 WEST 1234 5698 7654 32 for 4111 1111 1111 1111."
    logged = "".join([*map(logs.feed, pr.chunk_text(restored, rng)), logs.close()])
    assert logged == scope.to_log(restored)


# ---------------------------------------------------------------- streaming


ADVERSARIAL = [
    "Your card 4111 1111 1111 1111 is now blocked.",
    "digits 1234 5678 9012 3456 7890 1234 5678 and 4111111111111111111111",
    "x" * 3 + "a" * 38 + "z@" + "b" * 29 + ".example.co.uk tail",
    "IBAN GB82 WEST 1234 5698 7654 32, mail a@b.com.au, ip 10.0.0.1.",
    "phones (415) 555-0132 / +1 415 555 0132 / +91-9876543210 / 09876543210",
    "keys AKIAABCDEFGHIJKLMNOP and sk-proj-" + "q" * 85 + " end",
    "unicode café ₹ 2345 6789 0124 टेस्ट 123-45-6789",
    "",
    "4111111111111111",
]


def _texts() -> list[str]:
    rng = random.Random(42)
    texts = list(ADVERSARIAL)
    texts += [t for t, _ in pr.make_replies(60, seed=5)]
    texts += [d.text for d in pr.make_corpus(60, seed=6)]
    texts += [_fuzz_text(rng, 400) for _ in range(20)]
    return texts


@pytest.mark.parametrize("mode", ["run", "fixed"])
@pytest.mark.parametrize("policy", ["mask", "placeholder"])
def test_stream_equals_batch_for_every_chunking(mode, policy):
    rng = random.Random(f"{mode}{policy}")
    for text in _texts():
        want = pr.Redactor(default=policy).redact(text)
        for lo, hi in ((1, 1), (1, 6), (5, 40), (200, 400)):
            got = pr.stream_apply(
                pr.Redactor(default=policy), pr.chunk_text(text, rng, lo, hi), mode
            )
            assert got == want, (text, lo, hi)


def test_stream_rehydration_equals_batch():
    rng = random.Random(9)
    for text in _texts():
        vault = pr.Vault()
        vendor = pr.Redactor(default="placeholder", vault=vault).redact(text)
        want = pr.apply(pr.Rehydrator(vault), vendor)
        for lo, hi in ((1, 1), (1, 6), (3, 17)):
            got = pr.stream_apply(pr.Rehydrator(vault), pr.chunk_text(vendor, rng, lo, hi))
            assert got == want


def test_stream_committed_spans_are_global_and_match_batch():
    text = pr.DEMO_PROMPT * 3
    st = pr.StreamTransformer(pr.Redactor())
    for c in pr.chunk_text(text, random.Random(1)):
        st.feed(c)
        assert st.pending <= st.hold
    st.close()
    assert st.committed == pr.find_spans(text)


def test_naive_per_delta_leaks_split_card_stream_does_not():
    chunks = ["Your card 4111", " 1111 11", "11 1111 is", " now blocked."]
    assert "4111 1111 1111 1111" in pr.naive_apply(pr.Redactor(), chunks)
    assert pr.stream_apply(pr.Redactor(), chunks) == "Your card [CREDIT_CARD] is now blocked."


def test_run_mode_holds_back_far_less_than_fixed():
    text = "The quick brown fox jumps over the lazy dog. " * 4
    pend = {}
    for mode in ("run", "fixed"):
        st = pr.StreamTransformer(pr.Redactor(), mode)
        pend[mode] = max((st.feed(c), st.pending)[1] for c in pr.chunk_text(text, random.Random(2)))
        st.close()
    assert pend["run"] <= 12 < pend["fixed"]


def test_stream_lifecycle_errors():
    with pytest.raises(ValueError):
        pr.StreamTransformer(pr.Redactor(), mode="greedy")
    st = pr.StreamTransformer(pr.Redactor())
    st.feed("a")
    st.close()
    with pytest.raises(RuntimeError):
        st.feed("b")


# ---------------------------------------------------------------- experiments + CLI


def test_eval_validated_dominates_naive():
    docs = pr.make_corpus(600, seed=15)
    naive, valid = pr.evaluate(docs, False), pr.evaluate(docs, True)
    tn, tv = pr._totals(naive["per_kind"]), pr._totals(valid["per_kind"])
    assert tv["tp"] == tn["tp"] and tv["fn"] == 0  # validation never costs recall here
    assert tv["fp"] < tn["fp"] / 3
    for cat in ("SKU shaped like PAN", "SSN-shaped, never issued", "version, octet > 255"):
        assert valid["negatives"][cat][0] == 0
    u = valid["per_kind"][pr.UNSUPPORTED]
    assert u["tp"] == 0 and u["fn"] > 0


def test_stream_experiment_small():
    r = pr.run_stream_experiment(120, seed=3)
    assert r["batch_leaked"] == 0
    assert r["mismatch"] == {"run": 0, "fixed": 0}
    assert r["naive_leaked"] > 0.9 * r["entities"]
    assert r["rehydrate"]["stream_mismatch"] == 0
    assert (
        sorted(r["delays"]["run"])[len(r["delays"]["run"]) // 2]
        < sorted(r["delays"]["fixed"])[len(r["delays"]["fixed"]) // 2]
    )


def test_cli_commands(capsys):
    assert pr.main(["demo"]) == 0
    assert "[CREDIT_CARD_1]" in capsys.readouterr().out
    assert pr.main(["eval", "--docs", "200"]) == 0
    assert "hard negatives flagged" in capsys.readouterr().out
    assert pr.main(["stream", "--replies", "50"]) == 0
    assert "output != batch in 0 replies" in capsys.readouterr().out


def test_cli_redact_streams_stdin():
    data = ("log line card 4111-1111-1111-1111 from 10.2.3.4\n" * 300).encode()
    out = subprocess.run(
        [sys.executable, str(HERE / "piiredact.py"), "redact"],
        input=data,
        capture_output=True,
        check=True,
    ).stdout.decode()
    assert out == "log line card [CREDIT_CARD] from [IP_ADDRESS]\n" * 300
    res = subprocess.run(
        [sys.executable, str(HERE / "piiredact.py"), "redact", "--action", "hash"],
        input=b"x",
        capture_output=True,
        env={"PATH": "/usr/bin:/bin"},
    )
    assert res.returncode == 2
