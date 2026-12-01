import pytest

from twb.metrics import (
    Event,
    align_tokens,
    cer,
    confusion_pairs,
    cumulative_views,
    edit_counts,
    final_latency,
    final_text,
    keyword_error_counts,
    numeric_error_counts,
    pareto_frontier,
    partial_stability,
    percentile,
    time_to_first_partial,
    wer,
    wer_counts,
)


def test_identical_is_zero():
    assert wer("the cat sat", "the cat sat") == 0.0


def test_known_counts():
    c = edit_counts(["a", "b", "c", "d"], ["a", "x", "c", "d", "e"])
    assert (c.substitutions, c.deletions, c.insertions, c.ref_len) == (1, 0, 1, 4)
    assert c.rate == pytest.approx(0.5)
    c = edit_counts(["a", "b", "c", "d"], ["a", "c", "d"])
    assert (c.substitutions, c.deletions, c.insertions) == (0, 1, 0)


def test_all_deleted_and_all_inserted():
    assert wer("a b c", "") == 1.0
    c = wer_counts("", "a b")
    assert c.insertions == 2 and c.rate == float("inf")
    assert wer("", "") == 0.0


def test_wer_can_exceed_one():
    assert wer("a", "b c d") == pytest.approx(3.0)


def test_wer_uses_normalizer():
    assert wer("DON'T GO", "do not go!") == 0.0


def test_cer():
    assert cer("abc", "abd") == pytest.approx(1 / 3)
    assert cer("hello world", "hello  world") == 0.0


def test_counts_add_up_to_corpus_wer():
    a = wer_counts("one two three", "one two")
    b = wer_counts("four five", "four six")
    total = a + b
    assert total.errors == 2 and total.ref_len == 5


def test_time_to_first_partial():
    ev = [Event("partial", "", 0.4), Event("partial", "hello", 0.9), Event("final", "hello there", 2.0)]
    assert time_to_first_partial(ev, speech_start=0.2) == pytest.approx(0.7)
    assert time_to_first_partial([Event("partial", "  ", 1.0)], 0.0) is None
    assert time_to_first_partial([Event("partial", "hi", 0.1)], 0.5) == 0.0


def test_final_latency_uses_last_final():
    ev = [Event("final", "a b", 1.5), Event("partial", "c", 1.8), Event("final", "c", 2.4)]
    assert final_latency(ev, speech_end=2.0) == pytest.approx(0.4)
    assert final_latency([Event("partial", "x", 1.0)], 2.0) is None


def test_final_text_joins_segments_or_falls_back():
    ev = [Event("partial", "he", 0.1), Event("final", "hello", 0.5), Event("final", "world", 1.0)]
    assert final_text(ev) == "hello world"
    assert final_text([Event("partial", "a", 0.1), Event("partial", "a b", 0.2)]) == "a b"
    assert final_text([]) == ""


def test_cumulative_views_commit_finals():
    ev = [
        Event("partial", "hello", 0.1),
        Event("final", "hello there", 0.5),
        Event("partial", "how", 0.8),
        Event("final", "how are you", 1.2),
    ]
    views = cumulative_views(ev)
    assert views == [["hello"], ["hello", "there"], ["hello", "there", "how"],
                     ["hello", "there", "how", "are", "you"]]


def test_stability_no_changes():
    ev = [Event("partial", "a", 0.1), Event("partial", "a b", 0.2), Event("final", "a b c", 0.3)]
    st = partial_stability(ev)
    assert st.words_retracted == 0 and st.flicker_rate == 0.0 and st.updates == 2


def test_stability_counts_rewritten_words():
    ev = [
        Event("partial", "i scream", 0.1),
        Event("partial", "ice cream shop", 0.2),  # "i scream" -> both words rewritten (2 retracted)
        Event("final", "ice cream shop", 0.3),
    ]
    st = partial_stability(ev)
    assert st.words_shown == 2 and st.words_retracted == 2
    assert st.retraction_rate == 1.0
    assert st.flicker_rate == pytest.approx(1.0)


def test_stability_ignores_repeats():
    ev = [Event("partial", "a", 0.1), Event("partial", "a", 0.2), Event("partial", "a b", 0.3)]
    assert partial_stability(ev).updates == 1


def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([], 50) is None


def test_align_tokens_matches_edit_counts():
    cases = [
        (["the", "cat", "sat", "down"], ["the", "bat", "sat", "down", "now"]),
        (["a", "b", "c"], ["a", "c"]),
        ([], ["x", "y"]),
        (["x", "y"], []),
        (["same", "words"], ["same", "words"]),
    ]
    for ref, hyp in cases:
        ops = align_tokens(ref, hyp)
        ec = edit_counts(ref, hyp)
        assert sum(1 for o, _, _ in ops if o == "sub") == ec.substitutions
        assert sum(1 for o, _, _ in ops if o == "del") == ec.deletions
        assert sum(1 for o, _, _ in ops if o == "ins") == ec.insertions
        assert [r for _, r, _ in ops if r is not None] == ref
        assert [h for _, _, h in ops if h is not None] == hyp


def test_numeric_error_counts_covers_digits_alphanum_amounts_dates_and_spoken():
    # Exact match on phone number, order ID, amount, and date
    ref = "Call 555-0192 about order AB-42 for $19.50 on April 15"
    assert numeric_error_counts(ref, ref).errors == 0
    assert numeric_error_counts(ref, ref).ref_len > 0

    # Substitution on one digit of phone number & alphanumeric order prefix
    hyp_wrong = "Call 555-0199 about order CD-42 for $19.50 on April 15"
    nc = numeric_error_counts(ref, hyp_wrong)
    assert nc.substitutions == 2  # "two" -> "nine" and "ab" -> "cd"
    assert nc.deletions == 0 and nc.insertions == 0

    # Spoken numbers in plain English (like LibriSpeech)
    nc_spoken = numeric_error_counts("twenty five dollars", "twenty four dollars")
    assert nc_spoken.ref_len == 3
    assert nc_spoken.substitutions == 1
    assert nc_spoken.rate == pytest.approx(1 / 3)

    # Spurious numeric insertion when reference has no numbers
    nc_ins = numeric_error_counts("the cat sat", "the five cats sat")
    assert nc_ins.ref_len == 0 and nc_ins.insertions == 1

    # No numeric tokens in either
    nc_empty = numeric_error_counts("the cat sat", "the dog sat")
    assert nc_empty.ref_len == 0 and nc_empty.errors == 0


def test_keyword_error_counts_single_and_multiword():
    # Single-word exact match, substitution, deletion, false-alarm insertion
    assert keyword_error_counts("ask stephen a question", "ask stephen a question", ["stephen"]).rate == 0.0
    sub = keyword_error_counts("ask stephen a question", "ask steven a question", ["stephen"])
    assert (sub.substitutions, sub.deletions, sub.insertions, sub.ref_len) == (1, 0, 0, 1)

    deleted = keyword_error_counts("ask stephen a question", "ask a question", ["stephen"])
    assert (deleted.substitutions, deleted.deletions, deleted.insertions, deleted.ref_len) == (0, 1, 0, 1)

    fa = keyword_error_counts("ask him a question", "ask stephen a question", ["stephen"])
    assert (fa.substitutions, fa.deletions, fa.insertions, fa.ref_len) == (0, 0, 1, 0)

    # Multi-word keyword phrase intact vs partially corrupted vs internal insertion
    ok = keyword_error_counts(
        "verify your credit card and account number",
        "verify your credit card and account number",
        ["credit card", "account number"],
    )
    assert (ok.errors, ok.ref_len) == (0, 2)

    corrupt = keyword_error_counts(
        "verify your credit card and account number",
        "verify your debit card and account really number",
        ["credit card", "account number"],
    )
    assert (corrupt.substitutions, corrupt.ref_len) == (2, 2)
    assert corrupt.rate == pytest.approx(1.0)


def test_confusion_pairs_ranks_and_tracks_conditions():
    rows = [
        ("clean-16k", align_tokens(["stephen", "said", "hello"], ["steven", "said", "hello"])),
        ("mulaw-8k", align_tokens(["stephen", "quietly", "went", "away"], ["steven", "quietly", "away"])),
        ("mulaw-8k", align_tokens(["hello"], ["oh", "hello"])),
    ]
    confs = confusion_pairs(rows, top_n=10)
    assert confs[0] == {
        "op": "sub",
        "ref": "stephen",
        "hyp": "steven",
        "count": 2,
        "conditions": ["clean-16k", "mulaw-8k"],
    }
    ops = {(c["op"], c["ref"], c["hyp"]) for c in confs}
    assert ("del", "went", None) in ops
    assert ("ins", None, "oh") in ops


def test_pareto_frontier_dominance():
    pts = [
        {"provider": "fast-noisy", "wer": 0.15, "latency_ms": 300.0},
        {"provider": "balanced", "wer": 0.08, "latency_ms": 600.0},
        {"provider": "dominated", "wer": 0.12, "latency_ms": 700.0},
        {"provider": "accurate-slow", "wer": 0.05, "latency_ms": 1400.0},
        {"provider": "no-lat", "wer": 0.04, "latency_ms": None},
    ]
    out = pareto_frontier(pts)
    by_name = {p["provider"]: p["pareto_optimal"] for p in out}
    assert by_name["fast-noisy"] is True
    assert by_name["balanced"] is True
    assert by_name["accurate-slow"] is True
    assert by_name["dominated"] is False
    assert by_name["no-lat"] is False
    # Sorted by latency ascending, None last
    assert [p["provider"] for p in out] == ["fast-noisy", "balanced", "dominated", "accurate-slow", "no-lat"]
