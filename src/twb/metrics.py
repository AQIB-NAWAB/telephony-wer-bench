"""Accuracy, entity/keyword error, confusion, latency and stability metrics.

Each metric is defined in docs/metrics.md.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from statistics import mean

import numpy as np

from .normalize import normalize

_NUMERIC_ENTITY_WORDS: frozenset[str] = frozenset(
    {
        # cardinals & scales
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen",
        "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
        "hundred", "thousand", "million", "billion", "trillion",
        # ordinals
        "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth",
        "ninth", "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth",
        "sixteenth", "seventeenth", "eighteenth", "nineteenth", "twentieth",
        "thirtieth", "fortieth", "fiftieth", "sixtieth", "seventieth", "eightieth",
        "ninetieth", "hundredth", "thousandth",
        # currency & percentage
        "dollar", "dollars", "cent", "cents", "euro", "euros", "pound", "pounds",
        "percent", "percentage",
        # unambiguous calendar months (excluding 'may' and 'march' due to verb ambiguity)
        "january", "february", "april", "june", "july", "august", "september",
        "october", "november", "december",
    }
)


@dataclass
class EditCounts:
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    ref_len: int = 0

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def rate(self) -> float:
        if self.ref_len == 0:
            return 0.0 if self.errors == 0 else float("inf")
        return self.errors / self.ref_len

    def __add__(self, other: EditCounts) -> EditCounts:
        return EditCounts(
            self.substitutions + other.substitutions,
            self.deletions + other.deletions,
            self.insertions + other.insertions,
            self.ref_len + other.ref_len,
        )


def edit_counts(ref: list[str], hyp: list[str]) -> EditCounts:
    """Levenshtein alignment counts between two token lists."""
    n, m = len(ref), len(hyp)
    # dp[i][j] = (cost, S, D, I)
    prev = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [(i, 0, i, 0)]
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                cur.append(prev[j - 1])
                continue
            c_sub, s, d, ins = prev[j - 1]
            c_del, s2, d2, i2 = prev[j]
            c_ins, s3, d3, i3 = cur[j - 1]
            options = [
                (c_sub + 1, s + 1, d, ins),
                (c_del + 1, s2, d2 + 1, i2),
                (c_ins + 1, s3, d3, i3 + 1),
            ]
            cur.append(min(options, key=lambda o: o[0]))
        prev = cur
    _, s, d, i = prev[m]
    return EditCounts(s, d, i, n)


def wer_counts(ref: str, hyp: str, normalizer=normalize) -> EditCounts:
    return edit_counts(normalizer(ref).split(), normalizer(hyp).split())


def cer_counts(ref: str, hyp: str, normalizer=normalize) -> EditCounts:
    """Character error counts. Spaces are kept as characters, collapsed to single spaces."""
    return edit_counts(list(normalizer(ref)), list(normalizer(hyp)))


def wer(ref: str, hyp: str) -> float:
    return wer_counts(ref, hyp).rate


def cer(ref: str, hyp: str) -> float:
    return cer_counts(ref, hyp).rate


def align_tokens(ref: list[str], hyp: list[str]) -> list[tuple[str, str | None, str | None]]:
    """Return optimal Levenshtein alignment ops between ``ref`` and ``hyp``.

    Each element is ``("equal", r, h)``, ``("sub", r, h)``, ``("del", r, None)``,
    or ``("ins", None, h)``. Tie-breaking matches ``edit_counts`` (sub < del < ins).
    """
    n, m = len(ref), len(hyp)
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    back = [[""] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0] = i
        back[i][0] = "del"
    for j in range(1, m + 1):
        cost[0][j] = j
        back[0][j] = "ins"
    for i in range(1, n + 1):
        ri = ref[i - 1]
        ci = cost[i]
        ci_prev = cost[i - 1]
        bi = back[i]
        for j in range(1, m + 1):
            if ri == hyp[j - 1]:
                ci[j] = ci_prev[j - 1]
                bi[j] = "equal"
                continue
            c_sub = ci_prev[j - 1] + 1
            c_del = ci_prev[j] + 1
            c_ins = ci[j - 1] + 1
            if c_sub <= c_del and c_sub <= c_ins:
                ci[j] = c_sub
                bi[j] = "sub"
            elif c_del <= c_ins:
                ci[j] = c_del
                bi[j] = "del"
            else:
                ci[j] = c_ins
                bi[j] = "ins"

    ops: list[tuple[str, str | None, str | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        op = back[i][j]
        if op in ("equal", "sub"):
            ops.append((op, ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif op == "del":
            ops.append(("del", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, hyp[j - 1]))
            j -= 1
    ops.reverse()
    return ops


def _entity_token_indices(raw_text: str, norm_words: list[str], normalizer=normalize) -> set[int]:
    """Return indices in ``norm_words`` that represent numeric, alphanumeric, or currency/date tokens."""
    indices: set[int] = {
        idx for idx, w in enumerate(norm_words) if w in _NUMERIC_ENTITY_WORDS or any(c.isdigit() for c in w)
    }
    cleaned = re.sub(r"[\[\(][^\]\)]*[\]\)]", " ", raw_text)
    rebuilt: list[str] = []
    digit_indices: set[int] = set()
    for raw_tok in cleaned.split():
        pieces = normalizer(raw_tok).split()
        has_digit = any(c.isdigit() for c in raw_tok)
        start = len(rebuilt)
        rebuilt.extend(pieces)
        if has_digit:
            digit_indices.update(range(start, len(rebuilt)))
    if rebuilt == norm_words:
        indices.update(digit_indices)
    else:
        # Fallback if a custom normalizer merges/splits across whitespace boundaries.
        raw_digit_pieces: set[str] = set()
        for raw_tok in cleaned.split():
            if any(c.isdigit() for c in raw_tok):
                raw_digit_pieces.update(normalizer(raw_tok).split())
        for idx, w in enumerate(norm_words):
            if w in raw_digit_pieces:
                indices.add(idx)
    return indices


def numeric_error_counts(ref: str, hyp: str, normalizer=normalize) -> EditCounts:
    """Error counts restricted to numeric, alphanumeric, currency, ordinal, and date tokens.

    Detects both raw digit-bearing / alphanumeric tokens (phone numbers, order IDs,
    dollar amounts, dates) and spoken numeric words after normalization, aligned on
    the full utterance.
    """
    ref_words = normalizer(ref).split()
    hyp_words = normalizer(hyp).split()
    ref_ent = _entity_token_indices(ref, ref_words, normalizer)
    hyp_ent = _entity_token_indices(hyp, hyp_words, normalizer)
    ops = align_tokens(ref_words, hyp_words)

    sub = dels = ins = 0
    ri = hi = 0
    for op, _r, _h in ops:
        if op == "equal":
            ri += 1
            hi += 1
        elif op == "sub":
            if ri in ref_ent:
                sub += 1
            elif hi in hyp_ent:
                ins += 1
            ri += 1
            hi += 1
        elif op == "del":
            if ri in ref_ent:
                dels += 1
            ri += 1
        else:  # ins
            if hi in hyp_ent:
                ins += 1
            hi += 1
    return EditCounts(sub, dels, ins, len(ref_ent))


def _find_phrase_spans(words: list[str], phrases: list[tuple[str, ...]]) -> list[tuple[int, int, tuple[str, ...]]]:
    """Greedy non-overlapping longest-first phrase match over ``words``."""
    spans: list[tuple[int, int, tuple[str, ...]]] = []
    i = 0
    n = len(words)
    while i < n:
        matched = None
        for ph in phrases:
            k = len(ph)
            if i + k <= n and tuple(words[i : i + k]) == ph:
                matched = (i, i + k, ph)
                break
        if matched is not None:
            spans.append(matched)
            i = matched[1]
        else:
            i += 1
    return spans


def keyword_error_counts(
    ref: str, hyp: str, keywords: Sequence[str], normalizer=normalize
) -> EditCounts:
    """Keyword / entity error counts (KER) for custom single- or multi-word terms.

    Each reference occurrence of a target keyword phrase counts as one reference
    entity (``ref_len``): intact aligned match -> correct, all tokens deleted ->
    deletion, any token substituted/partially deleted/internally inserted ->
    substitution. Spurious keyword occurrences in ``hyp`` not aligned to a
    reference occurrence count as insertions (false alarms).
    """
    phrases_set = {tuple(normalizer(k).split()) for k in keywords}
    phrases = sorted((p for p in phrases_set if p), key=lambda p: (-len(p), p))
    if not phrases:
        return EditCounts(0, 0, 0, 0)

    ref_words = normalizer(ref).split()
    hyp_words = normalizer(hyp).split()
    ops = align_tokens(ref_words, hyp_words)

    ref_op: list[tuple[str, int | None]] = []
    ins_before_ref: list[int] = [0] * (len(ref_words) + 1)
    ri = hi = 0
    for op, _r, _h in ops:
        if op in ("equal", "sub"):
            ref_op.append((op, hi))
            ri += 1
            hi += 1
        elif op == "del":
            ref_op.append(("del", None))
            ri += 1
        else:
            ins_before_ref[ri] += 1
            hi += 1

    ref_spans = _find_phrase_spans(ref_words, phrases)
    hyp_spans = _find_phrase_spans(hyp_words, phrases)

    sub = dels = 0
    covered_hyp: set[int] = set()
    for start, end, _ph in ref_spans:
        span_ops = [ref_op[idx][0] for idx in range(start, end)]
        span_hyps = [ref_op[idx][1] for idx in range(start, end) if ref_op[idx][1] is not None]
        covered_hyp.update(span_hyps)
        internal_ins = any(ins_before_ref[idx] > 0 for idx in range(start + 1, end))
        if all(o == "equal" for o in span_ops) and not internal_ins:
            continue
        if all(o == "del" for o in span_ops):
            dels += 1
        else:
            sub += 1

    ins = 0
    for h_start, h_end, _ph in hyp_spans:
        if not any(h_idx in covered_hyp for h_idx in range(h_start, h_end)):
            ins += 1
    return EditCounts(sub, dels, ins, len(ref_spans))


def confusion_pairs(
    aligned_rows: Iterable[tuple[str, list[tuple[str, str | None, str | None]]]],
    top_n: int = 20,
) -> list[dict]:
    """Aggregate most frequent substitutions, deletions, and insertions across utterances.

    ``aligned_rows`` yields ``(condition_name, alignment_ops)`` tuples.
    """
    counts: Counter[tuple[str, str | None, str | None]] = Counter()
    conds: dict[tuple[str, str | None, str | None], set[str]] = defaultdict(set)
    for cond, ops in aligned_rows:
        for op, r, h in ops:
            if op == "equal":
                continue
            key = (op, r, h)
            counts[key] += 1
            conds[key].add(cond)
    ranked = sorted(
        counts.items(),
        key=lambda item: (-item[1], item[0][0], item[0][1] or "", item[0][2] or ""),
    )[:top_n]
    return [
        {
            "op": op,
            "ref": r,
            "hyp": h,
            "count": n,
            "conditions": sorted(conds[(op, r, h)]),
        }
        for (op, r, h), n in ranked
    ]


def pareto_frontier(
    points: list[dict],
    wer_key: str = "wer",
    latency_key: str = "latency_ms",
) -> list[dict]:
    """Annotate points with ``pareto_optimal`` (minimizing both WER and latency).

    A point A dominates B when ``A.wer <= B.wer`` and ``A.latency <= B.latency``
    with strict improvement in at least one dimension. Points with ``None``
    latency cannot dominate and are marked ``pareto_optimal = False``.
    """
    valid = [p for p in points if p.get(wer_key) is not None and p.get(latency_key) is not None]
    out: list[dict] = []
    for p in points:
        item = dict(p)
        w = p.get(wer_key)
        lat = p.get(latency_key)
        if w is None or lat is None:
            item["pareto_optimal"] = False
        else:
            dominated = any(
                q[wer_key] <= w
                and q[latency_key] <= lat
                and (q[wer_key] < w or q[latency_key] < lat)
                for q in valid
            )
            item["pareto_optimal"] = not dominated
        out.append(item)
    out.sort(
        key=lambda d: (
            d.get(latency_key) is None,
            d.get(latency_key) if d.get(latency_key) is not None else float("inf"),
            d.get(wer_key) if d.get(wer_key) is not None else float("inf"),
            d.get("provider", ""),
        )
    )
    return out


@dataclass
class Event:
    """One transcript event from a provider.

    ``t`` is wall seconds since the first audio frame was sent. ``audio_t`` is
    the audio position (seconds) that had been sent when the event was seen.
    """

    kind: str  # "partial" or "final"
    text: str
    t: float
    audio_t: float = 0.0

    def to_dict(self) -> dict:
        return {"kind": self.kind, "text": self.text, "t": round(self.t, 4), "audio_t": round(self.audio_t, 4)}

    @classmethod
    def from_dict(cls, d: dict) -> Event:
        return cls(d["kind"], d["text"], float(d["t"]), float(d.get("audio_t", 0.0)))


def final_text(events: list[Event]) -> str:
    """Join all final segments. If the provider sent none, fall back to the last partial."""
    finals = [e.text for e in events if e.kind == "final" and e.text.strip()]
    if finals:
        return " ".join(finals)
    partials = [e.text for e in events if e.kind == "partial" and e.text.strip()]
    return partials[-1] if partials else ""


def time_to_first_partial(events: list[Event], speech_start: float) -> float | None:
    """Seconds from the start of speech to the first non-empty partial (or final)."""
    for e in events:
        if e.text.strip():
            return max(0.0, e.t - speech_start)
    return None


def final_latency(events: list[Event], speech_end: float) -> float | None:
    """Seconds from the end of speech to the last final event with text."""
    finals = [e for e in events if e.kind == "final" and e.text.strip()]
    if not finals:
        return None
    return finals[-1].t - speech_end


def _common_prefix(a: list[str], b: list[str]) -> int:
    k = 0
    for x, y in zip(a, b):
        if x != y:
            break
        k += 1
    return k


@dataclass
class Stability:
    partial_count: int = 0
    words_shown: int = 0
    words_retracted: int = 0
    changed_updates: int = 0
    updates: int = 0

    @property
    def retraction_rate(self) -> float:
        return self.words_retracted / self.words_shown if self.words_shown else 0.0

    @property
    def flicker_rate(self) -> float:
        """Share of partial updates that changed words that were already shown."""
        return self.changed_updates / self.updates if self.updates else 0.0

    def __add__(self, other: Stability) -> Stability:
        return Stability(
            self.partial_count + other.partial_count,
            self.words_shown + other.words_shown,
            self.words_retracted + other.words_retracted,
            self.changed_updates + other.changed_updates,
            self.updates + other.updates,
        )


def cumulative_views(events: list[Event], normalizer=normalize) -> list[list[str]]:
    """Rebuild what a caller would see: finalized segments plus the current partial.

    Consecutive identical views are collapsed.
    """
    committed: list[str] = []
    views: list[list[str]] = []
    for e in events:
        if e.kind not in ("partial", "final"):
            continue
        view = committed + normalizer(e.text).split()
        if e.kind == "final":
            committed = view
        if not views or views[-1] != view:
            views.append(view)
    return views


def partial_stability(events: list[Event], normalizer=normalize) -> Stability:
    """Measure how much shown words are rewritten by later updates.

    Walk consecutive views a -> b (see ``cumulative_views``). The words of
    ``a`` after their longest common prefix with ``b`` were shown and then
    taken back or rewritten. ``retraction_rate`` = retracted words / words
    shown. ``flicker_rate`` = updates that retracted anything / all updates.
    """
    views = cumulative_views(events, normalizer)
    st = Stability(partial_count=sum(1 for e in events if e.kind == "partial"))
    for a, b in zip(views, views[1:]):
        st.updates += 1
        st.words_shown += len(a)
        retracted = len(a) - _common_prefix(a, b)
        st.words_retracted += retracted
        if retracted > 0:
            st.changed_updates += 1
    return st


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


@dataclass
class Summary:
    """Aggregated metrics for a group of utterances (one provider, one condition)."""

    n: int = 0
    words: int = 0
    wer_counts: EditCounts = field(default_factory=EditCounts)
    cer_counts: EditCounts = field(default_factory=EditCounts)
    numeric_counts: EditCounts = field(default_factory=EditCounts)
    keyword_counts: EditCounts = field(default_factory=EditCounts)
    has_keywords: bool = False
    ttfp: list[float] = field(default_factory=list)
    final_lat: list[float] = field(default_factory=list)
    flush: list[float] = field(default_factory=list)
    rtf: list[float] = field(default_factory=list)
    stability: Stability = field(default_factory=Stability)
    empty: int = 0

    def to_dict(self) -> dict:
        def stats(vals: list[float]) -> dict | None:
            if not vals:
                return None
            return {
                "mean_ms": round(mean(vals) * 1000, 1),
                "p50_ms": round(percentile(vals, 50) * 1000, 1),
                "p95_ms": round(percentile(vals, 95) * 1000, 1),
                "n": len(vals),
            }

        out = {
            "utterances": self.n,
            "ref_words": self.wer_counts.ref_len,
            "wer": round(self.wer_counts.rate, 4),
            "wer_sub": self.wer_counts.substitutions,
            "wer_del": self.wer_counts.deletions,
            "wer_ins": self.wer_counts.insertions,
            "cer": round(self.cer_counts.rate, 4),
            "numeric_tokens": self.numeric_counts.ref_len,
            "numeric_errors": self.numeric_counts.errors,
            "numeric_error_rate": (
                None if self.numeric_counts.ref_len == 0 else round(self.numeric_counts.rate, 4)
            ),
            "empty_transcripts": self.empty,
            "time_to_first_partial": stats(self.ttfp),
            "final_latency_after_speech_end": stats(self.final_lat),
            "flush_after_stream_end": stats(self.flush),
            "real_time_factor": round(mean(self.rtf), 3) if self.rtf else None,
            "partials_total": self.stability.partial_count,
            "retraction_rate": round(self.stability.retraction_rate, 4),
            "flicker_rate": round(self.stability.flicker_rate, 4),
        }
        if self.has_keywords:
            out["keyword_tokens"] = self.keyword_counts.ref_len
            out["keyword_errors"] = self.keyword_counts.errors
            out["keyword_error_rate"] = (
                None if self.keyword_counts.ref_len == 0 else round(self.keyword_counts.rate, 4)
            )
        return out
