# Metrics

All metrics are computed from the recorded events of a run (`results.jsonl`), so you can re-score old runs with a new version of the scorer.

## Events

A provider sends two kinds of events while the audio streams:

- **partial**: the current best guess for the segment that has not been finalized yet.
- **final**: a segment that will not change.

Each event has `t`, the wall-clock seconds since the first audio frame was sent, and `audio_t`, how much audio had been sent at that moment. A provider that never finalizes mid-stream (for example the simulated-streaming Whisper provider) sends one final when the stream ends.

The **hypothesis** for accuracy is all final segments joined with spaces. If a provider sent no finals, the last partial is used.

## Text normalization

Applied to the reference and the hypothesis before scoring (`src/twb/normalize.py`):

1. Unicode decomposition, accents removed.
2. Lowercase.
3. Text inside brackets or parentheses removed (for example `[noise]`).
4. `%` becomes "percent", `&` becomes "and", `$` becomes "dollars".
5. Digits spelled out as words (`21` becomes "twenty one", `3.5` becomes "three point five").
6. Contractions expanded: `won't` to "will not", `can't` to "can not", `n't` to " not", `'re`, `'ve`, `'ll`, `'m`, `'d` to full words. A trailing `'s` is dropped.
7. Remaining apostrophes removed, other punctuation (including hyphens) becomes a space.
8. Filler words dropped: um, uh, umm, uhh, hmm, mm, mhm, ah, er, erm.
9. Whitespace collapsed.

It is inspired by the Whisper English normalizer that the Open ASR Leaderboard standardizes on, but it is smaller. It does not map British to American spelling and it does not handle ordinals or currency amounts beyond the rules above. Scores are therefore not directly comparable with leaderboard numbers.

## Word error rate (WER)

Levenshtein alignment on words. `WER = (S + D + I) / N` with substitutions S, deletions D, insertions I and N reference words. WER can be above 100% when the hypothesis has many insertions.

Per condition the bench reports **pooled WER**: total errors over all utterances divided by total reference words. This weights long utterances more, the same way the Open ASR Leaderboard and Pipecat's "Pooled WER" do. Mean of per-utterance WER is not used.

**95% CI**: 1000 bootstrap resamples of utterances with a fixed seed, percentile method. With 40 utterances (about 752 reference words per condition) the interval is wide, and two conditions or providers whose intervals overlap should not be called different.

## Character error rate (CER)

Levenshtein alignment on characters of the normalized text, with spaces kept as characters. Same pooled calculation.

## Numeric / entity error rate (`numeric_error_rate`)

Voice agents break when an STT engine drops or mishears a phone number, order ID, dollar amount, or date even if overall WER looks acceptable.

`numeric_error_counts` identifies numeric and alphanumeric entity tokens in two ways:
1. Any normalized token produced from a raw token containing a digit (such as `555-0192`, `AB-42`, `$19.50`, `2026-04-15`).
2. Spoken numeric, ordinal, currency, percentage, and unambiguous calendar-month words (`zero`..`billion`, `first`..`thousandth`, `dollar`/`dollars`, `percent`, `january`..`december`, excluding `may` and `march` because of verb ambiguity).

Errors (`sub`, `del`, and spurious numeric `ins`) are read from the full-utterance Levenshtein alignment and pooled across utterances. If a condition has zero reference numeric tokens, `numeric_error_rate` is `null` (`n/a`).

## Custom keyword error rate (`--keywords` / `keyword_error_rate`)

Pass `--keywords "term1,term2"` or `--keywords entities.txt` (one single- or multi-word phrase per line) to `twb report`.

Each non-overlapping occurrence of a target keyword phrase in the normalized reference counts as one entity:
- Intact aligned match with no internal insertions -> correct.
- All tokens deleted -> deletion.
- Any token substituted, partially deleted, or split by an internal insertion -> substitution.
- Spurious keyword occurrence in the hypothesis not aligned to a reference occurrence -> insertion (false alarm).

Pooled `KER = (S + D + I) / N_ref_occurrences`, or `null` (`n/a`) when none of the keywords appear in the reference.

## Top word confusion pairs

For each provider, `twb report` aggregates all non-equal alignment operations (`sub`, `del`, `ins`) across conditions, ranks them by count, and records the affected conditions in `top_confusions` (`report.json`, `report.md`, and `report.html`).

## WER vs. latency Pareto frontier

`pareto_frontier` evaluates providers minimizing both WER and median final latency after speech end (falling back to median time to first partial when finals are absent). A provider is marked `pareto_optimal` when no other provider has both lower-or-equal WER and lower-or-equal latency with strict improvement in at least one dimension. Computed both per condition and across shared conditions.

## Paired regression diffs (`twb diff`)

`twb diff base_report.json new_report.json` compares shared conditions across two reports for WER, CER, first-partial latency p50, final latency p50, flicker rate, and retraction rate.

When both reports contain per-utterance records (emitted by `twb report`), `twb diff` runs paired utterance bootstrap resampling (default 2000 resamples, fixed seed) over shared utterance IDs to compute 95% CIs on every delta (`new - base`, negative = improvement). A delta is flagged with `*` when its 95% CI excludes zero.

CI gates `--max-wer-regression`, `--max-latency-regression-ms`, `--max-ttfp-regression-ms`, and `--max-flicker-regression` return exit code `1` if any shared condition breaches a threshold.

## Time to first partial

Seconds from the start of speech to the first event with non-empty text (partial or final). Start of speech is `speech_start_s` in the manifest, found on the clean source audio with an energy threshold. The value is clamped at 0.

This number includes the time the caller takes to say the first word, because no engine can output a word before it has heard it. Compare it between conditions and providers, not against zero.

## Final latency after end of speech

Seconds from `speech_end_s` (end of speech in the clean source) to the arrival of the last non-empty final event. Same idea as the TTFS metric in the Pipecat STT benchmark.

The bench sends `--tail` seconds of digital silence after the speech (default 0.6 s) and then closes the stream. A provider that endpoints on silence can finalize inside that window. A provider that only finalizes on close will show roughly the tail plus its flush time. Look at **flush after stream end** to separate the two: it is the time from the last frame sent to the end of `finish()`.

## Partial stability

The caller-visible transcript at each event is the finalized segments so far plus the current partial. Consecutive identical views are dropped. For every consecutive pair of views `a -> b`:

- `retracted = len(a) - common_prefix(a, b)`, the words of `a` that were shown and then changed or removed.
- **retraction rate** = total retracted words / total words shown (the sum of `len(a)` over pairs).
- **flicker rate** = pairs with `retracted > 0` / all pairs.

Words are compared after normalization. A rate of 0 means the transcript only ever grew. This definition is the bench's own, not a published standard.

## Real-time factor

Provider compute seconds divided by audio seconds, when the provider can measure its own compute (local models). Values below 1 mean the model keeps up with real time on this machine. Hosted providers report `n/a`. Because the bench paces audio in real time, wall time is always at least the audio length, so wall time divided by audio length would say nothing.

## Empty transcripts

Utterances whose hypothesis is empty. They count as all-deletions in WER, and the number is shown so a high WER caused by a provider returning nothing is visible.

## Caveats

- Latency depends on the machine, the number of worker processes sharing the CPU, and for hosted providers the network. `run.json` records the worker count and CPU count.
- With `--no-pace` the audio is sent as fast as possible. Accuracy is still valid, latency is not.
