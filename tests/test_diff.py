import json

import pytest

from twb.cli import main
from twb.diff import diff_reports, load_report_json, render_diff_markdown, render_diff_text


def _make_report(
    provider: str,
    wer_errors: list[int],
    final_ms: list[float],
    ttfp_ms: list[float] | None = None,
    flicker_changed: list[int] | None = None,
    include_utterances: bool = True,
) -> dict:
    n = len(wer_errors)
    ref_words = 10
    ttfp_ms = ttfp_ms or [500.0] * n
    flicker_changed = flicker_changed or [1] * n
    utts = []
    for i in range(n):
        utts.append(
            {
                "id": f"u{i}@mulaw-8k",
                "utterance": f"u{i}",
                "condition": "mulaw-8k",
                "ref": "a " * ref_words,
                "hyp": "a " * ref_words,
                "wer": round(wer_errors[i] / ref_words, 4),
                "wer_sub": wer_errors[i],
                "wer_del": 0,
                "wer_ins": 0,
                "ref_words": ref_words,
                "cer_errors": wer_errors[i] * 2,
                "ref_chars": ref_words * 4,
                "numeric_errors": 0,
                "numeric_tokens": 0,
                "ttfp_ms": ttfp_ms[i],
                "final_lat_ms": final_ms[i],
                "words_shown": 10,
                "words_retracted": flicker_changed[i],
                "updates": 4,
                "changed_updates": flicker_changed[i],
                "retraction_rate": flicker_changed[i] / 10.0,
                "flicker_rate": flicker_changed[i] / 4.0,
                "error": None,
            }
        )
    tot_err = sum(wer_errors)
    tot_ref = ref_words * n
    sorted_fin = sorted(final_ms)
    sorted_tt = sorted(ttfp_ms)
    p50_fin = sorted_fin[n // 2] if n % 2 else (sorted_fin[n // 2 - 1] + sorted_fin[n // 2]) / 2
    p50_tt = sorted_tt[n // 2] if n % 2 else (sorted_tt[n // 2 - 1] + sorted_tt[n // 2]) / 2
    prov = {
        "info": {"name": provider, "tested": True, "description": "synthetic"},
        "run": {"utterances": n, "workers": 1, "paced_real_time": True},
        "conditions": {
            "mulaw-8k": {
                "utterances": n,
                "ref_words": tot_ref,
                "wer": round(tot_err / tot_ref, 4),
                "wer_sub": tot_err,
                "wer_del": 0,
                "wer_ins": 0,
                "cer": round((tot_err * 2) / (tot_ref * 4), 4),
                "empty_transcripts": 0,
                "time_to_first_partial": {"mean_ms": p50_tt, "p50_ms": p50_tt, "p95_ms": max(ttfp_ms), "n": n},
                "final_latency_after_speech_end": {
                    "mean_ms": p50_fin,
                    "p50_ms": p50_fin,
                    "p95_ms": max(final_ms),
                    "n": n,
                },
                "retraction_rate": round(sum(flicker_changed) / (10 * n), 4),
                "flicker_rate": round(sum(flicker_changed) / (4 * n), 4),
            }
        },
    }
    if include_utterances:
        prov["utterances"] = utts
    return {
        "twb_version": "0.1.0",
        "baseline_condition": "mulaw-8k",
        "condition_order": ["mulaw-8k"],
        "providers": {provider: prov},
    }


def test_diff_identical_reports_zero_delta_and_passes():
    rep = _make_report("vosk", [1, 1, 2, 1, 0, 1, 2, 1], [800.0] * 8)
    d = diff_reports(rep, rep, max_wer_regression=0.01, max_latency_regression_ms=50.0)
    assert d["passed"] is True
    assert d["failures"] == []
    c = d["comparisons"][0]["conditions"]["mulaw-8k"]
    assert c["wer"]["delta"] == 0.0
    assert c["wer"]["ci95"] == [0.0, 0.0]
    assert c["wer"]["significant"] is False
    assert c["final_p50_ms"]["delta"] == 0.0


def test_diff_detects_significant_regression_and_fails_gates():
    base = _make_report("model", [1, 1, 1, 1, 1, 1, 1, 1], [700.0] * 8, flicker_changed=[0] * 8)
    new = _make_report("model", [3, 3, 3, 3, 3, 3, 3, 3], [950.0] * 8, flicker_changed=[2] * 8)
    d = diff_reports(
        base,
        new,
        max_wer_regression=0.05,
        max_latency_regression_ms=100.0,
        max_flicker_regression=0.10,
    )
    assert d["passed"] is False
    metrics = {f["metric"] for f in d["failures"]}
    assert metrics == {"wer", "final_p50_ms", "flicker_rate"}
    c = d["comparisons"][0]["conditions"]["mulaw-8k"]
    assert c["wer"]["delta"] == pytest.approx(0.20)
    assert c["wer"]["significant"] is True
    assert c["wer"]["ci95"][0] > 0.0
    assert c["final_p50_ms"]["delta"] == pytest.approx(250.0)
    assert c["ci_method"] == "paired_utterance_bootstrap"
    txt = render_diff_text(d)
    md = render_diff_markdown(d)
    assert "RESULT: FAIL" in txt
    assert "## Threshold violations" in md


def test_diff_pairs_single_providers_with_different_names():
    base = _make_report("model-v1", [2, 2, 2, 2, 2, 2], [900.0] * 6)
    new = _make_report("model-v2", [1, 1, 1, 1, 1, 1], [700.0] * 6)
    d = diff_reports(base, new, max_wer_regression=0.0, max_latency_regression_ms=0.0)
    assert d["passed"] is True
    assert d["comparisons"][0]["label"] == "model-v1 -> model-v2"
    c = d["comparisons"][0]["conditions"]["mulaw-8k"]
    assert c["wer"]["delta"] == pytest.approx(-0.10)
    assert c["wer"]["significant"] is True


def test_diff_handles_legacy_reports_without_utterances():
    base = _make_report("vosk", [1, 1, 1, 1], [800.0] * 4, include_utterances=False)
    new = _make_report("vosk", [2, 2, 2, 2], [900.0] * 4, include_utterances=False)
    d = diff_reports(base, new, max_wer_regression=0.05)
    assert d["passed"] is False
    c = d["comparisons"][0]["conditions"]["mulaw-8k"]
    assert c["ci_method"] == "none"
    assert c["wer"]["ci95"] is None
    assert c["wer"]["delta"] == pytest.approx(0.10)


def test_cli_diff_exit_codes_and_output_formats(tmp_path, capsys):
    base = _make_report("vosk", [1, 1, 1, 1, 1, 1], [800.0] * 6)
    worse = _make_report("vosk", [3, 3, 3, 3, 3, 3], [1100.0] * 6)
    b_path = tmp_path / "base" / "report.json"
    n_path = tmp_path / "new" / "report.json"
    b_path.parent.mkdir()
    n_path.parent.mkdir()
    b_path.write_text(json.dumps(base))
    n_path.write_text(json.dumps(worse))

    assert load_report_json(b_path.parent)["baseline_condition"] == "mulaw-8k"

    # Pass when thresholds are generous (and test directory auto-resolution)
    rc_pass = main(
        ["diff", str(b_path.parent), str(n_path.parent), "--max-wer-regression", "0.5", "--max-latency-regression-ms", "500"]
    )
    assert rc_pass == 0
    assert "RESULT: PASS" in capsys.readouterr().out

    # Fail with exit code 1 when threshold breached, write markdown & json
    md_out = tmp_path / "diff.md"
    rc_fail = main(
        [
            "diff",
            str(b_path),
            str(n_path),
            "--max-wer-regression",
            "0.05",
            "--max-latency-regression-ms",
            "100",
            "--format",
            "markdown",
            "--out",
            str(md_out),
        ]
    )
    assert rc_fail == 1
    out = capsys.readouterr().out
    assert "# twb diff" in out
    assert md_out.exists() and "FAIL" in md_out.read_text()

    # JSON output mode
    rc_json = main(["diff", str(b_path), str(n_path), "--format", "json"])
    assert rc_json == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["passed"] is True
