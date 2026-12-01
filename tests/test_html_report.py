import json
import re
from pathlib import Path

from twb.html_report import render_html
from twb.report import build_report


def test_html_report_is_self_contained_and_renders_real_results():
    root = Path(__file__).parent.parent / "results"
    runs = [root / "vosk", root / "whisper-base-en"]
    report = build_report(
        runs,
        only=["clean-16k", "mulaw-8k", "mulaw-8k-loss5", "mulaw-8k-snr10"],
        keywords=["stephen,question"],
    )
    html_out = render_html(report)

    # Zero external CDN or network references
    assert "http://" not in html_out
    assert "https://" not in html_out
    assert "<link rel=" not in html_out

    # Core dark lab-report sections & inline SVG Pareto plot
    assert "<!doctype html>" in html_out
    assert "--page: #10161c;" in html_out
    assert '<svg id="pareto-svg"' in html_out
    assert "<polyline points=" in html_out
    assert "<circle cx=" in html_out
    assert "vosk-small-en" in html_out
    assert "faster-whisper-base.en" in html_out
    assert "Top Word Confusion Pairs" in html_out
    assert "Utterance Error Inspector" in html_out
    assert "Key ER" in html_out

    # Embedded JSON payload parses cleanly
    m = re.search(r'<script id="twb-report-data" type="application/json">(.*?)</script>', html_out, re.S)
    assert m is not None
    embedded = json.loads(m.group(1))
    assert set(embedded["providers"]) == {"vosk-small-en", "faster-whisper-base.en"}
    assert len(embedded["providers"]["vosk-small-en"]["utterances"]) == 160


def test_html_report_escapes_script_injection_in_transcripts():
    report = {
        "twb_version": "0.1.0",
        "baseline_condition": "clean-16k",
        "condition_order": ["clean-16k"],
        "keywords": [],
        "pareto_frontier": {"overall": [], "by_condition": {}, "shared_conditions": ["clean-16k"]},
        "providers": {
            "mock<prov>": {
                "info": {"name": "mock<prov>", "tested": False, "description": "test"},
                "run": {"utterances": 1, "workers": 1, "paced_real_time": True},
                "conditions": {
                    "clean-16k": {
                        "utterances": 1,
                        "ref_words": 2,
                        "wer": 0.5,
                        "cer": 0.2,
                        "numeric_error_rate": None,
                        "empty_transcripts": 0,
                        "time_to_first_partial": None,
                        "final_latency_after_speech_end": None,
                        "retraction_rate": 0.0,
                        "flicker_rate": 0.0,
                        "wer_ci95": None,
                    }
                },
                "top_confusions": [{"op": "sub", "ref": "</script>", "hyp": "<b>x</b>", "count": 1, "conditions": ["clean-16k"]}],
                "utterances": [
                    {
                        "id": "u1@clean-16k",
                        "utterance": "u1",
                        "condition": "clean-16k",
                        "ref": "</script><img src=x onerror=alert(1)>",
                        "hyp": "safe",
                        "wer": 0.5,
                        "wer_sub": 1,
                        "wer_del": 0,
                        "wer_ins": 0,
                        "ref_words": 2,
                        "numeric_errors": 0,
                        "numeric_tokens": 0,
                        "ttfp_ms": None,
                        "final_lat_ms": None,
                        "flicker_rate": 0.0,
                        "error": None,
                    }
                ],
            }
        },
    }
    html_out = render_html(report)
    # No unescaped closing script tag inside the embedded JSON block
    m = re.search(r'<script id="twb-report-data" type="application/json">(.*?)</script>', html_out, re.S)
    assert m is not None
    assert "</script>" not in m.group(1)
    assert "mock&lt;prov&gt;" in html_out
