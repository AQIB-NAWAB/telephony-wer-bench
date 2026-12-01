"""Score run directories and write JSON, Markdown, HTML and charts."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from . import __version__
from .metrics import (
    EditCounts,
    Event,
    Summary,
    align_tokens,
    cer_counts,
    confusion_pairs,
    final_latency,
    final_text,
    keyword_error_counts,
    numeric_error_counts,
    pareto_frontier,
    partial_stability,
    time_to_first_partial,
    wer_counts,
)
from .normalize import normalize


def load_keywords(specs: Sequence[str] | str | None) -> list[str]:
    """Parse ``--keywords`` specs: either file paths (one term per line) or comma-separated terms."""
    if not specs:
        return []
    items = [specs] if isinstance(specs, str) else list(specs)
    terms: list[str] = []
    for raw in items:
        p = Path(raw)
        if p.is_file():
            for line in p.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    terms.append(line)
        else:
            for part in raw.split(","):
                part = part.strip()
                if part:
                    terms.append(part)
    # preserve order, deduplicate by normalized form
    seen: set[str] = set()
    out: list[str] = []
    for t in terms:
        norm = normalize(t)
        if norm and norm not in seen:
            seen.add(norm)
            out.append(t)
    return out


def load_run(run_dir: str | Path) -> tuple[dict, list[dict]]:
    d = Path(run_dir)
    meta = json.loads((d / "run.json").read_text())
    rows = [json.loads(x) for x in (d / "results.jsonl").read_text().splitlines() if x.strip()]
    return meta, rows


def score_row(row: dict, keywords: Sequence[str] | None = None) -> dict:
    """Per-utterance metrics for one result row."""
    events = [Event.from_dict(e) for e in row.get("events", [])]
    hyp = final_text(events)
    ref = row["text"]
    wc = wer_counts(ref, hyp)
    cc = cer_counts(ref, hyp)
    nc = numeric_error_counts(ref, hyp)
    kc = keyword_error_counts(ref, hyp, keywords) if keywords else EditCounts()
    alignment = align_tokens(normalize(ref).split(), normalize(hyp).split())
    st = partial_stability(events)
    audio_s = row.get("audio_s") or row.get("duration_s")
    compute = row.get("compute_s")
    utt = row.get("utterance") or row["id"].split("@", 1)[0]
    return {
        "id": row["id"],
        "utterance": utt,
        "condition": row["condition"],
        "ref": ref,
        "hyp": hyp,
        "wer_counts": wc,
        "cer_counts": cc,
        "numeric_counts": nc,
        "keyword_counts": kc,
        "has_keywords": bool(keywords),
        "alignment": alignment,
        "ttfp": time_to_first_partial(events, row["speech_start_s"]),
        "final_lat": final_latency(events, row["speech_end_s"]),
        "flush": None if "done_t" not in row else max(0.0, row["done_t"] - row["stream_end_t"]),
        "rtf": None if compute is None or not audio_s else compute / audio_s,
        "stability": st,
        "error": row.get("error"),
    }


def _utterance_record(r: dict) -> dict:
    wc = r["wer_counts"]
    cc = r["cer_counts"]
    nc = r["numeric_counts"]
    st = r["stability"]
    rec = {
        "id": r["id"],
        "utterance": r["utterance"],
        "condition": r["condition"],
        "ref": r["ref"],
        "hyp": r["hyp"],
        "wer": 0.0 if wc.ref_len == 0 and wc.errors == 0 else round(wc.rate, 4) if wc.ref_len else None,
        "wer_sub": wc.substitutions,
        "wer_del": wc.deletions,
        "wer_ins": wc.insertions,
        "ref_words": wc.ref_len,
        "cer_errors": cc.errors,
        "ref_chars": cc.ref_len,
        "numeric_errors": nc.errors,
        "numeric_tokens": nc.ref_len,
        "ttfp_ms": None if r["ttfp"] is None else round(r["ttfp"] * 1000, 1),
        "final_lat_ms": None if r["final_lat"] is None else round(r["final_lat"] * 1000, 1),
        "words_shown": st.words_shown,
        "words_retracted": st.words_retracted,
        "updates": st.updates,
        "changed_updates": st.changed_updates,
        "retraction_rate": round(st.retraction_rate, 4),
        "flicker_rate": round(st.flicker_rate, 4),
        "error": r["error"],
    }
    if r["has_keywords"]:
        kc = r["keyword_counts"]
        rec["keyword_errors"] = kc.errors
        rec["keyword_tokens"] = kc.ref_len
    return rec


def summarize(scored: list[dict], has_keywords: bool = False) -> Summary:
    s = Summary(has_keywords=has_keywords)
    for r in scored:
        if r["error"]:
            continue
        s.n += 1
        s.wer_counts += r["wer_counts"]
        s.cer_counts += r["cer_counts"]
        s.numeric_counts += r["numeric_counts"]
        if has_keywords:
            s.keyword_counts += r["keyword_counts"]
        if not r["hyp"].strip():
            s.empty += 1
        if r["ttfp"] is not None:
            s.ttfp.append(r["ttfp"])
        if r["final_lat"] is not None:
            s.final_lat.append(r["final_lat"])
        if r["flush"] is not None:
            s.flush.append(r["flush"])
        if r["rtf"] is not None:
            s.rtf.append(r["rtf"])
        s.stability += r["stability"]
    return s


def bootstrap_wer_ci(scored: list[dict], iters: int = 1000, seed: int = 0) -> tuple[float, float] | None:
    ok = [r for r in scored if not r["error"]]
    if len(ok) < 5:
        return None
    errs = np.array([r["wer_counts"].errors for r in ok], dtype=np.float64)
    refs = np.array([r["wer_counts"].ref_len for r in ok], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ok), size=(iters, len(ok)))
    vals = errs[idx].sum(axis=1) / np.maximum(refs[idx].sum(axis=1), 1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def _compute_pareto(providers: dict[str, dict], cond_order: list[str]) -> dict:
    by_cond: dict[str, list[dict]] = {}
    for cond in cond_order:
        pts: list[dict] = []
        for name, p in providers.items():
            c = p["conditions"].get(cond)
            if not c:
                continue
            fl = c.get("final_latency_after_speech_end")
            tt = c.get("time_to_first_partial")
            final_ms = fl["p50_ms"] if fl else None
            ttfp_ms = tt["p50_ms"] if tt else None
            lat_ms = final_ms if final_ms is not None else ttfp_ms
            pts.append(
                {
                    "provider": name,
                    "wer": c["wer"],
                    "latency_ms": lat_ms,
                    "final_ms": final_ms,
                    "ttfp_ms": ttfp_ms,
                    "flicker_rate": c["flicker_rate"],
                }
            )
        by_cond[cond] = pareto_frontier(pts)

    shared = [c for c in cond_order if all(c in p["conditions"] for p in providers.values())]
    overall_pts: list[dict] = []
    for name, p in providers.items():
        use = shared if shared else [c for c in cond_order if c in p["conditions"]]
        if not use:
            continue
        wers = [p["conditions"][c]["wer"] for c in use]
        finals = [
            p["conditions"][c]["final_latency_after_speech_end"]["p50_ms"]
            for c in use
            if p["conditions"][c].get("final_latency_after_speech_end")
        ]
        ttfps = [
            p["conditions"][c]["time_to_first_partial"]["p50_ms"]
            for c in use
            if p["conditions"][c].get("time_to_first_partial")
        ]
        flicks = [p["conditions"][c]["flicker_rate"] for c in use]
        final_ms = round(sum(finals) / len(finals), 1) if finals else None
        ttfp_ms = round(sum(ttfps) / len(ttfps), 1) if ttfps else None
        overall_pts.append(
            {
                "provider": name,
                "conditions_compared": len(use),
                "wer": round(sum(wers) / len(wers), 4),
                "latency_ms": final_ms if final_ms is not None else ttfp_ms,
                "final_ms": final_ms,
                "ttfp_ms": ttfp_ms,
                "flicker_rate": round(sum(flicks) / len(flicks), 4),
            }
        )
    return {
        "latency_metric": "final_latency_after_speech_end.p50_ms",
        "shared_conditions": shared,
        "by_condition": by_cond,
        "overall": pareto_frontier(overall_pts),
    }


def build_report(
    run_dirs: list[str | Path],
    baseline: str | None = None,
    only: list[str] | None = None,
    keywords: Sequence[str] | None = None,
    top_confusions: int = 20,
) -> dict:
    kw_list = load_keywords(keywords)
    providers: dict[str, dict] = {}
    for rd in run_dirs:
        meta, rows = load_run(rd)
        name = meta["provider"]["name"]
        scored = [score_row(r, keywords=kw_list) for r in rows if only is None or r["condition"] in only]
        by_cond: dict[str, list[dict]] = defaultdict(list)
        for r in scored:
            by_cond[r["condition"]].append(r)
        conds = {}
        for cond, items in by_cond.items():
            d = summarize(items, has_keywords=bool(kw_list)).to_dict()
            ci = bootstrap_wer_ci(items)
            d["wer_ci95"] = None if ci is None else [round(ci[0], 4), round(ci[1], 4)]
            d["errors"] = sum(1 for i in items if i["error"])
            conds[cond] = d
        conf = confusion_pairs(
            [(r["condition"], r["alignment"]) for r in scored if not r["error"]],
            top_n=top_confusions,
        )
        providers[name] = {
            "info": meta["provider"],
            "run": {
                k: meta[k]
                for k in (
                    "utterances",
                    "entries",
                    "workers",
                    "tail_s",
                    "paced_real_time",
                    "machine",
                    "wall_seconds",
                    "errors",
                )
                if k in meta
            },
            "conditions": conds,
            "top_confusions": conf,
            "utterances": [_utterance_record(r) for r in scored],
        }
    first = next(iter(providers.values()))
    cond_order = [c for c in only if c in first["conditions"]] if only else list(first["conditions"])
    base = baseline or (cond_order[0] if cond_order else "")
    return {
        "twb_version": __version__,
        "baseline_condition": base,
        "condition_order": cond_order,
        "keywords": kw_list,
        "pareto_frontier": _compute_pareto(providers, cond_order),
        "providers": providers,
    }


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def _ms(d: dict | None, key: str = "p50_ms") -> str:
    return "n/a" if not d else f"{d[key]:.0f}"


def render_markdown(report: dict) -> str:
    has_kw = bool(report.get("keywords"))
    lines = ["# twb report", ""]
    lines.append(
        f"Generated by telephony-wer-bench {report['twb_version']}. Baseline condition: "
        f"`{report['baseline_condition']}`."
    )
    if has_kw:
        lines.append(f"Tracked keywords ({len(report['keywords'])}): {', '.join(f'`{k}`' for k in report['keywords'])}.")
    lines.append("")
    for name, p in report["providers"].items():
        info, run = p["info"], p["run"]
        lines += [f"## {name}", ""]
        status = "run on this machine" if info.get("tested", True) else "UNTESTED adapter"
        lines.append(f"{info.get('description', '')} ({status}).")
        lines.append("")
        lines.append(
            f"Sample: {run.get('utterances', '?')} utterances per condition, {run.get('workers', '?')} worker "
            f"process(es), {run.get('machine', {}).get('cpus', '?')} CPUs, "
            f"{'real-time paced' if run.get('paced_real_time') else 'NOT real-time paced (latency is not meaningful)'}."
        )
        lines.append("")
        header = (
            "| Condition | Utts | Ref words | WER | 95% CI | CER | Num ER | "
            + ("Key ER | " if has_kw else "")
            + "First partial p50 (ms) | First partial p95 | Final after speech end p50 (ms) | "
            "Final p95 | Retraction | Flicker | Empty |"
        )
        sep = (
            "| --- | ---: | ---: | ---: | --- | ---: | ---: | "
            + ("---: | " if has_kw else "")
            + "---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        lines.append(header)
        lines.append(sep)
        for cond in report["condition_order"]:
            c = p["conditions"].get(cond)
            if not c:
                continue
            ci = c.get("wer_ci95")
            ci_s = "n/a" if not ci else f"{ci[0] * 100:.1f} to {ci[1] * 100:.1f}"
            kw_col = f"{_pct(c.get('keyword_error_rate'))} | " if has_kw else ""
            lines.append(
                f"| {cond} | {c['utterances']} | {c['ref_words']} | {_pct(c['wer'])} | {ci_s} | "
                f"{_pct(c['cer'])} | {_pct(c.get('numeric_error_rate'))} | {kw_col}"
                f"{_ms(c['time_to_first_partial'])} | {_ms(c['time_to_first_partial'], 'p95_ms')} | "
                f"{_ms(c['final_latency_after_speech_end'])} | "
                f"{_ms(c['final_latency_after_speech_end'], 'p95_ms')} | {_pct(c['retraction_rate'])} | "
                f"{_pct(c['flicker_rate'])} | {c['empty_transcripts']} |"
            )
        lines.append("")
        rtfs = [c["real_time_factor"] for c in p["conditions"].values() if c.get("real_time_factor") is not None]
        if rtfs:
            lines.append(
                "Real-time factor (provider compute seconds per audio second), mean over conditions: "
                f"{sum(rtfs) / len(rtfs):.2f}."
            )
            lines.append("")

        confs = p.get("top_confusions") or []
        if confs:
            lines += [f"### Top word confusions ({name})", ""]
            lines.append("| Op | Ref | Hyp | Count | Conditions |")
            lines.append("| --- | --- | --- | ---: | --- |")
            for item in confs[:10]:
                ref_s = f"`{item['ref']}`" if item["ref"] is not None else "—"
                hyp_s = f"`{item['hyp']}`" if item["hyp"] is not None else "—"
                conds_s = ", ".join(item["conditions"][:4])
                if len(item["conditions"]) > 4:
                    conds_s += f" (+{len(item['conditions']) - 4})"
                lines.append(f"| {item['op']} | {ref_s} | {hyp_s} | {item['count']} | {conds_s} |")
            lines.append("")

    pareto = report.get("pareto_frontier") or {}
    overall_pf = pareto.get("overall") or []
    if overall_pf:
        lines += ["## WER vs. latency Pareto frontier", ""]
        shared = pareto.get("shared_conditions") or []
        scope = (
            f"Mean across {len(shared)} shared condition(s) ({', '.join(shared)})."
            if shared
            else "Mean across each provider's evaluated conditions."
        )
        lines.append(f"{scope} Minimizes both WER and median final latency after speech end.")
        lines.append("")
        lines.append("| Provider | Mean WER | Final p50 (ms) | First partial p50 (ms) | Mean flicker | Pareto optimal |")
        lines.append("| --- | ---: | ---: | ---: | ---: | --- |")
        for pt in overall_pf:
            f_ms = "n/a" if pt.get("final_ms") is None else f"{pt['final_ms']:.0f}"
            t_ms = "n/a" if pt.get("ttfp_ms") is None else f"{pt['ttfp_ms']:.0f}"
            opt = "yes" if pt.get("pareto_optimal") else "dominated"
            lines.append(
                f"| {pt['provider']} | {_pct(pt['wer'])} | {f_ms} | {t_ms} | {_pct(pt.get('flicker_rate'))} | {opt} |"
            )
        lines.append("")

    lines += [
        "## How to read this",
        "",
        "- WER, CER, Numeric/Entity ER and Keyword ER use the normalizer in `docs/metrics.md`, applied to reference and hypothesis.",
        "- The 95% CI comes from resampling utterances 1000 times. With few utterances it is wide. "
        "Differences smaller than the interval are not evidence of a real difference.",
        "- Latencies are wall-clock seconds measured against the audio clock. They depend on the machine, "
        "the number of worker processes and, for hosted providers, the network.",
        "",
    ]
    return "\n".join(lines)


def render_text(report: dict) -> str:
    """Compact fixed-width summary for the terminal."""
    has_kw = bool(report.get("keywords"))
    out = []
    for name, p in report["providers"].items():
        run = p["run"]
        flag = "" if p["info"].get("tested", True) else "  [UNTESTED ADAPTER]"
        out.append(f"{name}  ({run.get('utterances', '?')} utterances per condition){flag}")
        kw_h = f" {'KeyER':>6}" if has_kw else ""
        out.append(
            f"  {'condition':<18} {'WER':>6} {'CER':>6} {'NumER':>6}{kw_h} {'1st partial':>12} {'final':>9} {'flicker':>8}"
        )
        for cond in report["condition_order"]:
            c = p["conditions"].get(cond)
            if not c:
                continue
            tt = c["time_to_first_partial"]
            fl = c["final_latency_after_speech_end"]
            ner = c.get("numeric_error_rate")
            ner_s = "n/a" if ner is None else f"{ner * 100:.1f}%"
            kw_s = ""
            if has_kw:
                ker = c.get("keyword_error_rate")
                kw_s = f" {('n/a' if ker is None else f'{ker * 100:.1f}%'):>6}"
            out.append(
                f"  {cond:<18} {c['wer'] * 100:>5.1f}% {c['cer'] * 100:>5.1f}% {ner_s:>6}{kw_s} "
                f"{(str(round(tt['p50_ms'])) + ' ms') if tt else 'n/a':>12} "
                f"{(str(round(fl['p50_ms'])) + ' ms') if fl else 'n/a':>9} {c['flicker_rate'] * 100:>7.1f}%"
            )
        out.append("")
    overall_pf = (report.get("pareto_frontier") or {}).get("overall") or []
    if len(overall_pf) >= 2:
        front = [pt["provider"] for pt in overall_pf if pt.get("pareto_optimal")]
        out.append(f"Pareto frontier (WER vs final p50): {', '.join(front) if front else 'none'}")
    return "\n".join(out).rstrip()


def write_report(report: dict, out_dir: str | Path, charts: bool = True) -> list[Path]:
    from .html_report import render_html

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    p = out / "report.json"
    p.write_text(json.dumps(report, indent=2) + "\n")
    paths.append(p)
    p = out / "report.md"
    p.write_text(render_markdown(report))
    paths.append(p)
    p = out / "report.html"
    p.write_text(render_html(report))
    paths.append(p)
    if charts:
        from .plots import plot_latency, plot_wer

        paths.append(plot_wer(report, out / "wer_by_condition.png"))
        paths.append(plot_latency(report, out / "latency_by_condition.png"))
    return paths
