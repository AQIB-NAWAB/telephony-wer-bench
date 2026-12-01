"""Compare two ``twb report`` JSON files with paired bootstrap CIs and CI regression gates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_report_json(path: str | Path) -> dict:
    p = Path(path)
    if p.is_dir():
        p = p / "report.json"
    return json.loads(p.read_text())


def _resolve_provider_pairs(
    base_report: dict,
    new_report: dict,
    base_provider: str | None = None,
    new_provider: str | None = None,
) -> list[tuple[str, str]]:
    base_provs = list(base_report.get("providers", {}))
    new_provs = list(new_report.get("providers", {}))
    if not base_provs or not new_provs:
        raise ValueError("both reports must contain at least one provider")

    if base_provider or new_provider:
        bp = base_provider or (new_provider if new_provider in base_provs else (base_provs[0] if len(base_provs) == 1 else None))
        np_ = new_provider or (base_provider if base_provider in new_provs else (new_provs[0] if len(new_provs) == 1 else None))
        if bp not in base_provs:
            raise ValueError(f"base provider {bp!r} not found (available: {', '.join(base_provs)})")
        if np_ not in new_provs:
            raise ValueError(f"new provider {np_!r} not found (available: {', '.join(new_provs)})")
        return [(bp, np_)]

    shared = [name for name in base_provs if name in new_provs]
    if shared:
        return [(name, name) for name in shared]
    if len(base_provs) == 1 and len(new_provs) == 1:
        return [(base_provs[0], new_provs[0])]
    raise ValueError(
        f"no matching provider names between base ({', '.join(base_provs)}) and new ({', '.join(new_provs)}); "
        "pass --base-provider and --new-provider"
    )


def _paired_ratio_bootstrap(
    base_num: np.ndarray,
    base_den: np.ndarray,
    new_num: np.ndarray,
    new_den: np.ndarray,
    iters: int,
    seed: int,
) -> tuple[float, float] | None:
    n = len(base_num)
    if n < 2 or base_den.sum() == 0 or new_den.sum() == 0:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(iters, n))
    b_rate = base_num[idx].sum(axis=1) / np.maximum(base_den[idx].sum(axis=1), 1.0)
    n_rate = new_num[idx].sum(axis=1) / np.maximum(new_den[idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(n_rate - b_rate, [2.5, 97.5])
    return float(lo), float(hi)


def _paired_median_bootstrap(
    base_vals: np.ndarray,
    new_vals: np.ndarray,
    iters: int,
    seed: int,
) -> tuple[float, float] | None:
    n = len(base_vals)
    if n < 2:
        return None
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(iters, n))
    deltas = np.median(new_vals[idx], axis=1) - np.median(base_vals[idx], axis=1)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(lo), float(hi)


def _ci_dict(
    base_val: float | None,
    new_val: float | None,
    ci: tuple[float, float] | None,
    digits: int = 4,
) -> dict:
    delta = None if base_val is None or new_val is None else round(new_val - base_val, digits)
    ci_list = None if ci is None else [round(ci[0], digits), round(ci[1], digits)]
    sig = bool(ci is not None and (ci[0] > 0.0 or ci[1] < 0.0))
    return {
        "base": None if base_val is None else round(base_val, digits),
        "new": None if new_val is None else round(new_val, digits),
        "delta": delta,
        "ci95": ci_list,
        "significant": sig,
    }


def _pair_utterances(base_utts: list[dict], new_utts: list[dict], cond: str | None = None) -> list[tuple[dict, dict]]:
    def key(u: dict) -> tuple[str, str]:
        return (u.get("condition", ""), u.get("utterance") or u.get("id", ""))

    b_map = {
        key(u): u
        for u in base_utts
        if not u.get("error") and (cond is None or u.get("condition") == cond)
    }
    pairs: list[tuple[dict, dict]] = []
    for u in new_utts:
        if u.get("error"):
            continue
        if cond is not None and u.get("condition") != cond:
            continue
        k = key(u)
        if k in b_map:
            pairs.append((b_map[k], u))
    return pairs


def _compare_pairs(
    base_cond: dict,
    new_cond: dict,
    paired_utts: list[tuple[dict, dict]],
    iters: int,
    seed: int,
) -> dict:
    b_ttfp = (base_cond.get("time_to_first_partial") or {}).get("p50_ms")
    n_ttfp = (new_cond.get("time_to_first_partial") or {}).get("p50_ms")
    b_final = (base_cond.get("final_latency_after_speech_end") or {}).get("p50_ms")
    n_final = (new_cond.get("final_latency_after_speech_end") or {}).get("p50_ms")

    wer_ci = cer_ci = ttfp_ci = final_ci = flicker_ci = retraction_ci = None
    if len(paired_utts) >= 2:
        b_err = np.array([b["wer_sub"] + b["wer_del"] + b["wer_ins"] for b, _ in paired_utts], dtype=np.float64)
        b_ref = np.array([b["ref_words"] for b, _ in paired_utts], dtype=np.float64)
        n_err = np.array([n["wer_sub"] + n["wer_del"] + n["wer_ins"] for _, n in paired_utts], dtype=np.float64)
        n_ref = np.array([n["ref_words"] for _, n in paired_utts], dtype=np.float64)
        wer_ci = _paired_ratio_bootstrap(b_err, b_ref, n_err, n_ref, iters, seed)

        b_cerr = np.array([b.get("cer_errors", 0) for b, _ in paired_utts], dtype=np.float64)
        b_cref = np.array([b.get("ref_chars", 0) for b, _ in paired_utts], dtype=np.float64)
        n_cerr = np.array([n.get("cer_errors", 0) for _, n in paired_utts], dtype=np.float64)
        n_cref = np.array([n.get("ref_chars", 0) for _, n in paired_utts], dtype=np.float64)
        cer_ci = _paired_ratio_bootstrap(b_cerr, b_cref, n_cerr, n_cref, iters, seed + 1)

        ttfp_pairs = [(b["ttfp_ms"], n["ttfp_ms"]) for b, n in paired_utts if b.get("ttfp_ms") is not None and n.get("ttfp_ms") is not None]
        if len(ttfp_pairs) >= 2:
            ttfp_ci = _paired_median_bootstrap(
                np.array([x for x, _ in ttfp_pairs], dtype=np.float64),
                np.array([y for _, y in ttfp_pairs], dtype=np.float64),
                iters,
                seed + 2,
            )

        fin_pairs = [(b["final_lat_ms"], n["final_lat_ms"]) for b, n in paired_utts if b.get("final_lat_ms") is not None and n.get("final_lat_ms") is not None]
        if len(fin_pairs) >= 2:
            final_ci = _paired_median_bootstrap(
                np.array([x for x, _ in fin_pairs], dtype=np.float64),
                np.array([y for _, y in fin_pairs], dtype=np.float64),
                iters,
                seed + 3,
            )

        b_chg = np.array([b.get("changed_updates", 0) for b, _ in paired_utts], dtype=np.float64)
        b_upd = np.array([b.get("updates", 0) for b, _ in paired_utts], dtype=np.float64)
        n_chg = np.array([n.get("changed_updates", 0) for _, n in paired_utts], dtype=np.float64)
        n_upd = np.array([n.get("updates", 0) for _, n in paired_utts], dtype=np.float64)
        flicker_ci = _paired_ratio_bootstrap(b_chg, b_upd, n_chg, n_upd, iters, seed + 4)

        b_ret = np.array([b.get("words_retracted", 0) for b, _ in paired_utts], dtype=np.float64)
        b_shw = np.array([b.get("words_shown", 0) for b, _ in paired_utts], dtype=np.float64)
        n_ret = np.array([n.get("words_retracted", 0) for _, n in paired_utts], dtype=np.float64)
        n_shw = np.array([n.get("words_shown", 0) for _, n in paired_utts], dtype=np.float64)
        retraction_ci = _paired_ratio_bootstrap(b_ret, b_shw, n_ret, n_shw, iters, seed + 5)

    return {
        "paired_utterances": len(paired_utts),
        "ci_method": "paired_utterance_bootstrap" if len(paired_utts) >= 2 else "none",
        "wer": _ci_dict(base_cond.get("wer"), new_cond.get("wer"), wer_ci, digits=4),
        "cer": _ci_dict(base_cond.get("cer"), new_cond.get("cer"), cer_ci, digits=4),
        "ttfp_p50_ms": _ci_dict(b_ttfp, n_ttfp, ttfp_ci, digits=1),
        "final_p50_ms": _ci_dict(b_final, n_final, final_ci, digits=1),
        "flicker_rate": _ci_dict(base_cond.get("flicker_rate"), new_cond.get("flicker_rate"), flicker_ci, digits=4),
        "retraction_rate": _ci_dict(
            base_cond.get("retraction_rate"), new_cond.get("retraction_rate"), retraction_ci, digits=4
        ),
    }


def diff_reports(
    base_report: dict,
    new_report: dict,
    *,
    base_provider: str | None = None,
    new_provider: str | None = None,
    only: list[str] | None = None,
    max_wer_regression: float | None = None,
    max_latency_regression_ms: float | None = None,
    max_ttfp_regression_ms: float | None = None,
    max_flicker_regression: float | None = None,
    bootstrap_iters: int = 2000,
    seed: int = 0,
) -> dict:
    """Compare two benchmark reports across shared conditions and check regression gates."""
    pairs = _resolve_provider_pairs(base_report, new_report, base_provider, new_provider)
    comparisons: list[dict] = []
    failures: list[dict] = []

    for bp, np_ in pairs:
        b_prov = base_report["providers"][bp]
        n_prov = new_report["providers"][np_]
        b_order = base_report.get("condition_order") or list(b_prov["conditions"])
        shared_conds = [c for c in b_order if c in b_prov["conditions"] and c in n_prov["conditions"]]
        for c in b_prov["conditions"]:
            if c in n_prov["conditions"] and c not in shared_conds:
                shared_conds.append(c)
        if only:
            shared_conds = [c for c in only if c in shared_conds]
        if not shared_conds:
            raise ValueError(f"no shared conditions between {bp!r} and {np_!r}")

        b_utts = b_prov.get("utterances") or []
        n_utts = n_prov.get("utterances") or []
        pair_label = bp if bp == np_ else f"{bp} -> {np_}"

        cond_diffs: dict[str, dict] = {}
        for idx, cond in enumerate(shared_conds):
            paired = _pair_utterances(b_utts, n_utts, cond=cond)
            cd = _compare_pairs(
                b_prov["conditions"][cond],
                n_prov["conditions"][cond],
                paired,
                iters=bootstrap_iters,
                seed=seed + idx * 17,
            )
            cond_diffs[cond] = cd

            # Regression gate checks
            if max_wer_regression is not None and cd["wer"]["delta"] is not None and cd["wer"]["delta"] > max_wer_regression:
                failures.append(
                    {
                        "pair": pair_label,
                        "condition": cond,
                        "metric": "wer",
                        "base": cd["wer"]["base"],
                        "new": cd["wer"]["new"],
                        "delta": cd["wer"]["delta"],
                        "threshold": max_wer_regression,
                        "message": (
                            f"{pair_label} [{cond}]: WER regressed by {cd['wer']['delta'] * 100:+.2f} pp "
                            f"(limit +{max_wer_regression * 100:.2f} pp)"
                        ),
                    }
                )

            if max_latency_regression_ms is not None:
                lat_metric = "final_p50_ms" if cd["final_p50_ms"]["delta"] is not None else "ttfp_p50_ms"
                lat_d = cd[lat_metric]["delta"]
                if lat_d is not None and lat_d > max_latency_regression_ms:
                    failures.append(
                        {
                            "pair": pair_label,
                            "condition": cond,
                            "metric": lat_metric,
                            "base": cd[lat_metric]["base"],
                            "new": cd[lat_metric]["new"],
                            "delta": lat_d,
                            "threshold": max_latency_regression_ms,
                            "message": (
                                f"{pair_label} [{cond}]: {lat_metric} regressed by {lat_d:+.1f} ms "
                                f"(limit +{max_latency_regression_ms:.1f} ms)"
                            ),
                        }
                    )

            if (
                max_ttfp_regression_ms is not None
                and cd["ttfp_p50_ms"]["delta"] is not None
                and cd["ttfp_p50_ms"]["delta"] > max_ttfp_regression_ms
            ):
                tt_d = cd["ttfp_p50_ms"]["delta"]
                failures.append(
                    {
                        "pair": pair_label,
                        "condition": cond,
                        "metric": "ttfp_p50_ms",
                        "base": cd["ttfp_p50_ms"]["base"],
                        "new": cd["ttfp_p50_ms"]["new"],
                        "delta": tt_d,
                        "threshold": max_ttfp_regression_ms,
                        "message": (
                            f"{pair_label} [{cond}]: ttfp_p50_ms regressed by {tt_d:+.1f} ms "
                            f"(limit +{max_ttfp_regression_ms:.1f} ms)"
                        ),
                    }
                )

            if (
                max_flicker_regression is not None
                and cd["flicker_rate"]["delta"] is not None
                and cd["flicker_rate"]["delta"] > max_flicker_regression
            ):
                fl_d = cd["flicker_rate"]["delta"]
                failures.append(
                    {
                        "pair": pair_label,
                        "condition": cond,
                        "metric": "flicker_rate",
                        "base": cd["flicker_rate"]["base"],
                        "new": cd["flicker_rate"]["new"],
                        "delta": fl_d,
                        "threshold": max_flicker_regression,
                        "message": (
                            f"{pair_label} [{cond}]: flicker_rate regressed by {fl_d * 100:+.2f} pp "
                            f"(limit +{max_flicker_regression * 100:.2f} pp)"
                        ),
                    }
                )

        # Pooled overall summary across shared conditions
        all_paired = [
            p
            for c in shared_conds
            for p in _pair_utterances(b_utts, n_utts, cond=c)
        ]
        overall_base = _aggregate_conditions(b_prov["conditions"], shared_conds)
        overall_new = _aggregate_conditions(n_prov["conditions"], shared_conds)
        overall = _compare_pairs(overall_base, overall_new, all_paired, iters=bootstrap_iters, seed=seed + 999)

        comparisons.append(
            {
                "base_provider": bp,
                "new_provider": np_,
                "label": pair_label,
                "shared_conditions": shared_conds,
                "conditions": cond_diffs,
                "overall": overall,
            }
        )

    return {
        "thresholds": {
            "max_wer_regression": max_wer_regression,
            "max_latency_regression_ms": max_latency_regression_ms,
            "max_ttfp_regression_ms": max_ttfp_regression_ms,
            "max_flicker_regression": max_flicker_regression,
        },
        "passed": len(failures) == 0,
        "failures": failures,
        "comparisons": comparisons,
    }


def _aggregate_conditions(conds: dict[str, dict], names: list[str]) -> dict:
    wers = [conds[c]["wer"] for c in names]
    cers = [conds[c]["cer"] for c in names]
    flicks = [conds[c]["flicker_rate"] for c in names]
    rets = [conds[c]["retraction_rate"] for c in names]
    ttfps = [conds[c]["time_to_first_partial"]["p50_ms"] for c in names if conds[c].get("time_to_first_partial")]
    finals = [
        conds[c]["final_latency_after_speech_end"]["p50_ms"]
        for c in names
        if conds[c].get("final_latency_after_speech_end")
    ]
    return {
        "wer": sum(wers) / len(wers),
        "cer": sum(cers) / len(cers),
        "flicker_rate": sum(flicks) / len(flicks),
        "retraction_rate": sum(rets) / len(rets),
        "time_to_first_partial": {"p50_ms": sum(ttfps) / len(ttfps)} if ttfps else None,
        "final_latency_after_speech_end": {"p50_ms": sum(finals) / len(finals)} if finals else None,
    }


def _fmt_pp(entry: dict, include_ci: bool = True) -> str:
    d = entry.get("delta")
    if d is None:
        return "n/a"
    s = f"{d * 100:+.1f}pp"
    if entry.get("significant"):
        s += "*"
    if include_ci and entry.get("ci95") is not None:
        lo, hi = entry["ci95"]
        s += f" [{lo * 100:+.1f}, {hi * 100:+.1f}]"
    return s


def _fmt_ms(entry: dict, include_ci: bool = True) -> str:
    d = entry.get("delta")
    if d is None:
        return "n/a"
    s = f"{d:+.0f}ms"
    if entry.get("significant"):
        s += "*"
    if include_ci and entry.get("ci95") is not None:
        lo, hi = entry["ci95"]
        s += f" [{lo:+.0f}, {hi:+.0f}]"
    return s


def render_diff_text(diff: dict) -> str:
    """Compact fixed-width terminal diff summary."""
    lines: list[str] = []
    for comp in diff["comparisons"]:
        lines.append(f"diff: {comp['label']}  ({len(comp['shared_conditions'])} shared condition(s))")
        lines.append(
            f"  {'condition':<18} {'WER delta (95% CI)':<26} {'CER delta':>11} "
            f"{'1st partial':>12} {'final p50':>12} {'flicker':>10}"
        )
        for cond in comp["shared_conditions"]:
            c = comp["conditions"][cond]
            lines.append(
                f"  {cond:<18} {_fmt_pp(c['wer'], True):<26} {_fmt_pp(c['cer'], False):>11} "
                f"{_fmt_ms(c['ttfp_p50_ms'], False):>12} {_fmt_ms(c['final_p50_ms'], False):>12} "
                f"{_fmt_pp(c['flicker_rate'], False):>10}"
            )
        ov = comp["overall"]
        lines.append(
            f"  {'OVERALL (mean)':<18} {_fmt_pp(ov['wer'], True):<26} {_fmt_pp(ov['cer'], False):>11} "
            f"{_fmt_ms(ov['ttfp_p50_ms'], False):>12} {_fmt_ms(ov['final_p50_ms'], False):>12} "
            f"{_fmt_pp(ov['flicker_rate'], False):>10}"
        )
        if ov["ci_method"] == "none":
            lines.append("  note: paired utterance data absent; regenerate reports with current twb for paired CIs.")
        else:
            lines.append("  * 95% paired utterance bootstrap CI excludes 0 (negative delta = improvement).")
        lines.append("")

    if diff["passed"]:
        lines.append("RESULT: PASS (no regression thresholds exceeded)")
    else:
        lines.append(f"RESULT: FAIL ({len(diff['failures'])} regression(s) exceeded threshold)")
        for f in diff["failures"]:
            lines.append(f"  - {f['message']}")
    return "\n".join(lines)


def render_diff_markdown(diff: dict) -> str:
    """GitHub-flavored Markdown diff report."""
    lines = ["# twb diff", ""]
    status = "PASS" if diff["passed"] else f"FAIL ({len(diff['failures'])} regression(s))"
    lines.append(f"Status: **{status}**")
    lines.append("")
    for comp in diff["comparisons"]:
        lines += [f"## {comp['label']}", ""]
        lines.append(
            "| Condition | Base WER | New WER | WER delta (95% CI) | CER delta (95% CI) | "
            "First partial p50 delta | Final p50 delta | Flicker delta |"
        )
        lines.append("| --- | ---: | ---: | --- | --- | --- | --- | --- |")
        for cond in comp["shared_conditions"]:
            c = comp["conditions"][cond]
            bw = "n/a" if c["wer"]["base"] is None else f"{c['wer']['base'] * 100:.1f}%"
            nw = "n/a" if c["wer"]["new"] is None else f"{c['wer']['new'] * 100:.1f}%"
            lines.append(
                f"| {cond} | {bw} | {nw} | {_fmt_pp(c['wer'])} | {_fmt_pp(c['cer'])} | "
                f"{_fmt_ms(c['ttfp_p50_ms'])} | {_fmt_ms(c['final_p50_ms'])} | {_fmt_pp(c['flicker_rate'])} |"
            )
        ov = comp["overall"]
        bw = "n/a" if ov["wer"]["base"] is None else f"{ov['wer']['base'] * 100:.1f}%"
        nw = "n/a" if ov["wer"]["new"] is None else f"{ov['wer']['new'] * 100:.1f}%"
        lines.append(
            f"| **Overall** | **{bw}** | **{nw}** | **{_fmt_pp(ov['wer'])}** | **{_fmt_pp(ov['cer'])}** | "
            f"**{_fmt_ms(ov['ttfp_p50_ms'])}** | **{_fmt_ms(ov['final_p50_ms'])}** | **{_fmt_pp(ov['flicker_rate'])}** |"
        )
        lines.append("")

    if diff["failures"]:
        lines += ["## Threshold violations", ""]
        for f in diff["failures"]:
            lines.append(f"- {f['message']}")
        lines.append("")
    return "\n".join(lines)
