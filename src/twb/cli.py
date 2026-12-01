"""Command line entry point: ``twb``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__


def _parse_opts(pairs: list[str]) -> dict:
    out: dict = {}
    for p in pairs or []:
        if "=" not in p:
            raise SystemExit(f"--opt expects key=value, got {p!r}")
        k, v = p.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def cmd_fetch(args: argparse.Namespace) -> int:
    from .datasets import LIBRISPEECH_CITATION, fetch_librispeech

    items = fetch_librispeech(args.out, n=args.n, seed=args.seed, min_s=args.min_s, max_s=args.max_s,
                              tarball=args.tarball)
    print(f"wrote {len(items)} utterances to {args.out}")
    print("Source: LibriSpeech test-clean, CC BY 4.0.")
    print(LIBRISPEECH_CITATION)
    return 0


def cmd_prepare(args: argparse.Namespace) -> int:
    from .conditions import load_conditions
    from .datasets import bundled_sample_dir, load_source
    from .prepare import prepare

    cond_path = args.conditions
    if cond_path is None:
        raise SystemExit("pass --conditions path/to/conditions.yaml (see examples/conditions.yaml)")
    items = load_source(args.source)
    if args.limit:
        items = items[: args.limit]
    conds = load_conditions(cond_path)
    src_name = str(args.source or bundled_sample_dir())
    manifest = prepare(items, conds, args.out, seed=args.seed, source_name=src_name)
    print(f"prepared {len(items)} utterances x {len(conds)} conditions -> {manifest}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from .runner import run_manifest

    spec = {"name": args.provider, "options": _parse_opts(args.opt)}

    def progress(k: int, n: int) -> None:
        if k % 10 == 0 or k == n:
            print(f"  {k}/{n}", file=sys.stderr, flush=True)

    out = run_manifest(args.manifest, spec, args.out, workers=args.workers, tail_s=args.tail,
                       pace=not args.no_pace, limit=args.limit, only=args.only, progress=progress)
    meta = json.loads((Path(out) / "run.json").read_text())
    print(f"run finished in {meta['wall_seconds']}s, {meta['errors']} errors -> {out}")
    if args.no_pace:
        print("warning: --no-pace was used, so latency numbers are not meaningful", file=sys.stderr)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from .report import build_report, render_text, write_report

    report = build_report(args.runs, baseline=args.baseline, only=args.only, keywords=args.keywords)
    paths = write_report(report, args.out, charts=not args.no_charts)
    print(render_text(report))
    print("\nwrote:")
    for p in paths:
        print(f"  {p}")
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    from .diff import diff_reports, load_report_json, render_diff_markdown, render_diff_text

    base_rep = load_report_json(args.base)
    new_rep = load_report_json(args.new)
    res = diff_reports(
        base_rep,
        new_rep,
        base_provider=args.base_provider,
        new_provider=args.new_provider,
        only=args.only,
        max_wer_regression=args.max_wer_regression,
        max_latency_regression_ms=args.max_latency_regression_ms,
        max_ttfp_regression_ms=args.max_ttfp_regression_ms,
        max_flicker_regression=args.max_flicker_regression,
        bootstrap_iters=args.bootstrap_iters,
        seed=args.seed,
    )
    if args.format == "json":
        rendered = json.dumps(res, indent=2) + "\n"
    elif args.format == "markdown":
        rendered = render_diff_markdown(res)
    else:
        rendered = render_diff_text(res)
    print(rendered, end="" if rendered.endswith("\n") else "\n")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered if rendered.endswith("\n") else rendered + "\n")
    return 0 if res["passed"] else 1


def cmd_providers(args: argparse.Namespace) -> int:
    from .providers import PROVIDERS, make_provider

    for name in PROVIDERS:
        try:
            p = make_provider(name)
            status = "ready" if p.tested else "ready (adapter untested)"
        except Exception as exc:
            status = f"not available: {exc}"
        print(f"{name:16s} {status}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="twb", description="Telephony WER bench for streaming speech-to-text.")
    p.add_argument("--version", action="version", version=f"twb {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download LibriSpeech test-clean and keep a small sample")
    f.add_argument("--out", default="twb-data/librispeech")
    f.add_argument("-n", type=int, default=40)
    f.add_argument("--seed", type=int, default=7)
    f.add_argument("--min-s", type=float, default=3.0)
    f.add_argument("--max-s", type=float, default=12.0)
    f.add_argument("--tarball", help="use a local test-clean.tar.gz instead of downloading")
    f.set_defaults(fn=cmd_fetch)

    pr = sub.add_parser("prepare", help="apply telephony conditions to a source set")
    pr.add_argument("--source", help="folder with source.jsonl or transcripts.tsv (default: bundled sample)")
    pr.add_argument("--conditions", help="conditions YAML")
    pr.add_argument("--out", default="twb-data/prepared")
    pr.add_argument("--seed", type=int, default=1234)
    pr.add_argument("--limit", type=int, help="use only the first N utterances")
    pr.set_defaults(fn=cmd_prepare)

    r = sub.add_parser("run", help="stream a prepared set to a provider")
    r.add_argument("manifest", help="manifest.jsonl or the prepared folder")
    r.add_argument("--provider", required=True)
    r.add_argument("--opt", action="append", default=[], help="provider option key=value (repeatable)")
    r.add_argument("--out", default="twb-runs/run")
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--tail", type=float, default=0.6, help="seconds of silence sent after the audio")
    r.add_argument("--no-pace", action="store_true", help="send audio as fast as possible (debug only)")
    r.add_argument("--limit", type=int)
    r.add_argument("--only", nargs="+", help="run only these condition names")
    r.set_defaults(fn=cmd_run)

    rp = sub.add_parser("report", help="score run folders and write JSON, Markdown, HTML and charts")
    rp.add_argument("runs", nargs="+", help="run folders written by `twb run`")
    rp.add_argument("--out", default="twb-report")
    rp.add_argument("--baseline", help="baseline condition name (default: first condition)")
    rp.add_argument("--only", nargs="+", help="report only these condition names, in this order")
    rp.add_argument(
        "--keywords",
        action="append",
        default=None,
        help="comma-separated keywords/phrases or path to a newline-delimited entity list (repeatable)",
    )
    rp.add_argument("--no-charts", action="store_true")
    rp.set_defaults(fn=cmd_report)

    df = sub.add_parser("diff", help="compare two report.json files with paired bootstrap CIs and CI gates")
    df.add_argument("base", help="baseline report.json (or report directory)")
    df.add_argument("new", help="candidate report.json (or report directory)")
    df.add_argument("--base-provider", help="provider name in baseline report")
    df.add_argument("--new-provider", help="provider name in candidate report")
    df.add_argument("--only", nargs="+", help="compare only these condition names")
    df.add_argument(
        "--max-wer-regression",
        type=float,
        help="fail with exit code 1 if WER increases by more than this fraction (e.g. 0.02 for +2 pp)",
    )
    df.add_argument(
        "--max-latency-regression-ms",
        type=float,
        help="fail with exit code 1 if final latency p50 increases by more than this many ms",
    )
    df.add_argument(
        "--max-ttfp-regression-ms",
        type=float,
        help="fail with exit code 1 if first-partial latency p50 increases by more than this many ms",
    )
    df.add_argument(
        "--max-flicker-regression",
        type=float,
        help="fail with exit code 1 if flicker rate increases by more than this fraction",
    )
    df.add_argument("--bootstrap-iters", type=int, default=2000, help="paired bootstrap resamples (default 2000)")
    df.add_argument("--seed", type=int, default=0, help="bootstrap RNG seed")
    df.add_argument("--format", choices=("text", "markdown", "json"), default="text")
    df.add_argument("--out", help="optional path to write the rendered diff")
    df.set_defaults(fn=cmd_diff)

    pv = sub.add_parser("providers", help="list providers and whether they can start here")
    pv.set_defaults(fn=cmd_providers)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
