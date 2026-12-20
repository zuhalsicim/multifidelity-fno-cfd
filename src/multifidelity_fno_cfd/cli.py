"""Command-line entry point for the multi-fidelity FNO CFD benchmark."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from multifidelity_fno_cfd.benchmark import format_markdown_tables, run_benchmark


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="multifidelity-fno-cfd",
        description=(
            "Run the fixed-budget multi-fidelity Kolmogorov CFD corpus benchmark "
            "and Laplace-regularized FNO conservation gate audit."
        ),
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed.")
    parser.add_argument(
        "--budget",
        type=float,
        default=7.5,
        help="Total CFD simulation budget in fine-solver runtime equivalents.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON report to stdout.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write verified JSON benchmark report.",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Optional path to write Markdown summary tables.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run CLI benchmark and write requested JSON or Markdown outputs."""
    parser = build_parser()
    args = parser.parse_args(argv)

    report = run_benchmark(seed=int(args.seed), budget_fine_equiv=float(args.budget))
    json_text = json.dumps(report.to_dict(), indent=2) + "\n"
    md_text = format_markdown_tables(report) + "\n"

    if args.output_json is not None:
        out_json: Path = args.output_json
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json_text, encoding="utf-8", newline="\n")

    if args.output_md is not None:
        out_md: Path = args.output_md
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md_text, encoding="utf-8", newline="\n")

    if args.json:
        print(json_text, end="")
    else:
        print(f"Benchmark completed in {report.total_wall_time_s:.2f} s (seed={report.seed}).\n")
        print(md_text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
