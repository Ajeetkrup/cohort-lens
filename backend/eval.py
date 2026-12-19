"""Thin CLI wrapper around `backend.evaluation.run_evaluation()`.

Usage:
    python -m backend.eval [--bsa 10] [--json]
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from backend.evaluation import run_evaluation
from backend.schemas import VALID_BSA_CUTOFFS, EvalMode, EvalRunResponse, SplitMetrics

MODE_ORDER: tuple[EvalMode, EvalMode, EvalMode] = (
    "structured_screen",
    "chart_strict_binary",
    "chart_with_review",
)


def _fmt_rate(value: float | None) -> str:
    if value is None:
        return "unavailable"
    return f"{value * 100:.1f}%"


def _fmt_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _format_split(split: SplitMetrics) -> list[str]:
    ref = split.reference_counts
    tr = split.traceability
    lines = [
        f"=== {split.label} [{split.split_name}] ===",
        (
            f"Reference counts: Match={ref['Match']}  Exclude={ref['Exclude']}  "
            f"Review={ref['Review']}  (gold review share: {_fmt_pct(split.gold_review_share)})"
        ),
        (
            f"Traceability: {tr.verified_spans}/{tr.total_spans} verified "
            f"({_fmt_pct(tr.verification_rate)}), contract_errors={tr.contract_errors}"
        ),
        "",
        (
            f"{'Mode':<46} {'Prec':>11} {'Rec':>11} {'TP/FP/FN':>10} "
            f"{'M/E/R':>10} {'FM':>4} {'FE':>4} {'FE-R':>5} {'Def%':>7} {'Cap':>5}"
        ),
        "-" * 121,
    ]

    for mode_key in MODE_ORDER:
        m = split.modes[mode_key]
        pc = m.predicted_counts
        if not m.review_cap_checked:
            cap_str = "n/a"
        else:
            cap_str = "FAIL" if m.review_cap_exceeded else "PASS"
        tp_fp_fn = f"{m.tp}/{m.fp}/{m.fn}"
        pred_mer = f"{pc['Match']}/{pc['Exclude']}/{pc['Review']}"
        lines.append(
            f"{m.label:<46} "
            f"{_fmt_rate(m.match_precision):>11} "
            f"{_fmt_rate(m.match_recall):>11} "
            f"{tp_fp_fn:>10} "
            f"{pred_mer:>10} "
            f"{m.false_matches:>4} "
            f"{m.false_exclusions:>4} "
            f"{m.forced_exclusions_of_gold_review:>5} "
            f"{_fmt_pct(m.deferred_share):>7} "
            f"{cap_str:>5}"
        )

    lines.append("")
    lines.append("Confusion matrices (rows=reference, cols=predicted; Match / Exclude / Review):")
    for mode_key in MODE_ORDER:
        m = split.modes[mode_key]
        cm = m.confusion_matrix
        lines.append(
            f"  {m.label}: "
            f"M={cm[0]}  E={cm[1]}  R={cm[2]}"
        )
    lines.append("")
    return lines


def format_human_report(result: EvalRunResponse) -> str:
    """Format a concise, strictly aggregate evaluation summary."""
    lines = [
        f"Cohort Lens Evaluation — BSA cutoff >= {result.bsa_cutoff}%",
        (
            f"dataset={result.dataset_version}  model={result.model_version}  "
            f"rules={result.rules_version}  duration_ms={result.duration_ms:.2f}  "
            f"timestamp={result.run_timestamp}"
        ),
        "Note: Dev and holdout are scored separately (never pooled). "
        "No patient IDs or clinical notes are emitted.",
        "",
        *_format_split(result.dev),
        *_format_split(result.holdout),
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m backend.eval",
        description="Run live Cohort Lens evaluation on dev_60 and holdout_20 separately.",
    )
    parser.add_argument(
        "--bsa",
        type=int,
        default=10,
        choices=list(VALID_BSA_CUTOFFS),
        help="Active BSA percentage cutoff (default: 10).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit clean parseable EvalRunResponse JSON only to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_evaluation(bsa_cutoff=args.bsa)
    if args.as_json:
        sys.stdout.write(result.model_dump_json(indent=2) + "\n")
    else:
        sys.stdout.write(format_human_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
