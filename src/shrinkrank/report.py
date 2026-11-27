"""Plain-text and CSV rendering for the command line."""

from __future__ import annotations

import csv
import io
from collections.abc import Sequence

from shrinkrank.drift import DriftResult
from shrinkrank.impact import QueueRow
from shrinkrank.outliers import OutlierRow


def format_table(headers: Sequence[str], rows: Sequence[Sequence[str]], left: int = 1) -> str:
    """Fixed-width table; the first ``left`` columns are left-aligned, the rest right-aligned."""
    widths = [max(len(str(c)) for c in col) for col in zip(headers, *rows, strict=False)]

    def line(cells: Sequence[str]) -> str:
        parts = [
            str(c).ljust(w) if i < left else str(c).rjust(w)
            for i, (c, w) in enumerate(zip(cells, widths, strict=True))
        ]
        return "  ".join(parts).rstrip()

    rule = "  ".join("-" * w for w in widths)
    return "\n".join([line(headers), rule, *(line(r) for r in rows)])


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def queue_text(rows: Sequence[QueueRow], level: float) -> str:
    pct = int(round(level * 100))
    headers = [
        "#",
        "rule",
        "alerts/wk",
        "raw non-act",
        f"EB non-act ({pct}% interval)",
        "median min",
        "wasted min/wk (interval)",
    ]
    body = [
        [
            str(r.rank),
            r.rule_id,
            f"{r.alerts_per_week:.1f}",
            _pct(r.raw_non_actionable),
            f"{_pct(r.eb_non_actionable)} [{_pct(r.eb_lo)}, {_pct(r.eb_hi)}]",
            f"{r.median_minutes:.1f}",
            f"{r.wasted:.0f} [{r.wasted_lo:.0f}, {r.wasted_hi:.0f}]",
        ]
        for r in rows
    ]
    return format_table(headers, body, left=2)


def queue_csv(rows: Sequence[QueueRow]) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        [
            "rank",
            "rule_id",
            "alerts_per_week",
            "raw_non_actionable",
            "eb_non_actionable",
            "eb_lo",
            "eb_hi",
            "median_minutes",
            "wasted_per_week",
            "wasted_lo",
            "wasted_hi",
        ]
    )
    for r in rows:
        writer.writerow(
            [
                r.rank,
                r.rule_id,
                f"{r.alerts_per_week:.3f}",
                f"{r.raw_non_actionable:.4f}",
                f"{r.eb_non_actionable:.4f}",
                f"{r.eb_lo:.4f}",
                f"{r.eb_hi:.4f}",
                f"{r.median_minutes:.2f}",
                f"{r.wasted:.2f}",
                f"{r.wasted_lo:.2f}",
                f"{r.wasted_hi:.2f}",
            ]
        )
    return out.getvalue()


def outliers_text(rows: Sequence[OutlierRow]) -> str:
    headers = ["rule", "tenant", "tp/n", "expected", "p", "adj p"]
    body = [
        [
            r.rule_id,
            r.tenant_id,
            f"{r.tp}/{r.n}",
            _pct(r.expected_precision),
            f"{r.p_value:.2e}",
            f"{r.p_adjusted:.2e}",
        ]
        for r in rows
    ]
    return format_table(headers, body, left=2)


def drift_text(rows: Sequence[DriftResult], change_week: int) -> str:
    headers = ["rule", "before (n)", "after (n)", "P(decrease)", "flag"]
    body = [
        [
            d.rule_id,
            f"{_pct(d.mean_before)} ({d.n_before})",
            f"{_pct(d.mean_after)} ({d.n_after})",
            f"{d.p_decrease:.4f}",
            "DRIFT" if d.flagged else "",
        ]
        for d in rows
    ]
    return f"change at week {change_week}\n" + format_table(headers, body)
