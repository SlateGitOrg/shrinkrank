"""Disposition records: loading, validation and aggregation.

A disposition record is one closed alert: which rule fired, in which tenant, when the
analyst closed it, how they classified it and how long triage took. Precision is
``tp / (tp + btp + fp)``; both benign true positives and false positives are
non-actionable.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

COLUMNS = ("alert_id", "rule_id", "tenant_id", "closed_at", "disposition", "triage_minutes")
DISPOSITIONS = ("tp", "btp", "fp")
SECONDS_PER_WEEK = 7 * 24 * 3600
_MAX_REPORTED_ERRORS = 5


class DataError(ValueError):
    """Raised when a disposition file is malformed."""


@dataclass(frozen=True)
class Counts:
    """Disposition counts over a grid (rule x tenant or rule x week)."""

    tp: np.ndarray
    btp: np.ndarray
    fp: np.ndarray

    @property
    def n(self) -> np.ndarray:
        return self.tp + self.btp + self.fp


@dataclass(frozen=True, eq=False)
class Dataset:
    """Columnar disposition records with sorted rule and tenant vocabularies."""

    alert_id: tuple[str, ...]
    rule_idx: np.ndarray
    tenant_idx: np.ndarray
    closed_ts: np.ndarray  # integer seconds since the Unix epoch, UTC
    disp: np.ndarray  # 0 = tp, 1 = btp, 2 = fp
    minutes: np.ndarray
    rules: tuple[str, ...]
    tenants: tuple[str, ...]
    origin_ts: int  # start of week 0, seconds since the Unix epoch

    def __len__(self) -> int:
        return len(self.alert_id)

    @property
    def week(self) -> np.ndarray:
        return (self.closed_ts - self.origin_ts) // SECONDS_PER_WEEK

    @property
    def n_weeks(self) -> int:
        return int(self.week.max()) + 1 if len(self) else 0

    @property
    def origin(self) -> datetime:
        return datetime.fromtimestamp(self.origin_ts, tz=UTC)

    def cell_counts(self) -> Counts:
        """Counts per rule x tenant."""
        shape = (len(self.rules), len(self.tenants))
        return Counts(*(self._grid(self.disp == d, shape) for d in range(3)))

    def rule_week_counts(self) -> Counts:
        """Counts per rule x week (weeks are numbered from the dataset origin)."""
        shape = (len(self.rules), self.n_weeks)
        return Counts(*(self._grid(self.disp == d, shape, self.week) for d in range(3)))

    def rule_median_minutes(self) -> np.ndarray:
        """Median triage minutes per rule (0 for a rule with no records)."""
        out = np.zeros(len(self.rules))
        for r in range(len(self.rules)):
            m = self.minutes[self.rule_idx == r]
            if m.size:
                out[r] = float(np.median(m))
        return out

    def _grid(self, mask: np.ndarray, shape: tuple[int, int], cols: np.ndarray | None = None):
        cols = self.tenant_idx if cols is None else cols
        grid = np.zeros(shape, dtype=np.int64)
        np.add.at(grid, (self.rule_idx[mask], cols[mask]), 1)
        return grid


def week_origin(first_ts: int) -> int:
    """Monday 00:00 UTC of the ISO week containing ``first_ts``."""
    day = datetime.fromtimestamp(first_ts, tz=UTC).replace(hour=0, minute=0, second=0)
    return int((day - timedelta(days=day.weekday())).timestamp())


def build_dataset(
    alert_id: Sequence[str],
    rule_id: Sequence[str],
    tenant_id: Sequence[str],
    closed_ts: Sequence[int],
    disposition: Sequence[str],
    minutes: Sequence[float],
    origin_ts: int | None = None,
) -> Dataset:
    """Assemble a Dataset from parallel columns of already validated values."""
    rules = tuple(sorted(set(rule_id)))
    tenants = tuple(sorted(set(tenant_id)))
    r_lookup = {r: i for i, r in enumerate(rules)}
    t_lookup = {t: i for i, t in enumerate(tenants)}
    d_lookup = {d: i for i, d in enumerate(DISPOSITIONS)}
    ts = np.asarray(closed_ts, dtype=np.int64)
    if origin_ts is None:
        origin_ts = week_origin(int(ts.min())) if ts.size else 0
    return Dataset(
        alert_id=tuple(alert_id),
        rule_idx=np.array([r_lookup[r] for r in rule_id], dtype=np.int64),
        tenant_idx=np.array([t_lookup[t] for t in tenant_id], dtype=np.int64),
        closed_ts=ts,
        disp=np.array([d_lookup[d] for d in disposition], dtype=np.int8),
        minutes=np.asarray(minutes, dtype=float),
        rules=rules,
        tenants=tenants,
        origin_ts=origin_ts,
    )


def parse_timestamp(text: str) -> int:
    """ISO-8601 timestamp to epoch seconds; a missing offset means UTC."""
    value = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return int(value.timestamp())


def format_timestamp(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_dispositions(path: str | Path, origin_ts: int | None = None) -> Dataset:
    """Read and validate a disposition CSV.

    Raises DataError listing the first problems found (with line numbers) when the header
    is wrong, an alert id repeats, a field is empty, the disposition is not tp/btp/fp, the
    timestamp does not parse or triage minutes are negative or not finite.
    """
    with open(path, newline="", encoding="utf-8") as handle:
        return read_dispositions(handle, origin_ts)


def read_dispositions(lines: Iterable[str], origin_ts: int | None = None) -> Dataset:
    reader = csv.reader(lines)
    header = next(reader, None)
    if header is None or tuple(h.strip() for h in header) != COLUMNS:
        raise DataError(f"header must be exactly: {','.join(COLUMNS)}")
    cols: dict[str, list] = {k: [] for k in COLUMNS}
    errors: list[str] = []
    seen: set[str] = set()
    for row in reader:
        line = reader.line_num
        if not row:
            continue
        problem = _check_row(row, seen)
        if problem:
            errors.append(f"line {line}: {problem}")
            continue
        alert, rule, tenant, closed, disposition, minutes = (c.strip() for c in row)
        seen.add(alert)
        cols["alert_id"].append(alert)
        cols["rule_id"].append(rule)
        cols["tenant_id"].append(tenant)
        cols["closed_at"].append(parse_timestamp(closed))
        cols["disposition"].append(disposition)
        cols["triage_minutes"].append(float(minutes))
    if errors:
        shown = errors[:_MAX_REPORTED_ERRORS]
        extra = len(errors) - len(shown)
        suffix = f" (+{extra} more)" if extra else ""
        raise DataError("; ".join(shown) + suffix)
    if not cols["alert_id"]:
        raise DataError("no disposition records")
    return build_dataset(
        cols["alert_id"],
        cols["rule_id"],
        cols["tenant_id"],
        cols["closed_at"],
        cols["disposition"],
        cols["triage_minutes"],
        origin_ts,
    )


def _check_row(row: list[str], seen: set[str]) -> str | None:
    if len(row) != len(COLUMNS):
        return f"expected {len(COLUMNS)} fields, found {len(row)}"
    alert, rule, tenant, closed, disposition, minutes = (c.strip() for c in row)
    if not (alert and rule and tenant):
        return "alert_id, rule_id and tenant_id must not be empty"
    if alert in seen:
        return f"duplicate alert_id {alert}"
    if disposition not in DISPOSITIONS:
        return f"disposition {disposition!r} is not one of tp, btp, fp"
    try:
        parse_timestamp(closed)
    except ValueError:
        return f"closed_at {closed!r} is not an ISO-8601 timestamp"
    try:
        value = float(minutes)
    except ValueError:
        return f"triage_minutes {minutes!r} is not a number"
    if not math.isfinite(value) or value < 0:
        return f"triage_minutes {minutes!r} must be finite and non-negative"
    return None


def write_dispositions(ds: Dataset, path: str | Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(COLUMNS)
        for i in range(len(ds)):
            writer.writerow(
                [
                    ds.alert_id[i],
                    ds.rules[ds.rule_idx[i]],
                    ds.tenants[ds.tenant_idx[i]],
                    format_timestamp(int(ds.closed_ts[i])),
                    DISPOSITIONS[ds.disp[i]],
                    f"{ds.minutes[i]:.1f}",
                ]
            )
