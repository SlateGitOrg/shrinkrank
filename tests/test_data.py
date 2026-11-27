import io
from datetime import UTC, datetime

import numpy as np
import pytest

from shrinkrank.data import (
    DataError,
    build_dataset,
    format_timestamp,
    load_dispositions,
    parse_timestamp,
    read_dispositions,
    week_origin,
    write_dispositions,
)

HEADER = "alert_id,rule_id,tenant_id,closed_at,disposition,triage_minutes\n"
MONDAY = "2026-01-05T00:00:00Z"


def _read(body: str):
    return read_dispositions(io.StringIO(HEADER + body))


def _sample():
    return _read(
        "A1,R1,T1,2026-01-07T10:00:00Z,tp,5.0\n"
        "A2,R1,T1,2026-01-08T10:00:00Z,fp,7.5\n"
        "A3,R1,T2,2026-01-14T10:00:00Z,btp,3.0\n"
        "A4,R2,T1,2026-01-15T10:00:00Z,tp,12.0\n"
        "A5,R2,T2,2026-01-26T23:59:59Z,fp,1.0\n"
    )


def test_loader_builds_sorted_vocabularies_and_origin():
    ds = _sample()
    assert ds.rules == ("R1", "R2") and ds.tenants == ("T1", "T2")
    assert ds.origin == datetime(2026, 1, 5, tzinfo=UTC)
    assert len(ds) == 5


def test_cell_counts_are_exact():
    counts = _sample().cell_counts()
    assert counts.tp.tolist() == [[1, 0], [1, 0]]
    assert counts.btp.tolist() == [[0, 1], [0, 0]]
    assert counts.fp.tolist() == [[1, 0], [0, 1]]
    assert counts.n.tolist() == [[2, 1], [1, 1]]


def test_precision_counts_benign_true_positives_as_non_actionable():
    counts = _sample().cell_counts()
    # R1/T1 has one tp and one fp; R1/T2 has only a btp.
    assert counts.tp[0, 1] / counts.n[0, 1] == 0.0
    assert counts.tp[0, 0] / counts.n[0, 0] == 0.5


def test_rule_week_counts_use_monday_weeks_from_the_origin():
    ds = _sample()
    assert ds.week.tolist() == [0, 0, 1, 1, 3]
    assert ds.n_weeks == 4
    weekly = ds.rule_week_counts()
    assert weekly.n.tolist() == [[2, 1, 0, 0], [0, 1, 0, 1]]
    assert weekly.tp.tolist() == [[1, 0, 0, 0], [0, 1, 0, 0]]


def test_median_minutes_per_rule():
    assert _sample().rule_median_minutes().tolist() == [5.0, 6.5]


def test_week_origin_is_the_preceding_monday():
    sunday = parse_timestamp("2026-01-11T23:00:00Z")
    assert format_timestamp(week_origin(sunday)) == MONDAY
    assert format_timestamp(week_origin(parse_timestamp(MONDAY))) == MONDAY


def test_timestamps_with_offsets_and_without_are_normalised_to_utc():
    assert parse_timestamp("2026-01-05T01:00:00+01:00") == parse_timestamp(MONDAY)
    assert parse_timestamp("2026-01-05T00:00:00") == parse_timestamp(MONDAY)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("A1,R1,T1,2026-01-07T10:00:00Z,maybe,5\n", "not one of tp, btp, fp"),
        ("A1,R1,T1,yesterday,tp,5\n", "not an ISO-8601 timestamp"),
        ("A1,R1,T1,2026-01-07T10:00:00Z,tp,-2\n", "non-negative"),
        ("A1,R1,T1,2026-01-07T10:00:00Z,tp,nan\n", "finite"),
        ("A1,R1,T1,2026-01-07T10:00:00Z,tp,abc\n", "not a number"),
        ("A1,R1,T1,2026-01-07T10:00:00Z,tp\n", "expected 6 fields"),
        (",R1,T1,2026-01-07T10:00:00Z,tp,5\n", "must not be empty"),
        (
            "A1,R1,T1,2026-01-07T10:00:00Z,tp,5\nA1,R1,T1,2026-01-07T11:00:00Z,fp,5\n",
            "duplicate alert_id A1",
        ),
    ],
)
def test_validation_errors_name_the_line(body, message):
    with pytest.raises(DataError, match=message):
        _read(body)


def test_error_reports_line_numbers_and_caps_the_list():
    rows = "".join(f"A{i},R1,T1,2026-01-07T10:00:00Z,bad,5\n" for i in range(8))
    with pytest.raises(DataError) as info:
        _read(rows)
    text = str(info.value)
    assert text.startswith("line 2:") and "(+3 more)" in text


def test_wrong_header_and_empty_file_are_rejected():
    with pytest.raises(DataError, match="header must be exactly"):
        read_dispositions(io.StringIO("a,b,c\n"))
    with pytest.raises(DataError, match="no disposition records"):
        read_dispositions(io.StringIO(HEADER))


def test_csv_round_trip_preserves_records(tmp_path, ds):
    path = tmp_path / "d.csv"
    write_dispositions(ds, path)
    again = load_dispositions(path)
    assert again.rules == ds.rules and again.tenants == ds.tenants
    assert again.alert_id == ds.alert_id
    assert np.array_equal(again.closed_ts, ds.closed_ts)
    assert np.array_equal(again.disp, ds.disp)
    assert np.allclose(again.minutes, ds.minutes)
    assert again.origin_ts == ds.origin_ts


def test_build_dataset_accepts_an_explicit_origin():
    ds = build_dataset(["A"], ["R"], ["T"], [parse_timestamp("2026-01-20T00:00:00Z")], ["tp"], [1])
    shifted = build_dataset(
        ["A"], ["R"], ["T"], [parse_timestamp("2026-01-20T00:00:00Z")], ["tp"], [1],
        origin_ts=parse_timestamp(MONDAY),
    )  # fmt: skip
    assert ds.week.tolist() == [0] and shifted.week.tolist() == [2]
