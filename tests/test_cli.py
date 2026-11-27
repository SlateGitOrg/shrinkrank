import re

import pytest
from typer.testing import CliRunner

from shrinkrank import __version__
from shrinkrank.cli import app

runner = CliRunner()
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", _ANSI.sub("", text)).strip()


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    out = tmp_path_factory.mktemp("data")
    result = runner.invoke(app, ["gen", "--out", str(out)])
    assert result.exit_code == 0, result.output
    return out


def test_gen_writes_dispositions_and_truth(files):
    assert (
        (files / "dispositions.csv")
        .read_text()
        .startswith("alert_id,rule_id,tenant_id,closed_at,disposition,triage_minutes\n")
    )
    assert (files / "truth.json").exists()


def test_gen_reports_the_counts(tmp_path):
    result = runner.invoke(app, ["gen", "--out", str(tmp_path / "x"), "--seed", "19"])
    assert re.search(
        r"seed 19: \d+ dispositions, 60 rules, 25 tenants, 26 weeks", clean(result.output)
    )


def test_rank_lists_the_planted_rules_first_and_is_repeatable(files):
    args = ["rank", str(files / "dispositions.csv"), "--top", "5"]
    first, second = runner.invoke(app, args), runner.invoke(app, args)
    assert first.exit_code == 0 and first.output == second.output
    ids = re.findall(r"^\d+\s+(R\d+)", first.output, flags=re.M)
    assert set(ids) == {"R03", "R11", "R29", "R35", "R52"}
    assert "wasted min/wk" in clean(first.output)


def test_rank_writes_a_full_csv(files, tmp_path):
    target = tmp_path / "queue.csv"
    result = runner.invoke(app, ["rank", str(files / "dispositions.csv"), "--csv", str(target)])
    assert result.exit_code == 0
    lines = target.read_text().strip().splitlines()
    assert lines[0].startswith("rank,rule_id,alerts_per_week") and len(lines) == 61


def test_outliers_flags_the_scanner_tenant(files):
    result = runner.invoke(app, ["outliers", str(files / "dispositions.csv")])
    text = clean(result.output)
    assert result.exit_code == 0 and "flagged of" in text
    for rule in ("R21", "R22", "R23"):
        assert f"{rule} T13" in text


def test_drift_reports_r40(files):
    result = runner.invoke(app, ["drift", str(files / "dispositions.csv"), "--change-week", "14"])
    text = clean(result.output)
    assert result.exit_code == 0 and "change at week 14" in text
    assert re.search(r"R40 .* 1\.0000 DRIFT", text)


def test_drift_for_a_named_rule(files):
    args = ["drift", str(files / "dispositions.csv"), "--change-week", "14", "--rule", "R41"]
    text = clean(runner.invoke(app, args).output)
    assert "R41" in text and "DRIFT" not in text


def test_drift_rejects_bad_arguments(files):
    data = str(files / "dispositions.csv")
    late = runner.invoke(app, ["drift", data, "--change-week", "99"])
    assert late.exit_code == 2 and "outside 1..25" in clean(late.output)
    unknown = runner.invoke(app, ["drift", data, "--change-week", "14", "--rule", "R99"])
    assert unknown.exit_code == 2 and "unknown rule R99" in clean(unknown.output)


def test_evaluate_prints_and_writes_both_formats(files, tmp_path):
    args = ["evaluate", str(files / "dispositions.csv"), "--truth", str(files / "truth.json")]
    result = runner.invoke(app, [*args, "--out-dir", str(tmp_path / "eval")])
    assert result.exit_code == 0 and "Empirical Bayes" in result.output
    assert (tmp_path / "eval" / "evaluation.md").read_text() == result.output.rstrip("\n") + "\n"
    assert (tmp_path / "eval" / "evaluation.csv").read_text().startswith("method,mse")


def test_malformed_input_exits_with_a_readable_error(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("alert_id,rule_id,tenant_id,closed_at,disposition,triage_minutes\n"
                   "A1,R1,T1,2026-01-07T10:00:00Z,maybe,5\n")  # fmt: skip
    result = runner.invoke(app, ["rank", str(bad)])
    assert result.exit_code == 2
    assert "line 2" in clean(result.output) and "not one of tp, btp, fp" in clean(result.output)


def test_version_flag():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0 and result.output.strip() == __version__
