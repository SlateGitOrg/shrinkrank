"""Command line interface: gen, rank, outliers, drift, evaluate."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from shrinkrank import __version__
from shrinkrank.data import DataError, Dataset, load_dispositions, write_dispositions
from shrinkrank.drift import THRESHOLD, drift_scan
from shrinkrank.evaluate import evaluate as run_evaluation
from shrinkrank.gen import DEFAULT_SEED, generate, read_truth, write_truth
from shrinkrank.impact import tuning_queue
from shrinkrank.outliers import ALPHA, tenant_outliers
from shrinkrank.posterior import LEVEL, cell_posteriors
from shrinkrank.prior import fit_priors
from shrinkrank.report import drift_text, outliers_text, queue_csv, queue_text

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    rich_markup_mode=None,
    help="Empirical-Bayes precision for detection rules across MSSP tenants.",
)

DataArg = Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Disposition CSV.")]


def _load(path: Path) -> Dataset:
    try:
        return load_dispositions(path)
    except DataError as exc:
        typer.echo(f"error: {path}: {exc}", err=True)
        raise typer.Exit(2) from exc


def _version(value: bool) -> None:
    if value:
        typer.echo(__version__)
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool, typer.Option("--version", callback=_version, is_eager=True, help="Show version.")
    ] = False,
) -> None:
    pass


@app.command()
def gen(
    out: Annotated[Path, typer.Option(help="Output directory.")] = Path("data"),
    seed: Annotated[int, typer.Option(help="Generator seed.")] = DEFAULT_SEED,
) -> None:
    """Write synthetic dispositions (dispositions.csv) and ground truth (truth.json)."""
    out.mkdir(parents=True, exist_ok=True)
    ds, truth = generate(seed)
    write_dispositions(ds, out / "dispositions.csv")
    write_truth(truth, out / "truth.json")
    typer.echo(
        f"seed {seed}: {len(ds)} dispositions, {len(ds.rules)} rules, "
        f"{len(ds.tenants)} tenants, {ds.n_weeks} weeks -> {out}"
    )


@app.command()
def rank(
    data: DataArg,
    top: Annotated[int, typer.Option(min=1, help="Rows to show.")] = 15,
    csv_out: Annotated[
        Path | None, typer.Option("--csv", help="Write the full queue as CSV.")
    ] = None,
) -> None:
    """Tuning queue: rules ordered by expected wasted analyst minutes per week."""
    ds = _load(data)
    post = cell_posteriors(ds, fit_priors(ds))
    rows = tuning_queue(ds, post)
    typer.echo(queue_text(rows[:top], LEVEL))
    if csv_out is not None:
        csv_out.write_text(queue_csv(rows), encoding="utf-8")


@app.command()
def outliers(
    data: DataArg,
    alpha: Annotated[float, typer.Option(min=0.0, max=1.0, help="BH-adjusted threshold.")] = ALPHA,
    top: Annotated[int, typer.Option(min=1, help="Most extreme cells to show.")] = 20,
) -> None:
    """Tenants whose precision on a rule is lower than the other tenants' prior allows."""
    ds = _load(data)
    rows = tenant_outliers(ds, alpha)
    flagged = [r for r in rows if r.flagged]
    typer.echo(f"{len(flagged)} flagged of {len(rows)} cells tested (adjusted p < {alpha})")
    typer.echo(outliers_text(flagged[:top]))


@app.command()
def drift(
    data: DataArg,
    change_week: Annotated[int, typer.Option(min=1, help="First week of the after period.")],
    rule: Annotated[
        list[str] | None, typer.Option(help="Rule id (repeatable); default all.")
    ] = None,
    threshold: Annotated[float, typer.Option(help="Flag P(decrease) above this.")] = THRESHOLD,
    top: Annotated[int, typer.Option(min=1, help="Rows to show.")] = 10,
) -> None:
    """P(precision after < precision before) around a change week, per rule."""
    ds = _load(data)
    if change_week >= ds.n_weeks:
        typer.echo(f"error: change week {change_week} is outside 1..{ds.n_weeks - 1}", err=True)
        raise typer.Exit(2)
    unknown = [r for r in rule or [] if r not in ds.rules]
    if unknown:
        typer.echo(f"error: unknown rule {', '.join(unknown)}", err=True)
        raise typer.Exit(2)
    results = drift_scan(ds, change_week, rule, threshold)
    typer.echo(drift_text(results[:top], change_week))


@app.command()
def evaluate(
    data: DataArg,
    truth: Annotated[Path, typer.Option(exists=True, dir_okay=False, help="truth.json from gen.")],
    out_dir: Annotated[
        Path | None, typer.Option(help="Also write evaluation.md/.csv here.")
    ] = None,
) -> None:
    """Score raw, pooled and empirical-Bayes estimates against generator truth."""
    ds = _load(data)
    result = run_evaluation(ds, cell_posteriors(ds, fit_priors(ds)), read_truth(truth))
    typer.echo(result.to_markdown())
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "evaluation.md").write_text(result.to_markdown(), encoding="utf-8")
        (out_dir / "evaluation.csv").write_text(result.to_csv(), encoding="utf-8")
