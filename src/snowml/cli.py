"""Command line. The manuscript entry point is ``run --all``."""

from __future__ import annotations

import argparse
from pathlib import Path

from snowml.config import load_config, load_stations, set_seeds
from snowml.manifest import verify_manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="snowml", description="Absaroka–Beartooth SWE manuscript pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="Audit, features, models, tables, and figures")
    run.add_argument("--all", action="store_true", help="Run every manuscript step")
    run.add_argument("--n-estimators", type=int, default=None, help="Override the configured tree count")

    sub.add_parser("audit", help="Station audit, unit checks, and the Box Canyon note")
    sub.add_parser("features", help="Build the station-day table")
    evaluate = sub.add_parser("evaluate", help="Fit and score every validation scheme")
    evaluate.add_argument("--n-estimators", type=int, default=None)
    sub.add_parser("figures", help="Draw figures from saved predictions")

    maps = sub.add_parser(
        "map",
        help="Reconstruct 30 m SWE and snow-depth maps from supplied grids (thesis text; not Mary's code)",
    )
    maps.add_argument("--grids-root", type=Path, required=True, help="Directory with DEM, slope, aspect, ndsi/, and hrrr/")
    maps.add_argument("--water-year", type=int, action="append", dest="water_years", help="Repeat for each water year. Default: 2020-2024")
    maps.add_argument("--out", type=Path, default=None, help="Output directory. Default: outputs/maps")
    maps.add_argument("--min-valid-fraction", type=float, default=None, help="Cloud-free NDSI fraction on the DEM. Default 0.50")
    maps.add_argument(
        "--per-year",
        action="store_true",
        help="Fit a separate ensemble on that water year's station acquisitions, as the thesis describes",
    )
    maps.add_argument("--n-estimators", type=int, default=None)

    download = sub.add_parser("download", help="Optional raw-data rebuilds")
    download.add_argument("which", choices=["snotel", "hrrr"])
    download.add_argument("--force", action="store_true")
    download.add_argument("--fetch", action="store_true", help="Actually download HRRR (requires Herbie)")

    args = parser.parse_args(argv)
    root, cfg = load_config()
    set_seeds(int(cfg["seed"]))

    if args.cmd == "run":
        if not args.all:
            parser.error("run requires --all")
        _run_all(root, cfg, n_estimators=args.n_estimators)
        return 0
    if args.cmd == "audit":
        verify_manifest(root)
        from snowml.audit import run_audit

        run_audit(root, cfg)
        return 0
    if args.cmd == "features":
        verify_manifest(root)
        _features(root, cfg)
        return 0
    if args.cmd == "evaluate":
        _evaluate(root, cfg, n_estimators=args.n_estimators)
        return 0
    if args.cmd == "figures":
        from snowml.figures import make_figures

        make_figures(root)
        return 0
    if args.cmd == "map":
        from snowml.predict_raster import exit_code, format_report, run_maps

        report = run_maps(
            root,
            cfg,
            args.grids_root,
            years=args.water_years,
            out_dir=args.out,
            per_year=args.per_year,
            min_valid_fraction=args.min_valid_fraction,
            n_estimators=args.n_estimators,
        )
        print(format_report(report))
        return exit_code(report)
    if args.cmd == "download" and args.which == "snotel":
        from snowml.data.download_snotel import download_all

        written = download_all(root, load_stations(root), cfg, force=args.force)
        for path in written:
            print(path)
        return 0
    if args.cmd == "download" and args.which == "hrrr":
        from snowml.data.download_hrrr import download_hrrr_day, plan_hrrr_days

        plan = plan_hrrr_days(cfg)
        print(
            f"{len(plan)} HRRR analyses from {plan[0]} to {plan[-1]}. "
            "The manuscript extract is data/raw/hrrr/hrrr_at_snotel_alldays.csv."
        )
        if args.fetch:
            download_hrrr_day(plan[0], cfg)
        return 0
    parser.error(f"Unknown command {args.cmd}")
    return 2


def _run_all(root: Path, cfg: dict, *, n_estimators: int | None) -> None:
    verify_manifest(root)
    from snowml.audit import run_audit
    from snowml.evaluate import run_evaluation
    from snowml.features import build_feature_table, write_feature_table
    from snowml.figures import make_figures
    from snowml.reporting import write_summary

    run_audit(root, cfg)
    table, excluded = build_feature_table(root, cfg)
    path = write_feature_table(root, table, excluded)
    print(f"Feature table: {len(table):,} rows, excluded HRRR glitches {len(excluded)} -> {path}", flush=True)
    run_evaluation(root, cfg, table, n_estimators=n_estimators)
    summary = write_summary(root)
    print(f"Summary: {summary}", flush=True)
    make_figures(root)


def _features(root: Path, cfg: dict) -> None:
    from snowml.features import build_feature_table, write_feature_table

    table, excluded = build_feature_table(root, cfg)
    path = write_feature_table(root, table, excluded)
    print(f"Wrote {path} ({len(table):,} rows), excluded {len(excluded)} HRRR glitch rows")


def _evaluate(root: Path, cfg: dict, *, n_estimators: int | None) -> None:
    import pandas as pd

    from snowml.evaluate import run_evaluation
    from snowml.reporting import write_summary

    path = root / "data" / "processed" / "station_day.csv"
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Run `python -m snowml features` first.")
    table = pd.read_csv(path, parse_dates=["date"])
    run_evaluation(root, cfg, table, n_estimators=n_estimators)
    print(write_summary(root))
