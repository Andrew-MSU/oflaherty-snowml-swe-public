"""Publication figures for the external validation and the HRRR baselines.

Random 5-fold is omitted from the scatter plots. It is an internal score and
is shown only in the baseline bar chart, where the panel label says so.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from snowml.config import load_stations

PALETTE = [
    "#332288",
    "#117733",
    "#44AA99",
    "#88CCEE",
    "#CC6677",
    "#882255",
    "#AA4499",
    "#999933",
    "#DDCC77",
]
SERIES = {
    "with_hrrr_snow": ("#0072B2", "Ensemble with HRRR snow"),
    "without_hrrr_snow": ("#E69F00", "Ensemble, met/terrain/season"),
    "raw_hrrr": ("#666666", "Raw HRRR"),
}
EXTERNAL = [
    ("loso", "LOSO"),
    ("loyo", "LOYO"),
    ("temporal_wy2024", "WY2024 holdout"),
]


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _save(fig, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.15)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def _legend_below(fig, handles, labels, *, ncol: int = 5, bottom: float = 0.22) -> None:
    """Reserve a margin for tick labels, then hang the legend under that margin."""
    fig.tight_layout()
    fig.subplots_adjust(bottom=bottom, top=0.90)
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=ncol,
        frameon=False,
        fontsize=8,
        borderaxespad=0.0,
    )


def _station_style(stations: pd.DataFrame) -> dict[str, tuple[str, str]]:
    style = {}
    for i, row in enumerate(stations.itertuples(index=False)):
        style[row.station_id] = (PALETTE[i % len(PALETTE)], row.name)
    return style


def _limits(values, pad=0.04):
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    lo = min(0.0, float(finite.min()))
    hi = float(finite.max())
    span = hi - lo if hi > lo else 1.0
    return lo - pad * span, hi + pad * span


def _annotate(ax, y, p, units: str) -> None:
    err = np.asarray(p) - np.asarray(y)
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    ss_tot = float(np.sum((np.asarray(y) - np.mean(y)) ** 2))
    r2 = float(1 - np.sum(err**2) / ss_tot) if ss_tot else np.nan
    bias = float(np.mean(err))
    if units == "mm":
        text = f"RMSE {rmse:.0f} mm\nMAE {mae:.0f}\nR² {r2:.2f}\nbias {bias:+.0f}\nn {len(y):,}"
    else:
        text = f"RMSE {rmse:.2f} m\nMAE {mae:.2f}\nR² {r2:.2f}\nbias {bias:+.2f}\nn {len(y):,}"
    ax.text(
        0.04,
        0.96,
        text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.5,
        linespacing=1.25,
        bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": "#dddddd", "alpha": 0.92},
    )


def make_figures(root: Path) -> None:
    _style()
    stations = load_stations(root)
    style = _station_style(stations)
    oof = pd.read_csv(root / "outputs" / "predictions" / "oof_predictions.csv.gz", parse_dates=["date"])
    daily = pd.read_csv(root / "outputs" / "tables" / "metrics_daily.csv")
    peak_metrics = pd.read_csv(root / "outputs" / "tables" / "metrics_peak.csv")
    by_station = pd.read_csv(root / "outputs" / "tables" / "metrics_by_station.csv")
    by_year = pd.read_csv(root / "outputs" / "tables" / "metrics_by_water_year.csv")
    peaks = pd.read_csv(root / "outputs" / "tables" / "annual_peaks.csv")
    out = root / "outputs" / "figures"
    for target, units, noun in (("swe_mm", "mm", "SWE"), ("depth_m", "m", "snow depth")):
        _pred_vs_obs(oof, style, target, units, noun, out / f"pred_vs_obs_{'swe' if target == 'swe_mm' else 'depth'}")
        _peaks_figure(peaks, style, target, units, noun, out / f"annual_peak_{'swe' if target == 'swe_mm' else 'depth'}")
        _error_by_station(by_station, stations, target, units, noun, out / f"error_by_station_{'swe' if target == 'swe_mm' else 'depth'}")
        _error_by_year(by_year, target, units, noun, out / f"error_by_water_year_{'swe' if target == 'swe_mm' else 'depth'}")
        _calibration(oof, target, units, noun, out / f"ensemble_sd_calibration_{'swe' if target == 'swe_mm' else 'depth'}")
        _baseline(daily, peak_metrics, target, units, noun, out / f"baseline_comparison_{'swe' if target == 'swe_mm' else 'depth'}")
    print(f"Wrote figures to {out}", flush=True)


def _pred_vs_obs(oof, style, target, units, noun, stem: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 8.2), sharex=True, sharey=True)
    feature_rows = (
        ("with_hrrr_snow", "With HRRR snow"),
        ("without_hrrr_snow", "Without HRRR snow"),
    )
    plotted = []
    for row, (feature_set, row_label) in enumerate(feature_rows):
        for col, (scheme, scheme_label) in enumerate(EXTERNAL):
            ax = axes[row, col]
            part = oof.loc[
                (oof["target"] == target)
                & (oof["station_set"] == "nine")
                & (oof["feature_set"] == feature_set)
                & (oof["scheme"] == scheme)
            ]
            for station, (color, name) in style.items():
                g = part.loc[part["station"] == station]
                if g.empty:
                    continue
                ax.scatter(
                    g["y_true"],
                    g["y_ensemble"],
                    s=8,
                    alpha=0.35,
                    c=color,
                    linewidths=0,
                    rasterized=True,
                    label=name,
                )
            if not part.empty:
                plotted.append(part["y_true"].to_numpy())
                plotted.append(part["y_ensemble"].to_numpy())
                _annotate(ax, part["y_true"], part["y_ensemble"], units)
            if row == 0:
                ax.set_title(f"{scheme_label} (external)")
            if col == 0:
                ax.set_ylabel(f"{row_label}\nPredicted {noun} ({units})")
            if row == 1:
                ax.set_xlabel(f"Observed {noun} ({units})")
    if plotted:
        lo, hi = _limits(np.concatenate(plotted))
        for ax in axes.ravel():
            ax.plot([lo, hi], [lo, hi], color="#444444", lw=0.8, ls="--", zorder=0)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal", adjustable="box")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(f"Ensemble {noun} vs. SNOTEL, nine stations", y=0.98)
    _legend_below(fig, handles, labels, ncol=5, bottom=0.20)
    _save(fig, stem)


def _peaks_figure(peaks, style, target, units, noun, stem: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 8.0), sharex=True, sharey=True)
    schemes = (("loso", "LOSO"), ("temporal_wy2024", "WY2024 holdout"))
    columns = (
        ("raw_hrrr", "y_raw_hrrr", "Raw HRRR"),
        ("with_hrrr_snow", "y_ensemble", "Ensemble with HRRR snow"),
        ("without_hrrr_snow", "y_ensemble", "Ensemble without HRRR snow"),
    )
    plotted = []
    for row, (scheme, scheme_label) in enumerate(schemes):
        for col, (feature_set, pred_col, title) in enumerate(columns):
            ax = axes[row, col]
            part = peaks.loc[
                (peaks["target"] == target)
                & (peaks["station_set"] == "nine")
                & (peaks["scheme"] == scheme)
                & (peaks["feature_set"] == ("with_hrrr_snow" if feature_set == "raw_hrrr" else feature_set))
            ]
            for station, (color, name) in style.items():
                g = part.loc[part["station"] == station]
                if g.empty:
                    continue
                yerr = g["y_peak_sd"] if pred_col == "y_ensemble" else None
                ax.errorbar(
                    g["y_true"],
                    g[pred_col],
                    yerr=yerr,
                    fmt="o",
                    ms=5,
                    color=color,
                    ecolor=color,
                    elinewidth=0.6,
                    capsize=0,
                    alpha=0.9,
                    label=name,
                )
            if not part.empty:
                plotted.extend([part["y_true"].to_numpy(), part[pred_col].to_numpy()])
                _annotate(ax, part["y_true"], part[pred_col], units)
            if row == 0:
                ax.set_title(title)
            if col == 0:
                ax.set_ylabel(f"{scheme_label}\nPredicted peak {noun} ({units})")
            if row == 1:
                ax.set_xlabel(f"Observed peak {noun} ({units})")
    if plotted:
        lo, hi = _limits(np.concatenate(plotted))
        for ax in axes.ravel():
            ax.plot([lo, hi], [lo, hi], color="#444444", lw=0.8, ls="--", zorder=0)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.suptitle(
        f"Annual peak {noun}. Error bars are the SD of the three members' peaks.",
        y=0.98,
    )
    _legend_below(fig, handles, labels, ncol=5, bottom=0.18)
    _save(fig, stem)


def _error_by_station(by_station, stations, target, units, noun, stem: Path) -> None:
    part = by_station.loc[
        (by_station["target"] == target)
        & (by_station["station_set"] == "nine")
        & (by_station["scheme"] == "loso")
    ]
    order = stations.sort_values("elev_m", ascending=True)
    labels = []
    series = []
    for feature_set, (color, name) in SERIES.items():
        model = "Raw HRRR" if feature_set == "raw_hrrr" else "Ensemble"
        vals = []
        for station in order["station_id"]:
            hit = part.loc[
                (part["station"] == station) & (part["feature_set"] == feature_set) & (part["model"] == model)
            ]
            vals.append(float(hit["RMSE"].iloc[0]) if len(hit) else np.nan)
        series.append((name, color, vals))
        labels = [f"{row.name}  ({row.elev_m:.0f} m)" for row in order.itertuples(index=False)]
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    y = np.arange(len(labels))
    height = 0.24
    for i, (name, color, vals) in enumerate(series):
        ax.barh(y + (i - 1) * height, vals, height=height, color=color, label=name)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel(f"LOSO daily {noun} RMSE ({units})")
    ax.set_title("Error by station when that station is held out")
    handles, labels = ax.get_legend_handles_labels()
    _legend_below(fig, handles, labels, ncol=3, bottom=0.16)
    _save(fig, stem)


def _error_by_year(by_year, target, units, noun, stem: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.2), sharey=False)
    for ax, scale, title in (
        (axes[0], "daily", f"Daily {noun}"),
        (axes[1], "annual_peak", f"Annual peak {noun}"),
    ):
        part = by_year.loc[
            (by_year["target"] == target)
            & (by_year["station_set"] == "nine")
            & (by_year["scheme"] == "loyo")
            & (by_year["scale"] == scale)
        ]
        years = sorted(part["water_year"].unique())
        x = np.arange(len(years))
        width = 0.24
        for i, (feature_set, (color, name)) in enumerate(SERIES.items()):
            model = "Raw HRRR" if feature_set == "raw_hrrr" else "Ensemble"
            vals = []
            for year in years:
                hit = part.loc[
                    (part["water_year"] == year)
                    & (part["feature_set"] == feature_set)
                    & (part["model"] == model)
                ]
                vals.append(float(hit["RMSE"].iloc[0]) if len(hit) else np.nan)
            ax.bar(x + (i - 1) * width, vals, width=width, color=color, label=name)
        ax.set_xticks(x)
        ax.set_xticklabels([str(int(y)) for y in years])
        ax.set_xlabel("Held-out water year")
        ax.set_ylabel(f"RMSE ({units})")
        ax.set_title(title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Leave-one-year-out error by water year, nine stations", y=0.98)
    _legend_below(fig, handles, labels, ncol=3, bottom=0.22)
    _save(fig, stem)


def _calibration(oof, target, units, noun, stem: Path) -> None:
    part = oof.loc[
        (oof["target"] == target)
        & (oof["station_set"] == "nine")
        & (oof["feature_set"] == "with_hrrr_snow")
        & (oof["scheme"] == "loso")
        & (oof["y_true"] > (1.0 if target == "swe_mm" else 0.01))
    ].copy()
    part = part.reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2))
    sd = part["y_sd"].to_numpy()
    resid = part["y_true"].to_numpy() - part["y_ensemble"].to_numpy()
    ok = np.isfinite(sd) & (sd > 0) & np.isfinite(resid)
    z = resid[ok] / sd[ok]
    coverage = float(np.mean(np.abs(resid[ok]) <= sd[ok])) if np.any(ok) else np.nan
    ax = axes[0]
    counts, _bins, _patches = ax.hist(z, bins=41, range=(-6, 6), color="#0072B2", alpha=0.85, density=True)
    peak = float(np.max(counts)) if len(counts) else 0.1
    ax.set_ylim(0, max(peak * 1.45, 0.02))
    grid = np.linspace(-6, 6, 240)
    ax.plot(grid, np.exp(-0.5 * grid**2) / np.sqrt(2 * np.pi), color="#222222", lw=1.0, label="N(0, 1)")
    ax.axvline(-1, color="#666666", lw=0.6, ls="--")
    ax.axvline(1, color="#666666", lw=0.6, ls="--")
    ax.set_xlim(-6, 6)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_xlabel("(observed − ensemble) / inter-model SD")
    ax.set_ylabel("Density")
    ax.set_title(f"Coverage within ±1 SD is {coverage:.0%}. N(0,1) peaks at 0.40.")
    ax = axes[1]
    frame = part.loc[ok].copy()
    frame["sd"] = sd[ok]
    frame["abs_err"] = np.abs(resid[ok])
    try:
        frame["bin"] = pd.qcut(frame["sd"], 8, duplicates="drop")
    except ValueError:
        frame["bin"] = pd.cut(frame["sd"], 5)
    grouped = frame.groupby("bin", observed=True).agg(sd=("sd", "mean"), rmse=("abs_err", lambda s: np.sqrt(np.mean(s**2))))
    ax.plot(grouped["sd"], grouped["rmse"], "o-", color="#0072B2")
    hi = float(max(grouped["sd"].max(), grouped["rmse"].max())) * 1.05
    ax.plot([0, hi], [0, hi], ls="--", color="#444444", lw=0.8)
    ax.set_xlabel(f"Mean inter-model SD ({units})")
    ax.set_ylabel(f"RMSE in bin ({units})")
    ax.set_title("Spread vs. error")
    fig.suptitle(f"LOSO ensemble uncertainty, {noun}, nine stations, with HRRR snow", y=1.03)
    fig.tight_layout()
    _save(fig, stem)


def _baseline(daily, peak, target, units, noun, stem: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 8.0), sharex=True)
    schemes = ["random_5fold", "loso", "loyo", "temporal_wy2024"]
    scheme_labels = ["Random 5-fold\n(internal)", "LOSO\n(external)", "LOYO\n(external)", "WY2024\n(external)"]
    panels = (
        (0, 0, "nine", daily, "all_days", f"Nine stations, daily {noun}"),
        (0, 1, "nine", peak, "annual_peak", f"Nine stations, peak {noun}"),
        (1, 0, "eight", daily, "all_days", f"Eight stations, daily {noun}"),
        (1, 1, "eight", peak, "annual_peak", f"Eight stations, peak {noun}"),
    )
    for r, c, station_set, table, subset, title in panels:
        ax = axes[r, c]
        part = table.loc[
            (table["target"] == target)
            & (table["station_set"] == station_set)
            & (table["row_subset"] == subset)
        ]
        x = np.arange(len(schemes))
        width = 0.24
        for i, (feature_set, (color, name)) in enumerate(SERIES.items()):
            model = "Raw HRRR" if feature_set == "raw_hrrr" else "Ensemble"
            vals = []
            for scheme in schemes:
                hit = part.loc[
                    (part["scheme"] == scheme) & (part["feature_set"] == feature_set) & (part["model"] == model)
                ]
                vals.append(float(hit["RMSE"].iloc[0]) if len(hit) else np.nan)
            ax.bar(x + (i - 1) * width, vals, width=width, color=color, label=name)
        ax.set_xticks(x)
        ax.set_xticklabels(scheme_labels)
        ax.set_ylabel(f"RMSE ({units})")
        ax.set_title(title)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(f"{noun} RMSE. Random 5-fold is internal; LOSO, LOYO, and WY2024 are external.", y=0.98)
    _legend_below(fig, handles, labels, ncol=3, bottom=0.20)
    _save(fig, stem)
