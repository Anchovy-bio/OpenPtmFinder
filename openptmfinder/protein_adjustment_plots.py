#!/usr/bin/env python3
"""Standalone figures for protein-adjustment quality-control tables.

The plotting code is intentionally separate from the statistical pipeline.
It consumes CSV files produced by ``simulation/protein_adjustment_benchmark.py``
or by the reusable functions in ``protein_adjustment_qc.py``.

Example:
    python3 protein_adjustment_plots.py --qc-dir /path/to/qc --formats png pdf

No volcano plot, reduction in hit count, or correlation involving the same
estimated protein effect on both axes is used as evidence of successful
adjustment.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RAW_COLOR = "#D55E00"
ADJ_COLOR = "#0072B2"
PROTEIN_COLOR = "#009E73"
GRID = dict(alpha=0.25, linewidth=0.7)


def _read(path: Path, required: bool = True) -> pd.DataFrame:
    if not path.exists():
        if required:
            raise FileNotFoundError(path)
        return pd.DataFrame()
    return pd.read_csv(path, keep_default_na=False)


def _numeric(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    out = frame.copy()
    for column in columns:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def _save(fig: plt.Figure, out_dir: Path, name: str,
          formats: Sequence[str]) -> list[Path]:
    paths = []
    for fmt in formats:
        path = out_dir / f"{name}.{fmt}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        paths.append(path)
    plt.close(fig)
    return paths


def _category_order(frame: pd.DataFrame) -> list[str]:
    column = "category" if "category" in frame.columns else "truth_class"
    values = [str(v) for v in frame[column].drop_duplicates() if str(v)]
    preferred = ["null", "outlier_null", "protein_driven_g2", "true_up_g2",
                 "true_down_g3", "ptm_specific_g4", "high_variance_g2",
                 "missing_g2", "one_batch_g2", "no_reference_g2"]
    return [v for v in preferred if v in values] + sorted(set(values) - set(preferred))


def plot_estimated_vs_true(results: pd.DataFrame, out_dir: Path,
                           formats: Sequence[str]) -> list[Path]:
    data = _numeric(results, ["true_raw_effect", "true_adjusted_effect",
                              "raw_logFC", "adjusted_logFC"])
    categories = _category_order(data)
    palette = plt.cm.tab20(np.linspace(0, 1, max(20, len(categories))))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=False)
    specs = [("true_raw_effect", "raw_logFC", "Raw site contrast"),
             ("true_adjusted_effect", "adjusted_logFC", "Protein-adjusted contrast")]
    for ax, (xcol, ycol, title) in zip(axes, specs):
        for color, category in zip(palette, categories):
            group = data[data["category"].astype(str) == category] \
                if "category" in data else data[data["truth_class"].astype(str) == category]
            ax.scatter(group[xcol], group[ycol], s=20, alpha=0.72,
                       color=color, label=category, edgecolors="none")
        values = pd.concat([data[xcol], data[ycol]]).replace([np.inf, -np.inf], np.nan).dropna()
        if len(values):
            low, high = float(values.min()), float(values.max())
            pad = max(0.15, 0.06 * (high - low))
            ax.plot([low - pad, high + pad], [low - pad, high + pad],
                    "--", color="black", linewidth=1, label="unbiased: y = x")
            ax.set_xlim(low - pad, high + pad)
            ax.set_ylim(low - pad, high + pad)
        ax.set_xlabel("True log2 effect")
        ax.set_ylabel("Estimated log2 effect")
        ax.set_title(title)
        ax.grid(**GRID)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", bbox_to_anchor=(1.22, 0.5),
               fontsize=8, frameon=False)
    fig.suptitle("Ground-truth recovery before and after protein adjustment")
    fig.tight_layout()
    return _save(fig, out_dir, "01_estimated_vs_true_effects", formats)


def plot_error_by_category(results: pd.DataFrame, out_dir: Path,
                           formats: Sequence[str]) -> list[Path]:
    data = _numeric(results, ["raw_error", "adjusted_error"])
    categories = _category_order(data)
    cat_col = "category" if "category" in data else "truth_class"
    raw = [data.loc[data[cat_col].astype(str) == c, "raw_error"].dropna()
           for c in categories]
    adjusted = [data.loc[data[cat_col].astype(str) == c, "adjusted_error"].dropna()
                for c in categories]
    positions = np.arange(len(categories), dtype=float)
    fig, ax = plt.subplots(figsize=(max(11, len(categories) * 1.15), 5.8))
    width = 0.34
    bp1 = ax.boxplot(raw, positions=positions - width / 2, widths=width,
                     patch_artist=True, showfliers=True,
                     medianprops=dict(color="black"))
    bp2 = ax.boxplot(adjusted, positions=positions + width / 2, widths=width,
                     patch_artist=True, showfliers=True,
                     medianprops=dict(color="black"))
    for patch in bp1["boxes"]:
        patch.set_facecolor(RAW_COLOR)
        patch.set_alpha(0.65)
    for patch in bp2["boxes"]:
        patch.set_facecolor(ADJ_COLOR)
        patch.set_alpha(0.65)
    ax.axhline(0, color="black", linestyle="--", linewidth=1)
    ax.set_xticks(positions, categories, rotation=40, ha="right")
    ax.set_ylabel("Estimated minus true log2 effect")
    ax.set_title("Effect-estimation error by ground-truth category")
    ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ["Raw", "Protein-adjusted"],
              frameon=False)
    ax.grid(axis="y", **GRID)
    fig.tight_layout()
    return _save(fig, out_dir, "02_estimation_error_by_category", formats)


def plot_protein_only(results: pd.DataFrame, out_dir: Path,
                      formats: Sequence[str]) -> list[Path]:
    data = _numeric(results, ["raw_logFC", "adjusted_logFC", "raw_P.Value",
                              "adjusted_P.Value", "raw_adj.P.Val",
                              "adjusted_adj.P.Val", "true_protein_effect"])
    subset = data[data["truth_class"].astype(str) == "protein_only"].copy()
    if subset.empty and "category" in data:
        subset = data[data["category"].astype(str).str.contains("protein", case=False)].copy()
    if subset.empty:
        return []
    subset = subset.sort_values(["contrast", "site"]).reset_index(drop=True)
    x = np.arange(len(subset))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4),
                             gridspec_kw={"width_ratios": [2.1, 1]})
    ax = axes[0]
    for i, row in subset.iterrows():
        ax.plot([i, i], [row["raw_logFC"], row["adjusted_logFC"]],
                color="grey", alpha=0.35, linewidth=0.8)
    ax.scatter(x, subset["raw_logFC"], color=RAW_COLOR, s=24, label="Raw")
    ax.scatter(x, subset["adjusted_logFC"], color=ADJ_COLOR, s=24,
               label="Protein-adjusted")
    ax.axhline(0, color="black", linestyle="--", linewidth=1,
               label="Expected adjusted effect")
    ax.set_ylabel("Estimated log2 effect")
    ax.set_xlabel("Protein-only site × contrast (sorted)")
    ax.set_title("Removal of known protein-only effects")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", **GRID)

    rates = {
        "Raw": [(subset["raw_P.Value"] < 0.05).mean(),
                (subset["raw_adj.P.Val"] < 0.05).mean()],
        "Adjusted": [(subset["adjusted_P.Value"] < 0.05).mean(),
                     (subset["adjusted_adj.P.Val"] < 0.05).mean()],
    }
    pos = np.arange(2)
    axes[1].bar(pos - 0.18, rates["Raw"], width=0.36, color=RAW_COLOR,
                label="Raw")
    axes[1].bar(pos + 0.18, rates["Adjusted"], width=0.36, color=ADJ_COLOR,
                label="Protein-adjusted")
    axes[1].set_xticks(pos, ["p < 0.05", "BH q < 0.05"])
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("False-positive rate")
    axes[1].set_title("True adjusted effect = 0")
    axes[1].legend(frameon=False, fontsize=9)
    axes[1].grid(axis="y", **GRID)
    fig.tight_layout()
    return _save(fig, out_dir, "03_protein_only_before_after", formats)


def plot_performance_metrics(performance: pd.DataFrame, out_dir: Path,
                             formats: Sequence[str]) -> list[Path]:
    data = _numeric(performance, ["raw_bias", "adjusted_bias", "raw_rmse",
                                  "adjusted_rmse", "adjusted_ci95_coverage"])
    data = data[data["category"].astype(str) != ""].copy() if "category" in data else data
    if data.empty:
        return []
    categories = _category_order(data)
    data["_order"] = data["category"].map({c: i for i, c in enumerate(categories)})
    data = data.sort_values("_order")
    x = np.arange(len(data))
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4))
    for ax, raw_col, adj_col, title, ylabel in [
        (axes[0], "raw_bias", "adjusted_bias", "Bias", "Mean estimation error"),
        (axes[1], "raw_rmse", "adjusted_rmse", "RMSE", "Root mean squared error"),
    ]:
        ax.bar(x - 0.19, data[raw_col], width=0.38, color=RAW_COLOR, label="Raw")
        ax.bar(x + 0.19, data[adj_col], width=0.38, color=ADJ_COLOR,
               label="Protein-adjusted")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, data["category"], rotation=45, ha="right")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis="y", **GRID)
    axes[2].bar(x, data["adjusted_ci95_coverage"], color=ADJ_COLOR)
    axes[2].axhline(0.95, color="black", linestyle="--", label="Nominal 95%")
    axes[2].set_ylim(0, 1.05)
    axes[2].set_ylabel("Ground-truth CI coverage")
    axes[2].set_title("Adjusted 95% CI coverage")
    axes[2].set_xticks(x, data["category"], rotation=45, ha="right")
    axes[2].legend(frameon=False, fontsize=8)
    axes[2].grid(axis="y", **GRID)
    fig.tight_layout()
    return _save(fig, out_dir, "04_bias_rmse_ci_coverage", formats)


def plot_detection_rates(performance: pd.DataFrame, out_dir: Path,
                         formats: Sequence[str]) -> list[Path]:
    columns = ["n_zero_adjusted_effect", "n_nonzero_adjusted_effect",
               "raw_fpr_p05", "adjusted_fpr_p05", "raw_fpr_q05",
               "adjusted_fpr_q05", "raw_recovery_q05", "adjusted_recovery_q05"]
    data = _numeric(performance, columns)
    zero = data[data["n_zero_adjusted_effect"] > 0].copy()
    nonzero = data[data["n_nonzero_adjusted_effect"] > 0].copy()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ax, subset, raw_p, adj_p, title, ylabel in [
        (axes[0], zero, "raw_fpr_p05", "adjusted_fpr_p05",
         "Zero adjusted effects: false positives", "False-positive rate"),
        (axes[1], nonzero, "raw_recovery_q05", "adjusted_recovery_q05",
         "Nonzero adjusted effects: recovery", "Recovery at BH q < 0.05"),
    ]:
        x = np.arange(len(subset))
        ax.bar(x - 0.19, subset[raw_p], width=0.38, color=RAW_COLOR, label="Raw")
        ax.bar(x + 0.19, subset[adj_p], width=0.38, color=ADJ_COLOR,
               label="Protein-adjusted")
        ax.set_xticks(x, subset["category"], rotation=45, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis="y", **GRID)
    if "raw_fpr_q05" in zero:
        # Add q-based FPR as points without hiding the p-value bars.
        x = np.arange(len(zero))
        axes[0].scatter(x, zero["raw_fpr_q05"], color=RAW_COLOR, marker="x",
                        s=50, label="Raw q < 0.05")
        axes[0].scatter(x, zero["adjusted_fpr_q05"], color=ADJ_COLOR, marker="x",
                        s=50, label="Adjusted q < 0.05")
        axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return _save(fig, out_dir, "05_false_positive_and_recovery_rates", formats)


def plot_reference_evidence(reference_qc: pd.DataFrame, out_dir: Path,
                            formats: Sequence[str]) -> list[Path]:
    data = _numeric(reference_qc, ["reference_n_peptides", "reference_n_psms",
                                   "n_peptides_with_value"])
    if "reference_n_peptides" not in data:
        data["reference_n_peptides"] = data["n_peptides_with_value"]
    evidence = data.drop_duplicates(["protein", "batch"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, column, title in [
        (axes[0], "reference_n_peptides", "Reference peptides"),
        (axes[1], "reference_n_psms", "Reference PSMs"),
    ]:
        if column not in evidence:
            ax.text(0.5, 0.5, "Not available", ha="center", va="center")
            ax.set_axis_off()
            continue
        values = evidence[column].dropna()
        if not len(values):
            ax.text(0.5, 0.5, "Not available", ha="center", va="center")
            ax.set_axis_off()
            continue
        bins = np.arange(0.5, max(2.5, float(values.max()) + 1.5), 1)
        ax.hist(values, bins=bins, color=PROTEIN_COLOR, edgecolor="white")
        ax.set_xlabel(f"{title} per protein × batch")
        ax.set_ylabel("Protein × batch count")
        ax.set_title(title)
        ax.grid(axis="y", **GRID)
    fig.suptitle("Evidence supporting the parent-protein estimate")
    fig.tight_layout()
    return _save(fig, out_dir, "06_reference_evidence", formats)


def plot_identity_errors(identity_observations: pd.DataFrame,
                         results: pd.DataFrame, out_dir: Path,
                         formats: Sequence[str]) -> list[Path]:
    identity = _numeric(identity_observations, ["adjustment_identity_error"])
    effects = _numeric(results, ["effect_identity_error"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    values = identity["adjustment_identity_error"].dropna()
    axes[0].hist(values, bins=40, color=PROTEIN_COLOR, edgecolor="white")
    axes[0].set_xlabel("raw − protein − adjusted (log2)")
    axes[0].set_ylabel("Site × sample count")
    axes[0].set_title("Per-sample arithmetic identity")
    axes[0].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[0].grid(axis="y", **GRID)
    effect_values = effects["effect_identity_error"].dropna()
    if len(effect_values):
        axes[1].hist(effect_values, bins=30, color=ADJ_COLOR, edgecolor="white")
    else:
        axes[1].text(0.5, 0.5, "Protein contrast not supplied",
                     ha="center", va="center")
    axes[1].set_xlabel("raw effect − protein effect − adjusted effect")
    axes[1].set_ylabel("Site × contrast count")
    axes[1].set_title("Contrast arithmetic identity")
    axes[1].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[1].grid(axis="y", **GRID)
    fig.tight_layout()
    return _save(fig, out_dir, "07_adjustment_identity_errors", formats)


def plot_reference_robustness(reference_qc: pd.DataFrame, out_dir: Path,
                              formats: Sequence[str]) -> list[Path]:
    columns = ["n_peptides_with_value", "between_peptide_sd_log2",
               "split_half_difference_log2", "max_abs_loo_change_log2"]
    data = _numeric(reference_qc, columns)
    data = data[data["n_peptides_with_value"] >= 2]
    if data.empty:
        return []
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7))
    for ax, column, xlabel, title in [
        (axes[0], "between_peptide_sd_log2", "Between-peptide SD (log2)",
         "Reference dispersion"),
        (axes[1], "split_half_difference_log2", "Half A − half B (log2)",
         "Deterministic split-half difference"),
        (axes[2], "max_abs_loo_change_log2", "Maximum |LOO shift| (log2)",
         "Leave-one-peptide-out robustness"),
    ]:
        values = data[column].dropna()
        ax.hist(values, bins=30, color=PROTEIN_COLOR, edgecolor="white")
        if column == "split_half_difference_log2":
            ax.axvline(0, color="black", linestyle="--", linewidth=1)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Protein × batch × sample count")
        ax.set_title(title)
        ax.grid(axis="y", **GRID)
    fig.tight_layout()
    return _save(fig, out_dir, "08_reference_robustness", formats)


def generate_all_figures(qc_dir: str | Path, out_dir: str | Path | None = None,
                         formats: Sequence[str] = ("png", "pdf")) -> list[Path]:
    """Generate every estimable diagnostic figure and return saved paths."""
    qc_dir = Path(qc_dir)
    out_dir = Path(out_dir) if out_dir is not None else qc_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = _read(qc_dir / "matched_site_contrasts.csv")
    performance = _read(qc_dir / "performance_by_category.csv")
    reference = _read(qc_dir / "reference_peptide_sample_qc.csv")
    identity = _read(qc_dir / "adjustment_identity_by_site_sample.csv")
    paths = []
    paths += plot_estimated_vs_true(results, out_dir, formats)
    paths += plot_error_by_category(results, out_dir, formats)
    paths += plot_protein_only(results, out_dir, formats)
    paths += plot_performance_metrics(performance, out_dir, formats)
    paths += plot_detection_rates(performance, out_dir, formats)
    paths += plot_reference_evidence(reference, out_dir, formats)
    paths += plot_identity_errors(identity, results, out_dir, formats)
    paths += plot_reference_robustness(reference, out_dir, formats)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qc-dir", required=True,
                        help="Directory containing protein-adjustment QC CSV files")
    parser.add_argument("--out", default=None,
                        help="Figure directory (default: <qc-dir>/figures)")
    parser.add_argument("--formats", nargs="+", default=["png", "pdf"],
                        choices=["png", "pdf", "svg"])
    args = parser.parse_args()
    paths = generate_all_figures(args.qc_dir, args.out, args.formats)
    for path in paths:
        print(path)
    if not (Path(args.qc_dir) / "reference_peptide_sample_qc.csv").exists():
        return
    reference = _read(Path(args.qc_dir) / "reference_peptide_sample_qc.csv")
    reference = _numeric(reference, ["n_peptides_with_value"])
    if not (reference["n_peptides_with_value"] >= 2).any():
        print("Reference robustness figure skipped: at least two observed "
              "reference peptides are required; current metrics are not estimable.")


if __name__ == "__main__":
    main()
