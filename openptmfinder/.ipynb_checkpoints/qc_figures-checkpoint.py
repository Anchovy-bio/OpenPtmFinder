#!/usr/bin/env python3
"""QC figures for the openptmfinder statistics pipeline.

Builds the four diagnostics described in the analysis report from the CSV
files the pipeline writes into its output directory:

  1. Spike-in power curve (TPR and FP vs the spiked |log2FC|) from
     spikein_<method>_<tag>.csv
  2. Null p-value calibration histograms (permutation null vs uniform)
     from permutation_pvalues_<method>_<tag>.csv, KS statistic annotated
  3. Pooled-model vs Welch-diagnostic agreement (scatter P.Value vs
     pval_ttest with significance-quadrant counts) from
     final_stat_result_<method>_<tag>.csv
  4. Group variance diagnostics (median log2 variance ratio and the
     fraction of >2-fold sites per contrast) from
     permutation_<method>_<tag>.csv (columns written by calc_stats.py)

Outputs one combined 2x2 overview figure and one figure per panel, as PNG
and PDF, into --out (default: <dir>/qc_figures).

Usage:
    python3 qc_figures.py --dir /path/to/run_output [--tag Phospho]
                          [--out /path/to/figures] [--formats png pdf]
"""

import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from scipy import stats as sstats

PALETTE = ["#1d4e89", "#2a9d8f", "#e07a5f", "#7b2cbf", "#00b4d8",
           "#f3722c", "#4361ee", "#90be6d"]


# ---------------------------------------------------------------- helpers
def find_one(pattern, what, required=False):
    hits = sorted(glob.glob(pattern))
    if not hits:
        msg = f"{what}: no file matches {pattern}"
        if required:
            raise FileNotFoundError(msg)
        print(f"  [skip] {msg}")
        return None
    if len(hits) > 1:
        print(f"  [warn] {what}: multiple matches, using {hits[0]}")
    return hits[0]


def save(fig, out_dir, name, formats):
    for fmt in formats:
        fig.savefig(os.path.join(out_dir, f"{name}.{fmt}"),
                    dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [ok] {name}.{{{','.join(formats)}}}")


def find_perm_summary(pattern, what):
    """Like find_one, but never matches the permutation_pvalues_* table."""
    hits = [h for h in sorted(glob.glob(pattern))
            if "pvalues" not in os.path.basename(h)]
    if not hits:
        print(f"  [skip] {what}: no file matches {pattern}")
        return None
    if len(hits) > 1:
        print(f"  [warn] {what}: multiple matches, using {hits[0]}")
    return hits[0]


def family_label(path, prefix):
    base = os.path.basename(path)
    stem = base[:-4] if base.endswith(".csv") else base
    # strip trailing "_<tag>" from "<prefix><method>_<tag>"
    if stem.startswith(prefix) and "_" in stem[len(prefix):]:
        return stem[len(prefix):].rsplit("_", 1)[0]
    return stem


def short_contrast(con):
    """'TMT_group2_vs_TMT_group1' -> 'group2 vs group1' (label space)."""
    if not isinstance(con, str) or "_vs_" not in con:
        return str(con)

    def _side(s):
        return s.replace("TMT_group", "group").replace("group_", "group")

    a, b = con.split("_vs_", 1)   # pipeline convention: "gB_vs_gA"
    return f"{_side(a)} vs {_side(b)}"


# ------------------------------------------------------------ panel 1
def fig_spikein(path, ax_tpr=None, ax_fp=None):
    """Spike-in power: TPR (FC-gated solid, p-only dashed) + mean FP."""
    df = pd.read_csv(path)
    if df.empty or "tpr" not in df.columns:
        print("  [skip] spike-in table empty or has no 'tpr' column")
        return None
    own = ax_tpr is None
    if own:
        fig, (ax_tpr, ax_fp) = plt.subplots(1, 2, figsize=(11, 4.2))
    for i, (con, g) in enumerate(df.groupby("contrast")):
        color = PALETTE[i % len(PALETTE)]
        lab = short_contrast(con)
        gg = g.groupby("effect_size")
        eff = gg.size().index.to_numpy(dtype=float)
        tpr = gg["tpr"].mean().reindex(eff).to_numpy()
        tpr_lo = gg["tpr"].min().reindex(eff).to_numpy()
        tpr_hi = gg["tpr"].max().reindex(eff).to_numpy()
        fp = gg["n_false_pos"].mean().reindex(eff).to_numpy()
        ax_tpr.fill_between(eff, tpr_lo, tpr_hi, color=color, alpha=0.15)
        ax_tpr.plot(eff, tpr, "o-", color=color, label=lab)
        if "tpr_pval" in g.columns:
            ax_tpr.plot(eff, gg["tpr_pval"].mean().reindex(eff).to_numpy(),
                        "s--", color=color, alpha=0.55,
                        label=f"{lab} (p-only)")
        ax_fp.plot(eff, fp, "o-", color=color, label=lab)
        thr = gg["fc_thresh_used"].mean().reindex(eff).to_numpy()
        for x, y, t in zip(eff, fp, thr):
            ax_fp.annotate(f"FC≥{t:g}", (x, y), textcoords="offset points",
                           xytext=(0, 6), fontsize=7, ha="center",
                           color=color)
    ax_tpr.set_xlabel("spiked |log2FC|")
    ax_tpr.set_ylabel("TPR (recovery rate)")
    ax_tpr.set_ylim(-0.03, 1.08)
    ax_tpr.set_title("Spike-in power")
    ax_tpr.grid(alpha=0.3)
    ax_fp.set_xlabel("spiked |log2FC|")
    ax_fp.set_ylabel("mean false positives per replicate")
    ax_fp.set_title("False positives on the permuted null")
    ax_fp.grid(alpha=0.3)
    ax_fp.legend(fontsize=8)
    if own:
        fig.suptitle(f"Spike-in sensitivity — {family_label(path, 'spikein_')}",
                     fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        return fig
    return True


# ------------------------------------------------------------ panel 2
def fig_pvalue_calibration(path, axes=None, max_points=400000):
    """Null p-value histograms per contrast vs uniform; KS annotated."""
    df = pd.read_csv(path)
    if df.empty or "p_value" not in df.columns:
        print("  [skip] calibration table empty or has no 'p_value' column")
        return None
    cons = list(df["contrast"].unique()) if "contrast" in df.columns else [None]
    own = axes is None
    if own:
        fig, axes = plt.subplots(1, len(cons), figsize=(5 * len(cons), 4),
                                 squeeze=False)
        axes = axes[0]
    bins = np.linspace(0, 1, 21)
    for ax, con in zip(np.ravel(axes), cons):
        sub = df if con is None else df[df["contrast"] == con]
        pv = sub["p_value"].dropna().to_numpy()
        if pv.size > max_points:
            rng = np.random.default_rng(0)
            pv = rng.choice(pv, max_points, replace=False)
        ks = sstats.kstest(pv, "uniform")
        ax.hist(pv, bins=bins, density=True, color="#1d4e89", alpha=0.75)
        ax.axhline(1.0, color="#e07a5f", ls="--", lw=1.2,
                   label="uniform (calibrated)")
        ax.set_xlabel("p-value (permuted null)")
        ax.set_ylabel("density")
        title = f"{short_contrast(con)}\n" if con else ""
        title += (f"n={pv.size:,}; KS={ks.statistic:.3f}, "
                  f"p={ks.pvalue:.1e}")
        ax.set_title(title, fontsize=9)
        ax.legend(fontsize=7)
    if own:
        fig.suptitle(f"Null p-value calibration — "
                     f"{family_label(path, 'permutation_pvalues_')}",
                     fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        return fig
    return True


# ------------------------------------------------------------ panel 3
def fig_welch_agreement(path, axes=None, max_points=60000, alpha=0.05):
    """Scatter P.Value (pooled model) vs pval_ttest (Welch diagnostic)."""
    df = pd.read_csv(path)
    need = {"P.Value", "pval_ttest"}
    if df.empty or not need.issubset(df.columns):
        print("  [skip] final result table lacks P.Value/pval_ttest")
        return None
    cons = list(df["contrast"].dropna().unique()) if "contrast" in df.columns else [None]
    own = axes is None
    if own:
        fig, axes = plt.subplots(1, len(cons), figsize=(5.4 * len(cons), 4.6),
                                 squeeze=False)
        axes = axes[0]
    for ax, con in zip(np.ravel(axes), cons):
        sub = df if con is None else df[df["contrast"] == con]
        sub = sub.dropna(subset=["P.Value", "pval_ttest"])
        if len(sub) > max_points:
            sub = sub.sample(max_points, random_state=0)
        x = -np.log10(sub["P.Value"].clip(lower=1e-300))
        y = -np.log10(sub["pval_ttest"].clip(lower=1e-300))
        lim = max(1.0, float(np.nanpercentile(np.concatenate([x, y]), 99.8)))
        ax.scatter(x, y, s=6, alpha=0.25, color="#1d4e89", edgecolors="none")
        ax.plot([0, lim], [0, lim], color="#e07a5f", ls="--", lw=1,
                label="identity")
        ax.axvline(-np.log10(alpha), color="grey", ls=":", lw=1)
        ax.axhline(-np.log10(alpha), color="grey", ls=":", lw=1)
        # significance-quadrant agreement at the raw-p < alpha level
        sig_p, sig_w = sub["P.Value"] < alpha, sub["pval_ttest"] < alpha
        n_pp = int((sig_p & sig_w).sum())
        n_po = int((sig_p & ~sig_w).sum())
        n_op = int((~sig_p & sig_w).sum())
        n_nn = int((~sig_p & ~sig_w).sum())
        rho = (sstats.spearmanr(sub["P.Value"], sub["pval_ttest"]).statistic
               if len(sub) > 10 else np.nan)
        title = f"{short_contrast(con)}\n" if con else ""
        title += (f"both={n_pp:,} · pooled-only={n_po:,}\n"
                  f"Welch-only={n_op:,} · neither={n_nn:,}\n"
                  f"Spearman ρ = {rho:.3f}")
        ax.set_title(title, fontsize=8)
        ax.set_xlabel(r"$-\log_{10}$ p, pooled model")
        ax.set_ylabel(r"$-\log_{10}$ p, Welch diag.")
        ax.set_xlim(0, lim * 1.02)
        ax.set_ylim(0, lim * 1.02)
        ax.legend(fontsize=8, loc="upper left")
        print(f"    {con}: concordant {(n_pp + n_nn) / max(len(sub), 1):.1%} "
              f"of {len(sub):,} sites at p<{alpha}")
    if own:
        fig.suptitle(f"Pooled model vs Welch diagnostic — "
                     f"{family_label(path, 'final_stat_result_')}",
                     fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        return fig
    return True


# ------------------------------------------------------------ panel 4
def fig_variance_diag(path, ax=None):
    """Group residual-variance diagnostics per contrast."""
    df = pd.read_csv(path)
    if df.empty or "median_log2_var_ratio" not in df.columns:
        print("  [skip] permutation summary lacks variance diagnostics "
              "(needs a current calc_stats.py run)")
        return None
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
    sub = df.dropna(subset=["median_log2_var_ratio"])
    cons = sub["contrast"].tolist()
    vals = sub["median_log2_var_ratio"].to_numpy()
    fracs = (sub["frac_sites_gt_2fold"].to_numpy() * 100
             if "frac_sites_gt_2fold" in sub.columns else None)
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(cons))]
    bars = ax.bar(range(len(cons)), vals, color=colors, alpha=0.85)
    ax.axhline(1.0, color="#c0392b", ls="--", lw=1.2,
               label="|median| = 1 (2-fold, warning threshold)")
    ax.axhline(-1.0, color="#c0392b", ls="--", lw=1.2)
    ax.axhline(0.0, color="black", lw=0.8)
    for i, (b, v) in enumerate(zip(bars, vals)):
        note = f"{v:+.2f}"
        if fracs is not None:
            note += f"\n{fracs[i]:.0f}% sites >2-fold"
        ax.annotate(note, (b.get_x() + b.get_width() / 2, v),
                    textcoords="offset points",
                    xytext=(0, 6 if v >= 0 else -18), ha="center",
                    fontsize=8)
    ax.set_xticks(range(len(cons)))
    ax.set_xticklabels(cons, rotation=15, ha="right")
    ax.set_ylabel("median log2(var_groupB / var_groupA)")
    ax.set_title("Group residual-variance diagnostic "
                 "(pooled-variance assumption)")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8, loc="upper left")
    if own:
        fig.tight_layout()
        return fig
    return True


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", required=True, help="pipeline output directory")
    ap.add_argument("--out", default=None,
                    help="figure output directory (default: <dir>/qc_figures)")
    ap.add_argument("--tag", default="*",
                    help="modification tag filter, e.g. Phospho (default: *)")
    ap.add_argument("--formats", nargs="+", default=["png", "pdf"],
                    choices=["png", "pdf", "svg"])
    args = ap.parse_args()

    d, out_dir = args.dir, args.out or os.path.join(args.dir, "qc_figures")
    os.makedirs(out_dir, exist_ok=True)
    tag = args.tag

    print(f"Reading pipeline outputs from: {d}")
    print(f"Writing figures to: {out_dir}\n")

    p_spike = find_one(os.path.join(d, f"spikein_*_{tag}.csv"), "spike-in")
    p_calib = find_one(os.path.join(d, f"permutation_pvalues_*_{tag}.csv"),
                       "p-value calibration")
    p_final = find_one(os.path.join(d, f"final_stat_result_*_{tag}.csv"),
                       "final statistics")
    p_perm = find_perm_summary(os.path.join(d, f"permutation_*_{tag}.csv"),
                               "permutation summary")

    # individual panels
    f1 = fig_spikein(p_spike) if p_spike else None
    if f1:
        save(f1, out_dir, "qc1_spikein_power", args.formats)
    f2 = fig_pvalue_calibration(p_calib) if p_calib else None
    if f2:
        save(f2, out_dir, "qc2_null_pvalue_calibration", args.formats)
    f3 = fig_welch_agreement(p_final) if p_final else None
    if f3:
        save(f3, out_dir, "qc3_welch_agreement", args.formats)
    f4 = fig_variance_diag(p_perm) if p_perm else None
    if f4:
        save(f4, out_dir, "qc4_group_variance", args.formats)

    # combined overview
    made = [f is not None for f in (f1, f2, f3, f4)]
    if not any(made):
        print("No panels could be built - nothing to combine.")
        return 1
    print("\nCombined overview:")
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.32)
    if made[0]:
        sub = gs[0, 0].subgridspec(1, 2)
        fig_spikein(p_spike,
                    ax_tpr=fig.add_subplot(sub[0, 0]),
                    ax_fp=fig.add_subplot(sub[0, 1]))
    if made[1]:
        cons = (pd.read_csv(p_calib)["contrast"].nunique()
                if p_calib else 1)
        ncols = min(int(cons), 3)
        sub = gs[0, 1].subgridspec(1, ncols)
        fig_pvalue_calibration(p_calib,
                               axes=[fig.add_subplot(sub[0, j])
                                     for j in range(ncols)])
    if made[2]:
        ncons = (pd.read_csv(p_final)["contrast"].nunique()
                 if p_final else 1)
        ncols = min(int(ncons), 3)
        sub = gs[1, 0].subgridspec(1, ncols)
        fig_welch_agreement(p_final,
                            axes=[fig.add_subplot(sub[0, j])
                                  for j in range(ncols)])
    if made[3]:
        fig_variance_diag(p_perm, ax=fig.add_subplot(gs[1, 1]))
    fig.suptitle("Statistics QC overview", fontsize=13)
    save(fig, out_dir, "qc_overview", args.formats)

    if not all(made):
        missing = [name for name, ok in
                   zip(("spike-in", "p-value calibration", "Welch agreement",
                        "variance diagnostic"), made) if not ok]
        print(f"\nNote: panels missing for: {', '.join(missing)} "
              f"(run the pipeline with run_permutation/run_spikein enabled "
              f"and a current calc_stats.py to produce all inputs).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
