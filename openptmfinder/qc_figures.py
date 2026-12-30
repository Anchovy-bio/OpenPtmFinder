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
  5. Permutation null distribution of the hit count with the observed
     count marked (perm_counts column of permutation_<method>_<tag>.csv)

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
    """Spike-in power and false-positive behaviour.

    Left:  TPR vs the spiked |log2FC| (solid = the reporting rule,
           adj.P.Val < alpha AND |logFC| >= gate; dashed = p-only power).
           The FC gate is ADAPTIVE per effect size (fc_thresh_used =
           min(logfc_thresh, 0.5*effect)), so the gate of every point is
           written into the x tick labels - the power curve is only
           interpretable together with its gate.
    Right: false positives among NON-spiked sites vs the FC gate actually
           used for the row (fc_thresh_used), NOT vs the spiked effect:
           FP is a property of the permuted null and the reporting gate,
           not of the spike magnitude. Plotting it against effect_size and
           annotating the gate mislabels every point (a point at x=2.0
           would carry the label 'FC>=1.0'). Points = individual
           replicates (jittered) - with few replicates the MEAN hides the
           heavy tail (single labelings can yield hundreds of FPs), so the
           line is the MEDIAN; the right axis shows the median empirical
           FDR with the nominal alpha reference. A top axis maps each gate
           back to the spike size it was measured in. Rows sharing a gate
           (effect >= 2*logfc_thresh) are pooled within the gate.
    """
    df = pd.read_csv(path)
    if df.empty or "tpr" not in df.columns:
        print("  [skip] spike-in table empty or has no 'tpr' column")
        return None
    own = ax_tpr is None
    if own:
        fig, (ax_tpr, ax_fp) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax_fp2 = ax_fp.twinx()

    contrasts = list(df.groupby("contrast"))
    n_con = len(contrasts)
    for i, (con, g) in enumerate(contrasts):
        color = PALETTE[i % len(PALETTE)]
        lab = short_contrast(con)
        # ---- power vs the spiked effect ----
        gg = g.groupby("effect_size")
        eff = gg.size().index.to_numpy(dtype=float)
        tpr = gg["tpr"].mean().reindex(eff).to_numpy()
        tpr_lo = gg["tpr"].min().reindex(eff).to_numpy()
        tpr_hi = gg["tpr"].max().reindex(eff).to_numpy()
        ok = np.isfinite(tpr)
        ax_tpr.fill_between(eff[ok], tpr_lo[ok], tpr_hi[ok],
                            color=color, alpha=0.15)
        ax_tpr.plot(eff[ok], tpr[ok], "o-", color=color, label=lab)
        if "tpr_pval" in g.columns:
            tpr_p = gg["tpr_pval"].mean().reindex(eff).to_numpy()
            ax_tpr.plot(eff[ok], tpr_p[ok], "s--", color=color, alpha=0.55,
                        label=f"{lab} (p-only)")
        # ---- false positives vs the gate actually used ----
        gx = g.groupby("fc_thresh_used")
        gates = gx.size().index.to_numpy(dtype=float)
        jitter = (i - (n_con - 1) / 2.0) * 0.02
        for gate, sub in gx:
            ax_fp.scatter(np.full(len(sub), gate + jitter),
                          sub["n_false_pos"], s=14, color=color, alpha=0.45,
                          edgecolors="none", zorder=2)
        ax_fp.plot(gates, gx["n_false_pos"].median().reindex(gates),
                   "o-", color=color, label=lab, zorder=3)
        if "empirical_fdr" in g.columns:
            ax_fp2.plot(gates,
                        gx["empirical_fdr"].median().reindex(gates),
                        "s:", color=color, alpha=0.8,
                        label=f"{lab} (median FDR)")

    # gates are identical across contrasts: write them into the tick labels
    gate_of_eff = df.groupby("effect_size")["fc_thresh_used"].first()
    ax_tpr.set_xticks(list(gate_of_eff.index))
    ax_tpr.set_xticklabels([f"{e:g}\nFC≥{gt:g}"
                            for e, gt in gate_of_eff.items()], fontsize=8)
    ax_tpr.set_xlabel("spiked |log2FC|  (reporting FC gate below)")
    ax_tpr.set_ylabel("TPR (recovery rate)")
    ax_tpr.set_ylim(-0.03, 1.08)
    ax_tpr.set_title("Spike-in power")
    ax_tpr.grid(alpha=0.3)
    ax_tpr.legend(fontsize=8, loc="lower right")

    all_gates = np.sort(df["fc_thresh_used"].unique())
    ax_fp.set_xticks(all_gates)
    ax_fp.set_xticklabels([f"{gt:g}" for gt in all_gates], fontsize=8)
    ax_fp.set_xlim(all_gates[0] - 0.06, all_gates[-1] + 0.06)
    ax_fp.set_yscale("symlog", linthresh=10, linscale=1)
    ymax = max(float(df["n_false_pos"].max()) * 1.35, 15.0)
    ax_fp.set_ylim(-1, ymax)
    ticks = [t for t in (0, 1, 3, 10, 30, 100, 300) if t <= ymax]
    ax_fp.set_yticks(ticks)
    ax_fp.set_yticklabels([str(t) for t in ticks])
    ax_fp.minorticks_off()
    ax_fp.set_xlabel("reporting FC gate (|log2FC| ≥)")
    ax_fp.set_ylabel("false positives per replicate\n"
                     "(points = replicates, line = median)")
    ax_fp.set_title("False positives on the permuted null")
    ax_fp.grid(alpha=0.3)
    # map every gate back to the spike size it was measured at
    eff_of_gate = df.groupby("fc_thresh_used")["effect_size"].mean()
    ax_top = ax_fp.secondary_xaxis("top")
    ax_top.set_xticks(list(eff_of_gate.index))
    ax_top.set_xticklabels([f"{e:g}" for e in eff_of_gate.values],
                           fontsize=8)
    ax_top.set_xlabel("spiked |log2FC| of the replicate", fontsize=8)

    fdr_top = float(df.groupby(["contrast", "fc_thresh_used"])
                    ["empirical_fdr"].median().max()) \
        if "empirical_fdr" in df.columns else 0.0
    ax_fp2.set_ylim(0, min(1.0, fdr_top * 1.3 + 0.02))
    ax_fp2.set_ylabel("median empirical FDR")
    ax_fp2.axhline(0.05, color="#c0392b", ls="--", lw=1,
                   label="nominal FDR = 0.05")
    h1, l1 = ax_fp.get_legend_handles_labels()
    h2, l2 = ax_fp2.get_legend_handles_labels()
    ax_fp.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper left")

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
    ax.set_xticklabels([short_contrast(c) for c in cons],
                       rotation=15, ha="right")
    ax.set_ylabel("median log2(var_groupB / var_groupA)")
    ax.set_title("Group residual-variance diagnostic "
                 "(pooled-variance assumption)")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8, loc="upper left")
    if own:
        fig.tight_layout()
        return fig
    return True


# ------------------------------------------------------------ panel 5
def fig_perm_null(path, axes=None):
    """Permutation null distribution of the hit count per contrast.

    Histogram of hits under batch-stratified label permutation with the
    observed hit count marked. The x-axis is symlog (linear to 10, log
    above): the bulk of labelings gives 0-3 hits, but the heavy right tail
    (rare labelings aligned with latent sample structure producing
    hundreds of "null" hits) is exactly the part that matters for the
    permutation p-value and the empirical FDR - both are annotated
    together with the null mean/p95/max.
    """
    df = pd.read_csv(path)
    need = {"perm_counts", "obs_hits", "contrast"}
    if df.empty or not need.issubset(df.columns):
        print("  [skip] permutation summary lacks perm_counts/obs_hits")
        return None
    df = df.dropna(subset=["perm_counts"])
    if df.empty:
        print("  [skip] permutation summary: perm_counts empty")
        return None
    own = axes is None
    if own:
        fig, axes = plt.subplots(1, len(df), figsize=(5.2 * len(df), 4.0),
                                 squeeze=False)
        axes = axes[0]
    for ax, (_, r) in zip(np.ravel(axes), df.iterrows()):
        try:
            counts = np.array([float(x) for x in str(r["perm_counts"])
                               .split(";") if x.strip() != ""])
        except ValueError:
            continue
        counts = counts[np.isfinite(counts)]
        if counts.size == 0:
            continue
        obs = float(r["obs_hits"])
        xmax = max(counts.max(), obs) * 1.05
        bins = np.unique(np.concatenate([np.arange(0, 11),
                                         np.geomspace(10, xmax, 24)]))
        ax.hist(counts, bins=bins, color="#1d4e89", alpha=0.75)
        ax.axvline(obs, color="#e07a5f", ls="--", lw=1.5,
                   label=f"observed = {obs:g}")
        # log-y: the heavy right tail (single-digit labeling counts) is the
        # informative part and is invisible on a linear count scale
        ax.set_yscale("log")
        ax.set_ylim(0.8, None)
        ax.set_xscale("symlog", linthresh=10, linscale=1)
        xt = [t for t in (0, 1, 3, 10, 30, 100, 300, 500) if t <= xmax]
        ax.set_xticks(xt)
        ax.set_xticklabels([str(t) for t in xt], fontsize=8)
        ax.minorticks_off()
        ax.set_xlabel("hits under permuted labels")
        ax.set_ylabel("# labelings")
        title = f"{short_contrast(r['contrast'])}\n"
        if "perm_pval" in r and pd.notna(r["perm_pval"]):
            title += f"perm p = {r['perm_pval']:.3g}"
        if "empirical_fdr" in r and pd.notna(r["empirical_fdr"]):
            title += f" · empirical FDR = {r['empirical_fdr']:.3g}"
        title += (f"\nnull: mean={counts.mean():.1f}, "
                  f"p95={np.percentile(counts, 95):.0f}, "
                  f"max={counts.max():.0f} of {counts.size:,}")
        ax.set_title(title, fontsize=8)
        ax.legend(fontsize=8, loc="upper right")
    if own:
        fig.suptitle(f"Permutation null of the hit count — "
                     f"{family_label(path, 'permutation_')}", fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        return fig
    return True


# ------------------------------------------- RT isomer diagnostics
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
    f5 = fig_perm_null(p_perm) if p_perm else None
    if f5:
        save(f5, out_dir, "qc5_permutation_null", args.formats)

    # combined overview
    made = [f is not None for f in (f1, f2, f3, f4, f5)]
    if not any(made):
        print("No panels could be built - nothing to combine.")
        return 1
    print("\nCombined overview:")
    fig = plt.figure(figsize=(16, 16))
    gs = fig.add_gridspec(3, 2, hspace=0.55, wspace=0.32,
                          height_ratios=[1, 1, 0.9])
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
    if made[4]:
        nnull = int(pd.read_csv(p_perm)["perm_counts"].notna().sum())
        sub = gs[2, :].subgridspec(1, nnull)
        fig_perm_null(p_perm,
                      axes=[fig.add_subplot(sub[0, j])
                            for j in range(nnull)])
    fig.suptitle("Statistics QC overview", fontsize=13)
    save(fig, out_dir, "qc_overview", args.formats)

    if not all(made):
        missing = [name for name, ok in
                   zip(("spike-in", "p-value calibration", "Welch agreement",
                        "variance diagnostic", "permutation null"), made)
                   if not ok]
        print(f"\nNote: panels missing for: {', '.join(missing)} "
              f"(run the pipeline with run_permutation/run_spikein enabled "
              f"and a current calc_stats.py to produce all inputs).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
