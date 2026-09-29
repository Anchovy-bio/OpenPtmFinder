#!/usr/bin/env python3
"""
Variance-calibration figure: is the PREDICTED aggregation variance honest?

Companion to variance_profile_figure.py. That script compares the empirical
variance of the point estimates - which are nearly identical between the
weighted and the plain-median aggregation on PSM-sparse data (most subgroups
are singletons, so all methods collapse to the same location estimate). The
actual advantage of the weighted scheme is the honesty of the variance it
exports (the *_var / *_prec columns feeding the WLS model). This script
visualizes exactly that.

Design: split-half standardized residuals.
  For every (site, batch) with enough PSMs, the PSMs are split into two
  random halves; each half is aggregated independently, giving x_A, x_B and
  the method's own predicted variances v_A, v_B. Both halves estimate the
  SAME quantity, so

      z = (x_A - x_B) / sqrt(v_A + v_B)  ~  N(0, 1)

  iff the predicted variances are honest. Overconfident variances (too
  small) yield |z| >> 1; conservative ones yield |z| << 1. The same split
  is evaluated by three methods:

    * weighted + tau2 (new)      - random-effects weights
                                   1/(sigma_i^2/n_eff_i + tau^2);
    * weighted fixed-effects     - legacy precision weights n_eff/sigma^2
      (legacy, tau2=0)             (tau2_mode = off);
    * plain median               - per-half median with the classical
                                   asymptotic variance of the median,
                                   var = (pi/2) * s^2 / n, s^2 = within-half
                                   PSM scatter (the iid assumption the plain
                                   median implicitly makes).

  Panel A: normal QQ plot of the pooled z-scores - the honest method lies
  on the diagonal, overconfident methods bend up.
  Panel B: variance inflation factor VIF = mean(z^2) per n_psm stratum
  (same bins as variance_profile_figure.py); honest = 1.

Input: the PSM-level table fed into statistics() (main.py saves it as
normalization_df.pickle; csv also accepted). One table is enough - all
three methods are computed internally from the same PSMs.

    python3 variance_calibration_figure.py \
        --psm_table /path/to/normalization_df.pickle \
        --tag Phospho \
        --out variance_calibration.png

NOTE: repeated splits of the same site are correlated, so the QQ plot is
illustrative; the per-stratum VIF with --reps kept small (default 6) is
the robust summary. Sites are subsampled with --max_sites for speed.
"""

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as sps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from calc_stats import (bayesian_site_aggregation,
                            compute_batch_global_prior,
                            compute_batch_tau2)
except ModuleNotFoundError:
    # calc_stats imports three small utilities from functions.py, which in
    # turn requires the heavy preprocessing stack (pyteomics, deeplc).
    # The aggregation functions used here never call those utilities, so
    # when the preprocessing stack is unavailable a minimal stub lets the
    # calibration figure run standalone. On a full pipeline installation
    # the normal import above succeeds and this branch never executes.
    import types
    stub = types.ModuleType("functions")
    stub.drop_duplicates_list_safe = lambda d: d
    stub.normalize_tmt_token = lambda x: x
    stub.tmt_label_ordinal_map = lambda x: {}
    sys.modules["functions"] = stub
    from calc_stats import (bayesian_site_aggregation,
                            compute_batch_global_prior,
                            compute_batch_tau2)

# same strata as variance_profile_figure.py: PSMs per (batch, site)
BINS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 10**9)]
BIN_LABELS = ["1", "2", "3-4", "5-8", "9+"]

METHODS = [
    # key, label, color, marker
    ("median",  "plain median (naive var)",        "#b2182b", "s"),
    ("legacy",  "weighted, fixed-effects (tau2=0)", "#7570b3", "^"),
    ("new",     "weighted + tau2 (new)",            "#2166ac", "o"),
]


def load_psm(path):
    df = pd.read_pickle(path) if path.endswith((".pickle", ".pkl")) \
        else pd.read_csv(path)
    need = {"protein", "peptide", "batch", "charge", "scannr"}
    missing = need - set(df.columns)
    if missing:
        sys.exit(f"[error] {path}: missing columns {sorted(missing)}")
    return df


def prepare(df, tag, site_mode, type_experiment):
    """Mirror the pipeline's dedup/filter and build the site key."""
    channel_cols = [c for c in df.columns if str(c).endswith("_norm")]
    if not channel_cols:
        sys.exit("[error] no *_norm channel columns found - is this the "
                 "normalized PSM table (normalization_df.pickle)?")

    dedup = [c for c in ["peptide", "isotope_error", "charge",
                         "file_name", "scannr"] if c in df.columns]
    df = df.drop_duplicates(subset=dedup).reset_index(drop=True)

    if "Modification" in df.columns:
        if tag:
            df = df[df["Modification"] == tag]
        else:
            df = df[df["Modification"] != "reference"]
    if df.empty:
        sys.exit(f"[error] no rows left after filtering (tag={tag!r})")

    if site_mode == "aggregate":
        if "position_in_protein" not in df.columns:
            sys.exit("[error] --site aggregate needs the "
                     "'position_in_protein' column")
        pos = pd.to_numeric(df["position_in_protein"],
                            errors="coerce").astype("Int64").astype(str)
        df["site"] = df["protein"].astype(str) + "_" + pos
    else:  # median: peptide-level sites, as in calculating_method=median
        df["site"] = df["protein"].astype(str) + "_" + df["peptide"].astype(str)
    return df, channel_cols


def aggregate_half(half, site_mode, type_experiment, channel_cols,
                   prior, tau2, which):
    """Aggregate one half of a site's PSMs; return (values, variances)."""
    if which == "median":
        X = half[channel_cols].to_numpy(dtype=float, copy=True)
        X[X == 0] = np.nan
        n = np.sum(np.isfinite(X), axis=0).astype(float)
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            vals = np.nanmedian(X, axis=0)
            s2 = np.nanvar(X, axis=0, ddof=1)
        # classical asymptotic variance of the median under iid noise
        var = (np.pi / 2.0) * s2 / np.maximum(n, 1)
        var[(n < 2) | ~np.isfinite(s2)] = np.nan
        return vals, var

    tau2_batch = tau2 if which == "new" else None
    out = bayesian_site_aggregation(
        half, prior, method=site_mode, type_experiment=type_experiment,
        channel_cols=channel_cols, tau2_batch=tau2_batch)
    vals = out[channel_cols].to_numpy(dtype=float)
    var = out[[c.replace("_norm", "_var") for c in channel_cols]] \
        .to_numpy(dtype=float)
    return vals, var


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--psm_table", required=True,
                    help="PSM-level table (normalization_df.pickle or csv)")
    ap.add_argument("--tag", default=None,
                    help="value of the 'Modification' column to keep "
                         "(e.g. Phospho); default: all non-reference rows")
    ap.add_argument("--site", choices=["median", "aggregate"],
                    default="median",
                    help="site definition: median = protein_peptide (default), "
                         "aggregate = protein_position")
    ap.add_argument("--type_experiment", default="phospho enrichment",
                    choices=["phospho enrichment", "whole proteome"])
    ap.add_argument("--tau2", choices=["site", "estimate", "off"],
                    default="site",
                    help="tau^2 mode for the 'new' curve: site = per-site "
                         "EB partial pooling (default), estimate = flat "
                         "channel-level tau^2, off = tau2 disabled")
    ap.add_argument("--dump_z", default=None,
                    help="optional csv path: per-(site, batch, split, method) "
                         "mean z^2 and max |z| for tail diagnostics (which "
                         "sites drive the residual overconfidence)")
    ap.add_argument("--reps", type=int, default=6,
                    help="random splits per (site, batch) (default 6)")
    ap.add_argument("--min_half", type=int, default=2,
                    help="minimum PSMs per half (default 2 -> sites with "
                         ">= 4 PSMs per batch enter the calibration)")
    ap.add_argument("--max_sites", type=int, default=2000,
                    help="random subsample of (site, batch) units for speed "
                         "(default 2000; 0 = all)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="variance_calibration.png")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    df = load_psm(args.psm_table)
    df, channel_cols = prepare(df, args.tag, args.site, args.type_experiment)
    df["batch"] = df["batch"].astype(int)

    # batch-level priors and tau2, exactly as statistics() computes them
    psm_cols = (["peptide", "charge", "isotope_error"]
                if args.type_experiment == "phospho enrichment"
                else ["peptide", "charge"])
    psm_cols = [c for c in psm_cols if c in df.columns]
    site_keys = (["protein", "position_in_protein"]
                 if args.site == "aggregate" else ["protein", "peptide"])
    site_keys = [c for c in site_keys if c in df.columns]

    prior, tau2 = {}, {}
    for b in df["batch"].unique():
        sub = df[df["batch"] == b]
        prior[b] = compute_batch_global_prior(sub, channel_cols=channel_cols)
        if args.tau2 == "off":
            tau2[b] = np.zeros(len(channel_cols))
        elif args.tau2 == "site":
            tau2[b] = compute_batch_tau2(
                sub, site_keys, psm_cols, channel_cols,
                var_within_prior=prior[b], return_sites=True)
        else:
            tau2[b] = compute_batch_tau2(
                sub, site_keys, psm_cols, channel_cols,
                var_within_prior=prior[b])
    chan_vecs = [t[0] if isinstance(t, tuple) else t for t in tau2.values()]
    med_tau2 = float(np.nanmedian(np.vstack(chan_vecs)))
    n_site = sum(len(t[1]) for t in tau2.values()
                 if isinstance(t, tuple) and t[1] is not None)
    print(f"[info] batches: {len(prior)}, channels: {len(channel_cols)}, "
          f"median tau2 = {med_tau2:.4f} (mode={args.tau2}"
          + (f", per-site tau2 for {n_site} sites" if args.tau2 == "site"
             else "") + ")")

    # ---- split-half z-scores per (site, batch) ----
    z_by_method = {k: [] for k, _, _, _ in METHODS}
    n_by_method = {k: [] for k, _, _, _ in METHODS}
    dump_rows = []
    units = [g for _, g in df.groupby(["site", "batch"], sort=False)
             if len(g) >= 2 * args.min_half]
    if args.max_sites and len(units) > args.max_sites:
        idx = rng.choice(len(units), args.max_sites, replace=False)
        units = [units[i] for i in idx]
    print(f"[info] (site, batch) units with >= {2 * args.min_half} PSMs: "
          f"{len(units)}")

    for g in units:
        b = int(g["batch"].iloc[0])
        n_psm = len(g)
        site_name = g["site"].iloc[0]
        for rep in range(args.reps):
            perm = rng.permutation(n_psm)
            h = n_psm // 2
            halves = (g.iloc[perm[:h]], g.iloc[perm[h:]])
            for key, _, _, _ in METHODS:
                va, pa = aggregate_half(halves[0], args.site,
                                        args.type_experiment, channel_cols,
                                        {b: prior[b]}, {b: tau2[b]}, key)
                vb, pb = aggregate_half(halves[1], args.site,
                                        args.type_experiment, channel_cols,
                                        {b: prior[b]}, {b: tau2[b]}, key)
                with np.errstate(invalid="ignore", divide="ignore"):
                    z = (va - vb) / np.sqrt(pa + pb)
                z = z[np.isfinite(z)]
                if len(z):
                    z_by_method[key].append(z)
                    n_by_method[key].append(n_psm)
                    if args.dump_z:
                        dump_rows.append({
                            "site": site_name, "batch": b, "n_psm": n_psm,
                            "rep": rep, "method": key,
                            "mean_z2": float(np.mean(z ** 2)),
                            "max_abs_z": float(np.max(np.abs(z))),
                            "n_channels": len(z)})

    # ---- console summary ----
    print("\nmethod                           VIF=mean(z^2)  median(z^2)/0.455  n_z")
    summary = {}
    for key, label, _, _ in METHODS:
        z = np.concatenate(z_by_method[key]) if z_by_method[key] \
            else np.array([np.nan])
        vif = float(np.mean(z ** 2))
        med_ratio = float(np.median(z ** 2) / 0.455)
        summary[key] = (vif, med_ratio)
        print(f"{label:34s} {vif:12.2f}  {med_ratio:18.2f}  {len(z):6d}")
    print("\nVIF = 1: honest variance;  > 1: overconfident (variance too small);"
          "  < 1: conservative.")

    # ---- tail diagnostics: the mean VIF is driven by the extreme z's ----
    print("\ntail calibration (expected under N(0,1): "
          "P(|z|>2)=4.55%, P(|z|>3)=0.27%):")
    print("method                           P(|z|>2), %   P(|z|>3), %   "
          "share of sum(z^2) from top 1% |z|, %")
    for key, label, _, _ in METHODS:
        z = np.concatenate(z_by_method[key])
        az = np.abs(z)
        p2 = 100.0 * float(np.mean(az > 2))
        p3 = 100.0 * float(np.mean(az > 3))
        thr = np.percentile(az, 99)
        share = 100.0 * float(np.sum(z[az >= thr] ** 2) / np.sum(z ** 2))
        print(f"{label:34s} {p2:11.2f}  {p3:12.3f}  {share:18.1f}")

    if args.dump_z:
        dz = pd.DataFrame(dump_rows)
        dz.to_csv(args.dump_z, index=False)
        # which sites dominate the residual overconfidence of the new method
        top = (dz[dz["method"] == "new"]
               .groupby(["site", "batch", "n_psm"], as_index=False)["mean_z2"]
               .mean()
               .sort_values("mean_z2", ascending=False).head(20))
        print(f"\n[saved] {args.dump_z} ({len(dz)} rows)")
        print("top-20 sites by mean z^2 (method 'new') — candidates for "
              "the residual overconfidence:")
        print(top.to_string(index=False))

    # ---- figure ----
    fig, (axq, axb) = plt.subplots(1, 2, figsize=(11.5, 5.0))

    # Panel A: normal QQ of pooled z. The grid reaches 0.05/99.95%:
    # the differences between methods live mostly in the extreme tail
    # (a grid truncated at 99.5% makes the curves spuriously coincide).
    grid = np.concatenate([np.linspace(0.05, 5, 60),
                           np.linspace(5.5, 94.5, 180),
                           np.linspace(95, 99.95, 60)])
    theo = sps.norm.ppf(grid / 100.0)
    for key, label, color, marker in METHODS:
        z = np.concatenate(z_by_method[key])
        qs = np.percentile(z, grid)
        axq.plot(theo, qs, lw=1.8, color=color,
                 label=f"{label}  (VIF={summary[key][0]:.2f})")
    lim = float(np.abs(theo).max()) * 1.05
    axq.plot([-lim, lim], [-lim, lim], "k--", lw=1, alpha=0.6)
    axq.set_xlim(-lim, lim)
    axq.set_ylim(-lim * 1.3, lim * 1.3)
    axq.set_xlabel("theoretical N(0,1) quantiles")
    axq.set_ylabel("observed z quantiles")
    axq.set_title("A. Split-half z-scores: calibration of the\n"
                  "predicted aggregation variance")
    axq.legend(frameon=False, fontsize=8, loc="upper left")
    axq.grid(alpha=0.3)

    # Panel B: VIF per n_psm stratum
    x = np.arange(len(BIN_LABELS))
    width = 0.25
    populated = set()
    for i, (key, label, color, marker) in enumerate(METHODS):
        ns = np.array(n_by_method[key], dtype=float)
        # per-split mean z^2 -> stratum median of split-level VIF
        split_vif = np.array([np.mean(zz ** 2) for zz in z_by_method[key]])
        vals = []
        for lo, hi in BINS:
            m = (ns >= lo) & (ns <= hi)
            vals.append(float(np.median(split_vif[m])) if m.any() else np.nan)
            if m.any():
                populated.add(BIN_LABELS[BINS.index((lo, hi))])
        axb.plot(x + (i - 1) * width, vals, marker=marker, color=color,
                 lw=1.8, ms=6, label=label)
    axb.axhline(1.0, color="k", ls="--", lw=1, alpha=0.6)
    axb.set_xticks(x)
    axb.set_xticklabels(BIN_LABELS)
    for xi, lab in zip(x, BIN_LABELS):
        if lab not in populated:
            axb.annotate("n/a", (xi, 1.0), textcoords="offset points",
                         xytext=(0, -14), ha="center", fontsize=8,
                         color="gray")
    if any(lab not in populated for lab in BIN_LABELS):
        axb.set_xlabel("PSMs per (batch, site)   [n/a: < "
                       f"{2 * args.min_half} PSMs — cannot split]",
                       fontsize=9)
    else:
        axb.set_xlabel("PSMs per (batch, site)")
    axb.set_ylabel("VIF = mean(z²)  (median over splits)")
    axb.set_title("B. Variance inflation by PSM support\n(honest = 1)")
    axb.legend(frameon=False, fontsize=8)
    axb.grid(alpha=0.3)

    fig.suptitle(f"Variance calibration of PSM aggregation"
                 + (f" [{args.tag}]" if args.tag else ""), y=1.02)
    fig.tight_layout()
    out_pdf = os.path.splitext(args.out)[0] + ".pdf"
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    print(f"\n[saved] {args.out}, {out_pdf}")


if __name__ == "__main__":
    main()
