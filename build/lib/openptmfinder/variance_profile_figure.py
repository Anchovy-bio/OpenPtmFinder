#!/usr/bin/env python3
"""
Variance-vs-n_PSM profile: weighted aggregation vs plain median.

For every site, the per-group dispersion of its batch-level log-intensities
(expr_all_corrected_*.csv: batch effects removed, within a group the batches
are replicate measurements of the same site) is a noise proxy. The
between-batch biological variation is shared by both aggregation methods, so
the DIFFERENCE between the two curves isolates the aggregation noise: plain
median treats every PSM equally, the weighted/shrunken estimate leans on the
precise PSMs. Curves are expected to be equal at n=1 (single PSM - nothing to
weight) and to converge at high n_psm (aggregation noise negligible vs the
shared biological floor).

Inputs are two pipeline run directories (two runs of the SAME dataset with
calculating_method = median / median_plain):

    python3 variance_profile_figure.py \
        --weighted_run /path/to/run_weighted \
        --plain_run    /path/to/run_plain \
        --tag Phospho \
        --psm_table /path/to/normalization_df.pickle \
        --out variance_profile.png

Each directory must contain:
    expr_all_corrected_*_{tag}.csv   (site x sample matrix)
    final_stat_result_*_{tag}.csv    (site-level table with n_psm column)

--psm_table (optional, csv/pickle): the PSM-level table that was fed into
statistics() (main.py saves it as normalization_df.pickle). When given, the
x axis is the median number of PSMs per (batch, site) - the quantity that
actually drives the variance of each batch-level aggregate. Without it, the
pipeline's n_psm (total PSMs per site across batches) is used instead.

Sample names are '<group>_<batch>' (pipeline convention), so the group of a
sample is the token before the last underscore and batches are the suffix.
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def find_one(directory, pattern, what):
    hits = sorted(glob.glob(os.path.join(directory, pattern)))
    if not hits:
        sys.exit(f"[error] {what}: no file matching {pattern} in {directory}")
    return hits[0]


def load_run(directory, tag):
    """Return (expr, n_psm Series) for one run directory."""
    expr_path = find_one(directory, f"expr_all_corrected_*_{tag}.csv",
                         f"corrected expression matrix [{tag}]")
    stat_path = find_one(directory, f"final_stat_result_*_{tag}.csv",
                         f"site statistics [{tag}]")
    expr = pd.read_csv(expr_path, index_col=0)
    stat = pd.read_csv(stat_path)
    if "n_psm" not in stat.columns or "site" not in stat.columns:
        sys.exit(f"[error] {stat_path}: expected 'site' and 'n_psm' columns")
    n_psm = stat.drop_duplicates("site").set_index("site")["n_psm"]
    return expr, n_psm


def per_batch_psm_counts(psm_table_path):
    """Median per-(batch, site) PSM count per site.

    Mirrors the dedup the pipeline applies before counting (peptide,
    isotope_error, charge, file_name, scannr). Site key = protein_peptide,
    matching the median / median_plain site definition.
    """
    if psm_table_path.endswith((".pickle", ".pkl")):
        psm = pd.read_pickle(psm_table_path)
    else:
        psm = pd.read_csv(psm_table_path)
    need = {"protein", "peptide", "batch", "charge", "isotope_error",
            "file_name", "scannr"}
    missing = need - set(psm.columns)
    if missing:
        sys.exit(f"[error] {psm_table_path}: missing columns {sorted(missing)}")
    psm = psm.drop_duplicates(subset=["peptide", "isotope_error", "charge",
                                      "file_name", "scannr"])
    psm["site"] = psm["protein"].astype(str) + "_" + psm["peptide"].astype(str)
    per_batch = psm.groupby(["site", "batch"]).size()
    return per_batch.groupby("site").median()


def site_variance(expr, min_batches=2):
    """Per-site mean over groups of the across-batch variance (ddof=1).

    Samples are '<group>_<batch>'. Within a group the batches are replicates;
    the across-batch variance of the site's log-values is computed per group
    and averaged over groups with >= min_batches observations.
    """
    groups = {}
    for col in expr.columns:
        token = str(col).rsplit("_", 1)          # '<group>', '<batch>'
        if len(token) != 2:
            continue
        groups.setdefault(token[0], []).append(col)

    n_groups = pd.Series(0.0, index=expr.index)
    out = pd.Series(0.0, index=expr.index)
    for cols in groups.values():
        ok = expr[cols].notna().sum(axis=1) >= min_batches
        v = expr.loc[ok, cols].var(axis=1, ddof=1)
        out.loc[ok] = out.loc[ok] + v
        n_groups.loc[ok] += 1
    out = out / n_groups.replace(0, np.nan)   # NaN where no group had >=2 batches
    return out


# strata: edges are left-inclusive, last bin open. Semantics = PSMs per
# (batch, site) with --psm_table, total PSMs per site without it.
BINS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 10**9)]
BIN_LABELS = ["1", "2", "3-4", "5-8", "9+"]


def stratify(var, n_psm, min_sites=5):
    """Median/IQR of `var` per n_psm stratum."""
    df = pd.DataFrame({"var": var, "n_psm": n_psm}).dropna()
    rows = []
    for (lo, hi), lab in zip(BINS, BIN_LABELS):
        sub = df[(df["n_psm"] >= lo) & (df["n_psm"] <= hi)]["var"]
        if len(sub) < min_sites:
            rows.append({"bin": lab, "median": np.nan, "q25": np.nan,
                         "q75": np.nan, "n_sites": len(sub)})
        else:
            rows.append({"bin": lab, "median": sub.median(),
                         "q25": sub.quantile(0.25), "q75": sub.quantile(0.75),
                         "n_sites": len(sub)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weighted_run", required=True,
                    help="run directory of the weighted aggregation")
    ap.add_argument("--plain_run", required=True,
                    help="run directory of the plain-median aggregation")
    ap.add_argument("--tag", default="Phospho")
    ap.add_argument("--psm_table", default=None,
                    help="PSM-level table (csv/pickle, normalization_df.pickle) "
                         "for per-(batch,site) PSM counts on the x axis")
    ap.add_argument("--labels", default="weighted,plain",
                    help="curve labels, comma-separated (default: weighted,plain)")
    ap.add_argument("--min_sites", type=int, default=5,
                    help="minimum sites per stratum to draw a point (default 5)")
    ap.add_argument("--out", default="variance_profile.png")
    args = ap.parse_args()
    labels = [s.strip() for s in args.labels.split(",")]

    strat = per_batch_psm_counts(args.psm_table) if args.psm_table else None
    xlabel = ("median PSMs per batch-site"
              if strat is not None else "PSMs per site (n_psm, all batches)")

    curves = {}
    for key, d in (("weighted", args.weighted_run), ("plain", args.plain_run)):
        expr, n_psm = load_run(d, args.tag)
        var = site_variance(expr)
        support = strat.reindex(var.index) if strat is not None \
            else n_psm.reindex(var.index)
        curves[key] = (stratify(var, support, min_sites=args.min_sites),
                       expr.shape[0])

    x = np.arange(len(BIN_LABELS))
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    styles = {"weighted": dict(color="#2166ac", marker="o", ls="-"),
              "plain": dict(color="#b2182b", marker="s", ls="--")}
    for key, lab in zip(("weighted", "plain"), labels):
        s, n_sites = curves[key]
        ax.plot(x, s["median"], label=f"{lab} (sites={n_sites:,})",
                lw=2, ms=6, **styles[key])
        ax.fill_between(x, s["q25"], s["q75"], alpha=0.15,
                        color=styles[key]["color"])
        for xi, m, n in zip(x, s["median"], s["n_sites"]):
            if np.isfinite(m):
                ax.annotate(f"n={n}", (xi, m), textcoords="offset points",
                            xytext=(0, 10), ha="center", fontsize=7.5,
                            color=styles[key]["color"])

    ax.set_xticks(x)
    ax.set_xticklabels(BIN_LABELS)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("median across-batch variance of site log-intensities\n"
                  "(mean over groups; band = IQR)")
    ax.set_title("Variance profile vs PSM support: "
                 f"{labels[0]} vs {labels[1]} [{args.tag}]")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    out_pdf = os.path.splitext(args.out)[0] + ".pdf"
    fig.savefig(args.out, dpi=200)
    fig.savefig(out_pdf)
    print(f"[saved] {args.out}, {out_pdf}")

    # console summary: ratio of medians per stratum (plain / weighted)
    s_w, _ = curves["weighted"]
    s_p, _ = curves["plain"]
    print("\nstratum  median_var_weighted  median_var_plain  ratio_plain/weighted")
    for i, lab in enumerate(BIN_LABELS):
        mw, mp = s_w["median"].iloc[i], s_p["median"].iloc[i]
        ratio = mp / mw if np.isfinite(mw) and mw > 0 and np.isfinite(mp) else np.nan
        print(f"{lab:>7}  {mw:>18.4f}  {mp:>15.4f}  {ratio:>18.2f}")


if __name__ == "__main__":
    main()
