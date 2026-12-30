"""Quality-control metrics for protein adjustment of PTM quantitative data.

The functions in this module deliberately separate four questions:

* whether ``adjusted = raw - protein`` holds numerically;
* whether the protein reference has enough independent peptide evidence;
* whether known protein-only effects are removed without removing true PTM
  effects (requires ground truth);
* whether a statistical test detects effects (power/FDR), which is related to
  but not evidence of a correct protein reference by itself.

Reference robustness is calculated from equal-weight peptide medians.  It is a
diagnostic approximation, not a refit of the production robust protein
aggregator.  Metrics requiring at least two observed reference peptides are
returned as NaN otherwise; absence of information is never encoded as zero.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats


RESULT_KEY = ["site", "contrast"]
STAT_COLUMNS = [
    "logFC", "t", "P.Value", "df", "sigma2", "sigma2_post", "status",
    "n_obs", "rank", "adj.P.Val", "protein_adjusted", "pval_ttest",
]


def _result_with_site_column(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with ``site`` as a regular column."""
    if frame is None:
        return pd.DataFrame()
    out = frame.copy()
    if "site" not in out.columns:
        if out.index.name is None:
            raise ValueError("A statistics table needs a 'site' column or index")
        out = out.reset_index()
        if "site" not in out.columns:
            out = out.rename(columns={out.columns[0]: "site"})
    return out


def _prefixed_result(frame: pd.DataFrame, prefix: str,
                     contrast: Optional[str] = None) -> pd.DataFrame:
    out = _result_with_site_column(frame)
    if "contrast" not in out.columns:
        if contrast is None:
            raise ValueError(f"{prefix} statistics have no contrast label")
        out["contrast"] = contrast
    keep = [c for c in RESULT_KEY + STAT_COLUMNS if c in out.columns]
    out = out[keep].copy()
    return out.rename(columns={
        c: f"{prefix}_{c}" for c in out.columns if c not in RESULT_KEY
    })


def match_raw_adjusted_results(raw_results: pd.DataFrame,
                               adjusted_results: pd.DataFrame,
                               protein_results: Optional[pd.DataFrame] = None,
                               contrast: Optional[str] = None) -> pd.DataFrame:
    """Join raw, adjusted and optional protein contrasts on the same sites.

    The no-protein-reference result family must not be passed as
    ``raw_results``: it contains a disjoint estimand and site population.
    Raw results should instead be fitted on the raw expression values of the
    protein-adjusted sites with the same design and observation weights.
    """
    raw = _prefixed_result(raw_results, "raw", contrast)
    adjusted = _prefixed_result(adjusted_results, "adjusted", contrast)
    common = ["site"] if contrast is None and "contrast" in raw.columns and \
        "contrast" in adjusted.columns else None
    if common is None:
        if contrast is None:
            raise ValueError("Both result tables need a 'contrast' column")
        raw["contrast"] = contrast
        adjusted["contrast"] = contrast
        common = RESULT_KEY
    else:
        common = RESULT_KEY
    matched = adjusted.merge(raw, on=common, how="inner", validate="one_to_one")
    if protein_results is not None:
        protein = _prefixed_result(protein_results, "protein", contrast)
        if "contrast" not in protein.columns:
            protein["contrast"] = contrast
        matched = matched.merge(protein, on=common, how="left",
                                validate="one_to_one")
    required = {"raw_logFC", "adjusted_logFC"}
    missing = required.difference(matched.columns)
    if missing:
        raise ValueError(f"Matched results lack columns: {sorted(missing)}")
    if "protein_logFC" in matched.columns:
        matched["effect_identity_error"] = (
            matched["raw_logFC"] - matched["protein_logFC"]
            - matched["adjusted_logFC"])
    return matched


def _truth_value(row: pd.Series, group: int, scale: str) -> float:
    return pd.to_numeric(
        pd.Series([row.get(f"eff_g{int(group)}_{scale}", np.nan)]),
        errors="coerce").iloc[0]


def classify_truth(raw_effect: float, adjusted_effect: float,
                   atol: float = 1e-12) -> str:
    """Classify a ground-truth contrast without using estimated values."""
    raw_zero = bool(np.isclose(raw_effect, 0.0, atol=atol, rtol=0.0))
    adj_zero = bool(np.isclose(adjusted_effect, 0.0, atol=atol, rtol=0.0))
    if not np.isfinite(raw_effect) or not np.isfinite(adjusted_effect):
        return "unknown"
    if raw_zero and adj_zero:
        return "null"
    if not raw_zero and adj_zero:
        return "protein_only"
    if raw_zero and not adj_zero:
        return "compensatory"
    protein_effect = raw_effect - adjusted_effect
    if np.isclose(protein_effect, 0.0, atol=atol, rtol=0.0):
        return "ptm_only"
    return "mixed"


def attach_ground_truth(matched_results: pd.DataFrame,
                        truth: pd.DataFrame,
                        contrast_pattern: str = r"TMT_group(\d+)_vs_TMT_group(\d+)"
                        ) -> pd.DataFrame:
    """Add true raw/protein/adjusted effects and estimation errors.

    ``truth`` must contain one row per site and columns ``eff_g<N>_raw`` and
    ``eff_g<N>_adjusted``.  Protein truth is their difference.  A literal
    category named ``null`` is preserved when the caller reads CSV with
    ``keep_default_na=False``.
    """
    required = {"site", "contrast", "raw_logFC", "adjusted_logFC"}
    missing = required.difference(matched_results.columns)
    if missing:
        raise ValueError(f"Matched results lack columns: {sorted(missing)}")
    if "site" not in truth.columns:
        raise ValueError("Ground truth needs a 'site' column")
    if truth["site"].duplicated().any():
        raise ValueError("Ground truth must contain one row per site")
    out = matched_results.merge(truth, on="site", how="left",
                                validate="many_to_one", suffixes=("", "_truth"))
    groups = out["contrast"].astype(str).str.extract(contrast_pattern)
    if groups.shape[1] != 2 or groups.isna().any().any():
        raise ValueError("Could not parse both group numbers from every contrast")
    out["group_baseline"] = pd.to_numeric(groups[1]).astype(int)
    out["group_comparison"] = pd.to_numeric(groups[0]).astype(int)
    out["true_raw_effect"] = [
        _truth_value(row, row["group_comparison"], "raw")
        - _truth_value(row, row["group_baseline"], "raw")
        for _, row in out.iterrows()]
    out["true_adjusted_effect"] = [
        _truth_value(row, row["group_comparison"], "adjusted")
        - _truth_value(row, row["group_baseline"], "adjusted")
        for _, row in out.iterrows()]
    out["true_protein_effect"] = (
        out["true_raw_effect"] - out["true_adjusted_effect"])
    out["truth_class"] = [
        classify_truth(raw, adjusted) for raw, adjusted in zip(
            out["true_raw_effect"], out["true_adjusted_effect"])]
    out["raw_error"] = out["raw_logFC"] - out["true_raw_effect"]
    out["adjusted_error"] = (
        out["adjusted_logFC"] - out["true_adjusted_effect"])

    # Standard error is identifiable from beta/t in the production output.
    # It is used only for ground-truth CI coverage, not for a second test.
    beta = pd.to_numeric(out["adjusted_logFC"], errors="coerce")
    t_stat = pd.to_numeric(out.get("adjusted_t"), errors="coerce")
    df = pd.to_numeric(out.get("adjusted_df"), errors="coerce")
    with np.errstate(divide="ignore", invalid="ignore"):
        se = np.abs(beta / t_stat)
    critical = stats.t.ppf(0.975, df)
    out["adjusted_standard_error"] = se
    out["adjusted_ci95_low"] = beta - critical * se
    out["adjusted_ci95_high"] = beta + critical * se
    out["adjusted_ci95_covers_truth"] = (
        (out["true_adjusted_effect"] >= out["adjusted_ci95_low"])
        & (out["true_adjusted_effect"] <= out["adjusted_ci95_high"])).astype(float)
    invalid = ~np.isfinite(se) | ~np.isfinite(critical) | (se <= 0)
    out.loc[invalid, "adjusted_ci95_covers_truth"] = np.nan
    return out


def _mean_finite(values: Iterable[float]) -> float:
    array = pd.to_numeric(pd.Series(list(values)), errors="coerce").to_numpy(float)
    array = array[np.isfinite(array)]
    return float(np.mean(array)) if array.size else np.nan


def _rmse(values: Iterable[float]) -> float:
    array = pd.to_numeric(pd.Series(list(values)), errors="coerce").to_numpy(float)
    array = array[np.isfinite(array)]
    return float(np.sqrt(np.mean(np.square(array)))) if array.size else np.nan


def _rate(mask: pd.Series, hits: pd.Series) -> float:
    mask = mask.fillna(False).to_numpy(bool)
    if not mask.any():
        return np.nan
    valid_hits = hits[mask].fillna(False).to_numpy(bool)
    return float(np.mean(valid_hits))


def _false_discovery_proportion(truth_zero: pd.Series, hits: pd.Series,
                                eligible: pd.Series) -> float:
    eligible = eligible.fillna(False).to_numpy(bool)
    hits = hits.fillna(False).to_numpy(bool) & eligible
    if not hits.any():
        return np.nan
    zero = truth_zero.fillna(False).to_numpy(bool)
    return float(np.mean(zero[hits]))


def _performance_row(group: pd.DataFrame) -> dict:
    true_adj = pd.to_numeric(group["true_adjusted_effect"], errors="coerce")
    zero = pd.Series(np.isclose(true_adj, 0.0, atol=1e-12, rtol=0.0),
                     index=group.index) & true_adj.notna()
    nonzero = ~zero & true_adj.notna()
    raw_p_hit = pd.to_numeric(group.get("raw_P.Value"), errors="coerce") < 0.05
    adj_p_hit = pd.to_numeric(group.get("adjusted_P.Value"), errors="coerce") < 0.05
    raw_q_hit = pd.to_numeric(group.get("raw_adj.P.Val"), errors="coerce") < 0.05
    adj_q_hit = pd.to_numeric(group.get("adjusted_adj.P.Val"), errors="coerce") < 0.05
    raw_testable = pd.to_numeric(group.get("raw_P.Value"), errors="coerce").notna()
    adj_testable = pd.to_numeric(group.get("adjusted_P.Value"), errors="coerce").notna()
    raw_error = pd.to_numeric(group["raw_error"], errors="coerce")
    adj_error = pd.to_numeric(group["adjusted_error"], errors="coerce")
    row = {
        "n_tests": int(len(group)),
        "n_raw_testable": int(raw_testable.sum()),
        "n_adjusted_testable": int(adj_testable.sum()),
        "n_zero_adjusted_effect": int(zero.sum()),
        "n_nonzero_adjusted_effect": int(nonzero.sum()),
        "raw_bias": _mean_finite(raw_error),
        "adjusted_bias": _mean_finite(adj_error),
        "raw_mae": _mean_finite(raw_error.abs()),
        "adjusted_mae": _mean_finite(adj_error.abs()),
        "raw_median_absolute_error": float(raw_error.abs().median()),
        "adjusted_median_absolute_error": float(adj_error.abs().median()),
        "raw_rmse": _rmse(raw_error),
        "adjusted_rmse": _rmse(adj_error),
        "raw_fpr_p05": _rate(zero & raw_testable, raw_p_hit),
        "adjusted_fpr_p05": _rate(zero & adj_testable, adj_p_hit),
        "raw_fpr_q05": _rate(zero & raw_testable, raw_q_hit),
        "adjusted_fpr_q05": _rate(zero & adj_testable, adj_q_hit),
        "raw_recovery_p05": _rate(nonzero & raw_testable, raw_p_hit),
        "adjusted_recovery_p05": _rate(nonzero & adj_testable, adj_p_hit),
        "raw_recovery_q05": _rate(nonzero & raw_testable, raw_q_hit),
        "adjusted_recovery_q05": _rate(nonzero & adj_testable, adj_q_hit),
        "raw_empirical_fdr_p05": _false_discovery_proportion(
            zero, raw_p_hit, raw_testable),
        "adjusted_empirical_fdr_p05": _false_discovery_proportion(
            zero, adj_p_hit, adj_testable),
        "raw_empirical_fdr_q05": _false_discovery_proportion(
            zero, raw_q_hit, raw_testable),
        "adjusted_empirical_fdr_q05": _false_discovery_proportion(
            zero, adj_q_hit, adj_testable),
        "adjusted_ci95_coverage": _mean_finite(
            group["adjusted_ci95_covers_truth"].astype(float)),
        "n_adjusted_ci95": int(group["adjusted_ci95_covers_truth"].notna().sum()),
    }
    if "effect_identity_error" in group.columns:
        identity = pd.to_numeric(group["effect_identity_error"], errors="coerce").abs()
        row["median_absolute_effect_identity_error"] = float(identity.median())
        row["max_absolute_effect_identity_error"] = float(identity.max())
    return row


def summarize_performance(results_with_truth: pd.DataFrame,
                          group_by: Sequence[str] = ()) -> pd.DataFrame:
    """Calculate bias, error, CI coverage, FPR, FDP and recovery.

    Raw and adjusted effect errors use their respective ground truths.  For a
    coherent comparison of detection on the adjusted estimand, FPR/recovery
    for BOTH models are stratified by whether the true ADJUSTED effect is zero.
    Rates are NaN when their denominator is zero.  In particular, empirical
    FDR is undefined when a model makes no discoveries; it is not reported as
    zero merely because there were no hits.
    """
    required = {"true_adjusted_effect", "raw_error", "adjusted_error",
                "adjusted_ci95_covers_truth"}
    missing = required.difference(results_with_truth.columns)
    if missing:
        raise ValueError(f"Ground-truth result table lacks: {sorted(missing)}")
    if not group_by:
        return pd.DataFrame([_performance_row(results_with_truth)])
    missing_groups = set(group_by).difference(results_with_truth.columns)
    if missing_groups:
        raise ValueError(f"Unknown grouping columns: {sorted(missing_groups)}")
    rows = []
    for keys, group in results_with_truth.groupby(list(group_by), dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_by, keys))
        row.update(_performance_row(group))
        rows.append(row)
    return pd.DataFrame(rows)


def sample_adjustment_identity(raw_expression: pd.DataFrame,
                               adjusted_expression: pd.DataFrame,
                               protein_reference: pd.DataFrame,
                               site_protein_map: Mapping[str, str]
                               ) -> tuple[pd.DataFrame, dict]:
    """Check ``raw - reference = adjusted`` for every observed site/sample.

    Returns one row per site/sample and a compact summary.  Only triplets with
    finite raw, reference and adjusted values enter the numerical-error
    statistics; reference coverage is reported separately.
    """
    metadata = [c for c in ["n_psm", "n_batches"] if c in raw_expression.columns]
    raw = raw_expression.drop(columns=metadata)
    common_sites = raw.index.intersection(adjusted_expression.index)
    common_samples = raw.columns.intersection(adjusted_expression.columns)
    raw = raw.loc[common_sites, common_samples]
    adjusted = adjusted_expression.loc[common_sites, common_samples]
    observations = raw.stack(dropna=False).rename("raw_log2").to_frame()
    observations["adjusted_log2"] = adjusted.stack(dropna=False)
    observations.index.names = ["site", "sample"]
    observations = observations.reset_index()
    observations["protein"] = observations["site"].map(site_protein_map)
    required = {"protein", "sample", "protein_abundance_log2"}
    missing = required.difference(protein_reference.columns)
    if missing:
        raise ValueError(f"Protein reference table lacks: {sorted(missing)}")
    reference = protein_reference[["protein", "sample", "protein_abundance_log2"]].drop_duplicates()
    if reference.duplicated(["protein", "sample"]).any():
        raise ValueError("Protein reference values are not unique per protein/sample")
    observations = observations.merge(reference, on=["protein", "sample"], how="left")
    observations["adjustment_identity_error"] = (
        observations["raw_log2"] - observations["protein_abundance_log2"]
        - observations["adjusted_log2"])
    finite = np.isfinite(observations[["raw_log2", "adjusted_log2",
                                       "protein_abundance_log2"]]).all(axis=1)
    errors = observations.loc[finite, "adjustment_identity_error"].abs()
    summary = {
        "n_raw_sites": int(len(raw_expression.index)),
        "n_adjusted_sites": int(len(common_sites)),
        "site_reference_coverage": float(len(common_sites) / len(raw_expression.index))
        if len(raw_expression.index) else np.nan,
        "n_site_sample_pairs": int(len(observations)),
        "n_observed_raw_site_sample_pairs": int(np.isfinite(observations["raw_log2"]).sum()),
        "observed_raw_pair_fraction": float(np.isfinite(observations["raw_log2"]).mean())
        if len(observations) else np.nan,
        "n_reference_matched": int(observations["protein_abundance_log2"].notna().sum()),
        "reference_match_fraction": float(observations["protein_abundance_log2"].notna().mean())
        if len(observations) else np.nan,
        "n_finite_triplets": int(finite.sum()),
        "median_absolute_identity_error": float(errors.median()) if len(errors) else np.nan,
        "mean_absolute_identity_error": float(errors.mean()) if len(errors) else np.nan,
        "max_absolute_identity_error": float(errors.max()) if len(errors) else np.nan,
        "fraction_identity_error_gt_1e-8": float((errors > 1e-8).mean())
        if len(errors) else np.nan,
    }
    return observations, summary


def _reference_input_columns(reference_psms: pd.DataFrame) -> tuple[str, str]:
    protein = "protein" if "protein" in reference_psms.columns else "id_prot"
    peptide = "peptide" if "peptide" in reference_psms.columns else "modified_peptide_x"
    missing = [c for c in [protein, peptide, "batch"] if c not in reference_psms.columns]
    if missing:
        raise ValueError(f"Reference PSM table lacks: {missing}")
    return protein, peptide


def reference_peptide_sample_qc(reference_psms: pd.DataFrame,
                                protein_reference: Optional[pd.DataFrame] = None
                                ) -> pd.DataFrame:
    """Describe reference-peptide agreement per protein, batch and sample.

    PSM values must already be log2 normalized channel intensities.  For each
    peptide the median over its reference PSMs is used.  Between-peptide SD,
    split-half contrast and leave-one-peptide-out shifts are descriptive
    equal-weight diagnostics and require two observed peptides.
    """
    protein_col, peptide_col = _reference_input_columns(reference_psms)
    channels = [c for c in reference_psms.columns
                if str(c).endswith("_norm") and
                not str(c).endswith(("_var_norm", "_prec_norm"))]
    if not channels:
        raise ValueError("Reference PSM table has no normalized *_norm channels")
    frame = reference_psms.copy()
    if "Modification" in frame.columns:
        frame = frame[frame["Modification"] == "reference"]
    if frame.empty:
        raise ValueError("No rows with Modification == 'reference'")
    frame = frame.rename(columns={protein_col: "protein", peptide_col: "peptide"})
    long = frame.melt(id_vars=["protein", "batch", "peptide"],
                      value_vars=channels, var_name="channel", value_name="value")
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    # This is the same channel-to-sample convention used by statistics().
    token = long["channel"].astype(str).str.split("_").str[1]
    long["sample"] = token + "_" + long["batch"].astype(int).astype(str)
    peptide_values = (long.groupby(["protein", "batch", "sample", "peptide"],
                                   sort=False, as_index=False)["value"].median())

    rows = []
    for (protein, batch, sample), group in peptide_values.groupby(
            ["protein", "batch", "sample"], sort=False):
        observed = group[np.isfinite(group["value"])].copy()
        observed["peptide"] = observed["peptide"].astype(str)
        observed = observed.sort_values("peptide")
        values = observed["value"].to_numpy(float)
        peptides = observed["peptide"].tolist()
        n = len(values)
        row = {
            "protein": protein, "batch": int(batch), "sample": sample,
            "n_peptides_with_value": n,
            "reference_peptides_observed": ";".join(peptides),
            "between_peptide_sd_log2": float(np.std(values, ddof=1)) if n >= 2 else np.nan,
            "between_peptide_mad_log2": float(np.median(np.abs(values - np.median(values))))
            if n >= 2 else np.nan,
            "between_peptide_range_log2": float(np.ptp(values)) if n >= 2 else np.nan,
            "split_half_difference_log2": np.nan,
            "max_abs_loo_change_log2": np.nan,
            "mean_abs_loo_change_log2": np.nan,
            "reference_robustness_estimable": bool(n >= 2),
        }
        if n >= 2:
            # Alternating assignment after sorting is deterministic and avoids
            # random split-half results in exported QC tables.
            left = values[0::2]
            right = values[1::2]
            row["split_half_difference_log2"] = float(np.median(left) - np.median(right))
            full_median = float(np.median(values))
            loo_changes = [abs(full_median - float(np.median(np.delete(values, i))))
                           for i in range(n)]
            row["max_abs_loo_change_log2"] = float(np.max(loo_changes))
            row["mean_abs_loo_change_log2"] = float(np.mean(loo_changes))
        rows.append(row)
    qc = pd.DataFrame(rows)
    if protein_reference is not None and not protein_reference.empty:
        required = {"protein", "batch", "sample"}
        missing = required.difference(protein_reference.columns)
        if missing:
            raise ValueError(f"Protein reference export lacks: {sorted(missing)}")
        base = protein_reference.copy()
        base["batch"] = pd.to_numeric(base["batch"], errors="raise").astype(int)
        qc = base.merge(qc, on=["protein", "batch", "sample"], how="left")
        qc["n_peptides_with_value"] = qc["n_peptides_with_value"].fillna(0).astype(int)
        qc["reference_robustness_estimable"] = (
            qc["n_peptides_with_value"] >= 2)
    return qc


def summarize_reference_quality(sample_qc: pd.DataFrame,
                                group_by: Sequence[str] = ()) -> pd.DataFrame:
    """Summarize evidence counts and estimable reference robustness metrics."""
    if "n_peptides_with_value" not in sample_qc.columns:
        raise ValueError("Reference sample QC lacks 'n_peptides_with_value'")

    def one(group: pd.DataFrame) -> dict:
        n = pd.to_numeric(group["n_peptides_with_value"], errors="coerce")
        estimable = n >= 2
        protein_batch = group[["protein", "batch"]].drop_duplicates() \
            if {"protein", "batch"}.issubset(group.columns) else pd.DataFrame()
        evidence_n = (pd.to_numeric(group["reference_n_peptides"], errors="coerce")
                      if "reference_n_peptides" in group else n)
        evidence_psm = (pd.to_numeric(group["reference_n_psms"], errors="coerce")
                        if "reference_n_psms" in group else pd.Series(np.nan, index=group.index))
        return {
            "n_protein_batch": int(len(protein_batch)),
            "n_protein_sample_rows": int(len(group)),
            "n_single_peptide_samples": int((n == 1).sum()),
            "single_peptide_sample_fraction": float((n == 1).mean()) if len(group) else np.nan,
            "median_reference_n_peptides": float(evidence_n.median()),
            "median_reference_n_psms": float(evidence_psm.median()),
            "n_robustness_estimable_samples": int(estimable.sum()),
            "robustness_estimable_sample_fraction": float(estimable.mean()) if len(group) else np.nan,
            "median_between_peptide_sd_log2": float(group.loc[estimable, "between_peptide_sd_log2"].median())
            if estimable.any() else np.nan,
            "median_abs_split_half_difference_log2": float(group.loc[estimable, "split_half_difference_log2"].abs().median())
            if estimable.any() else np.nan,
            "median_max_abs_loo_change_log2": float(group.loc[estimable, "max_abs_loo_change_log2"].median())
            if estimable.any() else np.nan,
            "reference_robustness_status": "estimable" if estimable.any()
            else "not_estimable_single_peptide_reference",
        }

    if not group_by:
        return pd.DataFrame([one(sample_qc)])
    rows = []
    for keys, group in sample_qc.groupby(list(group_by), dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_by, keys))
        row.update(one(group))
        rows.append(row)
    return pd.DataFrame(rows)


def residual_protein_dependence(results_with_truth: pd.DataFrame,
                                group_by: Sequence[str] = ()) -> pd.DataFrame:
    """Regress adjusted estimation error on *true* protein effects.

    Using ground truth on the x-axis avoids the mechanical coupling created by
    plotting ``raw - estimated protein`` against that same estimated protein.
    A slope near zero means that residual error does not systematically grow
    with the protein shift; it is not a stand-alone proof of correction.
    """
    required = {"adjusted_error", "true_protein_effect"}
    missing = required.difference(results_with_truth.columns)
    if missing:
        raise ValueError(f"Residual-dependence table lacks: {sorted(missing)}")

    def one(group: pd.DataFrame) -> dict:
        x = pd.to_numeric(group["true_protein_effect"], errors="coerce").to_numpy(float)
        y = pd.to_numeric(group["adjusted_error"], errors="coerce").to_numpy(float)
        keep = np.isfinite(x) & np.isfinite(y)
        x, y = x[keep], y[keep]
        variable = len(x) >= 3 and np.ptp(x) > 0
        if variable:
            fit = stats.linregress(x, y)
            slope, intercept, pvalue, r = fit.slope, fit.intercept, fit.pvalue, fit.rvalue
        else:
            slope = intercept = pvalue = r = np.nan
        return {
            "n": int(len(x)),
            "n_distinct_true_protein_effects": int(len(np.unique(x))),
            "residual_protein_slope": slope,
            "residual_protein_intercept": intercept,
            "residual_protein_correlation": r,
            "residual_protein_slope_pvalue": pvalue,
            "status": "estimable" if variable else "not_estimable_no_protein_effect_variation",
        }

    if not group_by:
        return pd.DataFrame([one(results_with_truth)])
    rows = []
    for keys, group in results_with_truth.groupby(list(group_by), dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_by, keys))
        row.update(one(group))
        rows.append(row)
    return pd.DataFrame(rows)
