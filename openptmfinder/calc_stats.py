import itertools
import logging
import re
import warnings
from math import comb
from typing import Optional, Tuple, Dict, Any

import numpy as np
import pandas as pd
from scipy import stats, special
from scipy.optimize import brentq
from scipy.special import polygamma
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests

try:
    from .functions import (drop_duplicates_list_safe, normalize_tmt_token,
                            tmt_label_ordinal_map, tmt_normalization)
except ImportError:  # standalone (non-package) use
    from functions import (drop_duplicates_list_safe, normalize_tmt_token,
                           tmt_label_ordinal_map, tmt_normalization)

# Configure logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

# Minimum residual degrees of freedom for an UNMODERATED (ordinary)
# per-site t-test: a t statistic on df < 3 has infinite theoretical
# variance, so its p-values are numerically unstable. Sites below this
# floor are reported with status 'insufficient_residual_df'. When EB
# moderation is active the total df = d0 + df_resid is always safely
# above the floor and this guard does not apply.
MIN_DF_UNMODERATED = 3.0


CALCULATION_METHOD_ALIASES = {
    'aggregate': 'site_robust',
    'median': 'peptide_robust',
    'median_plain': 'peptide_median',
    'sum': 'peptide_sum',
    'site_robust': 'site_robust',
    'peptide_robust': 'peptide_robust',
    'peptide_median': 'peptide_median',
    'peptide_sum': 'peptide_sum',
}
CALCULATION_METHODS = frozenset(CALCULATION_METHOD_ALIASES.values())


def normalize_calculation_method(method: str) -> str:
    """Return the canonical aggregation method name."""
    value = str(method).strip().lower()
    value = CALCULATION_METHOD_ALIASES.get(value, value)
    if value not in CALCULATION_METHODS:
        choices = ', '.join(sorted(CALCULATION_METHODS))
        raise ValueError(f"Unknown calculating_method={method!r}; choose one of: {choices}")
    return value


def _pos_to_str(series: pd.Series) -> pd.Series:
    """Safe conversion of position column to string (NaN -> '<NA>')."""
    return pd.to_numeric(series, errors="coerce").astype("Int64").astype(str)


def _attach_mod_aa(psm_stats: pd.DataFrame, df: pd.DataFrame,
                   group_cols: list) -> pd.DataFrame:
    """Attach all distinct non-null amino-acid labels per result group.

    The analysis is type-level: the amino acid is NOT part of any grouping
    or site key, it is carried along purely as a result annotation column.
    Multiple modified residues in one peptide are preserved as ``S;T``.
    No-op when the input table has no 'mod_AA' column.
    """
    if 'mod_AA' not in df.columns:
        return psm_stats

    def _format_residues(values) -> Any:
        unique = sorted({str(v) for v in values if pd.notna(v) and str(v)})
        if not unique:
            return pd.NA
        return unique[0] if len(unique) == 1 else ';'.join(unique)

    aa = (df.loc[df['mod_AA'].notna()]
          .groupby(group_cols)['mod_AA'].agg(_format_residues).reset_index())
    return psm_stats.merge(aa, on=group_cols, how='left')


def _median_site_position_annotation(df: pd.DataFrame) -> pd.DataFrame:
    """Build the position annotation for peptide-level median-family results.

    Median/median_plain/sum aggregate by (protein, peptide), not by position.
    A result therefore usually has one position, but a peptide carrying several
    modified residues can legitimately have several. Preserve all of them in
    ascending order as ``101;105`` instead of silently choosing an arbitrary
    coordinate. The aggregation and statistical model are unaffected.
    """
    if not {'site', 'position_in_protein'}.issubset(df.columns):
        return pd.DataFrame(columns=['site', 'position_in_protein'])
    pos = df[['site', 'position_in_protein']].copy()
    pos['position_in_protein'] = (pd.to_numeric(pos['position_in_protein'],
                                                 errors='coerce')
                                  .round().astype('Int64'))
    pos = pos.dropna(subset=['site', 'position_in_protein']).drop_duplicates()
    if pos.empty:
        return pd.DataFrame(columns=['site', 'position_in_protein'])

    def _format_positions(values) -> Any:
        unique = sorted({int(v) for v in values})
        if len(unique) == 1:
            return unique[0]
        return ';'.join(map(str, unique))

    return (pos.groupby('site', sort=False)['position_in_protein']
            .agg(_format_positions).reset_index())


def _protein_reference_export(unmod_df: pd.DataFrame,
                              long_un: pd.DataFrame) -> pd.DataFrame:
    """Export the exact protein-abundance values and reference evidence used.

    One row is returned per protein and sample. Peptide/PSM counts are computed
    on the same reference rows passed to the aggregation, after all preceding
    filtering and de-duplication, and are joined by protein and batch.
    """
    columns = ['protein', 'batch', 'sample', 'protein_abundance_log2',
               'reference_n_peptides', 'reference_n_psms', 'reference_peptides']
    if unmod_df.empty or long_un.empty:
        return pd.DataFrame(columns=columns)

    abundance = long_un.loc[
        ~long_un['channel'].str.endswith(('_var', '_prec')),
        ['protein', 'batch', 'sample', 'value']
    ].rename(columns={'value': 'protein_abundance_log2'})
    counts = (unmod_df.groupby(['protein', 'batch'], sort=False, as_index=False)
              .agg(reference_n_peptides=('peptide', pd.Series.nunique),
                   reference_n_psms=('peptide', 'size'),
                   reference_peptides=(
                       'peptide',
                       lambda s: ';'.join(sorted({str(v) for v in s.dropna()})))))
    return abundance.merge(counts, on=['protein', 'batch'], how='left')[columns]


def _estimate_k_shrink(vars_, counts_local, floor=2.0, ceil=200.0, winsor_q=(0.05, 0.95)):
    """
    Estimate prior degrees of freedom k (analogous to limma's d0)
    from the distribution of log-variances using method of moments.

    Var(log s^2_g) = trigamma(k/2) + trigamma(df_g/2)  (Smyth 2004, fitFDist),

    so the moment equation is

        trigamma(k/2) = Var_winsorized(log s^2) - mean_g trigamma(df_g/2).

    The sampling term is the MEAN of the per-group trigammas, not the
    trigamma of the mean df: trigamma is convex, so
    trigamma(mean df / 2) <= mean trigamma(df / 2) (Jensen), and with the
    heterogeneous ICC-deflated effective counts used here the difference is
    large. Using the trigamma of the mean underestimates the sampling part,
    attributes too much of Var(log s^2) to the prior and biases k downward
    (too little shrinkage).
    """
    mask = np.isfinite(vars_) & (vars_ > 0) & (counts_local >= 3)
    if mask.sum() < 5:
        return floor

    log_var = np.log(vars_[mask])
    lo, hi = np.percentile(log_var, [100.0 * winsor_q[0], 100.0 * winsor_q[1]])
    log_var_w = np.clip(log_var, lo, hi)

    df_obs = counts_local[mask] - 1
    sampling_part = float(np.mean(polygamma(1, df_obs / 2.0)))

    var_log = float(np.var(log_var_w, ddof=1))

    def obj(k):
        if k <= 0:
            return np.inf
        return polygamma(1, k / 2.0) + sampling_part - var_log

    try:
        k_est = brentq(obj, floor, ceil)
    except ValueError:
        # obj(k) is monotone DECREASING in k (trigamma decreases), so a
        # same-sign failure of brentq means the root lies OUTSIDE
        # [floor, ceil]:
        #   obj(floor) < 0  -> var_log exceeds the sampling variance
        #     reachable at k = floor; the root is below floor (maximally
        #     heterogeneous variances) -> clamp DOWN to floor (weakest
        #     shrinkage);
        #   obj(floor) > 0  -> then obj(ceil) > 0 too; the root is above
        #     ceil (variances more homogeneous than the sampling noise,
        #     i.e. no detectable heterogeneity) -> clamp UP to ceil
        #     (strongest shrinkage).
        k_est = floor if obj(floor) < 0 else ceil
    return float(k_est)


# Finite-sample bias correction for the MAD-based variance estimator
# (1.4826 * MAD)^2, tabulated by Monte Carlo on N(0, 1) samples
# (4e5 draws per n, seed fixed). The raw estimator is biased DOWN for
# small n (e.g. ~24% at n = 3, where the MAD is the distance from the
# sample median to the NEAREST of the two outer points). Multiplying by
# _MAD_VAR_FACTOR[n] makes the estimator unbiased for normal data.
# For n >= 30 the site-level estimator uses pure std anyway
# (alpha = (n-3)/27 = 1), so the table only needs to cover small n;
# beyond the table the factor decays as 1 + c/n towards 1.
_MAD_VAR_FACTOR = {
    3: 1.3153, 4: 1.3929, 5: 1.1031, 6: 1.1543, 7: 1.0560,
    8: 1.0863, 9: 1.0337, 10: 1.0555, 11: 1.0280, 12: 1.0414,
    13: 1.0188, 14: 1.0316, 15: 1.0168, 16: 1.0249, 17: 1.0136,
    18: 1.0197, 19: 1.0116, 20: 1.0176, 21: 1.0110, 22: 1.0148,
    23: 1.0102, 24: 1.0134, 25: 1.0089, 26: 1.0123, 27: 1.0076,
    28: 1.0105, 29: 1.0065, 30: 1.0110, 31: 1.0064, 32: 1.0071,
}
_MAD_VAR_FACTOR_MAX_N = max(_MAD_VAR_FACTOR)


def _mad_var_factor(n):
    """
    Bias-correction factor for (1.4826 * MAD)^2 at sample size n.
    Accepts a scalar or a numpy array of counts; returns the same shape.
    For n < 3 the MAD variance is not used (returns 1.0); for n beyond
    the table the correction decays smoothly to 1 (residual bias < 1%).
    """
    scalar = np.isscalar(n)
    n_arr = np.atleast_1d(np.asarray(n, dtype=float))
    out = np.ones_like(n_arr)
    for key, val in _MAD_VAR_FACTOR.items():
        out[n_arr == key] = val
    beyond = n_arr > _MAD_VAR_FACTOR_MAX_N
    if np.any(beyond):
        tail_c = (_MAD_VAR_FACTOR[_MAD_VAR_FACTOR_MAX_N] - 1.0) * _MAD_VAR_FACTOR_MAX_N
        out[beyond] = 1.0 + tail_c / n_arr[beyond]
    return float(out[0]) if scalar else out


def _estimate_icc_per_channel(grouped, channel_cols):
    """
    Per-channel rough ICC(1,1) from one-way ANOVA across PSM groups.

    Returns two lists aligned with channel_cols: the point ICC estimates
    (NaN where not identifiable) and the number of multi-PSM groups G_c
    that informed each estimate (drives the pooling weight downstream).
    """
    iccs = []
    n_groups_used = []
    # Materialize the groups once and replace tuple keys with int indices
    groups_list = list(grouped)

    for col in channel_cols:
        vals = []
        group_ids = []
        for grp_idx, (gid, g) in enumerate(groups_list):
            x = g[col].dropna().to_numpy()
            if len(x) >= 2:
                vals.extend(x.tolist())
                group_ids.extend([grp_idx] * len(x))
        if len(vals) < 10:
            iccs.append(np.nan)
            n_groups_used.append(0)
            continue

        vals = np.array(vals, dtype=float)
        group_ids = np.array(group_ids, dtype=int)   # guaranteed 1D
        grand_mean = np.mean(vals)

        unique_g = np.unique(group_ids)
        ss_between = 0.0
        # ss_within is accumulated directly: computing it as
        # ss_total - ss_between loses precision to catastrophic
        # cancellation when the between-group component dominates.
        ss_within = 0.0
        sum_nsq = 0.0
        n_total = len(vals)
        for ug in unique_g:
            mask = group_ids == ug
            xg = vals[mask]
            mean_g = np.mean(xg)
            ss_between += xg.size * (mean_g - grand_mean) ** 2
            ss_within += np.sum((xg - mean_g) ** 2)
            sum_nsq += float(xg.size) ** 2

        df_between = len(unique_g) - 1
        df_within = n_total - len(unique_g)
        if df_within <= 0 or df_between <= 0:
            iccs.append(np.nan)
            n_groups_used.append(0)
            continue

        ms_between = ss_between / df_between
        ms_within = ss_within / df_within

        # ICC(1,1) for possibly unbalanced groups: k0 is the ANOVA
        # effective group size (Shrout & Fleiss 1979), not the plain mean
        # group size (which is biased for unequal n_g). For balanced groups
        # k0 reduces to the common group size.
        k_avg = (n_total - sum_nsq / n_total) / df_between
        if k_avg <= 1.0:
            iccs.append(np.nan)
            n_groups_used.append(0)
            continue
        denom = ms_between + (k_avg - 1) * ms_within
        if denom <= 0:
            iccs.append(np.nan)
            n_groups_used.append(0)
            continue
        icc = (ms_between - ms_within) / denom
        if np.isfinite(icc):
            iccs.append(icc)
            n_groups_used.append(len(unique_g))
        else:
            iccs.append(np.nan)
            n_groups_used.append(0)

    return iccs, n_groups_used


def _estimate_icc_rough(grouped, channel_cols):
    """
    Hierarchical (partial-pooling) ICC(1,1) estimate, one value per channel.

    The per-channel ANOVA estimates are combined with an empirical-Bayes
    random-effects model on the Fisher-z scale:

        z_c = atanh(rho_c),   z_c ~ N(mu, s^2 + v_c),   v_c = 1 / (G_c - 1.5)

    where G_c is the number of multi-PSM groups informing channel c and
    s^2 is the across-channel heterogeneity estimated by the
    DerSimonian-Laird moment method. Channels with few informative groups
    (noisy z_c) are shrunk towards the pooled mean mu; well-estimated
    channels essentially keep their own value. This replaces the former
    point estimate (plain median across channels), which ignored the very
    different precision of the per-channel estimates and collapsed to a
    single rho for all channels.

    Returns a per-channel numpy array clipped to [0, 0.95], or the scalar
    0.0 when NO channel has enough multi-PSM groups (ICC not
    identifiable -> n_eff = n, the legacy fallback).
    """
    iccs, n_groups_used = _estimate_icc_per_channel(grouped, channel_cols)
    iccs = np.asarray(iccs, dtype=float)
    n_groups_used = np.asarray(n_groups_used, dtype=float)

    valid = np.isfinite(iccs) & (n_groups_used >= 2)
    if not np.any(valid):
        return 0.0

    # Fisher-z stabilizes the ICC scale; sampling variance ~ 1/(G - 1.5)
    z = np.arctanh(np.clip(iccs[valid], 0.0, 0.95))
    v = 1.0 / np.maximum(n_groups_used[valid] - 1.5, 0.5)
    w = 1.0 / v

    if len(z) == 1:
        # a single estimable channel: no pooling possible, use it for all
        rho_pooled = float(np.tanh(z[0]))
        return np.full(len(channel_cols), np.clip(rho_pooled, 0.0, 0.95))

    # DerSimonian-Laird across-channel heterogeneity s^2
    mu_fe = np.sum(w * z) / np.sum(w)
    q = float(np.sum(w * (z - mu_fe) ** 2))
    df = len(z) - 1
    denom = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    s2 = max(0.0, (q - df) / denom) if denom > 0 else 0.0

    # empirical-Bayes posterior: partial pooling towards the RE mean
    prec = 1.0 / (s2 + v)
    mu_re = np.sum(prec * z) / np.sum(prec)
    shrink = s2 / (s2 + v)          # 1 -> keep own estimate, 0 -> full pooling
    z_shrunk = shrink * z + (1.0 - shrink) * mu_re
    rho_shrunk = np.tanh(z_shrunk)

    rho = np.full(len(channel_cols), np.tanh(mu_re))
    rho[valid] = rho_shrunk
    return np.clip(rho, 0.0, 0.95)


def bayesian_site_aggregation(
    group: pd.DataFrame,
    global_batch: dict,
    method: str = 'site_robust',
    type_experiment: str = 'phospho enrichment',
    k_shrink: float = None,
    channel_cols: list = None,
    icc_mode: str = 'estimate',   # 'estimate' | 'fixed' | 'sqrt' (legacy)
    fixed_icc: float = 0.30,
    huber_c: float = 1.345,
    huber_iters: int = 3,
    var_floor_pct: float = 10.0,
    tau2_batch: dict = None
) -> pd.Series:
    """
    Robust Bayesian aggregation of PSMs into site-level abundances.

      - Group location = mean (compatible with precision weights)
      - Adaptive std/MAD mixture: alpha = clip((n-3)/27, 0, 1), with the
        MAD term bias-corrected for small n (Monte-Carlo factors)
      - Data-driven k_shrink via trigamma method-of-moments
      - Effective sample size n_eff = n / (1 + (n-1)*rho_c) with the ICC
        rho_c estimated PER CHANNEL under hierarchical partial pooling
        across channels
      - Random-effects weights: each group mean contributes with weight
        1 / (sigma_i^2 / n_eff_i + tau^2), where tau^2 is the
        between-group variance component (pooled DerSimonian-Laird
        estimate per batch x channel, or its per-site empirical-Bayes
        partial-pooling version when tau2_mode='site'; passed via
        tau2_batch as {batch: vector} or {batch: (vector, site_table)};
        see compute_batch_tau2). tau^2 = 0
        recovers the former fixed-effects precision weights; tau^2 > 0
        prevents overconfident weights when (peptide, charge[, iso])
        subgroups of the same site genuinely measure different levels —
        the dominant heterogeneity regime for PSM-sparse data.
      - Huber-IRLS robust aggregation
      - Aggregated variance: Var = 1 / sum(weights) (now including the
        tau^2 component through the weights); precision kept consistent
        with the (floored) variance on output
    """
    if method != 'protein':
        method = normalize_calculation_method(method)
    if not channel_cols:
        return pd.Series(dtype=float)

    if 'batch' in group.columns:
        batch = int(group['batch'].iloc[0])
    elif method in ('peptide_robust', 'protein'):
        # median: (batch, peptide[, protein]); protein: (batch, protein)
        batch = int(group.name[0])
    else:
        # aggregate: (..., batch)
        batch = int(group.name[-1])

    # --- grouping keys ---
    if method in ('site_robust', 'protein'):
        if type_experiment == 'phospho enrichment':
            psm_cols = ["peptide", "charge", "isotope_error"]
        else:
            psm_cols = ["peptide", "charge"]
    elif method == 'peptide_robust':
        if type_experiment == 'phospho enrichment':
            psm_cols = ["charge", "isotope_error"]
        else:
            psm_cols = ["charge"]
    else:
        raise ValueError("Invalid method")

    # --- numeric matrix ---
    data = group[channel_cols].to_numpy(dtype=float, copy=True)
    data[data == 0] = np.nan
    df_numeric = pd.DataFrame(data, columns=channel_cols, index=group.index)

    group_for_calc = pd.concat([group[psm_cols], df_numeric], axis=1)
    grouped = group_for_calc.groupby(psm_cols, sort=False)

    # --- per-group stats ---
    counts = grouped[channel_cols].count().to_numpy(dtype=float)   # (n_groups, n_channels)
    means = grouped[channel_cols].mean().to_numpy(dtype=float)

    vars_list = []
    for _, g in grouped:
        X = g[channel_cols].to_numpy(dtype=float)
        counts_local = np.sum(~np.isnan(X), axis=0)
        var = np.full(len(channel_cols), np.nan)
        valid = counts_local >= 3

        if np.any(valid):
            Xv = X[:, valid]
            med = np.nanmedian(Xv, axis=0)
            mad = np.nanmedian(np.abs(Xv - med), axis=0)
            std = np.nanstd(Xv, axis=0, ddof=1)

            mad_floor = np.nanpercentile(mad[np.isfinite(mad)], 5) if np.any(np.isfinite(mad)) else 1e-6
            mad = np.maximum(mad, mad_floor)

            # Adaptive convex combination:
            #   n=3  -> pure MAD  (robustness dominates)
            #   n=30 -> pure std  (efficiency dominates)
            # The MAD term is multiplied by a finite-sample bias
            # correction: the raw (1.4826*MAD)^2 underestimates sigma^2
            # by ~24% at n=3 (see _MAD_VAR_FACTOR), which would
            # overstate the precision of exactly the small groups that
            # dominate PSM-sparse data.
            alpha = np.clip((counts_local[valid] - 3) / 27, 0, 1)
            mad_corr = _mad_var_factor(counts_local[valid])
            var_valid = (alpha * (std ** 2)
                         + (1 - alpha) * mad_corr * ((1.4826 * mad) ** 2))
            var[valid] = var_valid

        vars_list.append(var)

    vars_ = np.vstack(vars_list)

    # --- ICC and effective sample size ---
    if icc_mode == 'estimate':
        rho = _estimate_icc_rough(grouped, channel_cols)
    elif icc_mode == 'fixed':
        rho = fixed_icc
    elif icc_mode == 'sqrt':
        rho = None
    else:
        raise ValueError("icc_mode must be 'estimate', 'fixed', or 'sqrt'")

    # --- local & global prior ---
    n_local = np.sum(np.isfinite(vars_), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        local_prior = np.nanmedian(vars_, axis=0)
    local_prior[n_local < 3] = np.nan

    global_prior = global_batch.get(batch, np.ones(len(channel_cols), dtype=float))
    var_prior = 0.5 * local_prior + 0.5 * global_prior
    var_prior = np.where(np.isfinite(var_prior), var_prior, global_prior)

    # --- shrinkage with effective n ---
    if icc_mode == 'sqrt':
        effective_n = np.sqrt(counts)
    else:
        effective_n = counts / (1.0 + np.maximum(counts - 1, 0) * rho)

    # --- estimate k_shrink from data if not provided ---
    # PSMs inside a (peptide, charge[, isotope_error]) group are correlated
    # (ICC rho estimated above), so the sampling variance of the group
    # variance s^2 corresponds to n_eff - 1 residual df, not n - 1. Passing
    # the RAW counts would underestimate Var(log s^2)'s sampling part
    # (trigamma(df/2) too small) and hence overestimate k_shrink, i.e. give
    # the prior too much weight exactly for the large, noisy, highly
    # correlated groups. _estimate_k_shrink converts counts to df internally
    # (df_obs = counts - 1), so it receives effective_n.
    if k_shrink is None:
        k_shrink = _estimate_k_shrink(vars_, effective_n, floor=2.0, ceil=200.0)

    w = effective_n / (effective_n + k_shrink)

    var_shrinked = np.where(
        np.isnan(vars_),
        var_prior[None, :],
        w * vars_ + (1.0 - w) * var_prior[None, :]
    )

    # --- floor per channel ---
    floor = np.nanpercentile(var_shrinked, var_floor_pct, axis=0)
    floor = np.where((floor <= 0) | (~np.isfinite(floor)), 1e-8, floor)
    var_shrinked = np.maximum(var_shrinked, floor[None, :])

    # --- precision (random-effects weights) ---
    # Var(group mean) = sigma_i^2 / n_eff_i + tau^2: the within-group
    # replicate scatter PLUS the between-group variance component tau^2
    # (pooled DerSimonian-Laird estimate per batch x channel). With
    # tau^2 = 0 (or tau2_batch=None) this reduces exactly to the former
    # fixed-effects precision n_eff / sigma^2. When subgroups of a site
    # genuinely disagree (charge-state / peptide effects), tau^2 > 0 both
    # equalizes their weights towards a common-mean-of-means and, through
    # var_agg = 1/sum(weights) below, yields an honest aggregated variance
    # for the downstream WLS instead of an overconfident one.
    if tau2_batch:
        entry = tau2_batch.get(batch)
        chan_vec = entry
        site_df = None
        if isinstance(entry, tuple):
            # tau2_mode='site': (channel-level tau2, per-site EB table)
            chan_vec, site_df = entry
        tau2_vec = np.asarray(
            chan_vec if chan_vec is not None
            else np.zeros(len(channel_cols), dtype=float),
            dtype=float).ravel()
        if tau2_vec.size != len(channel_cols) or not np.all(np.isfinite(tau2_vec)):
            tau2_vec = np.zeros(len(channel_cols), dtype=float)
        tau2_vec = np.maximum(tau2_vec, 0.0)

        if site_df is not None and len(site_df):
            # rebuild the site key exactly as compute_batch_tau2 does
            # ('\x1f'-joined stringified site-key columns)
            if method == 'protein':
                sk = ['protein']
            elif method == 'site_robust':
                sk = (['protein', 'position_in_protein']
                      if type_experiment == 'phospho enrichment'
                      else ['Modification', 'protein', 'position_in_protein'])
            else:  # median
                sk = ['protein', 'peptide']
            sk = [c for c in sk if c in group.columns]
            if sk:
                key = '\x1f'.join(str(group[c].iloc[0]) for c in sk)
                if key in site_df.index:
                    row = site_df.loc[key].to_numpy(dtype=float)
                    # channels without a per-site estimate keep the
                    # channel-level tau2 (partial-pooling fallback)
                    tau2_vec = np.where(np.isfinite(row), row, tau2_vec)
    else:
        tau2_vec = np.zeros(len(channel_cols), dtype=float)

    with np.errstate(divide='ignore', invalid='ignore'):
        prec_full = 1.0 / (var_shrinked / np.maximum(effective_n, 1e-12)
                           + tau2_vec[None, :])
    prec_per_group = np.where(counts > 0, prec_full, 0.0)
    prec_per_group[~np.isfinite(prec_per_group)] = 0.0

    # --- Huber-IRLS robust aggregation ---
    beta = np.full(len(channel_cols), np.nan)
    den = np.nansum(prec_per_group, axis=0)
    num = np.nansum(means * prec_per_group, axis=0)
    valid_init = den > 0
    beta[valid_init] = num[valid_init] / den[valid_init]

    for _ in range(max(int(huber_iters), 0)):
        resid = means - beta[None, :]          # (n_groups, n_channels)
        with warnings.catch_warnings():
            # channels where no group has observations are all-NaN here —
            # they stay NaN in beta via the den > 0 mask below
            warnings.simplefilter("ignore", category=RuntimeWarning)
            mad_resid = np.nanmedian(np.abs(resid), axis=0)
        mad_resid = np.maximum(mad_resid, 1e-12)

        with np.errstate(divide='ignore', invalid='ignore'):
            r = np.abs(resid) / mad_resid[None, :]
            huber_w = np.where(r <= huber_c, 1.0, huber_c / r)
        huber_w = np.where(np.isfinite(resid), huber_w, 0.0)

        final_w = prec_per_group * huber_w
        den = np.nansum(final_w, axis=0)
        num = np.nansum(means * final_w, axis=0)
        valid = den > 0
        # Masked division: np.where(valid, num / den, nan) would still
        # evaluate num / den everywhere and flood RuntimeWarning on the
        # (normal) channels where no group has observations (den == 0).
        beta = np.full(len(channel_cols), np.nan)
        beta[valid] = num[valid] / den[valid]

    # --- aggregated variance & precision ---
    out_vals = beta.copy()
    var_agg = np.full(len(channel_cols), np.nan)

    valid = den > 0
    var_agg[valid] = 1.0 / den[valid]      # Var = 1 / sum(weights) — correct for WLS

    # floor for the aggregated variance
    var_floor = np.nanpercentile(var_agg[np.isfinite(var_agg)], 1) if np.any(np.isfinite(var_agg)) else 1e-8
    if not np.isfinite(var_floor) or var_floor <= 0:
        var_floor = 1e-8
    var_agg = np.maximum(var_agg, var_floor)

    # export precision consistent with the (floored) variance so that the
    # (var, prec) pair does not contradict itself in the output files
    prec_agg = np.where(np.isfinite(var_agg), 1.0 / var_agg, np.nan)

    # --- output ---
    out = pd.Series(out_vals, index=channel_cols)
    var_series = pd.Series(var_agg, index=[c.replace('_norm', '_var') for c in channel_cols])
    prec_series = pd.Series(prec_agg, index=[c.replace('_norm', '_prec') for c in channel_cols])

    return pd.concat([out, var_series, prec_series])


def _sum_agg_channels(group: pd.DataFrame, channel_cols: list) -> pd.Series:
    """LEGACY fallback: sum of back-transformed *_norm values per channel.

    Only valid when the *_norm values are plain log2 intensities (median
    normalization without a bridge): then 2**x = I * K_ch with a per-channel
    constant K_ch, so the sum is a channel-scaled intensity sum. With GIS /
    bridge normalization (norm_target='gis'/'auto' + mix_channels) the *_norm
    values are PER-PSM log2 ratios to the PSM's own bridge intensity, and
    2**x = I / g_psm * K_ch: summing those yields a sum-of-ratios that
    (a) upweights PSMs with a weak bridge signal and (b) makes every PSM
    contribute ~equally, so the result becomes strongly confounded with the
    PSM count. No mainstream tool does this: Proteome Discoverer sums RAW
    PSM abundances and computes ratios/normalization AFTER the summation.
    Use _sum_aggregate_sites() instead; this fallback is only used when the
    raw intensity columns are unavailable.
    """
    X = group[channel_cols].to_numpy(dtype=float)
    lin = np.where(np.isfinite(X) & (X > 0), 2.0 ** X, 0.0)
    summed = lin.sum(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        out = np.where(summed > 0, np.log2(summed), np.nan)
    return pd.Series(out, index=channel_cols)


def _sum_agg_raw(group: pd.DataFrame, raw_cols: list) -> pd.Series:
    """Stage 1 of method='peptide_sum': sum of RAW reporter intensities per channel.

    Proteome Discoverer peptide-group abundance = sum of the constituent
    PSM reporter-ion abundances, computed on raw (not log2, not
    ratio-normalized) intensities. Zeros/missing are absent reporter
    signals and contribute 0; all-zero channels stay 0 and are turned into
    NaN by tmt_normalization (its replace(0, NaN) semantics).
    """
    X = group[raw_cols].apply(pd.to_numeric, errors='coerce')
    X = X.where(np.isfinite(X) & (X > 0), 0.0)
    return X.sum(axis=0)


def _sum_aggregate_sites(df: pd.DataFrame, group_keys: list, channel_cols: list,
                         type_experiment: str,
                         norm_min_fraction_valid: float = 0.5,
                         norm_target: str = 'auto') -> pd.DataFrame:
    """Sum-of-intensities aggregation (method='peptide_sum'), Proteome Discoverer-style.

    Two stages, mirroring the PD Reporter Ions Quantifier + normalization
    order:
      1. per group (batch x protein x peptide), sum the RAW linear reporter
         intensities of all constituent PSMs (PD peptide-group abundance);
      2. apply the SAME TMT normalization as at the PSM level to the summed
         intensities (bridge/GIS ratio-of-sums + per-channel median
         centering, or plain median centering), by re-running
         functions.tmt_normalization on the aggregated table.

    This keeps the summed values on exactly the same scale as the
    PSM-level *_norm channels used by the other aggregation methods, while
    avoiding the legacy sum-of-per-PSM-ratios artifact (see
    _sum_agg_channels). No _var/_prec columns are produced, so the
    downstream model runs OLS, exactly as for 'peptide_median'.

    Falls back to the legacy behavior when the raw intensity columns are
    not present in df.
    """
    raw_cols = [c[:-len('_norm')] for c in channel_cols]
    if not all(c in df.columns for c in raw_cols):
        logger.warning("method='peptide_sum': raw intensity columns not found in the "
                       "input table; falling back to summing back-transformed "
                       "*_norm values (legacy sum-of-ratios behavior).")
        return (df.groupby(group_keys)
                  .apply(lambda g: _sum_agg_channels(g, channel_cols))
                  .reset_index())

    df_raw = (df.groupby(group_keys)
                .apply(lambda g: _sum_agg_raw(g, raw_cols))
                .reset_index())

    # tmt_normalization derives the per-batch GIS (bridge) channels from the
    # 'mix_channels' annotation column; carry it over from the PSM table.
    if 'mix_channels' in df.columns and 'batch' in df_raw.columns:
        mix_map = (df[['batch', 'mix_channels']]
                   .dropna(subset=['mix_channels'])
                   .drop_duplicates('batch')
                   .set_index('batch')['mix_channels'])
        df_raw['mix_channels'] = df_raw['batch'].map(mix_map)

    if any(str(c).startswith('intensity_') for c in raw_cols):
        prefix = 'intensity_'
    else:
        prefix = 'tmt_'

    df_norm = tmt_normalization(df_raw,
                                intensity_prefix=prefix,
                                min_fraction_valid=norm_min_fraction_valid,
                                normalize_target=norm_target,
                                type_experiment=type_experiment)
    return df_norm[group_keys + channel_cols]


def build_expression_noagg(df: pd.DataFrame, method: str = "site_robust",
                           type_experiment: str = 'phospho enrichment',
                           channel_cols: list = None,
                           norm_min_fraction_valid: float = 0.5,
                           norm_target: str = 'auto') -> pd.DataFrame:
    """
    Build site x sample matrix without Bayesian aggregation.

    For method='peptide_sum' the diagnostic matrix must contain the same quantity
    as the main expression matrix — PD-style raw-intensity sums with
    post-summation normalization — not a median.
    """
    method = normalize_calculation_method(method)
    if not channel_cols:
        return pd.DataFrame()

    pos_str = (_pos_to_str(df["position_in_protein"])
               if "position_in_protein" in df.columns else None)

    if method == "site_robust":
        if type_experiment == 'phospho enrichment':
            site = df["protein"].astype(str) + "_" + pos_str
        else:
            site = df["Modification"].astype(str) + "_" + df["protein"].astype(str) + "_" + pos_str
        df2 = df.assign(site=site)
    elif method in ("peptide_robust", "peptide_median", "peptide_sum"):
        site = df["protein"].astype(str) + "_" + df["peptide"].astype(str)
        df2 = df.assign(site=site)
    else:
        raise ValueError("invalid method")

    group_cols = ["site", "batch"]
    if method == "peptide_sum":
        df_med = _sum_aggregate_sites(
            df2, group_cols, channel_cols, type_experiment,
            norm_min_fraction_valid=norm_min_fraction_valid,
            norm_target=norm_target)
    else:
        df_med = df2.groupby(group_cols)[channel_cols].median().reset_index()

    long_df = df_med.melt(id_vars=group_cols, var_name="channel", value_name="value")
    long_df["sample"] = long_df["channel"].str.split("_").str[1] + "_" + long_df["batch"].astype(str)

    expr_noagg = long_df.pivot_table(index="site", columns="sample", values="value", aggfunc="mean")
    return expr_noagg


def _estimate_d0_from_varlog(var_log: float,
                             d0_floor: float = 2.0,
                             d0_ceil: float = 200.0) -> float:
    """
    Solve trigamma(d0/2) = var_log by bisection (trigamma is monotone decreasing).
    """
    var_log = float(var_log)
    if not np.isfinite(var_log) or var_log <= 0:
        return d0_ceil

    lo, hi = d0_floor, d0_ceil
    target = var_log

    for _ in range(60):
        mid = 0.5 * (lo + hi)
        val = special.polygamma(1, mid / 2.0)
        if val > target:
            lo = mid
        else:
            hi = mid
    return float(np.clip(0.5 * (lo + hi), d0_floor, d0_ceil))


def empirical_bayes_global(sigma2_in,
                           df_resid_in,
                           d0_floor: float = 2.0,
                           d0_ceil: float = 200.0,
                           winsor_q: Tuple[float, float] = (0.05, 0.95)):
    """
    limma-style empirical Bayes shrinkage of residual variances
    (Smyth 2004, fitFDist), generalized to heterogeneous residual df.

    For z = log(s^2), prior sigma^2 ~ scaled-inv-chi2(d0, s0^2):

        E[z]   = log(s0^2) + log(d0/2) - psi(d0/2) + psi(d/2) - log(d/2)
        Var(z) = trigamma(d0/2) + trigamma(d/2)

    We therefore work with  e = z - psi(d/2) + log(d/2),  for which

        E[e]   = log(s0^2) + log(d0/2) - psi(d0/2)
        Var(e) = trigamma(d0/2)

    so that  s0^2 = exp( mean(e) + psi(d0/2) - log(d0/2) )
    and d0 comes from Var(e) after subtracting the sampling part
    mean(trigamma(d/2)). If no residual heterogeneity is detected,
    the prior collapses to a point (d0 = Inf, as in limma).
    """
    sigma2 = np.asarray(sigma2_in, dtype=float).copy()
    df_resid = np.asarray(df_resid_in, dtype=float).copy()

    out_sigma2_post = np.full_like(sigma2, np.nan, dtype=float)
    out_df_total = np.full_like(df_resid, np.nan, dtype=float)

    mask = np.isfinite(sigma2) & np.isfinite(df_resid) & (df_resid > 0) & (sigma2 > 0)
    if mask.sum() < 3:
        out_sigma2_post[mask] = sigma2[mask]
        out_df_total[mask] = df_resid[mask]
        return out_sigma2_post, out_df_total

    s2 = np.clip(sigma2[mask], 1e-12, None)
    d = df_resid[mask]

    z = np.log(s2)
    e = z - special.digamma(d / 2.0) + np.log(d / 2.0)

    lo = np.nanpercentile(e, 100.0 * winsor_q[0])
    hi = np.nanpercentile(e, 100.0 * winsor_q[1])
    e_w = np.clip(e, lo, hi)

    emean = float(np.mean(e_w))
    # Var(z) = trigamma(d0/2) + trigamma(d/2)  ->  prior part only
    evar = float(np.var(e_w, ddof=1)) - float(np.mean(special.polygamma(1, d / 2.0)))

    if not np.isfinite(evar) or evar <= 0:
        # No detectable variance heterogeneity. limma collapses the prior to
        # a point mass (d0 = Inf, sigma2_post = s0^2 for every site); here d0
        # is instead capped at d0_ceil. Two reasons: (1) e was winsorised
        # above, so Var(e) is biased DOWNWARD and evar <= 0 can occur even
        # when the per-site variances genuinely differ; (2) d0 = Inf turns
        # the tests into z-tests against a common variance and discards all
        # per-site variance information. A large finite d0 keeps the
        # shrinkage strong while preserving finite t tails.
        d0 = d0_ceil
        s0_sq = float(np.exp(emean + special.digamma(d0 / 2.0) - np.log(d0 / 2.0)))
        out_sigma2_post[mask] = (d0 * s0_sq + d * s2) / (d0 + d)
        out_df_total[mask] = d0 + d
        logger.info("EB: no residual variance heterogeneity detected; "
                    f"d0 capped at d0_ceil={d0_ceil:g} instead of infinity.")
        return out_sigma2_post, out_df_total

    d0 = _estimate_d0_from_varlog(evar, d0_floor=d0_floor, d0_ceil=d0_ceil)
    s0_sq = float(np.exp(emean + special.digamma(d0 / 2.0) - np.log(d0 / 2.0)))

    out_sigma2_post[mask] = (d0 * s0_sq + d * s2) / (d0 + d)
    out_df_total[mask] = d0 + d

    return out_sigma2_post, out_df_total


def _is_estimable_contrast(X: np.ndarray, c: np.ndarray, tol: float = 1e-10) -> bool:
    """
    Check whether contrast c is estimable in design matrix X.
    """
    if X.size == 0:
        return False

    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    if s.size == 0:
        return False

    eps = np.finfo(float).eps
    sv_tol = max(X.shape) * s[0] * eps
    rank = int(np.sum(s > sv_tol))

    if rank == X.shape[1]:
        return True

    null_basis = Vt[rank:, :]
    if null_basis.size == 0:
        return True

    return np.all(np.abs(null_basis @ c) <= tol)


def lm_sitewise(y: np.ndarray,
                X: np.ndarray,
                coef_idx: int,
                w_obs: Optional[np.ndarray] = None,
                min_obs_over_coef: float = 1.0) -> Dict[str, Any]:
    """
    OLS/WLS per-site fit with explicit failure reasons.

    Stores only the diagonal element (X'X)^{-1}[coef, coef] needed for the
    standard error — full matrices are never retained (memory).
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)

    if w_obs is None:
        mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    else:
        w_obs = np.asarray(w_obs, dtype=float)
        mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1) & np.isfinite(w_obs) & (w_obs > 0)

    y = y[mask]
    X = X[mask]
    if w_obs is not None:
        w_obs = w_obs[mask]

    n_obs, n_coef = X.shape

    if n_obs == 0:
        return {"ok": False, "reason": "no_observations"}

    if w_obs is None:
        X_eff = X
        y_eff = y
    else:
        sqrtw = np.sqrt(w_obs)
        X_eff = X * sqrtw[:, None]
        y_eff = y * sqrtw

    rank = int(np.linalg.matrix_rank(X_eff))

    # Minimum effective sample size: need at least one residual df.
    min_required = max(rank + 1, int(np.ceil(min_obs_over_coef * rank)))
    if n_obs < min_required:
        return {
            "ok": False,
            "reason": "too_few_observations",
            "n_obs": n_obs,
            "rank": rank
        }

    c = np.zeros(n_coef, dtype=float)
    c[coef_idx] = 1.0

    if not _is_estimable_contrast(X_eff, c):
        return {
            "ok": False,
            "reason": "coef_not_estimable",
            "n_obs": n_obs,
            "rank": rank
        }

    XtX = X_eff.T @ X_eff
    XtX_inv = np.linalg.pinv(XtX)

    # Minimal-norm solution; for estimable contrasts the target coefficient is valid.
    beta = np.linalg.pinv(X_eff) @ y_eff

    resid = y_eff - X_eff @ beta
    df_resid = n_obs - rank
    if df_resid <= 0:
        return {
            "ok": False,
            "reason": "no_residual_df",
            "n_obs": n_obs,
            "rank": rank
        }

    sigma2 = float(np.dot(resid, resid) / df_resid)

    return {
        "ok": True,
        "reason": "ok",
        "beta": beta,
        "sigma2": sigma2,
        "XtX_cc": max(float(XtX_inv[coef_idx, coef_idx]), 0.0),
        "df_resid": float(df_resid),
        "rank": rank,
        "n_obs": n_obs
    }


def filter_sites_by_sample_coverage(
        expr: pd.DataFrame,
        design: pd.DataFrame,
        min_samples_per_group: Optional[int],
        sample_weights: Optional[pd.DataFrame] = None,
        coef_name: str = "Condition",
        family: str = "expression",
        log_level: int = logging.INFO) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], pd.DataFrame]:
    """Keep sites with enough ACTUAL observations in every contrast group.

    Counting is performed on the aggregated site x sample matrix, separately
    for each contrast and expression family.  For WLS, an observation counts
    only when its value and weight are finite and the weight is positive,
    matching the mask used by :func:`lm_sitewise`.  Ineligible sites are
    removed BEFORE the model call, so they cannot enter EB estimation or BH.

    Returns ``(filtered_expr, filtered_weights, coverage)``.  The coverage
    table contains one row per input site and the observed group sizes used
    for the decision; it is diagnostic and never alters values or weights.
    Top-level contrast summaries use INFO; repeated internal calls can use
    DEBUG without changing the filtering itself.
    """
    if expr is None:
        empty = pd.DataFrame()
        return empty, None, empty
    if min_samples_per_group is None:
        coverage = pd.DataFrame(index=expr.index)
        return expr, sample_weights, coverage
    if int(min_samples_per_group) < 1:
        raise ValueError("min_samples_per_group must be >= 1 or None")
    if coef_name not in design.columns:
        raise KeyError(f"coef_name='{coef_name}' not found in design.columns")

    min_samples_per_group = int(min_samples_per_group)
    common = [s for s in design.index if s in expr.columns]
    if not common:
        raise ValueError("No overlapping samples between expr and design")

    cond = pd.to_numeric(design.loc[common, coef_name], errors="coerce")
    groups = sorted(cond.dropna().unique().tolist())
    if len(groups) != 2:
        raise ValueError("Per-site sample coverage filtering requires exactly "
                         f"two contrast groups; got {groups}")

    values = expr.reindex(columns=common).apply(pd.to_numeric, errors="coerce")
    observed = np.isfinite(values.to_numpy(dtype=float))
    weights_al = None
    if sample_weights is not None and not sample_weights.empty:
        weights_al = sample_weights.reindex(index=values.index, columns=common)
        w = weights_al.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        observed &= np.isfinite(w) & (w > 0)

    cond_np = cond.to_numpy(dtype=float)
    coverage = pd.DataFrame(index=values.index)
    eligible = np.ones(len(values), dtype=bool)
    for group_value in groups:
        group_mask = np.isfinite(cond_np) & (cond_np == group_value)
        counts = observed[:, group_mask].sum(axis=1)
        label = str(int(group_value)) if float(group_value).is_integer() else str(group_value)
        coverage[f"n_group_{label}"] = counts.astype(int)
        eligible &= counts >= min_samples_per_group
    coverage["eligible"] = eligible
    coverage["min_samples_per_group"] = min_samples_per_group

    filtered = values.loc[eligible].copy()
    filtered_weights = (weights_al.loc[eligible].copy()
                        if weights_al is not None else None)
    n_excluded = int((~eligible).sum())
    logger.log(
        log_level,
        f"Per-site coverage [{family}]: {int(eligible.sum())}/{len(eligible)} "
        f"sites retained; {n_excluded} excluded before EB/BH because either "
        f"group has fewer than {min_samples_per_group} usable observations.")
    return filtered, filtered_weights, coverage


def run_limma_py(expr: pd.DataFrame,
                 design: pd.DataFrame,
                 sample_weights: Optional[pd.DataFrame] = None,
                 coef_name: str = "Condition",
                 min_obs_over_coef: float = 1.0,
                 skip_eb: bool = False,
                 min_sites_eb: int = 30,
                 eb_d0_floor: float = 2.0,
                 eb_d0_ceil: float = 200.0,
                 min_samples_per_group: Optional[int] = None) -> pd.DataFrame:
    """
    Limma-like site-wise linear model with global empirical Bayes variance moderation.

    Workflow:
      1. Fit all sites independently (WLS if sample_weights given).
      2. Estimate global variance prior from all residual variances.
      3. Apply empirical Bayes moderation.
      4. Moderated t-statistics.
      5. BH correction.

    EB moderation is skipped (ordinary t per site) when skip_eb=True or when
    fewer than min_sites_eb sites were successfully fitted: the moment
    estimator of (d0, s0^2) is unreliable on a handful of sites.

    When min_samples_per_group is set, the per-site/per-contrast coverage
    filter is applied again inside this function.  This matters for label
    permutations: a site eligible under the observed labels is not
    automatically eligible under every permuted labeling.
    """
    if coef_name not in design.columns:
        raise KeyError(f"coef_name='{coef_name}' not found in design.columns")

    # Zero-row expression matrix: every site of this run may have been moved
    # to the unadjusted (no-protein-reference) family by the caller. Without
    # this guard the site loop never runs, `records` stays empty and
    # from_records([]).set_index("site") raises KeyError.
    if expr is None or expr.empty or len(expr.index) == 0:
        logger.info("run_limma_py: expression matrix has no sites - "
                    "nothing to test, returning an empty result.")
        return pd.DataFrame()

    # ---- align samples ----
    common_samples = [s for s in design.index if s in expr.columns]
    if len(common_samples) == 0:
        raise ValueError("No overlapping samples between expr and design")

    expr_al = expr.loc[:, common_samples].copy()
    design_al = design.loc[common_samples].copy()

    X_full = design_al.to_numpy(dtype=float)
    cols_full = design_al.columns
    coef_idx_global = cols_full.get_loc(coef_name)

    # ---- align weights ----
    if sample_weights is not None and not sample_weights.empty:
        w_al = sample_weights.reindex(index=expr_al.index, columns=common_samples)
    else:
        w_al = None

    if min_samples_per_group is not None:
        expr_al, w_al, _coverage = filter_sites_by_sample_coverage(
            expr_al, design_al, min_samples_per_group,
            sample_weights=w_al, coef_name=coef_name,
            family="run_limma_py", log_level=logging.DEBUG)
        if expr_al.empty:
            logger.info("run_limma_py: no sites satisfy the per-site "
                        "sample-coverage requirement; returning an empty result.")
            return pd.DataFrame()

    # ---- first pass: collect beta, sigma2, df ----
    fit_results = []
    sigma2_all = []
    df_all = []

    for site, row in expr_al.iterrows():
        y = row.to_numpy(dtype=float)
        w = w_al.loc[site].to_numpy(dtype=float) if w_al is not None else None

        fit = lm_sitewise(y=y, X=X_full, coef_idx=coef_idx_global,
                          w_obs=w, min_obs_over_coef=min_obs_over_coef)

        if not fit["ok"]:
            fit_results.append({"site": site, "ok": False, "reason": fit["reason"]})
            continue

        fit_results.append({"site": site, "ok": True, "fit": fit})
        sigma2_all.append(fit["sigma2"])
        df_all.append(fit["df_resid"])

    # ---- global empirical Bayes ----
    sigma2_all = np.asarray(sigma2_all, dtype=float)
    df_all = np.asarray(df_all, dtype=float)

    if not skip_eb and len(sigma2_all) >= max(3, min_sites_eb):
        sigma2_post_all, df_total_all = empirical_bayes_global(
            sigma2_all, df_all, d0_floor=eb_d0_floor, d0_ceil=eb_d0_ceil)
        eb_applied = True
    else:
        if not skip_eb and len(sigma2_all) >= 3:
            logger.info(
                f"Only {len(sigma2_all)} fitted sites (< min_sites_eb={min_sites_eb}); "
                "skipping EB moderation (ordinary t-statistics)."
            )
        sigma2_post_all = sigma2_all.copy()
        df_total_all = df_all.copy()
        eb_applied = False

    # ---- second pass: moderated statistics ----
    records = []
    eb_index = 0

    for item in fit_results:
        site = item["site"]

        if not item["ok"]:
            records.append({
                "site": site, "logFC": np.nan, "t": np.nan, "P.Value": np.nan,
                "df": np.nan, "sigma2": np.nan, "sigma2_post": np.nan,
                "status": item["reason"], "n_obs": np.nan, "rank": np.nan
            })
            continue

        fit = item["fit"]
        beta = fit["beta"]
        sigma2 = fit["sigma2"]
        XtX_cc = fit["XtX_cc"]

        # Without EB moderation the t-statistic relies on the per-site
        # residual df alone; a t on df < 3 has infinite theoretical variance
        # and its p-values are numerically unstable, so such sites are
        # reported as untestable instead of being assigned noise p-values.
        # With EB moderation df_total = d0 + df_resid is always safely
        # above this floor.
        if not eb_applied and fit["df_resid"] < MIN_DF_UNMODERATED:
            records.append({
                "site": site, "logFC": np.nan, "t": np.nan, "P.Value": np.nan,
                "df": np.nan, "sigma2": np.nan, "sigma2_post": np.nan,
                "status": "insufficient_residual_df",
                "n_obs": fit["n_obs"], "rank": fit["rank"]
            })
            eb_index += 1
            continue

        sigma2_post = sigma2_post_all[eb_index]
        df_total = df_total_all[eb_index]
        eb_index += 1

        beta_c = float(beta[coef_idx_global])
        se = np.sqrt(sigma2_post * XtX_cc)

        if not np.isfinite(se) or se <= 0:
            t_stat = np.nan
            pval = np.nan
        else:
            t_stat = beta_c / se
            pval = 2 * stats.t.sf(abs(t_stat), df_total)

        records.append({
            "site": site,
            "logFC": beta_c,
            "t": t_stat,
            "P.Value": pval,
            "df": df_total,
            "sigma2": sigma2,
            "sigma2_post": sigma2_post,
            "status": "ok",
            "n_obs": fit["n_obs"],
            "rank": fit["rank"]
        })

    if not records:
        return pd.DataFrame()
    res = pd.DataFrame.from_records(records).set_index("site")
    if res.empty:
        return pd.DataFrame()

    # ---- BH correction ----
    res["adj.P.Val"] = np.nan
    ok = np.isfinite(res["P.Value"])
    if ok.sum() > 0:
        res.loc[ok, "adj.P.Val"] = multipletests(res.loc[ok, "P.Value"], method="fdr_bh")[1]

    return res


def _batch_perm_structure(design: pd.DataFrame, coef_name: str = "Condition"):
    """Within-batch permutation structure of the condition labels.

    Returns (cond, per_batch, n_distinct):
      cond        - label vector (float 0/1) aligned with design.index;
      per_batch   - list of (sample index array, n_ones) for batches that
                    contain BOTH groups (only these are permutable);
      n_distinct  - total number of distinct within-batch labelings
                    (product of C(n_b, n1_b) over permutable batches).
    """
    if coef_name not in design.columns:
        raise KeyError(f"coef_name='{coef_name}' not found in design.columns")

    batch_cols = [c for c in design.columns if str(c).startswith("Batch")]
    if batch_cols:
        batch_id = design[batch_cols].apply(
            lambda r: r.idxmax() if r.sum() > 0 else "Batch_first", axis=1)
    else:
        batch_id = pd.Series("all", index=design.index)

    cond = design[coef_name].to_numpy(dtype=float)
    batch_arr = batch_id.to_numpy()

    per_batch = []
    n_distinct = 1
    for b in pd.unique(batch_id):
        idx = np.where(batch_arr == b)[0]
        n_b = len(idx)
        n1 = int(round(cond[idx].sum()))
        if n1 == 0 or n1 == n_b:
            continue      # no permutable group structure in this batch
        per_batch.append((idx, n1))
        n_distinct *= comb(n_b, n1)

    return cond, per_batch, n_distinct


def _mad_fc_threshold(logfc: pd.Series, multiplier: float = 3.0,
                      fallback: float = 1.0) -> float:
    """Adaptive fold-change gate: multiplier * MAD of the logFC distribution.

    Reproduces the hit-calling rule of the primary analysis
    (thr = 3 * median(|logFC - median(logFC)|)). Must be recomputed on EVERY
    dataset it is applied to: under permuted labels the logFC distribution
    (and thus the MAD) changes, so a threshold frozen on the observed data
    would not match the primary decision rule. Non-finite or non-positive
    estimates (degenerate distributions) fall back to `fallback`.
    """
    fc = pd.to_numeric(logfc, errors='coerce').dropna().to_numpy(dtype=float)
    if fc.size < 10:
        return float(fallback)
    med = float(np.median(fc))
    mad = float(np.median(np.abs(fc - med)))
    thr = multiplier * mad
    if not np.isfinite(thr) or thr <= 0:
        return float(fallback)
    return float(thr)


def add_differential_calls(results: pd.DataFrame,
                           alpha: float = 0.05,
                           fc_gate: str = "mad",
                           logfc_thresh: float = 1.0,
                           mad_multiplier: float = 3.0) -> pd.DataFrame:
    """Add differential-expression calls to one fitted contrast/BH family.

    A site is differentially expressed when its BH-adjusted P value is below
    ``alpha`` and its absolute log2FC reaches the selected gate. In ``mad``
    mode the gate is estimated from this result table only, so contrasts and
    protein-adjustment families never share an adaptive threshold. The actual
    gate is exported as ``diff_logfc_threshold`` for reproducibility.
    """
    gate = str(fc_gate).strip().lower()
    if gate not in {"mad", "fixed"}:
        raise ValueError("diff_fc_gate must be 'mad' or 'fixed'")
    alpha = float(alpha)
    logfc_thresh = float(logfc_thresh)
    mad_multiplier = float(mad_multiplier)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("diff_alpha must be between 0 and 1")
    if not np.isfinite(logfc_thresh) or logfc_thresh < 0:
        raise ValueError("diff_logfc_thresh must be a finite value >= 0")
    if not np.isfinite(mad_multiplier) or mad_multiplier <= 0:
        raise ValueError("diff_mad_multiplier must be a finite value > 0")

    out = results.copy()
    if out.empty:
        out["diff_logfc_threshold"] = pd.Series(dtype=float)
        out["is_diff"] = pd.Series(dtype=bool)
        return out
    missing = [c for c in ("logFC", "adj.P.Val") if c not in out.columns]
    if missing:
        raise KeyError(f"Cannot calculate is_diff; missing columns: {missing}")

    if gate == "mad":
        threshold = _mad_fc_threshold(
            out["logFC"], multiplier=mad_multiplier, fallback=logfc_thresh)
    else:
        threshold = logfc_thresh
    adjusted_p = pd.to_numeric(out["adj.P.Val"], errors="coerce")
    logfc = pd.to_numeric(out["logFC"], errors="coerce")
    out["diff_logfc_threshold"] = float(threshold)
    out["is_diff"] = (adjusted_p.lt(alpha)
                      & logfc.abs().ge(threshold)).fillna(False).astype(bool)
    return out


def permutation_limma(expr_pw: pd.DataFrame, design: pd.DataFrame,
                      weights_df: Optional[pd.DataFrame] = None,
                      n_perm: int = 1000, alpha: float = 0.05,
                      logfc_thresh: float = 1.0,
                      fc_gate: str = "mad",
                      mad_multiplier: float = 3.0,
                      exact_threshold: int = 5000,
                      seed: Optional[int] = None,
                      skip_eb: bool = False,
                      min_sites_eb: int = 30,
                      eb_d0_floor: float = 2.0,
                      eb_d0_ceil: float = 200.0,
                      coef_name: str = "Condition",
                      min_samples_per_group: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """
    Batch-stratified label-permutation validation of the testing procedure.

    Under the global null (no group effect anywhere) sample labels are
    exchangeable only WITHIN a TMT batch, so Condition labels are permuted
    within batches. The null distribution is generated by the SAME testing
    procedure (WLS + EB moderation + BH) as the observed analysis.

    The fold-change gate matches the primary analysis by `fc_gate`:
      * "mad"   - adaptive threshold mad_multiplier * MAD(logFC), recomputed
                  SEPARATELY on the observed table and on every permuted
                  dataset (the primary analysis derives its gate from the
                  data, so the null must derive it the same way);
      * "fixed" - the constant `logfc_thresh` (legacy behaviour).
    The p-value gate is adj.P.Val < alpha in both cases. The threshold used
    for the observed table and the median of the per-permutation thresholds
    are reported as 'obs_fc_thresh' / 'perm_fc_thresh_median'.

    Number of distinct labelings = prod over batches of C(n_b, n1_b).
    If it does not exceed `exact_threshold` — OR the requested `n_perm`
    already covers the whole labeling space — ALL labelings are enumerated
    exhaustively (no Monte-Carlo error; the observed labeling is among them,
    so the permutation p-value is a plain proportion). Otherwise `n_perm`
    random labelings are drawn and the +1 correction is applied
    (Phipson & Smyth 2010: permutation p-values should never be zero).
    Monte-Carlo standard error of the sampled p-value is ~ sqrt(p(1-p)/n):
    for p = 0.004 and n = 1000 it is ~0.002, so raise `n_perm` (or lower
    `exact_threshold` below n_distinct) when a precise p-value matters.

    Returns a dict with:
      obs_hits          - observed number of hits (adj.P.Val < alpha &
                          |logFC| >= gate)
      perm_counts       - null distribution of the hit count (np.array)
      perm_pval         - P(N_null >= N_obs)
      empirical_fdr     - mean(N_null) / max(N_obs, 1), capped at 1
      plus summary statistics of the null distribution.
    """
    lm_kwargs = dict(skip_eb=skip_eb, min_sites_eb=min_sites_eb,
                     eb_d0_floor=eb_d0_floor, eb_d0_ceil=eb_d0_ceil,
                     min_samples_per_group=min_samples_per_group)

    def n_hits(res) -> Tuple[int, float]:
        if res is None or res.empty or 'adj.P.Val' not in res.columns:
            return 0, float('nan')
        if fc_gate == "mad":
            thr = _mad_fc_threshold(res['logFC'], multiplier=mad_multiplier,
                                    fallback=logfc_thresh)
        else:
            thr = float(logfc_thresh)
        hits = int(((res['adj.P.Val'] < alpha) &
                    (res['logFC'].abs() >= thr)).sum())
        return hits, float(thr)

    res_obs = run_limma_py(expr_pw, design, sample_weights=weights_df,
                           coef_name=coef_name, **lm_kwargs)
    obs_hits, obs_fc_thresh = n_hits(res_obs)

    # --- batch structure of the design ---
    cond, per_batch, n_distinct = _batch_perm_structure(design, coef_name)

    if len(per_batch) == 0:
        logger.warning("permutation_limma: no batch contains both groups; "
                       "nothing to permute.")
        return None

    # Exact enumeration when the whole labeling space is affordable — either
    # by the explicit threshold or because the requested n_perm already
    # covers every distinct labeling (sampling more labelings than exist
    # would only add duplicates and Monte-Carlo noise).
    exact = (n_distinct <= exact_threshold) or (n_distinct <= n_perm)
    rng = np.random.default_rng(seed)

    def run_one(new_cond: np.ndarray) -> Tuple[int, float]:
        perm_design = design.copy()
        perm_design[coef_name] = new_cond
        res = run_limma_py(expr_pw, perm_design, sample_weights=weights_df,
                           coef_name=coef_name, **lm_kwargs)
        return n_hits(res)

    counts, gate_vals = [], []
    if exact:
        combo_lists = [list(itertools.combinations(idx, n1)) for idx, n1 in per_batch]
        for combo in itertools.product(*combo_lists):
            new_cond = np.zeros_like(cond)
            for chosen in combo:
                new_cond[list(chosen)] = 1.0
            c, t = run_one(new_cond)
            counts.append(c)
            gate_vals.append(t)
        n_eval = n_distinct
    else:
        for _ in range(n_perm):
            new_cond = cond.copy()
            for idx, _n1 in per_batch:
                new_cond[idx] = cond[rng.permutation(idx)]
            c, t = run_one(new_cond)
            counts.append(c)
            gate_vals.append(t)
        n_eval = n_perm

    counts = np.asarray(counts, dtype=int)
    if counts.size == 0:
        return None

    ge = int(np.sum(counts >= obs_hits))
    if exact:
        perm_pval = ge / n_eval
    else:
        perm_pval = (1 + ge) / (1 + n_eval)

    perm_mean = float(np.mean(counts))
    perm_fc_median = float(np.nanmedian(gate_vals)) if gate_vals else float('nan')
    logger.info(f"permutation_limma: obs_hits={obs_hits}, "
                f"null mean={perm_mean:.1f} (n={n_eval}, exact={exact}, "
                f"distinct={n_distinct}), perm_pval={perm_pval:.4f}, "
                f"fc_gate={fc_gate} (obs_thr={obs_fc_thresh:.3f}, "
                f"perm_thr_median={perm_fc_median:.3f})")

    return {
        'obs_hits': obs_hits,
        'n_perm': int(n_eval),
        'exact': bool(exact),
        'n_distinct_labelings': int(n_distinct),
        'perm_mean': perm_mean,
        'perm_median': float(np.median(counts)),
        'perm_p95': float(np.percentile(counts, 95)),
        'perm_max': int(np.max(counts)),
        'perm_pval': float(perm_pval),
        'empirical_fdr': float(min(1.0, perm_mean / max(obs_hits, 1))),
        'alpha': alpha,
        'fc_gate': fc_gate,
        'mad_multiplier': mad_multiplier if fc_gate == "mad" else np.nan,
        'logfc_thresh': (obs_fc_thresh if fc_gate == "mad"
                         else float(logfc_thresh)),
        'obs_fc_thresh': obs_fc_thresh,
        'perm_fc_thresh_median': perm_fc_median,
        'perm_counts': counts,
    }


def permutation_pvalue_calibration(expr_pw: pd.DataFrame, design: pd.DataFrame,
                                   weights_df: Optional[pd.DataFrame] = None,
                                   n_perms: int = 20,
                                   seed: Optional[int] = None,
                                   skip_eb: bool = False,
                                   min_sites_eb: int = 30,
                                   eb_d0_floor: float = 2.0,
                                   eb_d0_ceil: float = 200.0,
                                   coef_name: str = "Condition",
                                   min_samples_per_group: Optional[int] = None
                                   ) -> Optional[Tuple[pd.DataFrame, Dict[str, Any]]]:
    """Null p-value calibration of the testing procedure.

    Draws `n_perms` random within-batch label permutations, re-runs the SAME
    testing procedure (WLS + EB moderation) on each and collects the raw
    per-site p-values. Under a calibrated test the pooled null p-values are
    Uniform(0,1); per-permutation Kolmogorov-Smirnov statistics against the
    uniform are returned alongside.

    Returns (pvals_df, summary):
      pvals_df - long DataFrame [permutation, site, p_value];
      summary  - dict with per-permutation KS statistics and their medians
                 (ks_stat_median / ks_pval_median). A small KS p-value
                 (e.g. < 0.05) for most permutations indicates miscalibration.
    """
    cond, per_batch, _n_distinct = _batch_perm_structure(design, coef_name)
    if len(per_batch) == 0:
        logger.warning("permutation_pvalue_calibration: no batch contains "
                       "both groups; nothing to permute.")
        return None
    if n_perms <= 0:
        return None

    lm_kwargs = dict(skip_eb=skip_eb, min_sites_eb=min_sites_eb,
                     eb_d0_floor=eb_d0_floor, eb_d0_ceil=eb_d0_ceil,
                     min_samples_per_group=min_samples_per_group)
    rng = np.random.default_rng(None if seed is None else seed + 101)

    frames, ks_stats, ks_pvals = [], [], []
    for p in range(n_perms):
        new_cond = cond.copy()
        for idx, _n1 in per_batch:
            new_cond[idx] = cond[rng.permutation(idx)]
        perm_design = design.copy()
        perm_design[coef_name] = new_cond
        res = run_limma_py(expr_pw, perm_design, sample_weights=weights_df,
                           coef_name=coef_name, **lm_kwargs)
        if res is None or res.empty or 'P.Value' not in res.columns:
            continue
        pv = res['P.Value'].dropna()
        if pv.empty:
            continue
        frames.append(pd.DataFrame({'permutation': p,
                                    'site': pv.index.to_numpy(),
                                    'p_value': pv.to_numpy()}))
        ks = stats.kstest(pv.to_numpy(), 'uniform')
        ks_stats.append(float(ks.statistic))
        ks_pvals.append(float(ks.pvalue))

    if not frames:
        return None

    pvals_df = pd.concat(frames, ignore_index=True)
    summary = {
        'calib_n_perms': len(frames),
        'calib_ks_stat_median': float(np.median(ks_stats)),
        'calib_ks_pval_median': float(np.median(ks_pvals)),
    }
    logger.info(f"permutation_pvalue_calibration: n={len(frames)} permutations, "
                f"median KS stat={summary['calib_ks_stat_median']:.3f}, "
                f"median KS p={summary['calib_ks_pval_median']:.3g}")
    return pvals_df, summary


def spike_in_power(expr_pw: pd.DataFrame, design: pd.DataFrame,
                   weights_df: Optional[pd.DataFrame] = None,
                   effects: Tuple[float, ...] = (0.5, 0.75, 1.0, 1.5, 2.0),
                   fraction: float = 0.05,
                   n_reps: int = 3,
                   alpha: float = 0.05,
                   logfc_thresh: float = 1.0,
                   fc_thresh_frac: float = 0.5,
                   seed: Optional[int] = None,
                   skip_eb: bool = False,
                   min_sites_eb: int = 30,
                   eb_d0_floor: float = 2.0,
                   eb_d0_ceil: float = 200.0,
                   coef_name: str = "Condition",
                   min_samples_per_group: Optional[int] = None) -> Optional[pd.DataFrame]:
    """Spike-in sensitivity (power) experiment on top of the null.

    For every effect size x replicate: condition labels are permuted within
    batches (destroying the real signal), then a known log2 effect is ADDED
    to a random `fraction` of sites (half of them up-, half down-regulated,
    on the samples assigned to group 1 by the permuted labeling) and the SAME
    testing procedure is re-run. The recovery rate (TPR) among spiked sites
    and the false-positive count among non-spiked sites quantify the
    sensitivity and the FDR behavior at a known signal size.

    ``statistics()`` supplies the ALREADY protein-adjusted matrix as ``expr_pw``.
    Consequently, the artificial effect is added after protein subtraction and
    TPR measures detection power on the adjusted scale.  This experiment does
    NOT validate protein-reference accuracy, removal of protein-only shifts or
    overcorrection; those require raw/protein/adjusted ground truth, as in
    ``simulation/protein_adjustment_benchmark.py``.

    The fold-change gate is ADAPTIVE per effect size: the spiked truth has
    |log2FC| = effect_size, so a fixed threshold (e.g. 1.0) can never be
    passed by construction for effect sizes below it. For each effect the
    recovery threshold is min(logfc_thresh, fc_thresh_frac * effect_size)
    (recorded per row as 'fc_thresh_used'). This keeps the global reporting
    threshold for large effects while letting small spiked effects be judged
    against a threshold they can actually pass.

    Two hit definitions are reported so filter-limited and power-limited
    recovery are never confounded:
      * tpr            - spiked sites passing adj.P.Val < alpha AND
                         |logFC| >= fc_thresh_used (the reporting rule);
      * tpr_pval       - the same but p-value only (FC gate removed) -
                         the pure power of the test itself.

    Returns a DataFrame [effect_size, replicate, fc_thresh_used, n_spiked,
    n_recovered, tpr, n_false_pos, n_hits, empirical_fdr, n_recovered_pval,
    tpr_pval, n_false_pos_pval, empirical_fdr_pval].
    """
    cond, per_batch, _n_distinct = _batch_perm_structure(design, coef_name)
    if len(per_batch) == 0:
        logger.warning("spike_in_power: no batch contains both groups; "
                       "nothing to permute.")
        return None

    lm_kwargs = dict(skip_eb=skip_eb, min_sites_eb=min_sites_eb,
                     eb_d0_floor=eb_d0_floor, eb_d0_ceil=eb_d0_ceil,
                     min_samples_per_group=min_samples_per_group)
    rng = np.random.default_rng(None if seed is None else seed + 202)

    sites = expr_pw.index.to_numpy()
    n_spike_total = max(1, int(round(len(sites) * fraction)))
    grp1_cols = design.index.to_numpy()  # resolved per permutation below

    records = []
    for eff in effects:
        # Adaptive FC gate: the spiked truth is |logFC| = eff, so the
        # recovery threshold must not exceed what the spike can pass.
        eff_thresh = min(logfc_thresh, round(eff * fc_thresh_frac, 6))
        for rep in range(n_reps):
            new_cond = cond.copy()
            for idx, _n1 in per_batch:
                new_cond[idx] = cond[rng.permutation(idx)]
            perm_design = design.copy()
            perm_design[coef_name] = new_cond
            grp1 = grp1_cols[perm_design[coef_name].to_numpy() > 0.5]
            if grp1.size == 0:
                continue

            spiked = rng.choice(sites, size=n_spike_total, replace=False)
            signs = np.ones(n_spike_total)
            signs[rng.permutation(n_spike_total)[: n_spike_total // 2]] = -1.0

            expr_sp = expr_pw.copy()
            expr_sp.loc[spiked, grp1] = (expr_sp.loc[spiked, grp1]
                                         .add(eff * signs, axis=0))

            res = run_limma_py(expr_sp, perm_design, sample_weights=weights_df,
                               coef_name=coef_name, **lm_kwargs)
            if res is None or res.empty or 'adj.P.Val' not in res.columns:
                continue

            sig = (res['adj.P.Val'] < alpha).fillna(False)
            hits = (sig & (res['logFC'].abs() >= eff_thresh)).fillna(False)
            spiked_mask = res.index.isin(spiked)

            n_rec = int((hits & spiked_mask).sum())
            n_fp = int((hits & ~spiked_mask).sum())
            n_hits = n_rec + n_fp

            # p-value-only variant: power of the test itself, FC gate removed
            n_rec_p = int((sig & spiked_mask).sum())
            n_fp_p = int((sig & ~spiked_mask).sum())
            n_hits_p = n_rec_p + n_fp_p

            records.append({
                'effect_size': float(eff),
                'replicate': rep,
                'fc_thresh_used': float(eff_thresh),
                'n_spiked': int(n_spike_total),
                'n_recovered': n_rec,
                'tpr': n_rec / n_spike_total,
                'n_false_pos': n_fp,
                'n_hits': n_hits,
                'empirical_fdr': n_fp / max(n_hits, 1),
                'n_recovered_pval': n_rec_p,
                'tpr_pval': n_rec_p / n_spike_total,
                'n_false_pos_pval': n_fp_p,
                'empirical_fdr_pval': n_fp_p / max(n_hits_p, 1),
            })

    if not records:
        return None

    spk_df = pd.DataFrame(records)
    logger.info("spike_in_power: " + "; ".join(
        f"|log2FC|={eff:g} (FC>={sub['fc_thresh_used'].iloc[0]:g}): "
        f"TPR={sub['tpr'].mean():.2f}, TPR_pval={sub['tpr_pval'].mean():.2f}"
        for eff, sub in spk_df.groupby('effect_size')))
    return spk_df


def _group_variance_ratio(expr_pw: pd.DataFrame,
                          design: pd.DataFrame,
                          coef_name: str = "Condition",
                          max_sites: int = 300,
                          seed: int = 0) -> Optional[Dict[str, Any]]:
    """Median per-group residual variance ratio over a subsample of sites.

    The site-wise model (lm_sitewise) pools ONE residual variance across both
    groups (Student-style, required for the EB moderation). With imbalanced
    groups the pooled estimate is dominated by the larger group, so a
    systematically different variance in the small group miscalibrates the
    t-statistics exactly where the design is weakest.

    Diagnostic only (unweighted, ignores weights): per site the residuals of
    the design fit are split by group, and the median of
    log2(var_group1 / var_group0) over up to `max_sites` sites is returned.
    |median| > 1 (a two-fold variance difference) is a sign that the pooled
    variance assumption is shaky for this contrast.
    """
    sites = expr_pw.index.to_numpy()
    if len(sites) == 0:
        return None
    if len(sites) > max_sites:
        rng = np.random.default_rng(seed)
        sites = rng.choice(sites, max_sites, replace=False)

    X = design.to_numpy(dtype=float)
    cond = design[coef_name].to_numpy()
    log2_ratios = []

    for s in sites:
        y = expr_pw.loc[s].reindex(design.index).to_numpy(dtype=float)
        m = np.isfinite(y)
        if m.sum() < X.shape[1] + 2:
            continue
        Xm, ym = X[m], y[m]
        try:
            beta, *_ = np.linalg.lstsq(Xm, ym, rcond=None)
        except np.linalg.LinAlgError:
            continue
        r = ym - Xm @ beta
        c = cond[m]
        r0, r1 = r[c == 0], r[c == 1]
        if len(r0) < 3 or len(r1) < 3:
            continue
        v0, v1 = np.var(r0, ddof=1), np.var(r1, ddof=1)
        if v0 > 0 and v1 > 0:
            log2_ratios.append(np.log2(v1 / v0))

    if len(log2_ratios) < 10:
        return None
    log2_ratios = np.asarray(log2_ratios)
    return {
        "median_log2_var_ratio": float(np.median(log2_ratios)),
        "frac_sites_gt_2fold": float(np.mean(np.abs(log2_ratios) > 1.0)),
        "n_sites_used": int(len(log2_ratios)),
    }


def compute_experiment_global_priors(
        df: pd.DataFrame, channel_cols: list = None,
        min_group_obs: int = 3, return_qc: bool = False):
    """Estimate coherent WITHIN-group variance priors across all batches.

    A direct prior is the median robust variance of replicate PSMs belonging
    to the same peptide x charge [x isotope_error] group.  A channel without
    such a group never falls back to its TOTAL channel variance: that would
    mix within-replicate noise with between-peptide abundance differences.

    Fallback hierarchy, applied consistently over the whole experiment:
      1. the same channel's direct within-group priors in other batches;
      2. the median of all direct within-group priors in the experiment;
      3. if no direct within-group prior exists anywhere, the common value
         1.0 for every batch and channel, explicitly labelled
         ``unavailable_common`` (low reliability; not a data-derived scale).

    Returns ``{batch: channel_variance_vector}``.  With ``return_qc=True``,
    also returns one diagnostic row per batch x channel with its provenance
    and number of directly informative groups.  The QC table does not alter
    any prior or weight.
    """
    if not channel_cols:
        empty_qc = pd.DataFrame(columns=[
            'batch', 'channel', 'prior_variance', 'provenance',
            'n_within_groups', 'n_source_batches'])
        return ({}, empty_qc) if return_qc else {}
    if 'batch' not in df.columns:
        raise KeyError("compute_experiment_global_priors requires a 'batch' column")

    batches = pd.unique(df['batch'].dropna())
    direct = {b: np.full(len(channel_cols), np.nan, dtype=float) for b in batches}
    n_groups = {b: np.zeros(len(channel_cols), dtype=int) for b in batches}
    group_keys = [c for c in ('peptide', 'charge', 'isotope_error')
                  if c in df.columns]

    for b in batches:
        batch_df = df[df['batch'] == b]
        if not group_keys or batch_df.empty:
            continue
        gids = batch_df[group_keys].astype(str).agg('\x1f'.join, axis=1)
        for j, ch in enumerate(channel_cols):
            v = pd.to_numeric(batch_df[ch], errors='coerce')
            v = v.where(v != 0)  # zeros are missing reporters
            tmp = pd.DataFrame({'g': gids.values, 'v': v.values})
            grp = tmp.groupby('g', sort=False)['v']
            good = grp.count()
            good = good[good >= min_group_obs].index
            if len(good) == 0:
                continue
            tmp = tmp[tmp['g'].isin(good)]
            grp = tmp.groupby('g', sort=False)['v']
            n_g = grp.count().to_numpy(dtype=float)
            std2 = grp.std(ddof=1).to_numpy(dtype=float) ** 2
            med_g = grp.median()
            mad = (tmp.assign(absdev=(tmp['v'] - tmp['g'].map(med_g)).abs())
                      .groupby('g', sort=False)['absdev'].median()
                      .to_numpy(dtype=float))
            var_g = (0.5 * std2
                     + 0.5 * _mad_var_factor(n_g) * (1.4826 * mad) ** 2)
            finite = np.isfinite(var_g) & (var_g > 0) & (n_g >= min_group_obs)
            if np.any(finite):
                direct[b][j] = float(np.median(var_g[finite]))
                n_groups[b][j] = int(finite.sum())

    def valid(x):
        return np.isfinite(x) and x > 0

    priors = {b: arr.copy() for b, arr in direct.items()}
    provenance = {b: np.array(['within_batch' if valid(arr[j]) else ''
                               for j in range(len(channel_cols))], dtype=object)
                  for b, arr in direct.items()}
    n_source_batches = {b: np.array([1 if valid(arr[j]) else 0
                                     for j in range(len(channel_cols))], dtype=int)
                        for b, arr in direct.items()}

    # Borrow the SAME estimand for the same channel from other batches.
    for b in batches:
        for j in range(len(channel_cols)):
            if valid(priors[b][j]):
                continue
            other = [arr[j] for other_b, arr in direct.items()
                     if other_b != b and valid(arr[j])]
            if other:
                priors[b][j] = float(np.median(other))
                provenance[b][j] = 'borrowed_channel_other_batches'
                n_source_batches[b][j] = len(other)

    direct_values = np.concatenate([arr[ np.isfinite(arr) & (arr > 0) ]
                                    for arr in direct.values()])
    if direct_values.size:
        global_within = float(np.median(direct_values))
        for b in batches:
            for j in range(len(channel_cols)):
                if not valid(priors[b][j]):
                    priors[b][j] = global_within
                    provenance[b][j] = 'borrowed_global_within'
                    n_source_batches[b][j] = int(sum(
                        valid(arr[j]) for arr in direct.values()))
    else:
        logger.warning(
            "Variance-prior QC: no within-group variance is estimable in any "
            "batch/channel. Using the common low-reliability fallback 1.0; "
            "total channel variances are deliberately not substituted.")
        for b in batches:
            priors[b][:] = 1.0
            provenance[b][:] = 'unavailable_common'
            n_source_batches[b][:] = 0

    # Final defensive invariant: all batches share the same finite-positive
    # common fallback if unexpected numerical input defeated every estimator.
    if any(not np.all(np.isfinite(arr) & (arr > 0)) for arr in priors.values()):
        for b in batches:
            bad = ~np.isfinite(priors[b]) | (priors[b] <= 0)
            priors[b][bad] = 1.0
            provenance[b][bad] = 'unavailable_common'
            n_source_batches[b][bad] = 0

    qc_rows = []
    for b in batches:
        for j, ch in enumerate(channel_cols):
            qc_rows.append({
                'batch': b, 'channel': ch,
                'prior_variance': float(priors[b][j]),
                'provenance': provenance[b][j],
                'n_within_groups': int(n_groups[b][j]),
                'n_source_batches': int(n_source_batches[b][j]),
            })
    qc = pd.DataFrame(qc_rows)
    return (priors, qc) if return_qc else priors


def summarize_weight_prior_qc(weights_df: Optional[pd.DataFrame],
                              global_prior: Optional[dict] = None) -> pd.DataFrame:
    """Summarize WLS weights by batch WITHOUT changing any calculation.

    The returned/logged diagnostics expose orders-of-magnitude imbalances
    that can make one plex dominate a contrast.  There is deliberately no
    automatic clipping, down-weighting, or site exclusion here: such an
    intervention would require a separate explicit analysis parameter.
    """
    columns = ['batch', 'n_weights', 'weight_min', 'weight_median',
               'weight_max', 'prior_variance_min', 'prior_variance_median',
               'prior_variance_max']
    if weights_df is None or weights_df.empty:
        logger.info("Weight QC: no precision-weight matrix; the model uses OLS.")
        return pd.DataFrame(columns=columns)

    global_prior = global_prior or {}
    rows = []
    batches = []
    for sample in weights_df.columns:
        try:
            batches.append(int(str(sample).rsplit('_', 1)[1]))
        except (IndexError, ValueError):
            batches.append(-1)
    for b in sorted(set(batches)):
        cols = [c for c, cb in zip(weights_df.columns, batches) if cb == b]
        w = (weights_df[cols].apply(pd.to_numeric, errors='coerce')
             .to_numpy(dtype=float).ravel())
        w = w[np.isfinite(w) & (w > 0)]
        if not len(w):
            continue
        prior = global_prior.get(b)
        if prior is None:
            p = np.array([], dtype=float)
        else:
            p = np.asarray(prior, dtype=float).ravel()
            p = p[np.isfinite(p) & (p > 0)]
        rows.append({
            'batch': b, 'n_weights': int(len(w)),
            'weight_min': float(np.min(w)),
            'weight_median': float(np.median(w)),
            'weight_max': float(np.max(w)),
            'prior_variance_min': float(np.min(p)) if len(p) else np.nan,
            'prior_variance_median': float(np.median(p)) if len(p) else np.nan,
            'prior_variance_max': float(np.max(p)) if len(p) else np.nan,
        })
    qc = pd.DataFrame(rows, columns=columns)
    for row in rows:
        logger.info(
            f"Weight QC batch {row['batch']}: n={row['n_weights']}, "
            f"min={row['weight_min']:.6g}, median={row['weight_median']:.6g}, "
            f"max={row['weight_max']:.6g}; prior variance median="
            f"{row['prior_variance_median']:.6g}")
    if len(qc) >= 2:
        med = qc['weight_median'].to_numpy(dtype=float)
        ratio = float(np.max(med) / np.min(med)) if np.min(med) > 0 else np.inf
        logger.info(f"Weight QC: max/min between-batch median-weight ratio={ratio:.3g}. "
                    "Diagnostics only; weights are unchanged.")
        if ratio > 10:
            logger.warning(
                f"Weight QC: between-batch median weights differ by {ratio:.1f}x. "
                "A high-weight batch can dominate WLS. No automatic correction "
                "was applied; inspect normalization, PSM replication and prior QC.")
    return qc


def compute_batch_tau2(batch_df: pd.DataFrame,
                       site_keys: list,
                       psm_cols: list,
                       channel_cols: list = None,
                       var_within_prior: np.ndarray = None,
                       icc_mode: str = 'estimate',
                       fixed_icc: float = 0.30,
                       min_sites: int = 10,
                       winsor_pct: float = 95.0,
                       return_sites: bool = False):
    """
    Pooled DerSimonian-Laird estimate of the BETWEEN-group variance
    component tau^2, one value per channel.

    Within a site, the (peptide, charge[, isotope_error]) subgroup means
    scatter around the site level for two reasons: replicate noise of each
    group mean (sigma_i^2 / n_eff_i, the within component the precision
    weights already model) and genuine between-subgroup differences
    (charge-state / peptide-specific ionization effects). The classical
    fixed-effects precision weight n_eff_i / sigma_i^2 ignores the second
    component and becomes overconfident exactly when subgroups are
    mutually inconsistent — the typical regime of PSM-sparse data.

    tau^2 is estimated per channel by pooling Cochran's Q over all sites
    of the batch with >= 2 subgroups:

        tau^2 = max(0, (sum_s Q_s - sum_s df_s) / sum_s c_s),

        Q_s = sum_i p_i (m_i - m_w)^2,  c_s = sum p - sum p^2 / sum p,
        p_i = n_eff_i / sigma_i^2,

    with sigma_i^2 the group's own (MAD-bias-corrected) variance for
    n >= 3 and the batch within-group prior otherwise — mirroring what
    bayesian_site_aggregation will use for the same groups, and n_eff_i
    computed with the same ICC recipe (icc_mode) as the site-level
    aggregation. Per-site Q is winsorized at the 95th percentile: a few
    pathological sites must not dominate the pooled estimate (tau^2
    inflation is the conservative direction — it only equalizes weights).

    Channels informed by fewer than min_sites contributing sites get
    tau^2 = 0: the estimator is too unstable there and the fixed-effects
    weights are the safer fallback.

    When return_sites=True, additionally returns a per-site tau^2 table
    (DataFrame: site key x channel) obtained by empirical-Bayes partial
    pooling of the per-site DL estimates towards the channel value:

        tau2_raw_s = max(0, (Q_s - df_s) / c_s)
        Var(tau2_raw_s) ~= 2 df_s (1 + tau2 c_s / df_s)^2 / c_s^2
        tau2_eb_s = (tau2_raw_s / v_s + tau2 / s2_tau) / (1/v_s + 1/s2_tau)

    where s2_tau is the across-site variance of the TRUE tau^2, estimated
    by method of moments (variance of tau2_raw minus its mean sampling
    variance). Sites with few subgroups (huge v_s) shrink almost fully to
    the channel tau^2; sites with many subgroups keep their own value —
    so genuinely heterogeneous sites (the heavy tail of the calibration
    plot) get the large tau^2 they need while well-behaved sites are not
    penalized by the batch-wide average. Sites with a single subgroup
    carry no between-group information and are absent from the table:
    the caller falls back to the channel tau^2 for them, which is exactly
    the partial-pooling limit at zero information. If s2_tau ~ 0 in every
    channel (no per-site heterogeneity detected), the site table is None.
    """
    if not channel_cols:
        return (None, None) if return_sites else None

    site_keys = [c for c in (site_keys or []) if c in batch_df.columns]
    psm_cols = [c for c in (psm_cols or []) if c in batch_df.columns]
    if not site_keys or not psm_cols:
        zeros = np.zeros(len(channel_cols), dtype=float)
        return (zeros, None) if return_sites else zeros

    # ICC for the n_eff entering the DL weights. The groups are
    # (site, peptide, charge[, iso]) so that the between-group component
    # reflects subgroup differences within sites — the same estimand the
    # site-level aggregation uses — rather than cross-protein abundance
    # differences. NOTE: this rho still absorbs part of the between-
    # subgroup (charge/peptide) effects that tau^2 models separately;
    # the resulting mild double-deflation of the weights is in the
    # conservative direction and is accepted deliberately.
    if icc_mode == 'sqrt':
        rho = None
    elif icc_mode == 'fixed':
        rho = float(fixed_icc)
    else:
        try:
            rho = _estimate_icc_rough(
                batch_df.groupby(site_keys + psm_cols, sort=False),
                channel_cols)
        except Exception:
            rho = float(fixed_icc)

    if var_within_prior is None:
        var_within_prior = np.ones(len(channel_cols), dtype=float)
    var_within_prior = np.asarray(var_within_prior, dtype=float).ravel()

    sid = batch_df[site_keys].astype(str).agg('\x1f'.join, axis=1)
    gid = batch_df[site_keys + psm_cols].astype(str).agg('\x1f'.join, axis=1)

    tau2 = np.zeros(len(channel_cols), dtype=float)
    site_tau2 = {}          # site key -> per-channel vector (filled below)
    for j, ch in enumerate(channel_cols):
        v = pd.to_numeric(batch_df[ch], errors='coerce')
        v = v.where(v != 0)              # zeros are missing reporters
        tmp = pd.DataFrame({'s': sid.values, 'g': gid.values,
                            'v': v.values}).dropna(subset=['v'])
        if tmp.empty:
            continue

        grp = tmp.groupby('g', sort=False)['v']
        n_g = grp.count().to_numpy(dtype=float)
        m_g = grp.mean().to_numpy(dtype=float)

        # per-group within variance: own estimate for n >= 3 (same robust
        # mixture + MAD bias correction as the site level), batch prior
        # otherwise
        var_g = np.full(len(n_g), np.nan)
        has = n_g >= 3
        if np.any(has):
            keys_h = grp.count()[has].index
            sub = tmp[tmp['g'].isin(keys_h)]
            grp_h = sub.groupby('g', sort=False)['v']
            std2 = grp_h.std(ddof=1).to_numpy(dtype=float) ** 2
            med_g = grp_h.median()
            mad = (sub.assign(absdev=(sub['v'] - sub['g'].map(med_g)).abs())
                      .groupby('g', sort=False)['absdev'].median()
                      .to_numpy(dtype=float))
            n_h = grp_h.count().to_numpy(dtype=float)
            alpha = np.clip((n_h - 3) / 27.0, 0, 1)
            var_h = (alpha * std2
                     + (1 - alpha) * _mad_var_factor(n_h) * (1.4826 * mad) ** 2)
            # grp_h order matches grp order for the subset (sort=False,
            # same key order of first appearance)
            var_g[has] = var_h
        bad = ~np.isfinite(var_g) | (var_g <= 0)
        var_g[bad] = var_within_prior[j] if j < len(var_within_prior) else 1.0

        # effective n for the DL weights (same recipe as the site level)
        if rho is None:
            n_eff = np.sqrt(n_g)
        else:
            rho_j = rho[j] if isinstance(rho, np.ndarray) else rho
            n_eff = n_g / (1.0 + np.maximum(n_g - 1, 0) * rho_j)
        p = n_eff / var_g

        # map each group back to its site and pool Q over sites
        gkeys = tmp.groupby('g', sort=False)['s'].first().to_numpy()
        gdf = pd.DataFrame({'s': gkeys, 'm': m_g, 'p': p})
        gdf['pm'] = gdf['p'] * gdf['m']
        gdf['pmm'] = gdf['pm'] * gdf['m']
        gdf['p2'] = gdf['p'] ** 2
        agg = gdf.groupby('s', sort=False).agg(
            k=('m', 'size'), sp=('p', 'sum'), spm=('pm', 'sum'),
            spmm=('pmm', 'sum'), sp2=('p2', 'sum'))
        agg = agg[agg['k'] >= 2]
        if len(agg) < min_sites:
            if len(agg) > 0:
                logger.debug(f"compute_batch_tau2: channel {ch}: only "
                             f"{len(agg)} multi-group sites (< {min_sites}); "
                             "tau^2 set to 0 for this channel.")
            continue

        # Cochran's Q per site: sum p (m - m_w)^2 = spmm - spm^2 / sp
        c_all = (agg['sp'] - agg['sp2'] / agg['sp']).to_numpy(dtype=float)
        keep = c_all > 0
        if keep.sum() < min_sites:
            continue
        site_ids = agg.index.to_numpy(dtype=object)[keep]
        q_raw = (agg['spmm'] - agg['spm'] ** 2 / agg['sp']).to_numpy(dtype=float)
        q_raw = np.maximum(q_raw, 0.0)[keep]  # guard vs float cancellation
        df_s = (agg['k'] - 1).to_numpy(dtype=float)[keep]
        c_s = c_all[keep]

        # winsorize per-site Q so a few pathological sites cannot dominate
        # the POOLED estimate (the per-site EB below uses the raw Q -
        # the whole point of per-site tau^2 is to cover the heavy tail)
        q_s = np.minimum(q_raw, np.percentile(q_raw, winsor_pct))

        denom = float(np.sum(c_s))
        if denom <= 0:
            continue
        tau2[j] = max(0.0, (float(np.sum(q_s)) - float(np.sum(df_s))) / denom)

        # ---- per-site tau^2 with empirical-Bayes partial pooling ----
        if return_sites and tau2[j] > 0:
            t2_raw = np.maximum(0.0, (q_raw - df_s) / c_s)
            # sampling variance of the per-site DL estimate:
            # Q ~ (1 + tau2 c/df) * chi2_df  =>  Var(Q) = 2 df (1+tau2 c/df)^2
            v_s = (2.0 * df_s * (1.0 + tau2[j] * c_s / df_s) ** 2) / c_s ** 2
            # across-site variance of the TRUE tau^2 (method of moments on
            # the winsorized raw estimates: the extreme raw values are
            # mostly sampling noise of small-df sites)
            cap99 = np.percentile(t2_raw, 99.0)
            var_raw = float(np.var(np.minimum(t2_raw, cap99), ddof=1)) \
                if len(t2_raw) > 1 else 0.0
            s2_tau = max(0.0, var_raw - float(np.mean(v_s)))
            if s2_tau > 0:
                t2_eb = ((t2_raw / v_s + tau2[j] / s2_tau)
                         / (1.0 / v_s + 1.0 / s2_tau))
                t2_eb = np.maximum(t2_eb, 0.0)
                for sid_key, val in zip(site_ids, t2_eb):
                    rec = site_tau2.setdefault(
                        sid_key, np.full(len(channel_cols), np.nan))
                    rec[j] = val

    if not return_sites:
        return tau2
    site_df = None
    if site_tau2:
        site_df = pd.DataFrame.from_dict(site_tau2, orient='index',
                                         columns=channel_cols)
    return tau2, site_df


def _protein_adjustment_site_qc(
        raw: pd.DataFrame,
        corrected: pd.DataFrame,
        site_proteins: pd.Series,
        protein_reference_df: pd.DataFrame,
        protein_var: Optional[pd.DataFrame],
        raw_weights: Optional[pd.DataFrame],
        adjusted_weights: Optional[pd.DataFrame],
        min_samples: int = 8) -> pd.DataFrame:
    """Return per-site reference-quality and protein-coupling diagnostics.

    The inferred protein is exactly ``raw - corrected`` on shared observations.
    No site is excluded: coupling classes and reference-quality labels are QC
    annotations, not statistical filters. Regression is deliberately limited
    to sites with enough paired observations and non-degenerate variation.
    """
    raw = raw.loc[corrected.index, corrected.columns]
    inferred = raw - corrected
    reference_groups = {}
    if protein_reference_df is not None and not protein_reference_df.empty:
        reference_groups = {
            str(protein): block.set_index('sample')
            for protein, block in protein_reference_df.groupby('protein', sort=False)
        }

    records = []
    for site in corrected.index:
        protein = str(site_proteins.loc[site])
        paired = pd.DataFrame({
            'raw': raw.loc[site],
            'corrected': corrected.loc[site],
            'protein': inferred.loc[site],
        }).dropna()
        record = {
            'site': site,
            'protein': protein,
            'n_paired_samples': int(len(paired)),
            'n_lost_pairs': int((raw.loc[site].notna() &
                                 corrected.loc[site].isna()).sum()),
            'qc_eligible': False,
            'qc_class': 'insufficient_pairs',
        }

        ref = reference_groups.get(protein)
        if ref is not None:
            abundance = ref['protein_abundance_log2'].reindex(raw.columns)
            record['reference_coverage_fraction'] = float(abundance.notna().mean())
            peptides = pd.to_numeric(ref['reference_n_peptides'], errors='coerce')
            psms = pd.to_numeric(ref['reference_n_psms'], errors='coerce')
            record.update({
                'reference_n_peptides_median': float(peptides.median()),
                'reference_n_peptides_min': float(peptides.min()),
                'reference_n_peptides_max': float(peptides.max()),
                'reference_n_psms_median': float(psms.median()),
                'reference_single_peptide_fraction': float((peptides <= 1).mean()),
            })
            record['reference_quality'] = (
                'single_peptide' if peptides.median() <= 1 else
                'limited_peptides' if peptides.median() <= 2 else
                'multi_peptide')
        else:
            record['reference_coverage_fraction'] = 0.0
            record['reference_quality'] = 'unavailable'

        if protein_var is not None and protein in protein_var.index:
            prot_var = protein_var.loc[[protein]].reindex(columns=raw.columns)
            with np.errstate(divide='ignore', invalid='ignore'):
                prot_precision = 1.0 / prot_var
            record['reference_precision_median'] = float(
                prot_precision.stack().median())
        if raw_weights is not None and not raw_weights.empty:
            record['raw_weight_median'] = float(
                raw_weights.reindex(index=[site], columns=raw.columns).stack().median())
        if adjusted_weights is not None and not adjusted_weights.empty:
            record['adjusted_weight_median'] = float(
                adjusted_weights.reindex(index=[site], columns=raw.columns).stack().median())
        if raw_weights is not None and adjusted_weights is not None:
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = (adjusted_weights.reindex(index=[site], columns=raw.columns) /
                         raw_weights.reindex(index=[site], columns=raw.columns))
            record['adjusted_raw_weight_ratio_median'] = float(ratio.stack().median())

        if len(paired) < min_samples or min(paired.std(ddof=1).to_numpy()) <= 0:
            records.append(record)
            continue

        raw_fit = stats.linregress(paired['protein'], paired['raw'])
        corrected_fit = stats.linregress(paired['protein'], paired['corrected'])
        raw_var = float(paired['raw'].var(ddof=1))
        corrected_var = float(paired['corrected'].var(ddof=1))
        record.update({
            'qc_eligible': True,
            'raw_pearson_r': float(raw_fit.rvalue),
            'corrected_pearson_r': float(corrected_fit.rvalue),
            'raw_slope': float(raw_fit.slope),
            'corrected_slope': float(corrected_fit.slope),
            'raw_slope_stderr': float(raw_fit.stderr),
            'raw_r2': float(raw_fit.rvalue ** 2),
            'corrected_r2': float(corrected_fit.rvalue ** 2),
            'raw_variance': raw_var,
            'corrected_variance': corrected_var,
            'variance_ratio_corrected_raw': corrected_var / raw_var,
            'raw_abs_r': abs(float(raw_fit.rvalue)),
            'corrected_abs_r': abs(float(corrected_fit.rvalue)),
            'abs_r_improved': bool(abs(corrected_fit.rvalue) < abs(raw_fit.rvalue)),
            'variance_reduced': bool(corrected_var < raw_var),
            'protein_associated_slope': bool(0.75 <= raw_fit.slope <= 1.25),
            'weak_raw_coupling': bool(abs(raw_fit.slope) <= 0.25),
        })
        if 0.75 <= raw_fit.slope <= 1.25:
            record['qc_class'] = 'protein_associated'
        elif abs(raw_fit.slope) <= 0.25:
            record['qc_class'] = 'weak_coupling'
        elif raw_fit.slope < -0.25:
            record['qc_class'] = 'negative_coupling'
        else:
            record['qc_class'] = 'intermediate_coupling'
        records.append(record)
    result = pd.DataFrame(records).set_index('site')
    # Small designs may have no regression-eligible sites. Keep boolean QC
    # columns available for logging and downstream merging.
    for column in ('protein_associated_slope', 'weak_raw_coupling',
                   'abs_r_improved', 'variance_reduced'):
        if column not in result.columns:
            result[column] = False
    return result


def _unadjusted_adjusted_comparison(
        adjusted: pd.DataFrame,
        unadjusted: pd.DataFrame,
        site_qc: pd.DataFrame,
        alpha: float = 0.05) -> pd.DataFrame:
    """Pair raw and adjusted inference without merging their BH families."""
    adj_cols = ['site', 'contrast', 'logFC', 'P.Value', 'adj.P.Val', 'n_obs']
    unadj_cols = adj_cols.copy()
    left = adjusted.reindex(columns=adj_cols).rename(columns={
        'logFC': 'logFC_adjusted', 'P.Value': 'P.Value_adjusted',
        'adj.P.Val': 'adj.P.Val_adjusted', 'n_obs': 'n_obs_adjusted'})
    right = unadjusted.reindex(columns=unadj_cols).rename(columns={
        'logFC': 'logFC_unadjusted', 'P.Value': 'P.Value_unadjusted',
        'adj.P.Val': 'adj.P.Val_unadjusted', 'n_obs': 'n_obs_unadjusted'})
    paired = left.merge(right, on=['site', 'contrast'], how='outer')
    paired['protein_logFC'] = paired['logFC_unadjusted'] - paired['logFC_adjusted']
    paired['delta_logFC_adjusted_minus_unadjusted'] = (
        paired['logFC_adjusted'] - paired['logFC_unadjusted'])
    paired['abs_delta_logFC'] = paired['delta_logFC_adjusted_minus_unadjusted'].abs()
    paired['abs_logFC_unadjusted'] = paired['logFC_unadjusted'].abs()
    paired['abs_logFC_adjusted'] = paired['logFC_adjusted'].abs()
    paired['abs_logFC_ratio_adjusted_unadjusted'] = (
        paired['abs_logFC_adjusted'] / paired['abs_logFC_unadjusted'].replace(0, np.nan))
    paired['abs_logFC_reduced'] = (
        paired['abs_logFC_adjusted'] < paired['abs_logFC_unadjusted'])
    paired['direction_consistent'] = (
        np.sign(paired['logFC_adjusted']) == np.sign(paired['logFC_unadjusted']))
    paired['fc_gate_unadjusted'] = np.nan
    paired['fc_gate_adjusted'] = np.nan
    paired['significant_unadjusted'] = False
    paired['significant_adjusted'] = False

    for contrast, idx in paired.groupby('contrast').groups.items():
        block = paired.loc[idx]
        raw_thr = _mad_fc_threshold(block['logFC_unadjusted'], fallback=1.0)
        adj_thr = _mad_fc_threshold(block['logFC_adjusted'], fallback=1.0)
        paired.loc[idx, 'fc_gate_unadjusted'] = raw_thr
        paired.loc[idx, 'fc_gate_adjusted'] = adj_thr
        paired.loc[idx, 'significant_unadjusted'] = (
            (block['adj.P.Val_unadjusted'] < alpha) &
            (block['abs_logFC_unadjusted'] >= raw_thr)).to_numpy()
        paired.loc[idx, 'significant_adjusted'] = (
            (block['adj.P.Val_adjusted'] < alpha) &
            (block['abs_logFC_adjusted'] >= adj_thr)).to_numpy()

    conditions = [
        paired['significant_unadjusted'] & paired['significant_adjusted'],
        paired['significant_adjusted'],
        paired['significant_unadjusted'],
    ]
    paired['significance_agreement'] = np.select(
        conditions, ['both_significant', 'adjusted_only', 'unadjusted_only'],
        default='neither_significant')
    if site_qc is not None and not site_qc.empty:
        paired = paired.merge(site_qc.reset_index(), on='site', how='left')
    return paired


def statistics(df: pd.DataFrame,
               min_group_for_stats: int = 1,
               min_batches: int = 1,
               method: str = 'site_robust',
               type_experiment: str = 'whole proteome',
               skip_eb: bool = False,
               min_sites_eb: int = 30,
               min_samples_per_group: Optional[int] = None,
               icc_mode: str = 'estimate',
               fixed_icc: float = 0.30,
               huber_c: float = 1.345,
               huber_iters: int = 3,
               var_floor_pct: float = 10.0,
               tau2_mode: str = 'site',
               eb_d0_floor: float = 2.0,
               eb_d0_ceil: float = 200.0,
               run_permutation: bool = False,
               n_perm: int = 1000,
               perm_alpha: float = 0.05,
               perm_logfc_thresh: float = 1.0,
               perm_fc_gate: str = "mad",
               perm_mad_multiplier: float = 3.0,
               perm_exact_threshold: int = 5000,
               perm_seed: Optional[int] = None,
               perm_calib_perms: int = 20,
               run_spikein: bool = False,
               spike_effects: Tuple[float, ...] = (0.5, 0.75, 1.0, 1.5, 2.0),
               spike_fraction: float = 0.05,
               spike_reps: int = 3,
               spike_fc_thresh_frac: float = 0.5,
               norm_min_fraction_valid: float = 0.5,
               norm_target: str = 'auto',
               return_protein_reference: bool = False,
               primary_checkpoint=None,
               return_unadjusted_comparison: bool = False,
               comparison_checkpoint=None,
               min_protein_reference_peptides: int = 1,
               diff_alpha: float = 0.05,
               diff_fc_gate: str = "mad",
               diff_mad_multiplier: float = 3.0,
               diff_logfc_thresh: float = 1.0):
    """
    Main statistics pipeline.

    By default, returns the backward-compatible 11-tuple:
        (final_df, expr_all, expr_corrected, df_site, weights_df, design,
         noagg, perm_df, perm_pvals_df, spikein_df, final_unadj_df)

    With ``return_protein_reference=True``, a 12th element contains the
    protein-abundance value and reference peptide/PSM evidence per sample.
    No additional aggregation is performed for this audit table.

    final_df holds protein-adjusted sites; final_unadj_df holds sites whose
    protein had no reference PSMs or whose median reference peptide count is
    below ``min_protein_reference_peptides``. They are tested WITHOUT protein
    adjustment in separate limma runs (separate BH families) and must not
    be merged with final_df for hit calling. The default threshold of one
    preserves the original adjustment behavior.

    Contrasts are built dynamically from all TMT_group* columns
    (works for 2, 3 or more groups).

    Aggregation / EB hyperparameters are forwarded to
    bayesian_site_aggregation() and run_limma_py(). After each model fit,
    ``add_differential_calls`` exports ``is_diff`` using ``diff_alpha`` and
    either a fixed ``diff_logfc_thresh`` gate or a per-contrast, per-family
    ``diff_mad_multiplier * MAD(logFC)`` gate. The applied gate is retained in
    ``diff_logfc_threshold``. These observed-data hit-calling settings are
    independent of the optional permutation-validation settings below.

    If run_permutation=True, each contrast is additionally validated by
    batch-stratified label permutation (permutation_limma); the per-contrast
    summaries are returned in perm_df. The FC gate of the validation matches
    the primary analysis when perm_fc_gate="mad" (adaptive
    perm_mad_multiplier * MAD(logFC), recomputed on every permuted dataset);
    perm_logfc_thresh then serves only as a fallback for degenerate logFC
    distributions and as the fixed gate when perm_fc_gate="fixed". When perm_calib_perms > 0 the raw
    per-site p-values of that many permuted datasets are collected for the
    null-calibration check (perm_pvals_df), and with run_spikein=True a
    spike-in sensitivity experiment is performed (spikein_df). The spike-in
    FC gate is adaptive per effect size: recovery requires
    |logFC| >= min(perm_logfc_thresh, spike_fc_thresh_frac * effect_size),
    and both the FC-gated (tpr) and the p-value-only (tpr_pval) recovery
    rates are reported, so filter-limited and power-limited detection are
    never confounded.

    When permutation validation is enabled, ``primary_checkpoint`` may be a
    callable accepting ``(final_df, final_unadj_df)``. It is called before each
    contrast's validation with all primary contrasts accumulated so far. This
    lets the caller persist completed differential statistics without waiting
    for the expensive optional validation. The callback does not alter any
    values or the returned tuple.

    With ``return_unadjusted_comparison=True``, three additional elements are
    returned: full unadjusted inference for sites WITH a protein reference,
    the paired raw/adjusted QC table, and the original unadjusted weight
    matrix. QC classes never exclude sites or split BH families.
    """
    method = normalize_calculation_method(method)
    try:
        min_protein_reference_peptides = int(min_protein_reference_peptides)
    except (TypeError, ValueError) as exc:
        raise ValueError("min_protein_reference_peptides must be an integer >= 1") from exc
    if min_protein_reference_peptides < 1:
        raise ValueError("min_protein_reference_peptides must be an integer >= 1")
    EMPTY_RES = (pd.DataFrame(),) * (
        (12 if return_protein_reference else 11) +
        (3 if return_unadjusted_comparison else 0))

    # min_group_for_stats gates the number of PSMs per site (PSM-level
    # evidence); min_samples_per_group gates the number of SAMPLES per
    # contrast group (biological evidence). They are different entities —
    # the latter defaults to the former only when not set explicitly.
    if min_samples_per_group is None:
        min_samples_per_group = min_group_for_stats

    if df is None or df.empty:
        logger.warning("Input DataFrame is empty. Skipping statistics.")
        return EMPTY_RES

    # --- dynamic group columns and pairwise contrasts ---
    group_cols = sorted(
        [c for c in df.columns if re.fullmatch(r'TMT_group\d+', str(c))],
        key=lambda s: int(str(s).replace('TMT_group', ''))
    )
    if len(group_cols) < 2:
        logger.error("Need at least two TMT_group* columns to build contrasts.")
        return EMPTY_RES
    pairwise = list(itertools.combinations(group_cols, 2))

    # batch -> groups mapping (elements normalized to lists of stripped strings)
    df['batch'] = df['batch'].astype(int)
    batch_groups = df.drop_duplicates("batch").set_index("batch")[group_cols]
    batch_groups = batch_groups.apply(lambda col: col.map(
        lambda xs: [str(x).strip() for x in (xs if isinstance(xs, list) else [xs])]
    ))

    channel_cols = [c for c in df.columns if c.endswith('_norm')]
    if not channel_cols:
        logger.error("No *_norm channel columns found.")
        return EMPTY_RES

    # Sage-style ordinal channels (tmt_1..tmt_N): the grouping file may use
    # reporter mass labels ('126', '127N', ...); translate them to ordinals,
    # otherwise no sample name matches the group tokens and every contrast is
    # skipped with zero samples. MSFragger label channels (intensity_126, ...)
    # match the tokens directly and are left untouched.
    chan_tokens = [str(c).split('_')[1] for c in channel_cols if '_' in str(c)]
    label_to_ord = tmt_label_ordinal_map(chan_tokens)
    if label_to_ord:
        batch_groups = batch_groups.apply(lambda col: col.map(
            lambda xs: [label_to_ord.get(normalize_tmt_token(x),
                                         normalize_tmt_token(x)) for x in xs]))

    # drop rows with all channel columns NA
    df = df[~df[channel_cols].isna().all(axis=1)].copy()

    # Rename to canonical names; if the target name is already taken, the
    # source column (modified_peptide_x/spectrum_y/id_prot) wins, otherwise
    # we would get duplicated names and a "Grouper not 1-dimensional" error.
    for src, dst in {'id_prot': 'protein', 'spectrum_y': 'scannr',
                     'modified_peptide_x': 'peptide'}.items():
        if src in df.columns:
            if dst in df.columns and dst != src:
                df = df.drop(columns=[dst])
            df = df.rename(columns={src: dst})

    if {'protein', 'position_in_protein', 'scannr', 'peptide'}.issubset(df.columns):
        dedup_subset = ['protein', 'position_in_protein', 'scannr', 'peptide']
        # Sage scan numbers restart per file/batch; without file_name/batch the
        # deduplication below would discard legitimate PSMs from other plexes.
        dedup_subset += [c for c in ['file_name', 'batch'] if c in df.columns]
        df = df.drop_duplicates(subset=dedup_subset)
    else:
        # Full-frame fallback: the sample-annotation columns (TMT_group*,
        # mix_channels) are Python lists and cannot be hashed by a plain
        # drop_duplicates() ("TypeError: unhashable type: 'list'").
        df = drop_duplicates_list_safe(df)

    def batch_prior(sub: pd.DataFrame) -> dict:
        # Estimate all batches together: a batch without >=3-PSM groups must
        # borrow within-group variance from other batches, never substitute a
        # channel-specific total variance that would distort its WLS scale.
        prior, prior_qc = compute_experiment_global_priors(
            sub, channel_cols=channel_cols, return_qc=True)
        prior = {int(b): v for b, v in prior.items()}
        if not prior_qc.empty:
            provenance = (prior_qc.groupby('provenance').size()
                          .sort_values(ascending=False).to_dict())
            logger.info(f"Variance-prior QC provenance (batch x channel): {provenance}")
            for b, rows in prior_qc.groupby('batch', sort=True):
                vals = rows['prior_variance'].to_numpy(dtype=float)
                logger.info(
                    f"Variance-prior QC batch {int(b)}: min={vals.min():.6g}, "
                    f"median={np.median(vals):.6g}, max={vals.max():.6g}")
            unreliable = prior_qc[prior_qc['provenance'] == 'unavailable_common']
            if not unreliable.empty:
                logger.warning(
                    f"Variance-prior QC: {len(unreliable)} batch/channel priors "
                    "use the common low-reliability fallback; inspect PSM "
                    "replication before interpreting WLS results.")
        return prior

    def batch_tau2(sub: pd.DataFrame, site_keys: list, psm_cols: list,
                   prior: dict) -> dict:
        """
        Per-batch between-group variance component tau^2 (see
        compute_batch_tau2). Empty dict when tau2_mode='off', which makes
        bayesian_site_aggregation use the former fixed-effects weights.
        tau2_mode='estimate'  -> {batch: channel vector};
        tau2_mode='site'      -> {batch: (channel vector, per-site EB table)}.
        """
        if tau2_mode not in ('estimate', 'site'):
            return {}
        per_site = (tau2_mode == 'site')
        out = {}
        for b in sub['batch'].unique():
            res = compute_batch_tau2(
                sub[sub['batch'] == b], site_keys=site_keys, psm_cols=psm_cols,
                channel_cols=channel_cols,
                var_within_prior=prior.get(int(b)),
                icc_mode=icc_mode, fixed_icc=fixed_icc,
                return_sites=per_site)
            out[int(b)] = res
        return out

    # outputs initialized so every return path is well-defined
    df_site = pd.DataFrame()
    expr = pd.DataFrame()
    weights_df = pd.DataFrame()
    global_prior = {}
    psm_stats = pd.DataFrame(columns=["site", "n_psm", "n_batches"])
    protein_abundance = None
    protein_reference_df = pd.DataFrame()
    protein_var = None
    design = pd.DataFrame()
    noagg = pd.DataFrame()

    # ==================================================================
    if method == 'site_robust':
        if type_experiment == 'phospho enrichment':
            psm_stats = (df.groupby(["protein", "position_in_protein"])
                         .agg(n_psm=("scannr", "count"), n_batches=("batch", pd.Series.nunique))
                         .reset_index())
            psm_stats["site"] = psm_stats["protein"].astype(str) + "_" + _pos_to_str(psm_stats["position_in_protein"])
            merge_cols = ['protein', 'position_in_protein']
            psm_stats = _attach_mod_aa(psm_stats, df, merge_cols)
        else:
            psm_stats = (df.groupby(['Modification', "protein", "position_in_protein"])
                         .agg(n_psm=("scannr", "count"), n_batches=("batch", pd.Series.nunique))
                         .reset_index())
            psm_stats["site"] = (psm_stats["Modification"].astype(str) + "_" +
                                 psm_stats["protein"].astype(str) + "_" +
                                 _pos_to_str(psm_stats["position_in_protein"]))
            merge_cols = ['protein', 'position_in_protein', 'Modification']
            psm_stats = _attach_mod_aa(psm_stats, df, merge_cols)

        df = df.merge(psm_stats[["n_psm", "n_batches"] + merge_cols].drop_duplicates(),
                      on=merge_cols, how="left")
        # The n_psm/n_batches thresholds apply to MODIFIED rows only:
        # reference rows must survive so that protein-abundance correction
        # remains possible in the whole-proteome branch (same rule as in
        # the median branch below).
        if 'Modification' in df.columns:
            keep = (df['Modification'] == 'reference') | (
                (df["n_batches"] >= min_batches) & (df["n_psm"] >= min_group_for_stats))
        else:
            keep = (df["n_batches"] >= min_batches) & (df["n_psm"] >= min_group_for_stats)
        df = df[keep]
        if df.empty:
            logger.warning("No rows left after n_psm/n_batches filtering.")
            return EMPTY_RES

        if type_experiment == 'phospho enrichment':
            global_prior = batch_prior(df)
            tau2_prior = batch_tau2(df, ['protein', 'position_in_protein'],
                                    ['peptide', 'charge', 'isotope_error'],
                                    global_prior)
            df_site = (df.groupby(["protein", "position_in_protein", "batch"])
                       .apply(lambda g: bayesian_site_aggregation(
                           g, global_prior, method=method, type_experiment=type_experiment,
                           channel_cols=channel_cols, icc_mode=icc_mode,
                           fixed_icc=fixed_icc, huber_c=huber_c,
                           huber_iters=huber_iters, var_floor_pct=var_floor_pct,
                           tau2_batch=tau2_prior))
                       .reset_index())
            long_df = df_site.melt(id_vars=["protein", "position_in_protein", "batch"],
                                   var_name="channel", value_name="value")
            long_df["site"] = long_df["protein"].astype(str) + "_" + _pos_to_str(long_df["position_in_protein"])
            long_df["sample"] = (long_df["channel"].str.split("_").str[1] + "_" +
                                 long_df["batch"].astype(int).astype(str))
            stoich_df_long = long_df[~long_df['channel'].str.endswith(('_var', '_prec'))]
            prec_long = long_df[long_df['channel'].str.endswith('_prec')]

            expr = stoich_df_long.pivot_table(index="site", columns="sample",
                                              values="value", aggfunc="mean")
            weights_df = prec_long.pivot_table(index="site", columns="sample",
                                               values="value", aggfunc="mean").reindex(columns=expr.columns)

        else:  # whole proteome
            # ---- modified PSMs -> site level ----
            mod_df = df[df['Modification'] != 'reference'].copy()
            if mod_df.empty:
                logger.warning("No modified PSMs after filtering.")
                return EMPTY_RES
            global_prior = batch_prior(mod_df)
            tau2_prior = batch_tau2(mod_df,
                                    ['Modification', 'protein', 'position_in_protein'],
                                    ['peptide', 'charge'], global_prior)

            df_site = (mod_df.groupby(['Modification', "protein", "position_in_protein", "batch"])
                       .apply(lambda g: bayesian_site_aggregation(
                           g, global_prior, method=method, type_experiment=type_experiment,
                           channel_cols=channel_cols, icc_mode=icc_mode,
                           fixed_icc=fixed_icc, huber_c=huber_c,
                           huber_iters=huber_iters, var_floor_pct=var_floor_pct,
                           tau2_batch=tau2_prior))
                       .reset_index())

            long_df = df_site.melt(id_vars=['Modification', "protein", "position_in_protein", "batch"],
                                   var_name="channel", value_name="value")
            long_df["site"] = (long_df["Modification"].astype(str) + "_" +
                               long_df["protein"].astype(str) + "_" +
                               _pos_to_str(long_df["position_in_protein"]))
            long_df["sample"] = (long_df["channel"].str.split("_").str[1] + "_" +
                                 long_df["batch"].astype(int).astype(str))

            stoich_df_long = long_df[~long_df['channel'].str.endswith(('_var', '_prec'))]
            prec_long = long_df[long_df['channel'].str.endswith('_prec')]

            expr = stoich_df_long.pivot_table(index='site', columns='sample',
                                              values='value', aggfunc='first')
            weights_df = prec_long.pivot_table(index='site', columns='sample',
                                               values='value', aggfunc='first').reindex(columns=expr.columns)

            # ---- reference PSMs -> protein abundance ----
            unmod_df = df[df['Modification'] == 'reference'].copy()
            if not unmod_df.empty:
                global_prior_un = batch_prior(unmod_df)
                tau2_prior_un = batch_tau2(unmod_df, ['protein'],
                                           ['peptide', 'charge'], global_prior_un)
                df_site_un = (unmod_df.groupby(["batch", 'protein'])
                              .apply(lambda g: bayesian_site_aggregation(
                                  g, global_prior_un, method='protein',
                                  type_experiment=type_experiment,
                                  channel_cols=channel_cols, icc_mode=icc_mode,
                           fixed_icc=fixed_icc, huber_c=huber_c,
                           huber_iters=huber_iters, var_floor_pct=var_floor_pct,
                           tau2_batch=tau2_prior_un))
                              .reset_index())

                long_un = df_site_un.melt(id_vars=["protein", "batch"],
                                          var_name="channel", value_name="value")
                long_un["sample"] = (long_un["channel"].str.split("_").str[1] + "_" +
                                     long_un["batch"].astype(int).astype(str))
                protein_reference_df = _protein_reference_export(unmod_df, long_un)
                protein_abundance_long = long_un[~long_un['channel'].str.endswith(('_var', '_prec'))]
                protein_abundance = protein_abundance_long.pivot(index='protein',
                                                                 columns='sample',
                                                                 values='value')
                # per-channel aggregation variance of the protein estimate
                # (needed for the variance of the corrected site values)
                protein_var_long = long_un[long_un['channel'].str.endswith('_var')]
                protein_var = protein_var_long.pivot(index='protein',
                                                     columns='sample',
                                                     values='value')
            else:
                logger.warning("No reference PSMs: protein-abundance correction disabled.")

    # ==================================================================
    elif method in ('peptide_robust', 'peptide_median', 'peptide_sum'):
        if type_experiment == 'phospho enrichment':
            df = df.drop_duplicates(subset=["peptide", 'isotope_error', 'charge',
                                            'file_name', 'scannr']).reset_index(drop=True)
            psm_stats = (df.groupby(["peptide", 'protein'])
                         .agg(n_psm=("scannr", "count"), n_batches=("batch", pd.Series.nunique))
                         .reset_index())
            psm_stats['site'] = psm_stats["protein"].astype(str) + "_" + psm_stats["peptide"].astype(str)
            psm_stats = _attach_mod_aa(psm_stats, df, ["peptide", 'protein'])
            # 'site' must be merged back into df: the final-result assembly
            # below annotates the site table from df by this key.
            df = df.merge(psm_stats[["n_psm", "n_batches", "peptide", "protein", "site"]],
                          on=["peptide", "protein"], how="left")
        else:
            df = df.drop_duplicates(subset=['peptide', 'charge', 'protein',
                                            'scannr', 'file_name']).reset_index(drop=True)
            psm_stats = (df[df['Modification'] != 'reference']
                         .groupby(["peptide", 'protein'])
                         .agg(n_psm=("scannr", "count"), n_batches=("batch", pd.Series.nunique))
                         .reset_index())
            psm_stats['site'] = psm_stats["protein"].astype(str) + "_" + psm_stats["peptide"].astype(str)
            psm_stats = _attach_mod_aa(psm_stats, df, ["peptide", 'protein'])
            df = df.merge(psm_stats[["n_psm", "n_batches", "peptide", 'protein', 'site']],
                          on=["peptide", 'protein'], how="left")

        # The n_psm/n_batches thresholds apply to modified (peptide-level)
        # rows only: reference rows must survive so that protein-abundance
        # correction remains possible in the whole-proteome branch. Their
        # n_psm/n_batches are NaN because psm_stats was computed from the
        # modified subset.
        keep = (df['Modification'] == 'reference') | (
            (df["n_batches"] >= min_batches) & (df["n_psm"] >= min_group_for_stats))
        df = df[keep]
        if df.empty:
            logger.warning("No rows left after n_psm/n_batches filtering.")
            return EMPTY_RES

        if type_experiment == 'phospho enrichment':
            if method == 'peptide_median':
                # unweighted reference: plain per-(batch, protein, peptide)
                # median of PSM intensities; no _var/_prec columns, so the
                # weights matrix stays empty and the model runs OLS
                df_site = (df.groupby(["batch", "protein", "peptide"])[channel_cols]
                             .median().reset_index())
            elif method == 'peptide_sum':
                # unweighted sum of RAW PSM intensities per channel with the
                # TMT normalization applied AFTER summation (Proteome
                # Discoverer-style peptide-group abundance); like
                # median_plain, no _var/_prec columns -> OLS downstream
                df_site = _sum_aggregate_sites(
                    df, ["batch", "protein", "peptide"], channel_cols,
                    type_experiment,
                    norm_min_fraction_valid=norm_min_fraction_valid,
                    norm_target=norm_target)
            else:
                global_prior = batch_prior(df)
                tau2_prior = batch_tau2(df, ['protein', 'peptide'],
                                        ['charge', 'isotope_error'], global_prior)
                df_site = (df.groupby(["batch", "protein", "peptide"])
                           .apply(lambda g: bayesian_site_aggregation(
                               g, global_prior, method=method, type_experiment=type_experiment,
                               channel_cols=channel_cols, icc_mode=icc_mode,
                               fixed_icc=fixed_icc, huber_c=huber_c,
                               huber_iters=huber_iters, var_floor_pct=var_floor_pct,
                               tau2_batch=tau2_prior))
                           .reset_index())

            long_df = df_site.melt(id_vars=["protein", "batch", 'peptide'],
                                   var_name="channel", value_name="value")
            long_df["site"] = long_df["protein"].astype(str) + "_" + long_df["peptide"].astype(str)
            long_df["sample"] = (long_df["channel"].str.split("_").str[1] + "_" +
                                 long_df["batch"].astype(int).astype(str))
            stoich_df_long = long_df[~long_df['channel'].str.endswith(('_var', '_prec'))]
            prec_long = long_df[long_df['channel'].str.endswith('_prec')]

            expr = stoich_df_long.pivot_table(index='site', columns='sample',
                                              values='value', aggfunc='first')
            weights_df = prec_long.pivot_table(index='site', columns='sample',
                                               values='value', aggfunc='first').reindex(columns=expr.columns)

        else:  # whole proteome
            mod_df = df[df['Modification'] != 'reference'].copy()
            if mod_df.empty:
                logger.warning("No modified PSMs after filtering.")
                return EMPTY_RES

            if method == 'peptide_median':
                df_site = (mod_df.groupby(["batch", "peptide", 'protein'])[channel_cols]
                             .median().reset_index())
            elif method == 'peptide_sum':
                df_site = _sum_aggregate_sites(
                    mod_df, ["batch", "peptide", 'protein'], channel_cols,
                    type_experiment,
                    norm_min_fraction_valid=norm_min_fraction_valid,
                    norm_target=norm_target)
            else:
                global_prior = batch_prior(mod_df)
                tau2_prior = batch_tau2(mod_df, ['protein', 'peptide'],
                                        ['charge'], global_prior)
                df_site = (mod_df.groupby(["batch", "peptide", 'protein'])
                           .apply(lambda g: bayesian_site_aggregation(
                               g, global_prior, method=method, type_experiment=type_experiment,
                               channel_cols=channel_cols, icc_mode=icc_mode,
                               fixed_icc=fixed_icc, huber_c=huber_c,
                               huber_iters=huber_iters, var_floor_pct=var_floor_pct,
                               tau2_batch=tau2_prior))
                           .reset_index())

            long_df = df_site.melt(id_vars=["protein", "batch", 'peptide'],
                                   var_name="channel", value_name="value")
            long_df["site"] = long_df["protein"].astype(str) + "_" + long_df["peptide"].astype(str)
            long_df["sample"] = (long_df["channel"].str.split("_").str[1] + "_" +
                                 long_df["batch"].astype(int).astype(str))
            stoich_df_long = long_df[~long_df['channel'].str.endswith(('_var', '_prec'))]
            prec_long = long_df[long_df['channel'].str.endswith('_prec')]

            expr = stoich_df_long.pivot_table(index='site', columns='sample',
                                              values='value', aggfunc='first')
            weights_df = prec_long.pivot_table(index='site', columns='sample',
                                               values='value', aggfunc='first').reindex(columns=expr.columns)

            # ---- reference PSMs -> protein abundance ----
            unmod_df = df[df['Modification'] == 'reference'].copy()
            if not unmod_df.empty:
                if method == 'peptide_median':
                    df_site_un = (unmod_df.groupby(["batch", 'protein'])[channel_cols]
                                  .median().reset_index())
                elif method == 'peptide_sum':
                    df_site_un = _sum_aggregate_sites(
                        unmod_df, ["batch", 'protein'], channel_cols,
                        type_experiment,
                        norm_min_fraction_valid=norm_min_fraction_valid,
                            norm_target=norm_target)
                else:
                    global_prior_un = batch_prior(unmod_df)
                    # method='protein' groups reference PSMs by
                    # (peptide, charge) — tau^2 must use the same groups
                    tau2_prior_un = batch_tau2(unmod_df, ['protein'],
                                               ['peptide', 'charge'], global_prior_un)
                    df_site_un = (unmod_df.groupby(["batch", 'protein'])
                                  .apply(lambda g: bayesian_site_aggregation(
                                      g, global_prior_un, method='protein',
                                      type_experiment=type_experiment,
                                      channel_cols=channel_cols, icc_mode=icc_mode,
                               fixed_icc=fixed_icc, huber_c=huber_c,
                               huber_iters=huber_iters, var_floor_pct=var_floor_pct,
                               tau2_batch=tau2_prior_un))
                                  .reset_index())
                long_un = df_site_un.melt(id_vars=["protein", "batch"],
                                          var_name="channel", value_name="value")
                long_un["sample"] = (long_un["channel"].str.split("_").str[1] + "_" +
                                     long_un["batch"].astype(int).astype(str))
                protein_reference_df = _protein_reference_export(unmod_df, long_un)
                protein_abundance_long = long_un[~long_un['channel'].str.endswith(('_var', '_prec'))]
                protein_abundance = protein_abundance_long.pivot(index='protein',
                                                                 columns='sample',
                                                                 values='value')
                # per-channel aggregation variance of the protein estimate
                protein_var_long = long_un[long_un['channel'].str.endswith('_var')]
                protein_var = protein_var_long.pivot(index='protein',
                                                     columns='sample',
                                                     values='value')
            else:
                logger.warning("No reference PSMs: protein-abundance correction disabled.")

    else:
        raise ValueError("Not valid method")

    # ==================================================================
    # site x sample matrices, protein-abundance correction
    # ==================================================================
    if expr.empty:
        logger.warning("Expression matrix is empty after aggregation.")
        return EMPTY_RES

    expr = expr.merge(psm_stats.set_index("site")[["n_psm", "n_batches"]],
                      left_index=True, right_index=True, how="left")
    expr_all = expr.copy()
    expr_data = expr.drop(columns=["n_psm", "n_batches"])
    # Preserve raw weights before protein-reference variance propagation.
    # These are required for the independent unadjusted analysis.
    weights_unadjusted_df = weights_df.copy()
    expr_reference_unadjusted = pd.DataFrame()
    site_adjustment_qc = pd.DataFrame()

    # Sites WITHOUT a protein reference are NOT dropped: they are tested
    # separately, without protein adjustment (MSstatsPTM-style fallback).
    # They must never mix with the adjusted sites: the estimands differ
    # (log-FC of the site/protein ratio vs log-FC of the raw site signal),
    # so they go through separate limma runs with separate BH families and
    # end up in a separate result table.
    expr_unadjusted = pd.DataFrame()
    correction_applied = type_experiment == 'whole proteome' and protein_abundance is not None
    if correction_applied:
        # Use the protein accession already stored in psm_stats instead of
        # reconstructing it by splitting the display key.  The old left-side
        # split broke labels containing '_' (HN2_mustard) and falsely
        # classified their sites as having no protein reference.  Metadata
        # lookup is unambiguous even if BOTH label and accession contain '_'.
        site_protein_map = (psm_stats[['site', 'protein']]
                            .drop_duplicates('site').set_index('site')['protein'])
        site_proteins = site_protein_map.reindex(expr_data.index)
        if site_proteins.isna().any():
            # Defensive fallback for legacy/custom psm_stats tables.  Normal
            # pipeline output always takes the metadata path above.
            fallback = expr_data.index.to_series().map(
                lambda s: (s.rsplit('_', 2)[-2]
                           if method == 'site_robust' and
                           type_experiment != 'phospho enrichment'
                           else s.rsplit('_', 1)[0]))
            site_proteins = site_proteins.fillna(fallback)
        available_refs = set(protein_abundance.index.astype(str))
        has_any_ref = site_proteins.astype('string').isin(available_refs).fillna(False).to_numpy()

        # A reference must also have enough distinct peptide evidence. The
        # threshold uses the same per-protein median as reference_quality in
        # the paired QC table. Sites below it retain their raw values/weights
        # and join the separate no-reference estimand instead of being dropped.
        eligible_refs = available_refs
        if min_protein_reference_peptides > 1:
            if protein_reference_df.empty:
                eligible_refs = set()
            else:
                ref_counts = pd.to_numeric(
                    protein_reference_df['reference_n_peptides'], errors='coerce')
                peptide_medians = ref_counts.groupby(
                    protein_reference_df['protein'].astype(str)).median()
                eligible_refs = set(peptide_medians.loc[
                    peptide_medians >= min_protein_reference_peptides].index)

        has_ref = site_proteins.astype('string').isin(eligible_refs).fillna(False).to_numpy()
        insufficient_ref = has_any_ref & ~has_ref
        expr_unadjusted = expr_data[~has_ref].copy()

        missing_ref = ~has_any_ref
        if missing_ref.any():
            missing_proteins = sorted(site_proteins[missing_ref].dropna().unique())
            logger.info(f"{int(missing_ref.sum())} sites have no protein reference and will be "
                        f"tested WITHOUT protein adjustment (separate result table). "
                        f"Proteins without references: {len(missing_proteins)}.")
        if insufficient_ref.any():
            insufficient_proteins = site_proteins[insufficient_ref].dropna().unique()
            logger.info(
                f"{int(insufficient_ref.sum())} sites have median reference peptide support "
                f"below min_protein_reference_peptides="
                f"{min_protein_reference_peptides} and will be tested WITHOUT protein "
                f"adjustment (separate result table). Proteins below the threshold: "
                f"{len(insufficient_proteins)}.")

        expr_data = expr_data[has_ref]
        site_proteins = site_proteins[has_ref]
        # Same raw sites as in the adjusted analysis, retained for a separate
        # unadjusted model and paired raw/adjusted QC.
        expr_reference_unadjusted = expr_data.copy()

        expr_corrected = expr_data.copy()
        # protein_abundance may lack a sample column (e.g. a plex where no
        # reference PSM survived): a plain .loc[prot, columns] would raise
        # KeyError. reindex first — NaN then propagates into the corrected
        # values and is filtered by the lm_sitewise masks, exactly as the
        # existing var_prot reindex below already does.
        prot_abund = protein_abundance.reindex(columns=expr_data.columns)
        for site in expr_corrected.index:
            prot = site_proteins.loc[site]
            expr_corrected.loc[site] = expr_data.loc[site] - prot_abund.loc[prot]

        # The corrected value is a DIFFERENCE (site - protein), so its variance
        # is the sum of the two aggregation variances. Propagate this into the
        # WLS weights: prec_corr = 1 / (var_site + var_protein). Without this
        # step the standard errors after protein correction are too optimistic.
        if protein_var is not None and not weights_df.empty:
            site_prots = expr_corrected.index.to_series().map(site_proteins)
            var_prot = protein_var.reindex(index=site_prots.to_numpy(),
                                           columns=expr_corrected.columns)
            var_prot.index = expr_corrected.index
            with np.errstate(divide='ignore', invalid='ignore'):
                var_site = 1.0 / weights_df.reindex(index=expr_corrected.index,
                                                    columns=expr_corrected.columns)
                var_corr = var_site + var_prot
                weights_corr = 1.0 / var_corr
            weights_df.loc[expr_corrected.index, expr_corrected.columns] = \
                weights_corr.to_numpy(dtype=float)
    else:
        # phospho enrichment: no protein correction by design
        expr_corrected = expr_data.copy()

    if (return_unadjusted_comparison and correction_applied and
            not expr_reference_unadjusted.empty):
        site_adjustment_qc = _protein_adjustment_site_qc(
            expr_reference_unadjusted, expr_corrected, site_proteins,
            protein_reference_df, protein_var,
            weights_unadjusted_df, weights_df)
        n_associated = int(site_adjustment_qc['protein_associated_slope'].sum())
        n_weak = int(site_adjustment_qc['weak_raw_coupling'].sum())
        logger.info(
            f"Protein-adjustment QC: {len(site_adjustment_qc)} sites with a "
            f"reference; {n_associated} protein-associated, {n_weak} "
            "weak-coupling. Classes are diagnostic and do not exclude sites "
            "or split BH families.")

    # Diagnostics only: this call logs/summarizes the final WLS matrices but
    # never clips weights, changes priors, or excludes sites.
    summarize_weight_prior_qc(weights_df, global_prior)

    # build sample annotation
    sample_df = expr_corrected.columns.to_series().str.rsplit("_", n=1, expand=True).dropna()
    sample_df.columns = ["s", "batch"]
    sample_df["batch"] = sample_df["batch"].astype(int)
    sample_df.index = expr_corrected.columns

    # noagg (diagnostic matrix without aggregation)
    try:
        noagg = build_expression_noagg(df, method=method,
                                       type_experiment=type_experiment,
                                       channel_cols=channel_cols,
                                       norm_min_fraction_valid=norm_min_fraction_valid,
                                                          norm_target=norm_target)
        if not noagg.empty:
            noagg = noagg.reindex(index=expr_data.index.union(expr_unadjusted.index))
    except Exception as e:
        logger.warning(f"build_expression_noagg failed: {e}")
        noagg = pd.DataFrame()

    # ==================================================================
    # pairwise contrasts
    # ==================================================================
    final_df_list = []
    final_unadj_list = []
    final_unadjusted_with_ref_list = []
    perm_records = []
    perm_pval_frames = []
    spike_frames = []

    def assemble_result_table(frame_list):
        """Attach evidence and position annotations to one result family."""
        result = (pd.concat(frame_list, ignore_index=True)
                  if frame_list else pd.DataFrame())
        if result.empty:
            return result

        # Amino-acid label of the modification as a separate result column
        # (type-level analysis: it is not part of the site key).
        psm_out_cols = ["site", "n_psm", "n_batches"] + (
            ["mod_AA"] if "mod_AA" in psm_stats.columns else [])
        result = result.merge(psm_stats[psm_out_cols], on="site", how="left")
        if (method in ('peptide_robust', 'peptide_median', 'peptide_sum')
                and type_experiment == 'phospho enrichment'):
            # One annotation row per peptide-level site. Charge and
            # isotope_error are PSM-level technical variants used only
            # during aggregation; exporting one representative variant
            # alongside peptide-level statistics is misleading.
            annot_cols = [c for c in ["site", "peptide", "peptide_clean"]
                          if c in df.columns]
            annot = df[annot_cols].drop_duplicates("site")
            result = result.merge(annot, on='site', how="left")

        # Median-family statistics are peptide-level, so position_in_protein
        # is not part of their expression-matrix key. Add every covered
        # position rather than choosing an arbitrary representative.
        if method in ('peptide_robust', 'peptide_median', 'peptide_sum'):
            position_annot = _median_site_position_annotation(df)
            if not position_annot.empty:
                result = result.merge(position_annot, on='site', how='left')
        return result

    def assemble_primary_results():
        """Build the primary result tables without running any validation."""
        return (assemble_result_table(final_df_list),
                assemble_result_table(final_unadj_list))

    def assemble_comparison_results():
        """Build independent unadjusted inference and paired QC."""
        unadjusted_with_ref = assemble_result_table(final_unadjusted_with_ref_list)
        if unadjusted_with_ref.empty:
            return unadjusted_with_ref, pd.DataFrame()
        adjusted, _ = assemble_primary_results()
        comparison = _unadjusted_adjusted_comparison(
            adjusted, unadjusted_with_ref, site_adjustment_qc,
            alpha=perm_alpha)
        return unadjusted_with_ref, comparison

    for gA, gB in pairwise:
        def map_condition(row, gA=gA, gB=gB):
            b = int(row["batch"])
            s = row["s"]
            if s in batch_groups.loc[b, gB]:
                return 1
            if s in batch_groups.loc[b, gA]:
                return 0
            return np.nan

        condition = sample_df.apply(map_condition, axis=1)
        design = pd.DataFrame({"Intercept": 1, "Condition": condition,
                               "Batch": sample_df["batch"]}).dropna()
        design = pd.get_dummies(design, columns=["Batch"], drop_first=True)

        # per-group minimum sample requirement (NOT total-sample count)
        nA = int((design["Condition"] == 0).sum())
        nB = int((design["Condition"] == 1).sum())
        logger.info(f"=== Contrast {gB} vs {gA}: n({gA})={nA}, n({gB})={nB}, "
                    f"design={design.shape} ===")
        if min(nA, nB) < min_samples_per_group:
            logger.warning(f"Contrast {gB} vs {gA}: fewer than min_samples_per_group="
                           f"{min_samples_per_group} samples in a group - skipped.")
            continue

        # ---- imbalance / confounding diagnostics (design-only, cheap) ----
        # Power of a two-group contrast is driven by the harmonic mean of the
        # group sizes, not by the total N.
        n_eff = nA * nB / (nA + nB)
        se_infl = float(np.sqrt((1.0 / nA + 1.0 / nB) / (4.0 / (nA + nB))))
        logger.info(f"    effective group size n_eff={n_eff:.1f}; SE inflation vs a "
                    f"balanced split of the same N: {se_infl:.2f}x")
        if min(nA, nB) < 15:
            logger.warning(f"    min(n_A, n_B)={min(nA, nB)} < 15: the site-wise model "
                           f"assumes ONE pooled residual variance per site (limma-style "
                           f"moderated t, no group-specific variances / no Welch "
                           f"correction); per-site variance estimates are noisy at this "
                           f"n, so treat single-site p-values with care and check the "
                           f"group-variance diagnostic below, the Welch diagnostic "
                           f"column 'pval_ttest', and the permutation empirical_fdr.")

        # Batches that contain only ONE group of this contrast: Condition is
        # partially aliased with the batch dummies there (variance inflation).
        # If NO batch contains both groups, the contrast is fully confounded
        # and every site will come back as coef_not_estimable.
        batch_cols = [c for c in design.columns if str(c).startswith("Batch")]
        if batch_cols:
            batch_id = design[batch_cols].apply(
                lambda r: r.idxmax() if r.sum() > 0 else "Batch_first", axis=1)
            per_batch_groups = design["Condition"].groupby(batch_id).nunique()
            one_sided = per_batch_groups[per_batch_groups < 2].index.tolist()
            if len(one_sided) == len(per_batch_groups):
                logger.error("    NO batch contains both groups of this contrast - "
                             "Condition is fully confounded with batch. The contrast "
                             "is not estimable; regroup the plexes.")
            elif one_sided:
                logger.warning(f"    batches {one_sided} contain only one group of this "
                               f"contrast - partial Condition/batch confounding "
                               f"(SE inflation).")

        # Variance inflation of the contrast straight from the design matrix:
        # VIF = c'(X'X)^-1 c / (1/nA + 1/nB). 1.0 = no confounding; large
        # values mean the batch structure eats the group effect's information.
        # Computed ONLY for an estimable contrast: on a rank-deficient design
        # pinv() returns a meaningless (too small) value.
        try:
            X_np = design.to_numpy(dtype=float)
            ci = list(design.columns).index("Condition")
            c_vec = np.zeros(X_np.shape[1])
            c_vec[ci] = 1.0
            if _is_estimable_contrast(X_np, c_vec):
                cc = float(np.linalg.pinv(X_np.T @ X_np)[ci, ci])
                vif = cc / (1.0 / nA + 1.0 / nB)
                logger.info(f"    contrast variance inflation from design (confounding): "
                            f"{vif:.2f}x")
                if vif > 2:
                    logger.warning(f"    VIF={vif:.1f} > 2: substantial Condition/batch "
                                   f"confounding - SEs are ~{np.sqrt(vif):.1f}x wider than "
                                   f"an unconfounded design with the same group sizes.")
            else:
                logger.error("    contrast is NOT estimable in this design "
                             "(rank-deficient: Condition aliased with batch dummies) - "
                             "all sites will be skipped as coef_not_estimable.")
        except Exception:
            pass

        # Filter the ACTUAL aggregated site x sample matrices independently
        # for this contrast and for each estimand.  Ineligible sites are
        # removed before EB, BH, Welch diagnostics and all permutations.
        expr_pw_input = expr_corrected.reindex(columns=design.index)
        weights_gr_input = (weights_df.reindex(
            index=expr_pw_input.index, columns=design.index)
            if not weights_df.empty else None)
        expr_pw, weights_gr, coverage_pw = filter_sites_by_sample_coverage(
            expr_pw_input, design, min_samples_per_group,
            sample_weights=weights_gr_input,
            family=f"protein-adjusted {gB} vs {gA}")

        if not expr_unadjusted.empty:
            expr_pw_un_input = expr_unadjusted.reindex(columns=design.index)
            weights_un_input = (weights_df.reindex(
                index=expr_pw_un_input.index, columns=design.index)
                if not weights_df.empty else None)
            expr_pw_un, weights_un, coverage_un = filter_sites_by_sample_coverage(
                expr_pw_un_input, design, min_samples_per_group,
                sample_weights=weights_un_input,
                family=f"no-protein-reference {gB} vs {gA}")
        else:
            expr_pw_un = pd.DataFrame()
            weights_un = None

        # Diagnostic Welch t-test (equal_var=False), stored in 'pval_ttest'.
        # It is NOT part of the hit-calling model: unweighted, no batch
        # adjustment, no EB moderation - strictly a per-site agreement check
        # against the pooled-variance model's p-values.
        grpA_cols = design.index[design["Condition"] == 0]
        grpB_cols = design.index[design["Condition"] == 1]

        def _add_welch(res_df, expr_mat):
            if res_df.empty:
                res_df['pval_ttest'] = np.nan
                return res_df
            if len(grpA_cols) >= 1 and len(grpB_cols) >= 1:
                A = expr_mat[grpA_cols].to_numpy(dtype=float)
                B = expr_mat[grpB_cols].to_numpy(dtype=float)
                pvals = []
                for i in range(A.shape[0]):
                    xA = A[i, :]
                    xB = B[i, :]
                    xA = xA[~np.isnan(xA)]
                    xB = xB[~np.isnan(xB)]
                    if xA.size < 2 or xB.size < 2:
                        pvals.append(np.nan)
                    else:
                        _, p = ttest_ind(xA, xB, equal_var=False)
                        pvals.append(p)
                res_df['pval_ttest'] = (pd.Series(pvals, index=expr_mat.index.to_list())
                                        .reindex(res_df.index.to_list()).values)
            else:
                res_df['pval_ttest'] = np.nan
            return res_df

        # All sites of this modification may lack a protein reference (they
        # were moved to expr_unadjusted above): the adjusted expression
        # matrix then has zero rows and there is nothing to test in the
        # adjusted family - the unadjusted run below still covers them.
        if expr_pw.empty:
            logger.info(f"    no protein-adjusted sites for {gB} vs {gA} - "
                        f"all sites are tested in the separate "
                        f"not-protein-adjusted table.")
            res = pd.DataFrame()
        else:
            # The observed adjusted matrix was already filtered above. Repeating
            # the same filter cannot change it and only duplicates work/logging.
            # Permutation routines retain the threshold because their group
            # labels change and therefore require coverage reassessment.
            res = run_limma_py(expr_pw, design, sample_weights=weights_gr,
                               skip_eb=skip_eb, min_sites_eb=min_sites_eb,
                               eb_d0_floor=eb_d0_floor, eb_d0_ceil=eb_d0_ceil,
                               min_samples_per_group=None)
        res["contrast"] = f"{gB}_vs_{gA}"

        # Group-variance check on a site subsample: the model pools ONE
        # residual variance across both groups, and with imbalanced groups
        # the pooled estimate is dominated by the larger group. A systematic
        # difference miscalibrates the t-statistics exactly where the design
        # is weakest.
        gv = _group_variance_ratio(expr_pw, design, coef_name="Condition")
        if gv is not None:
            logger.info(f"    group residual variances: median log2(var_gB/var_gA)="
                        f"{gv['median_log2_var_ratio']:+.2f} over {gv['n_sites_used']} "
                        f"sites; {100.0 * gv['frac_sites_gt_2fold']:.0f}% of sites "
                        f"differ >2-fold")
            if abs(gv['median_log2_var_ratio']) > 1:
                logger.warning("    systematic >2-fold variance difference between "
                               "groups: the model uses ONE pooled residual variance "
                               "per site (no Welch-type correction in the hit-calling "
                               "path), so single-site p-values of this contrast may be "
                               "miscalibrated - rely on the permutation empirical_fdr "
                               "for the contrast-level call and cross-check individual "
                               "sites against the diagnostic column 'pval_ttest'.")
        # False also when the correction was globally unavailable (no
        # reference PSMs at all) — the flag must describe the values, not
        # the intended design
        res["protein_adjusted"] = bool(correction_applied)
        res = _add_welch(res, expr_pw)
        res = add_differential_calls(
            res, alpha=diff_alpha, fc_gate=diff_fc_gate,
            logfc_thresh=diff_logfc_thresh, mad_multiplier=diff_mad_multiplier)

        if not res.empty:
            final_df_list.append(res.reset_index())

        # Sites without a protein reference: same model and design, but
        # uncorrected values and a SEPARATE BH family (run_limma_py applies BH
        # within the table it receives). The two result tables never mix:
        # MAD-FC/p-value hit calling is meaningful only within one estimand.
        if not expr_pw_un.empty:
            # This observed no-reference matrix was also filtered above.
            res_un = run_limma_py(expr_pw_un, design, sample_weights=weights_un,
                                  skip_eb=skip_eb, min_sites_eb=min_sites_eb,
                                  eb_d0_floor=eb_d0_floor, eb_d0_ceil=eb_d0_ceil,
                                  min_samples_per_group=None)
            res_un["contrast"] = f"{gB}_vs_{gA}"
            res_un["protein_adjusted"] = False
            res_un = _add_welch(res_un, expr_pw_un)
            res_un = add_differential_calls(
                res_un, alpha=diff_alpha, fc_gate=diff_fc_gate,
                logfc_thresh=diff_logfc_thresh, mad_multiplier=diff_mad_multiplier)
            if not res_un.empty:
                final_unadj_list.append(res_un.reset_index())

        # Full independent unadjusted inference for the SAME sites that have a
        # protein reference. It uses raw values and raw weights and forms its
        # own EB/BH family. It is never merged with the no-reference family.
        if (return_unadjusted_comparison and correction_applied and
                not expr_reference_unadjusted.empty):
            expr_un_ref_input = expr_reference_unadjusted.reindex(columns=design.index)
            weights_un_ref_input = (weights_unadjusted_df.reindex(
                index=expr_un_ref_input.index, columns=design.index)
                if not weights_unadjusted_df.empty else None)
            expr_un_ref, weights_un_ref, _coverage_un_ref = filter_sites_by_sample_coverage(
                expr_un_ref_input, design, min_samples_per_group,
                sample_weights=weights_un_ref_input,
                family=f"unadjusted-with-reference {gB} vs {gA}")
            if not expr_un_ref.empty:
                res_un_ref = run_limma_py(
                    expr_un_ref, design, sample_weights=weights_un_ref,
                    skip_eb=skip_eb, min_sites_eb=min_sites_eb,
                    eb_d0_floor=eb_d0_floor, eb_d0_ceil=eb_d0_ceil,
                    min_samples_per_group=None)
                res_un_ref["contrast"] = f"{gB}_vs_{gA}"
                res_un_ref["protein_adjusted"] = False
                res_un_ref = _add_welch(res_un_ref, expr_un_ref)
                res_un_ref = add_differential_calls(
                    res_un_ref, alpha=diff_alpha, fc_gate=diff_fc_gate,
                    logfc_thresh=diff_logfc_thresh,
                    mad_multiplier=diff_mad_multiplier)
                if not res_un_ref.empty:
                    final_unadjusted_with_ref_list.append(res_un_ref.reset_index())

        # Persist all primary contrasts accumulated so far BEFORE starting the
        # expensive optional validation for this contrast. The callback is a
        # read-only checkpoint: no result table or model input is modified.
        if run_permutation and primary_checkpoint is not None:
            checkpoint_df, checkpoint_unadj_df = assemble_primary_results()
            primary_checkpoint(checkpoint_df, checkpoint_unadj_df)
        if run_permutation and comparison_checkpoint is not None:
            comparison_unadj, comparison_qc = assemble_comparison_results()
            comparison_checkpoint(comparison_unadj, comparison_qc)

        # --- optional batch-stratified permutation validation (adjusted set) ---
        if run_permutation and not expr_pw.empty:
            perm_res = permutation_limma(
                expr_pw, design, weights_gr,
                n_perm=n_perm, alpha=perm_alpha, logfc_thresh=perm_logfc_thresh,
                fc_gate=perm_fc_gate, mad_multiplier=perm_mad_multiplier,
                exact_threshold=perm_exact_threshold, seed=perm_seed,
                skip_eb=skip_eb, min_sites_eb=min_sites_eb,
                eb_d0_floor=eb_d0_floor, eb_d0_ceil=eb_d0_ceil,
                min_samples_per_group=min_samples_per_group)
            rec = None
            if perm_res is not None:
                rec = {k: v for k, v in perm_res.items() if k != 'perm_counts'}
                rec['contrast'] = f"{gB}_vs_{gA}"
                rec['perm_counts'] = ';'.join(map(str, perm_res['perm_counts'].tolist()))
                # carry the group-variance diagnostic (computed above on the
                # observed data) into the per-contrast summary so the QC
                # figure script can plot it post-hoc
                if gv is not None:
                    rec['median_log2_var_ratio'] = float(gv['median_log2_var_ratio'])
                    rec['frac_sites_gt_2fold'] = float(gv['frac_sites_gt_2fold'])
                    rec['n_sites_gv'] = int(gv['n_sites_used'])

            # null p-value calibration: collect raw per-site p-values from
            # permuted datasets (uniform distribution = calibrated test)
            if perm_calib_perms > 0:
                calib = permutation_pvalue_calibration(
                    expr_pw, design, weights_gr,
                    n_perms=perm_calib_perms, seed=perm_seed,
                    skip_eb=skip_eb, min_sites_eb=min_sites_eb,
                    eb_d0_floor=eb_d0_floor, eb_d0_ceil=eb_d0_ceil,
                    min_samples_per_group=min_samples_per_group)
                if calib is not None:
                    calib_df, calib_summary = calib
                    calib_df['contrast'] = f"{gB}_vs_{gA}"
                    perm_pval_frames.append(calib_df)
                    if rec is not None:
                        rec.update(calib_summary)

            # spike-in sensitivity experiment on the permuted null
            if run_spikein:
                spk = spike_in_power(
                    expr_pw, design, weights_gr,
                    effects=spike_effects, fraction=spike_fraction,
                    n_reps=spike_reps, alpha=perm_alpha,
                    logfc_thresh=perm_logfc_thresh,
                    fc_thresh_frac=spike_fc_thresh_frac, seed=perm_seed,
                    skip_eb=skip_eb, min_sites_eb=min_sites_eb,
                    eb_d0_floor=eb_d0_floor, eb_d0_ceil=eb_d0_ceil,
                    min_samples_per_group=min_samples_per_group)
                if spk is not None and not spk.empty:
                    spk['contrast'] = f"{gB}_vs_{gA}"
                    spike_frames.append(spk)

            if rec is not None:
                perm_records.append(rec)

    perm_df = pd.DataFrame(perm_records) if perm_records else pd.DataFrame()
    perm_pvals_df = (pd.concat(perm_pval_frames, ignore_index=True)
                     if perm_pval_frames else pd.DataFrame())
    spikein_df = (pd.concat(spike_frames, ignore_index=True)
                  if spike_frames else pd.DataFrame())

    final_df, final_unadj_df = assemble_primary_results()
    if return_unadjusted_comparison:
        comparison_unadj_df, comparison_qc_df = assemble_comparison_results()
    else:
        comparison_unadj_df, comparison_qc_df = pd.DataFrame(), pd.DataFrame()

    def with_comparison(output):
        result = output + ((protein_reference_df,) if return_protein_reference else ())
        if return_unadjusted_comparison:
            result += (comparison_unadj_df, comparison_qc_df, weights_unadjusted_df)
        return result

    if final_df.empty and final_unadj_df.empty:
        logger.warning("No contrast could be computed.")
        output = (pd.DataFrame(), expr_all, expr_corrected, df_site, weights_df,
                  design, noagg, perm_df, perm_pvals_df, spikein_df, pd.DataFrame())
        return with_comparison(output)

    output = (final_df, expr_all, expr_corrected, df_site, weights_df, design,
              noagg, perm_df, perm_pvals_df, spikein_df, final_unadj_df)
    return with_comparison(output)


