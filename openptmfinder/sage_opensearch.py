"""
Sage open-search preprocessing (whole-proteome branch) for OpenPtmFinder.

This module replicates the MSFragger pepXML pipeline
(functions.process_pepxml_files) for Sage ``results.sage.tsv`` files, so the
downstream steps (spectra_merge, prediction_rt, TMT normalization and the
statistics module) work unchanged:

  * the open-search mass shift is ``expmass - calcmass`` — the analog of the
    pepXML ``massdiff`` attribute (in Sage open-search output the peptide
    string carries only the fixed/variable modifications as brackets; the
    wide-window precursor shift is NOT written into the sequence);
  * FDR is the same pooled experiment-wide per-mass-bin target-decoy scheme
    as the pepXML branch (own q-value curve for abundant bins, transferred
    global threshold for rare ones — Fu & Qian, MCP 2014; "+1" pseudo-decoy
    correction — Levitsky et al., JPR 2017), built on the Sage discriminant
    score. The score is NEGATED so the expect-based (lower-is-better)
    machinery of functions.build_mod_thresholds is reused verbatim. When the
    files contain no decoys at all (Sage already filtered them out, e.g.
    per-batch runs exported with FDR applied), filtering falls back to
    Sage's own spectrum_q/peptide_q;
  * reporter intensities come from Sage's ``tmt.tsv`` (merged by
    (file_name, scan)) instead of the mzML extraction + tags_annotation
    steps of the MSFragger branch;
  * the AA_stat catalogue spectrum ids are resolved to the canonical PSM
    ids ("file_stem.scan.scan.charge") by (file_stem, scan) key matching —
    the file name makes the file<->spectrum correspondence unambiguous.
    Catalogue rows whose spectrum id carries no file name (e.g. the raw
    Sage scannr 'controllerType=0 ... scan=N') cannot be matched
    unambiguously and are dropped with a warning, as are keys pointing to
    several distinct PSM spectra.

Output column contract (mirrors the pepXML branch):
  all_psms_df:  spectrum (= "file_stem.scan.scan.charge"), peptide (clean
    sequence), protein (first protein of the Sage proteins list), file_mass
    (assigned mass bin), massdiff, hyperscore, expect (= posterior_error,
    lower = better), retention_time_sec (= rt * 60), file_name (FULL Sage
    filename incl. extension — matches the grouping file and tmt.tsv),
    index spectrum (scan number), plus the remaining Sage columns;
  cataloque_pos: the catalogue merged with the PSM rows of catalogue
    spectra (spectrum / retention_time_sec / massdiff / protein);
  results_unique_mods: PSMs of catalogue peptides regardless of the mass
    shift, FDR-filtered (diagnostic table, as in the pepXML branch).

Python 3.10 compatible.
"""

import glob
import logging
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .functions import _mod_tol, build_mod_thresholds, _release_memory

logger = logging.getLogger(__name__)

# 'controllerType=0 controllerNumber=1 scan=5612' -> 5612
_SCAN_RE = re.compile(r"scan=(\d+)")
# MSFragger/AA_stat style: 'file_stem.05612.05612.2' (stem may itself
# contain dots — take the LAST three dot-separated numeric groups).
_SPECTRUM_4_RE = re.compile(r"^(?P<stem>.*)\.(?P<scan>\d+)\.\d+\.(?P<charge>\d+)$")
_SPECTRUM_3_RE = re.compile(r"^(?P<stem>.*)\.(?P<scan>\d+)\.(?P<charge>\d+)$")
_SPECTRUM_2_RE = re.compile(r"^(?P<stem>.*)\.(?P<scan>\d+)$")


def find_sage_files(sage_dir: str, filename: str) -> List[str]:
    """Return all ``filename`` files: directly in sage_dir (single-run
    layout) or one level down (per-batch layout)."""
    direct = os.path.join(sage_dir, filename)
    if os.path.isfile(direct):
        return [direct]
    return sorted(f for f in glob.glob(os.path.join(sage_dir, "*", filename))
                  if os.path.isfile(f))


def extract_scan(scannr) -> Optional[int]:
    """Scan number from a Sage scannr value.

    Handles the native 'controllerType=0 controllerNumber=1 scan=5612'
    format, plain integer strings and, as a last resort, the last integer
    group of the string.
    """
    if scannr is None or (isinstance(scannr, float) and np.isnan(scannr)):
        return None
    if isinstance(scannr, (int, np.integer)):
        return int(scannr)
    s = str(scannr).strip()
    if not s:
        return None
    m = _SCAN_RE.search(s)
    if m:
        return int(m.group(1))
    if s.isdigit():
        return int(s)
    nums = re.findall(r"\d+", s)
    return int(nums[-1]) if nums else None


def file_stem(filename) -> str:
    """Filename without directory and without the last extension
    ('Rui_..._fr03.mzML' -> 'Rui_..._fr03')."""
    return os.path.splitext(os.path.basename(str(filename)))[0]


def parse_spectrum_key(spec) -> Tuple[Optional[str], Optional[int], Optional[int]]:
    """Tolerant spectrum-id parser -> (file_stem, scan, charge).

    Accepted formats:
      - 'file_stem.05612.05612.2'  (MSFragger/AA_stat pepXML style)
      - 'file_stem.05612.2'        (three parts)
      - 'file_stem.05612'          (two parts; charge unknown)
      - 'controllerType=0 ... scan=5612' (raw Sage scannr; no file name,
        stem=None)
    """
    s = str(spec).strip()
    if not s or s.lower() == "nan":
        return None, None, None
    for rx in (_SPECTRUM_4_RE, _SPECTRUM_3_RE):
        m = rx.match(s)
        if m:
            return m.group("stem"), int(m.group("scan")), int(m.group("charge"))
    m = _SPECTRUM_2_RE.match(s)
    if m:
        return m.group("stem"), int(m.group("scan")), None
    m = _SCAN_RE.search(s)
    if m:
        return None, int(m.group(1)), None
    return None, None, None


def _sage_decoy_mask(df: pd.DataFrame, decoy_regex: str) -> np.ndarray:
    """Decoy mask: Sage 'label' == -1 and/or a decoy pattern in proteins."""
    decoy = pd.Series(False, index=df.index)
    if "label" in df.columns:
        decoy = decoy | (pd.to_numeric(df["label"], errors="coerce") == -1)
    if "proteins" in df.columns:
        decoy = decoy | df["proteins"].astype(str).str.contains(
            decoy_regex, case=False, regex=True, na=False)
    return decoy.to_numpy(dtype=bool)


def _prepare_sage_frame(results: pd.DataFrame, score_column: str,
                        decoy_regex: str, rt_column: str,
                        pep_column: str = "posterior_error") -> pd.DataFrame:
    """Add the pepXML-analog columns to a raw Sage results table."""
    df = results
    if "rank" in df.columns:
        df = df[pd.to_numeric(df["rank"], errors="coerce").fillna(1) == 1].copy()
    else:
        df = df.copy()

    df["is_decoy"] = _sage_decoy_mask(df, decoy_regex)
    df["massdiff"] = (pd.to_numeric(df["expmass"], errors="coerce")
                      - pd.to_numeric(df["calcmass"], errors="coerce"))
    df["peptide_clean"] = df["peptide"].astype(str).str.replace(r"[^A-Z]", "", regex=True)
    df["protein"] = df["proteins"].astype(str).str.split(";").str[0]
    df["file_name"] = df["filename"].astype(str)
    df["scan"] = df["scannr"].map(extract_scan)
    df = df[df["scan"].notna()].copy()
    df["scan"] = df["scan"].astype(np.int64)
    df["_stem"] = df["file_name"].map(file_stem)
    charge = pd.to_numeric(df["charge"], errors="coerce").fillna(0).astype(int)
    # The pepXML-style id keeps spectra_merge (split('.') parsing) and the
    # catalogue merge working unchanged; the stem never contains '.mzML'.
    df["spectrum"] = (df["_stem"] + "." + df["scan"].astype(str) + "."
                      + df["scan"].astype(str) + "." + charge.astype(str))
    if rt_column in df.columns:
        df["retention_time_sec"] = pd.to_numeric(df[rt_column], errors="coerce") * 60.0
    else:
        logger.warning(f"RT column '{rt_column}' not found in a Sage results file; "
                       "RT-based filtering will not be available for it.")
        df["retention_time_sec"] = np.nan
    # 'expect' is the score contract of the downstream code (lower = better);
    # Sage's posterior_error is the direct analog. NOTE: some exports carry a
    # LOG-transformed posterior error (negative values) — it stays monotonic,
    # but the default_expect_threshold fallback then does not apply; the
    # q-value fallback is checked first anyway.
    if pep_column in df.columns:
        df["expect"] = pd.to_numeric(df[pep_column], errors="coerce")
    else:
        df["expect"] = np.nan
    if score_column in df.columns:
        df["_score"] = pd.to_numeric(df[score_column], errors="coerce")
    else:
        raise KeyError(f"Sage score column '{score_column}' not found.")
    return df


def _qvalue_filter(df: pd.DataFrame, fdr_threshold: float) -> pd.Series:
    """Boolean mask of PSMs passing Sage's own q-values (both spectrum and
    peptide level)."""
    if {"spectrum_q", "peptide_q"}.issubset(df.columns):
        return ((pd.to_numeric(df["spectrum_q"], errors="coerce") <= fdr_threshold)
                & (pd.to_numeric(df["peptide_q"], errors="coerce") <= fdr_threshold))
    return pd.Series(True, index=df.index)


def process_sage_files(cataloque: pd.DataFrame,
                       sage_dir: str,
                       mass_tolerance: float = 0.012,
                       fdr_threshold: float = 0.05,
                       n_processes: int = 1,
                       min_hits_for_fdr_calc: int = 20,
                       default_hyperscore_threshold: float = 20.0,
                       default_expect_threshold: float = 0.05,
                       decoy_regex: str = r"DECOY|rev_",
                       results_filename: str = "results.sage.tsv",
                       score_column: str = "sage_discriminant_score",
                       rt_column: str = "rt",
                       pep_column: str = "posterior_error"):
    """Sage analog of functions.process_pepxml_files.

    Two passes over every ``results.sage.tsv`` found in ``sage_dir`` (or one
    level of subdirectories — Sage is usually run per batch, and each
    results file holds the PSMs of ALL raw files of that batch):

      pass 1 pools (score, is_decoy) per mass bin over ALL batches and
      decides the experiment-wide per-bin filtering rule (own q-value curve
      for abundant bins, transferred global threshold for rare ones, Sage
      q-value fallback when no decoys exist at all);

      pass 2 applies the per-bin thresholds and returns the three tables
      with the same contract as process_pepxml_files.

    NOTE on pooling: Sage calibrates the discriminant score per run, so
    pooling scores across batches assumes their score scales are comparable
    (the same assumption the pepXML branch makes when pooling expect values
    across files). If batches differ strongly, consider a single joint Sage
    run or rely on the q-value fallback.
    """
    if cataloque.empty:
        logger.warning("Input catalogue is empty. Skipping Sage processing.")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    result_files = find_sage_files(sage_dir, results_filename)
    if not result_files:
        logger.warning(f"No {results_filename} found in {sage_dir} (or its subdirectories).")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    logger.info(f"Total {len(result_files)} Sage result files found.")

    # Catalogue spectrum ids vs Sage PSMs. AA_stat run on Sage results
    # writes '<file_stem>.<scan>' (the current format, no charge); the
    # pepXML-style 'stem.scan.scan.charge' / 'stem.scan.charge' ids are
    # accepted as well since they also carry the file name. Every id is
    # resolved to the canonical PSM-side spectrum string
    # ('stem.scan.scan.charge') by the (stem, scan) key — the file name
    # makes the correspondence unambiguous, and (stem, scan) is unique
    # within a raw file. Ids WITHOUT a file name (e.g. the raw Sage scannr
    # 'controllerType=0 ... scan=N') are NOT resolved: scan numbers repeat
    # across the raw files of a batch, so such rows are dropped with a
    # warning. Keys pointing to several distinct PSM spectra are dropped
    # as unresolvable, with a warning.
    cataloque = cataloque.copy()
    parsed = cataloque["spectrum"].map(parse_spectrum_key)
    cataloque["_stem"] = parsed.map(lambda t: t[0])
    cataloque["_scan"] = parsed.map(lambda t: t[1])
    has_stem = cataloque["_stem"].notna() & cataloque["_scan"].notna()
    no_stem = int((~has_stem).sum())
    if no_stem:
        logger.warning(f"{no_stem} catalogue rows have a 'spectrum' id without a "
                       "file name (or unparseable) and cannot be matched "
                       "unambiguously — they are dropped.")
    stem_scan_keys = set(zip(cataloque.loc[has_stem, "_stem"],
                             cataloque.loc[has_stem, "_scan"].astype(int)))
    peptide_set = frozenset(cataloque["peptide"].dropna().unique())
    modmass = [float(m) for m in cataloque["file_mass"].unique()]

    # ---- Pass 1: pooled (negated score, is_decoy) per mass bin ----------
    # Negating the discriminant score turns "higher is better" into the
    # expect-like "lower is better" contract of build_mod_thresholds, so the
    # exact pepXML subgroup-FDR machinery is reused.
    logger.info("Pass 1/2: pooling Sage scores for experiment-wide per-bin FDR estimation...")
    pooled_lists: Dict[float, Tuple[list, list]] = {}
    any_decoy = False
    have_qvalues = None
    for path in result_files:
        try:
            header = pd.read_csv(path, sep="\t", nrows=0)
            have_qvalues = {"spectrum_q", "peptide_q"}.issubset(header.columns)
            usecols = [c for c in ["peptide", "proteins", "expmass", "calcmass",
                                   score_column, "label"] if c in header.columns]
            slim = pd.read_csv(path, sep="\t", usecols=usecols)
        except Exception as e:
            logger.error(f"Cannot read scores from {path}: {e}")
            continue
        massdiff = (pd.to_numeric(slim["expmass"], errors="coerce")
                    - pd.to_numeric(slim["calcmass"], errors="coerce")).to_numpy(dtype=float)
        score = pd.to_numeric(slim[score_column], errors="coerce").to_numpy(dtype=float)
        decoy = _sage_decoy_mask(slim, decoy_regex)
        any_decoy = any_decoy or bool(decoy.any())
        for mod in modmass:
            m = np.abs(massdiff - mod) <= _mod_tol(mod, mass_tolerance)
            if m.any():
                pooled_lists.setdefault(mod, ([], []))
                pooled_lists[mod][0].append(-score[m])   # negated: lower = better
                pooled_lists[mod][1].append(decoy[m])
        del slim, massdiff, score, decoy

    pooled_scores = {mod: (np.concatenate(sl), np.concatenate(dl))
                     for mod, (sl, dl) in pooled_lists.items()}
    del pooled_lists
    if not any_decoy:
        # With zero decoys the "+1"-corrected q-value curve is degenerate:
        # FDR(t) = 1/T(t) attains its minimum at the LAST PSM, so the q-value
        # of every threshold becomes 1/N and ALL PSMs would pass. The Sage
        # files were then most likely exported already FDR-filtered — use
        # Sage's own q-values instead of the meaningless curve.
        mod_thresholds = {mod: {'method': 'score_default',
                                'expect_threshold': default_expect_threshold,
                                'hyperscore_threshold': default_hyperscore_threshold,
                                'n_targets': int((~d).sum()), 'n_decoys': 0}
                          for mod, (s, d) in pooled_scores.items()}
        if have_qvalues:
            logger.info("No decoy PSMs found in any Sage file — target-decoy FDR "
                        "is not estimable; filtering by spectrum_q/peptide_q "
                        f"<= {fdr_threshold} instead.")
        else:
            logger.warning("No decoy PSMs and no spectrum_q/peptide_q columns — "
                           "falling back to hyperscore/posterior_error defaults.")
    else:
        mod_thresholds = build_mod_thresholds(
            pooled_scores, fdr_threshold, min_hits_for_fdr_calc,
            default_hyperscore_threshold, default_expect_threshold)
    del pooled_scores
    _release_memory()

    logger.info("Per-mass-bin FDR decisions (pooled across all Sage runs):")
    for mod in sorted(mod_thresholds):
        info = mod_thresholds[mod]
        thr = info["expect_threshold"]
        logger.info(f"  mass shift {mod:+.4f}: method={info['method']}, "
                    f"targets={info['n_targets']}, decoys={info['n_decoys']}, "
                    f"score_threshold={(-thr if np.isfinite(thr) else thr):.4g}")

    # ---- Pass 2: per-file filtering with the pooled thresholds ----------
    parts, catal_parts, unique_parts = [], [], []
    key_matches = []        # (stem, scan) -> canonical spectrum resolution
    for i, path in enumerate(result_files):
        logger.info(f"Sage open search [{i + 1}/{len(result_files)}]: {path}")
        try:
            results = pd.read_csv(path, sep="\t", low_memory=False)
            df = _prepare_sage_frame(results, score_column, decoy_regex, rt_column,
                                     pep_column)
        except Exception as e:
            logger.error(f"Error processing file {path}: {e}")
            continue
        del results

        # catalogue-spectra subset (before any filtering, like the pepXML
        # branch): key match on (stem, scan) only — the file name makes the
        # file<->spectrum correspondence unambiguous
        hit = pd.Series(list(zip(df["_stem"], df["scan"])),
                        index=df.index).isin(stem_scan_keys)
        catal_df = df[hit]
        if not catal_df.empty:
            catal_parts.append(catal_df)
            key_matches.append(
                catal_df[["_stem", "scan", "spectrum"]])

        # catalogue-peptide subset regardless of the shift (diagnostics)
        df_unique = df[df["peptide_clean"].isin(peptide_set)]
        if not df_unique.empty:
            df_unique = df_unique[_qvalue_filter(df_unique, fdr_threshold)
                                  & (~df_unique["is_decoy"])]
            if not df_unique.empty:
                unique_parts.append(df_unique)

        # mass-bin candidates with the per-bin pooled thresholds
        massdiff = df["massdiff"].to_numpy(dtype=float)
        bin_mask = np.zeros(len(df), dtype=bool)
        for mod in modmass:
            bin_mask |= (np.abs(massdiff - mod) <= _mod_tol(mod, mass_tolerance))
        cand = df[bin_mask]
        del df
        dfs = []
        for mod in modmass:
            current = cand[np.abs(cand["massdiff"].to_numpy(dtype=float) - mod)
                           <= _mod_tol(mod, mass_tolerance)]
            if current.empty:
                continue
            info = (mod_thresholds or {}).get(float(mod)) or {"method": "score_default"}
            if info["method"] == "score_default":
                qmask = _qvalue_filter(current, fdr_threshold)
                if {"spectrum_q", "peptide_q"}.issubset(current.columns):
                    df1 = current[qmask & (~current["is_decoy"])].copy()
                else:
                    df1 = current[(current["hyperscore"] >= default_hyperscore_threshold)
                                  & (current["expect"] <= default_expect_threshold)
                                  & (~current["is_decoy"])].copy()
            else:
                df1 = current[(current["_score"] >= -info["expect_threshold"])
                              & (~current["is_decoy"])].copy()
            if df1.empty:
                continue
            df1["file_mass"] = mod
            dfs.append(df1)
        if dfs:
            parts.append(pd.concat(dfs, ignore_index=True))
        del cand, dfs

    # Resolve the catalogue spectra to canonical PSM spectrum ids. A
    # (stem, scan) key is accepted only when it points to exactly ONE PSM
    # spectrum across ALL Sage result files; collisions cannot be resolved
    # and the corresponding catalogue rows are dropped.
    stem_scan_to_spec = {}
    if key_matches:
        m = pd.concat(key_matches, ignore_index=True).drop_duplicates()
        n_spec = m.groupby(["_stem", "scan"])["spectrum"].nunique()
        ambiguous = set(n_spec[n_spec > 1].index)
        if ambiguous:
            logger.warning(f"{len(ambiguous)} catalogue (file, scan) keys match "
                           "several distinct PSM spectra and cannot be resolved "
                           "unambiguously — the corresponding catalogue rows "
                           "are dropped.")
        ok = m[~m.set_index(["_stem", "scan"]).index.isin(ambiguous)]
        stem_scan_to_spec = (ok.drop_duplicates(["_stem", "scan"])
                               .set_index(["_stem", "scan"])["spectrum"]
                               .to_dict())
    del key_matches

    resolved = [stem_scan_to_spec.get((stem, int(scan))) if pd.notna(stem) else None
                for stem, scan in zip(cataloque["_stem"], cataloque["_scan"])]
    n_resolved = int(pd.Series(resolved).notna().sum())
    cataloque["spectrum"] = resolved
    cataloque = cataloque.drop(columns=["_stem", "_scan"])
    logger.info(f"Spectrum matching resolved {n_resolved} of {len(cataloque)} "
                "catalogue spectra to canonical PSM ids.")

    if not parts:
        logger.warning("No matching records found after processing all Sage files.")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    df = pd.concat(parts, ignore_index=True)
    results_catal = (pd.concat(catal_parts, ignore_index=True)
                     if catal_parts else
                     pd.DataFrame(columns=["spectrum", "retention_time_sec",
                                           "massdiff", "protein"]))
    results_unique_mods = (pd.concat(unique_parts, ignore_index=True)
                           if unique_parts else pd.DataFrame())
    del parts, catal_parts, unique_parts
    _release_memory()

    df["index spectrum"] = df["scan"].astype("int32")
    # The catalogue merge needs the pepXML-side column names: the Sage
    # bracket peptide is the 'modified_peptide' analog, the clean sequence is
    # the 'peptide' — spectra_merge then produces modified_peptide_x/_y and
    # peptide_x/_y exactly as in the pepXML branch.
    df = df.rename(columns={"peptide": "modified_peptide"})
    df["peptide"] = df["peptide_clean"]

    cat_cols = ["spectrum"] + [c for c in ["retention_time_sec", "massdiff", "protein"]
                               if c in results_catal.columns]
    cataloque_pos = cataloque.merge(results_catal[cat_cols].drop_duplicates("spectrum"),
                                    how="inner", on="spectrum")

    return df, cataloque_pos, results_unique_mods


def merge_sage_tmt(df: pd.DataFrame,
                   sage_dir: str,
                   tmt_filename: str = "tmt.tsv",
                   intensity_prefix: str = "tmt_") -> pd.DataFrame:
    """Merge Sage reporter intensities from tmt.tsv onto a PSM table.

    Replaces the mzML intensity extraction + tags_annotation steps of the
    MSFragger branch: Sage quantifies the reporters itself, so the tmt_*
    columns are joined by (file_name, scan). ``df`` must carry the
    'file_name' (full Sage filename) and 'index spectrum' (scan) columns —
    both psms_zero and the filtered table of spectra_merge do.
    """
    if df is None or df.empty:
        logger.warning("Input DataFrame is empty. Skipping tmt.tsv merge.")
        return df

    tmt_files = find_sage_files(sage_dir, tmt_filename)
    if not tmt_files:
        raise FileNotFoundError(
            f"No {tmt_filename} found in {sage_dir} (or its subdirectories).")

    tmt_parts = []
    for path in tmt_files:
        tmt = pd.read_csv(path, sep="\t", low_memory=False)
        if "filename" not in tmt.columns and "file_name" in tmt.columns:
            tmt = tmt.rename(columns={"file_name": "filename"})
        intensity_cols = [c for c in tmt.columns if str(c).startswith(intensity_prefix)]
        if not intensity_cols:
            logger.warning(f"No '{intensity_prefix}*' reporter columns in {path}; skipped.")
            continue
        tmt = tmt[["filename", "scannr"] + intensity_cols].copy()
        tmt["file_name"] = tmt["filename"].astype(str)
        tmt["_scan_key"] = tmt["scannr"].map(extract_scan)
        tmt = tmt[tmt["_scan_key"].notna()]
        tmt["_scan_key"] = tmt["_scan_key"].astype(np.int64)
        tmt_parts.append(tmt[["file_name", "_scan_key"] + intensity_cols])
    if not tmt_parts:
        raise KeyError(f"No usable reporter columns found in any {tmt_filename} under {sage_dir}.")

    tmt_all = pd.concat(tmt_parts, ignore_index=True)
    # a spectrum must not be duplicated within one batch; across batches the
    # (file_name, scan) pair is unique by construction
    tmt_all = tmt_all.drop_duplicates(subset=["file_name", "_scan_key"])

    out = df.copy()
    out["_scan_key"] = pd.to_numeric(out["index spectrum"], errors="coerce").astype("Int64")
    out = out.merge(tmt_all, how="left", on=["file_name", "_scan_key"])
    out = out.drop(columns=["_scan_key"])

    intensity_cols = [c for c in tmt_all.columns if str(c).startswith(intensity_prefix)]
    matched = out[intensity_cols].notna().any(axis=1)
    n_missing = int((~matched).sum())
    if n_missing:
        logger.warning(f"{n_missing} of {len(out)} PSMs have no reporter intensities in "
                       f"{tmt_filename} (unmatched file_name/scan).")
    logger.info(f"TMT reporter intensities merged from {len(tmt_files)} {tmt_filename} file(s).")
    return out
