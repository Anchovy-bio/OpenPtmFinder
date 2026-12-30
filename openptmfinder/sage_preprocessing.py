"""
Sage / enriched-PTM preprocessing for OpenPtmFinder.

This module converts Sage output (results.sage.tsv + tmt.tsv) into the same
annotated PSM table that the MSFragger/pepXML branch stores in
annotated_df.pickle. It is intended for enrichment designs (by default
phospho), where there are no unmodified reference PSMs and statistics must run
with type_experiment='phospho enrichment'.

Python 3.10 compatible.
"""

import ast
import glob
import logging
import os
import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

try:
    from pyteomics import fasta as _pyteomics_fasta
except Exception:  # pragma: no cover - fallback for minimal environments
    _pyteomics_fasta = None

logger = logging.getLogger(__name__)


def _parse_channel_cell(x) -> List[str]:
    if isinstance(x, (list, tuple, set)):
        return [str(v).strip() for v in x if str(v).strip()]
    if pd.isna(x):
        return []
    if isinstance(x, str):
        s = x.strip()
        if not s:
            return []
        try:
            v = ast.literal_eval(s)
            if isinstance(v, (list, tuple, set)):
                return [str(z).strip() for z in v if str(z).strip()]
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return [str(v).strip()]
        except Exception:
            pass
        s = s.strip("[](){}")
        return [p.strip().strip("'").strip('"') for p in s.split(",") if p.strip()]
    return [str(x).strip()]


def _extract_protein_id(header: str) -> str:
    s = str(header).strip()
    if "|" in s:
        parts = s.split("|")
        if len(parts) >= 2 and parts[1]:
            return parts[1]
    return s.split()[0]


def _split_proteins(x) -> List[str]:
    if pd.isna(x):
        return []
    return [_extract_protein_id(p) for p in str(x).split(";") if str(p).strip()]


def load_fasta_dict(fasta_file: str) -> Dict[str, str]:
    """Load target protein sequences; supports UniProt and plain FASTA headers."""
    fasta_dict = {}
    if _pyteomics_fasta is not None:
        with _pyteomics_fasta.read(fasta_file) as db:
            for descr, seq in db:
                if re.search(r"DECOY_|rev_", str(descr), flags=re.IGNORECASE):
                    continue
                fasta_dict[_extract_protein_id(descr)] = seq
        return fasta_dict

    # Minimal FASTA fallback (no pyteomics): header lines start with '>'.
    descr = None
    chunks = []
    with open(fasta_file, 'r', encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if line.startswith('>'):
                if descr is not None and not re.search(r"DECOY_|rev_", descr, flags=re.IGNORECASE):
                    fasta_dict[_extract_protein_id(descr)] = ''.join(chunks)
                descr = line[1:]
                chunks = []
            elif line:
                chunks.append(line)
    if descr is not None and not re.search(r"DECOY_|rev_", descr, flags=re.IGNORECASE):
        fasta_dict[_extract_protein_id(descr)] = ''.join(chunks)
    return fasta_dict


def target_decoy_filter(psm_df: pd.DataFrame,
                        fdr_threshold: float = 0.01,
                        score_column: str = "sage_discriminant_score",
                        decoy_regex: str = r"DECOY|rev_",
                        correction: float = 1.0) -> pd.DataFrame:
    """Score-based target-decoy FDR for Sage discriminant scores.

    Uses the "+1" pseudo-decoy correction (Levitsky et al., J. Proteome Res.
    2017): FDR = (D + 1) / T, which keeps the procedure from reporting
    FDR = 0 when no decoy happened to pass the threshold.
    """
    df = psm_df.copy()
    if score_column not in df.columns:
        raise KeyError(f"Sage score column '{score_column}' not found.")
    df["is_decoy"] = df["proteins"].astype(str).str.contains(decoy_regex, case=False, regex=True)
    df = df.sort_values(score_column, ascending=False).reset_index(drop=True)
    is_decoy = df["is_decoy"].to_numpy(dtype=bool)
    df["decoy_cum"] = np.cumsum(is_decoy.astype(int))
    df["target_cum"] = np.cumsum((~is_decoy).astype(int))
    df["FDR"] = (df["decoy_cum"] + correction) / df["target_cum"].clip(lower=1)
    df["qvalue"] = df["FDR"][::-1].cummin()[::-1]
    return df[(df["qvalue"] <= fdr_threshold) & (~df["is_decoy"])].copy()


def discriminant_score_threshold(scores, is_decoy, fdr_threshold: float,
                                 correction: float = 1.0) -> Optional[float]:
    """
    Pooled target-decoy q-value threshold for Sage discriminant scores
    (higher = better) with the "+1" correction (Levitsky et al., 2017).

    Returns the smallest score whose q-value does not exceed `fdr_threshold`,
    or None when the pooled curve cannot resolve the requested level.
    """
    scores = np.asarray(scores, dtype=float)
    is_decoy = np.asarray(is_decoy, dtype=bool)
    ok = ~np.isnan(scores)
    scores, is_decoy = scores[ok], is_decoy[ok]
    if scores.size == 0:
        return None
    order = np.argsort(-scores, kind="mergesort")  # descending: higher score is better
    s, d = scores[order], is_decoy[order]
    T = np.cumsum(~d)
    D = np.cumsum(d)
    fdr_est = (D + correction) / np.maximum(T, 1)
    q = np.minimum.accumulate(fdr_est[::-1])[::-1]
    good = q <= fdr_threshold
    return float(s[good][-1]) if good.any() else None


# UniMod:21 monoisotopic mass. Sage normally keeps the modification mass
# unchanged and reports precursor isotope_error separately, but some exports
# encode isotope satellites directly in the peptide bracket. Accept both
# representations numerically; charge and isotope_error are never filters.
PHOSPHO_MASS = 79.966331
ISOTOPE_MASS = 1.003355
PHOSPHO_MASS_TOLERANCE = 0.02  # absolute mass tolerance in Da
MAX_PHOSPHO_ISOTOPE = 3

_MOD_BRACKET_RE = re.compile(r"\[([^\[\]]+)\]")
_NUMERIC_MASS_RE = re.compile(
    r"^[+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?\s*(?:Da)?$",
    flags=re.IGNORECASE,
)


def _parse_numeric_mass(content) -> Optional[float]:
    """Parse a numeric bracket mass without relying on its text formatting."""
    if content is None or isinstance(content, (list, tuple, set, dict)):
        return None
    text = str(content).strip()
    if not _NUMERIC_MASS_RE.fullmatch(text):
        return None
    try:
        mass = float(text.replace(",", ".").rstrip("dDaA").strip())
    except ValueError:
        return None
    return mass if np.isfinite(mass) else None


def _is_phospho_mass(content,
                     mass_tolerance: float = PHOSPHO_MASS_TOLERANCE) -> bool:
    """True for phospho and +/- 13C isotope-satellite bracket masses."""
    mass = _parse_numeric_mass(content)
    if mass is None:
        return False
    n = int(round((mass - PHOSPHO_MASS) / ISOTOPE_MASS))
    expected_mass = PHOSPHO_MASS + n * ISOTOPE_MASS
    return (abs(n) <= MAX_PHOSPHO_ISOTOPE
            and abs(mass - expected_mass) <= mass_tolerance)


def phospho_peptide_mask(
        peptides: pd.Series,
        mass_tolerance: float = PHOSPHO_MASS_TOLERANCE) -> np.ndarray:
    """
    Boolean mask of peptides carrying at least one phospho mass bracket.

    Matching is based on absolute mass error in Da, not on an exact string.
    Signed/unsigned decimals, scientific notation, decimal commas and an
    optional ``Da`` suffix are accepted. Other modification masses, including
    TMT and carbamidomethyl, are ignored.
    """
    if not np.isfinite(mass_tolerance) or mass_tolerance < 0:
        raise ValueError("mass_tolerance must be a finite non-negative number")
    return peptides.fillna("").astype(str).map(
        lambda p: any(
            _is_phospho_mass(content, mass_tolerance=mass_tolerance)
            for content in _MOD_BRACKET_RE.findall(p)
        )
    ).to_numpy(dtype=bool)


def _strip_mods_except_phospho(peptide: str) -> str:
    """Keep amino-acid letters and only phospho/isotope mass brackets."""
    s = str(peptide)
    out = []
    i = 0
    while i < len(s):
        ch = s[i]
        if "A" <= ch <= "Z":
            out.append(ch)
            i += 1
        elif ch == "[":
            j = s.find("]", i + 1)
            if j == -1:
                i += 1
                continue
            content = s[i + 1:j]
            if _is_phospho_mass(content):
                out.append(s[i:j + 1])
            i = j + 1
        else:
            i += 1
    return "".join(out)


def add_sage_peptide_columns(df: pd.DataFrame,
                             peptide_col: str = "peptide") -> pd.DataFrame:
    out = df.copy()
    if peptide_col not in out.columns:
        raise KeyError(f"Sage peptide column '{peptide_col}' not found.")
    out["peptide_clean"] = out[peptide_col].astype(str).str.replace(r"[^A-Z]", "", regex=True)
    out["peptide_phospho"] = out[peptide_col].astype(str).map(
        _strip_mods_except_phospho)
    return out


def _phospho_mod_offsets(peptide_phospho: str) -> List[int]:
    """
    Return offsets of phospho modifications as the number of residues preceding
    the mod bracket. With 0-based protein start (seq.find), start + offset is
    the conventional 1-based protein position.
    """
    s = str(peptide_phospho)
    offsets = []
    aa_count = 0
    i = 0
    while i < len(s):
        ch = s[i]
        if "A" <= ch <= "Z":
            aa_count += 1
            i += 1
        elif ch == "[":
            j = s.find("]", i + 1)
            if j == -1:
                break
            content = s[i + 1:j]
            if _is_phospho_mass(content):
                offsets.append(aa_count)
            i = j + 1
        else:
            i += 1
    return offsets


def map_mod_positions(results: pd.DataFrame,
                      fasta_dict: Dict[str, str],
                      all_proteins: bool = False,
                      mod_name: str = "Phospho") -> pd.DataFrame:
    """Map Sage modified peptides to protein positions without bracket-shift bugs."""
    rows = []
    for row in results.itertuples(index=False):
        clean_pep = getattr(row, "peptide_clean", None)
        pep_ph = getattr(row, "peptide_phospho", None)
        if not clean_pep or not pep_ph:
            continue
        offsets = _phospho_mod_offsets(pep_ph)
        if not offsets:
            continue
        prot_ids = _split_proteins(getattr(row, "proteins", ""))
        if not prot_ids:
            continue
        if not all_proteins:
            prot_ids = prot_ids[:1]
        base = row._asdict()
        base.pop("proteins", None)
        for prot_id in prot_ids:
            seq = fasta_dict.get(prot_id)
            if not seq:
                continue
            start = seq.find(clean_pep)
            if start == -1:
                continue
            for off in offsets:
                rec = dict(base)
                rec["protein"] = prot_id
                rec["position_in_protein"] = int(start + off)
                rec["peptide"] = pep_ph
                rec["Modification"] = mod_name
                rows.append(rec)
    return pd.DataFrame(rows)


def samples_annotation_sage(full_df: pd.DataFrame, group_df_link: str) -> pd.DataFrame:
    """Sage variant of sample annotation with dynamic TMT_groupN parsing.

    The merge key is the file STEM (basename without extension) on both
    sides: the PSM table carries full Sage filenames ('...fr03.mzML',
    matching tmt.tsv), while grouping files are usually written with
    extension-less stems ('...fr03') — matching on the raw strings would
    silently leave every file unannotated. The original 'file_name' of the
    PSM table is kept unchanged for the downstream steps.
    """
    if full_df.empty:
        return full_df
    df = full_df.copy()
    if "file_name" not in df.columns and "filename" in df.columns:
        df = df.rename(columns={"filename": "file_name"})
    if "file_name" not in df.columns:
        raise KeyError("Sage results need a 'filename' or 'file_name' column.")

    try:
        group_df = pd.read_csv(group_df_link, sep=None, engine="python")
    except Exception as e:
        raise RuntimeError(f"Error reading grouping file {group_df_link}: {e}")
    if "file_name" not in group_df.columns and "filename" in group_df.columns:
        group_df = group_df.rename(columns={"filename": "file_name"})
    if "file_name" not in group_df.columns or "batch" not in group_df.columns:
        raise KeyError("Grouping file must contain 'file_name' and 'batch' columns.")

    def _stem_key(s) -> str:
        return os.path.splitext(os.path.basename(str(s)))[0]

    df["_merge_stem"] = df["file_name"].map(_stem_key)
    group_df["_merge_stem"] = group_df["file_name"].map(_stem_key)
    dup = group_df["_merge_stem"].duplicated()
    if dup.any():
        raise ValueError(
            "Grouping file has duplicate file stems "
            f"{sorted(group_df.loc[dup, '_merge_stem'].unique())[:5]} — "
            "the file<->sample correspondence must be unambiguous.")
    merged = df.merge(group_df.drop(columns=["file_name"]),
                      how="left", on="_merge_stem")
    merged = merged.drop(columns=["_merge_stem"])
    group_cols = [c for c in merged.columns if re.fullmatch(r"TMT_group\d+", str(c))]
    if not group_cols:
        raise KeyError("Grouping file must contain at least TMT_group1/TMT_group2 columns.")
    missing = merged.loc[merged[group_cols[0]].isna(), "file_name"].nunique()
    if missing:
        logger.warning(f"There are no annotations for {missing} files.")
    merged = merged[merged[group_cols[0]].notna()].copy()
    for c in group_cols + (["mix_channels"] if "mix_channels" in merged.columns else []):
        merged[c] = merged[c].map(_parse_channel_cell)
    merged["batch"] = merged["batch"].astype(int)
    return merged


def _sage_result_dirs(sage_dir: str, results_filename: str, tmt_filename: str) -> List[str]:
    if os.path.isfile(os.path.join(sage_dir, results_filename)) and \
       os.path.isfile(os.path.join(sage_dir, tmt_filename)):
        return [sage_dir]
    dirs = []
    for d in sorted(glob.glob(os.path.join(sage_dir, "*"))):
        if os.path.isdir(d) and os.path.isfile(os.path.join(d, results_filename)) and \
           os.path.isfile(os.path.join(d, tmt_filename)):
            dirs.append(d)
    return dirs


def prepare_sage_phospho(sage_dir: str,
                         grouping_file: str,
                         fasta_file: str,
                         fdr_threshold: float = 0.05,
                         results_filename: str = "results.sage.tsv",
                         tmt_filename: str = "tmt.tsv",
                         intensity_prefix: str = "tmt_",
                         fdr_method: str = "pooled_phospho",
                         score_column: str = "sage_discriminant_score",
                         decoy_regex: str = r"DECOY|rev_",
                         mod_name: str = "Phospho",
                         map_all_proteins: bool = False,
                         min_hits_for_fdr_calc: int = 20) -> pd.DataFrame:
    """
    Build annotated_df for the Sage/enriched-PTM branch.

    FDR schemes (fdr_method):
      - 'pooled_phospho' (default): phospho PSMs are selected BEFORE FDR
        estimation; their scores are pooled over ALL result folders and an
        experiment-wide target-decoy q-value curve with the "+1" correction
        (Levitsky et al., JPR 2017) is built for the phospho subgroup. The
        subgroup gets its own curve when it has >= min_hits_for_fdr_calc PSMs
        and >= 1 decoy, otherwise the transferred global (all-PSM) threshold
        is used -- the same subgroup scheme as the pepXML branch
        (Fu & Qian, MCP 2014).
      - 'discriminant_score': pooled experiment-wide threshold computed on
        ALL PSMs; the phospho subset is filtered after FDR, so the phospho
        subgroup FDR itself is not controlled.
      - 'spectrum_peptide_q': filter on Sage's own spectrum_q/peptide_q.
        Valid experiment-wide only when Sage was run once over all files;
        for per-file runs these are per-file q-values.

    Phospho PSMs are always selected automatically by numeric bracket mass:
    79.966331 Da and its +/- 13C isotope satellites (up to three, tolerance
    0.02 Da). All charge states and Sage isotope_error values are eligible;
    there is no user-supplied modification regex or require-mod switch.

    Output columns include: file_name, scannr, batch, TMT_group*, mix_channels,
    protein, position_in_protein, peptide (= modified peptide), peptide_clean,
    peptide_phospho, charge, isotope_error, Modification and raw tmt_* columns.
    """
    result_dirs = _sage_result_dirs(sage_dir, results_filename, tmt_filename)
    if not result_dirs:
        raise FileNotFoundError(
            f"No Sage result folders with {results_filename} and {tmt_filename} found in {sage_dir}")

    fasta_dict = load_fasta_dict(fasta_file)
    all_mapped = []
    fdr_method = str(fdr_method or "pooled_phospho").strip().lower()

    # Pass 1 (pooled methods): pool the scores of ALL Sage runs and compute
    # an experiment-wide q-value threshold with the "+1" correction. When Sage
    # is run file-by-file, its spectrum_q/peptide_q are per-file q-values and
    # do not control the pooled FDR; the pooled threshold restores
    # experiment-wide control. For 'pooled_phospho' the phospho-containing
    # PSMs are selected BEFORE FDR estimation and get their own target-decoy
    # curve (transferred global threshold when the subgroup is too small) --
    # the same subgroup scheme as the pepXML branch. Only the peptide, score
    # and protein columns are read, so memory use stays tiny.
    discr_threshold = None
    if fdr_method in ("pooled_phospho", "discriminant_score"):
        logger.info("Pass 1/2: pooling Sage scores for experiment-wide FDR...")
        pooled_scores, pooled_decoy = [], []
        phos_scores, phos_decoy = [], []
        for d in result_dirs:
            try:
                usecols = ["peptide", score_column, "proteins"] \
                    if fdr_method == "pooled_phospho" else [score_column, "proteins"]
                slim = pd.read_csv(os.path.join(d, results_filename), sep="\t",
                                   usecols=usecols)
            except Exception as e:
                logger.warning(f"Cannot read scores from {d}: {e}")
                continue
            s = pd.to_numeric(slim[score_column], errors="coerce").to_numpy(dtype=float)
            dec = slim["proteins"].astype(str).str.contains(
                decoy_regex, case=False, regex=True).to_numpy(dtype=bool)
            pooled_scores.append(s)
            pooled_decoy.append(dec)
            if fdr_method == "pooled_phospho":
                phos = phospho_peptide_mask(slim["peptide"])
                phos_scores.append(s[phos])
                phos_decoy.append(dec[phos])
        if fdr_method == "pooled_phospho" and phos_scores:
            ps = np.concatenate(phos_scores)
            pdec = np.concatenate(phos_decoy)
            finite = np.isfinite(ps)
            n_phos = int(finite.sum())
            n_phos_decoy = int(pdec[finite].sum())
            if n_phos >= min_hits_for_fdr_calc and n_phos_decoy >= 1:
                discr_threshold = discriminant_score_threshold(
                    ps, pdec, fdr_threshold)
                if discr_threshold is not None:
                    logger.info(f"Phospho subgroup: {n_phos} PSMs ({n_phos_decoy} decoys) "
                                f"-> own experiment-wide q-value curve.")
                else:
                    logger.warning("Phospho subgroup q-value curve cannot resolve the "
                                   f"requested FDR {fdr_threshold}; trying the global curve.")
        if discr_threshold is None and pooled_scores:
            discr_threshold = discriminant_score_threshold(
                np.concatenate(pooled_scores), np.concatenate(pooled_decoy), fdr_threshold)
            if discr_threshold is not None and fdr_method == "pooled_phospho":
                logger.warning("Using the transferred global (all-PSM) threshold for the "
                               "phospho subgroup (Fu & Qian, MCP 2014).")
        if discr_threshold is None:
            logger.warning("Pooled score-based FDR could not resolve the requested "
                           "threshold (too few decoys). No PSMs will pass this filter.")
        else:
            logger.info(f"Pooled score threshold at FDR {fdr_threshold}: "
                        f"{discr_threshold:.4f}")

    for i, d in enumerate(result_dirs):
        logger.info(f"Sage preprocessing [{i + 1}/{len(result_dirs)}]: {d}")
        results = pd.read_csv(os.path.join(d, results_filename), sep="\t", low_memory=False)
        if "is_decoy" not in results.columns:
            results["is_decoy"] = results["proteins"].astype(str).str.contains(
                decoy_regex, case=False, regex=True)

        if fdr_method in ("pooled_phospho", "discriminant_score"):
            if discr_threshold is None:
                filtered = results.iloc[0:0].copy()
            else:
                if fdr_method == "pooled_phospho":
                    # The pass-1 FDR curve was estimated on phospho PSMs only,
                    # so exactly this subgroup must be thresholded here.
                    results = results[phospho_peptide_mask(results["peptide"])].copy()
                filtered = results[(results[score_column] >= discr_threshold) &
                                   (~results["is_decoy"])].copy()
        else:
            needed = {"spectrum_q", "peptide_q"}
            if not needed.issubset(results.columns):
                logger.warning(f"{needed} not found in {d}; falling back to discriminant_score FDR.")
                filtered = target_decoy_filter(results, fdr_threshold=fdr_threshold,
                                               score_column=score_column, decoy_regex=decoy_regex)
            else:
                filtered = results[(results["spectrum_q"] <= fdr_threshold) &
                                   (results["peptide_q"] <= fdr_threshold) &
                                   (~results["is_decoy"])].copy()

        # Phospho enrichment always analyses phospho PSMs.  Selection is
        # numeric (79.966331 and isotope satellites), independent of charge,
        # precursor isotope_error and the textual mass formatting.
        filtered = filtered[phospho_peptide_mask(filtered["peptide"])].copy()
        filtered = add_sage_peptide_columns(filtered, peptide_col="peptide")
        if filtered.empty:
            logger.warning(f"No PSMs left after filtering in {d}")
            continue

        annot_df = samples_annotation_sage(filtered, grouping_file)

        tmt = pd.read_csv(os.path.join(d, tmt_filename), sep="\t", low_memory=False)
        if "file_name" not in tmt.columns and "filename" in tmt.columns:
            tmt = tmt.rename(columns={"filename": "file_name"})
        intensity_cols = [c for c in tmt.columns if str(c).startswith(intensity_prefix)]
        if not intensity_cols:
            raise KeyError(f"No '{intensity_prefix}*' reporter columns found in {os.path.join(d, tmt_filename)}")
        for key in ("file_name", "scannr"):
            if key not in annot_df.columns or key not in tmt.columns:
                raise KeyError(f"Merge key '{key}' must be present in both Sage results and {tmt_filename}.")
        annot_df["scannr"] = annot_df["scannr"].astype(str)
        tmt["scannr"] = tmt["scannr"].astype(str)
        annot_df["file_name"] = annot_df["file_name"].astype(str)
        tmt["file_name"] = tmt["file_name"].astype(str)
        tmt_small = tmt[["file_name", "scannr"] + intensity_cols].copy()
        merged = annot_df.merge(tmt_small, on=["file_name", "scannr"], how="inner")
        if merged.empty:
            logger.warning(f"No PSMs matched between results.sage.tsv and tmt.tsv in {d}")
            continue
        all_mapped.append(merged)

    if not all_mapped:
        return pd.DataFrame()
    full_results = pd.concat(all_mapped, ignore_index=True)
    if "isotope_error" not in full_results.columns:
        full_results["isotope_error"] = 0
    mapped = map_mod_positions(full_results, fasta_dict,
                               all_proteins=map_all_proteins,
                               mod_name=mod_name)
    if mapped.empty:
        logger.warning("No modified positions could be mapped to the FASTA.")
    return mapped
