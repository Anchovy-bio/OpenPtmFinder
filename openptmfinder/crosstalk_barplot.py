"""PTM site-sharing analysis and Plotly figures for the HTML report.

Experimental site sharing means that two or more distinct PTM classes are
observed at the same protein residue across the identification catalogue. It
does not mean simultaneous modification of one molecule or prove functional
cross-talk. Database site sharing is calculated from iPTMnet and dbPTM
annotations at the same final coordinate.

Input files (at least one is required):
  iptmnet_positions.csv — catalogue rows with final/rescued coordinates and
      iPTMnet classes at the exact site.
  dbptm_positions.csv — catalogue rows with raw dbPTM classes at the exact
      site; window-only matches are not treated as exact-site evidence.

The exported tables contain complete results. Minimum support and enrichment
thresholds affect only the displayed bars and heatmap cells.
"""

from __future__ import annotations

import os
import re
from collections import Counter, defaultdict
from itertools import combinations
from typing import Dict, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go

try:  # package import
    from .dbptm_annotation import normalize_dbptm_type
    from .ptm_annotation import GLYCO_CLASSES, MOD_MAPPING, normalize_mod
except ImportError:  # standalone usage
    from dbptm_annotation import normalize_dbptm_type
    from ptm_annotation import GLYCO_CLASSES, MOD_MAPPING, normalize_mod

_CLASS_CANON = {
    c.lower(): c for c in (set(MOD_MAPPING.values()) | set(GLYCO_CLASSES))
}


def canonical_ptm_class(label) -> Optional[str]:
    """One class vocabulary for the study and the databases.

    Pipeline's normalize_mod first (raw Unimod labels -> broad PTM
    classes, residue markers stripped, glycan-composition fallback), then
    a case-insensitive match to the known-class vocabulary so that e.g.
    'phosphorylation' and 'Phosphorylation' are the SAME class.
    Unmapped labels are kept as-is (mirroring the pipeline: they are
    never DB-matched) instead of being silently dropped.
    """
    if not isinstance(label, str) or not label.strip():
        return None
    cls = normalize_mod(label.strip())
    if cls is None:
        return None
    return _CLASS_CANON.get(cls.lower(), cls)


IPTMNET_CACHE = "iptmnet_positions.csv"
DBPTM_CACHE = "dbptm_positions.csv"
REFERENCE_LABEL = "reference"

# Stacked-bar segments (column, legend label, color) — publication wording.
SEGMENTS = (
    ("study_only", "Study only", "skyblue"),
    ("study_db", "Study + PTM databases", "red"),
    ("db_only", "PTM databases only", "mediumseagreen"),
)

ANY_RESIDUE = "*"
SITE_INDEX_NAMES = ["id_prot", "position", "residue"]


# ---------------------------------------------------------------------------
# FASTA-derived residue annotation
# ---------------------------------------------------------------------------

def load_fasta_sequences(fasta_file: str) -> Dict[str, str]:
    """Load FASTA sequences keyed by UniProt accession (or first header token).

    UniProt ``sp|ACC|ENTRY`` / ``tr|ACC|ENTRY`` headers, including decoy
    prefixes, are supported.  Duplicate accessions keep the first sequence,
    matching the pipeline's FASTA-dictionary convention.
    """
    sequences: Dict[str, str] = {}
    header = None
    chunks = []

    def save_record():
        if header is None:
            return
        match = re.match(r"^(?:DECOY_\|?|rev_)?(?:sp|tr)\|([^|]+)\|", header)
        accession = (match.group(1) if match else header.split()[0])
        if accession and accession not in sequences:
            sequences[accession] = "".join(chunks).upper()

    with open(fasta_file, "r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line.startswith(">"):
                save_record()
                header = line[1:]
                chunks = []
            elif line:
                chunks.append(line)
        save_record()
    if not sequences:
        raise ValueError(f"Could not read sequences from FASTA: {fasta_file}")
    return sequences


def residue_series(id_prot: pd.Series, position: pd.Series,
                   sequences: Dict[str, str]) -> pd.Series:
    """Return the FASTA residue at each (protein, 1-based position)."""
    cache = {}
    values = []
    for prot, pos in zip(id_prot.astype(str), position):
        key = (prot, int(pos))
        if key not in cache:
            seq = sequences.get(prot)
            cache[key] = (seq[key[1] - 1].upper()
                          if seq is not None and 1 <= key[1] <= len(seq)
                          else None)
        values.append(cache[key])
    return pd.Series(values, index=id_prot.index, dtype="string")


def attach_residue(df: pd.DataFrame, position: pd.Series,
                   sequences: Optional[Dict[str, str]],
                   residue_aware: bool, db: str) -> pd.DataFrame:
    """Attach the final-coordinate residue, failing on incomplete annotation."""
    if not residue_aware:
        return df.assign(_residue=ANY_RESIDUE)
    residues = residue_series(df["id_prot"], position, sequences)
    missing = residues.isna()
    if missing.any():
        examples = (df.loc[missing, "id_prot"].astype(str) + ":" +
                    position.loc[missing].astype(str)).head(5).tolist()
        raise ValueError(
            f"{db}: FASTA residue could not be determined for "
            f"{int(missing.sum())} rows. Examples: {examples}. "
            "Check the FASTA/coordinates or use residue_aware=False.")
    return df.assign(_residue=residues)


# ---------------------------------------------------------------------------
# Loading and normalization helpers
# ---------------------------------------------------------------------------

def _truthy(series: pd.Series) -> pd.Series:
    """Interpret bools, 0/1 and CSV strings such as 'True'/'False'."""
    if series.dtype == bool:
        return series.fillna(False)
    return series.astype(str).str.strip().str.lower().isin(("true", "1", "yes"))


def _split_classes(value) -> list:
    """';'-joined class list -> list of stripped non-empty classes."""
    if not isinstance(value, str) or not value.strip():
        return []
    return [c.strip() for c in value.split(";") if c.strip()]


def _load_cache(path: str, db: str) -> pd.DataFrame:
    """Read a positions cache, drop excluded/reference rows, coerce types."""
    df = pd.read_csv(path)
    required = {"id_prot", "position_in_protein", "Modification"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{db}: missing required columns {sorted(missing)}")
    df = df.copy()
    if "excluded" in df.columns:
        df = df[~_truthy(df["excluded"])]
    df = df[df["Modification"].astype(str) != REFERENCE_LABEL]
    df["position_in_protein"] = pd.to_numeric(
        df["position_in_protein"], errors="coerce")
    df = df.dropna(subset=["id_prot", "position_in_protein"])
    df["position_in_protein"] = df["position_in_protein"].round().astype("int64")
    return df.reset_index(drop=True)


def _final_position_iptmnet(df: pd.DataFrame, use_rescued: bool) -> pd.Series:
    """Final site coordinate: rescued position when available and requested."""
    pos = df["position_in_protein"].astype("float64")
    if use_rescued and "rescued_position" in df.columns:
        rescued = pd.to_numeric(df["rescued_position"], errors="coerce")
        pos = rescued.fillna(pos)
    return pos.round().astype("int64")


def _row_class_iptmnet(df: pd.DataFrame) -> pd.Series:
    """Experimental class of a site row in the USER's vocabulary.

    rescued_ptm_type is the refined/validated class (always user
    vocabulary); rows without it (protein absent from the FASTA) fall back
    to the catalogue Modification label, which may still be a raw Unimod
    label — everything passes the pipeline's normalize_mod so the figure
    never splits one PTM across two spellings.
    """
    cls = df["Modification"].astype("string")
    if "rescued_ptm_type" in df.columns:
        cls = df["rescued_ptm_type"].astype("string").fillna(cls)
    return cls.map(canonical_ptm_class)


# ---------------------------------------------------------------------------
# Site -> class-set tables
# ---------------------------------------------------------------------------

def _empty_class_map() -> pd.Series:
    """Empty (protein, position, residue) -> class-set map."""
    idx = pd.MultiIndex.from_arrays([[], [], []], names=SITE_INDEX_NAMES)
    return pd.Series([], index=idx, dtype=object)


def _class_map(records: Dict[tuple, set]) -> pd.Series:
    """{site: classes} -> Series with a named three-level index."""
    if not records:
        return _empty_class_map()
    return pd.Series({k: frozenset(v) for k, v in records.items()},
                     dtype=object).rename_axis(SITE_INDEX_NAMES)

def experimental_classes_by_site(df: pd.DataFrame,
                                 use_rescued: bool = True) -> pd.Series:
    """(id_prot, final position, residue) -> observed PTM class set.

    Different Modification rows at one residue are independent observations
    (distinct mass shifts / localizations) — their pooling IS the
    experimental site-sharing signal.  One row per class, so
    multi-interpretation sites contribute only their primary label.
    """
    out = df.assign(_pos=_final_position_iptmnet(df, use_rescued),
                    _cls=_row_class_iptmnet(df))
    if "_residue" not in out.columns:
        out["_residue"] = ANY_RESIDUE
    out = out.dropna(subset=["_cls", "_residue"])
    grouped = out.groupby(["id_prot", "_pos", "_residue"])["_cls"].agg(
        lambda s: frozenset(s.astype(str)))
    grouped.index.set_names(SITE_INDEX_NAMES, inplace=True)
    return grouped


def iptmnet_db_classes_by_site(df: pd.DataFrame,
                               use_rescued: bool = True) -> pd.Series:
    """(id_prot, final position, residue) -> iPTMnet class set at the site.

    Non-rescued rows: all normalized iPTMnet classes at the exact position
    (iptm_ptm_types).  Rows rescued onto a database entry: the refined
    class of that entry (perhapse_ptm_type) — the only database evidence
    valid at the NEW coordinate.
    """
    df = df.assign(_pos=_final_position_iptmnet(df, use_rescued))
    if "_residue" not in df.columns:
        df["_residue"] = ANY_RESIDUE
    rescued_onto_db = pd.Series(False, index=df.index)
    if use_rescued and {"rescued_position", "perhapse_position"} <= set(df.columns):
        rescued = pd.to_numeric(df["rescued_position"], errors="coerce")
        perhapse = pd.to_numeric(df["perhapse_position"], errors="coerce")
        rescued_onto_db = rescued.notna() & perhapse.notna() & \
            (rescued == perhapse) & \
            (df["rescued_position"].astype("float64") !=
             df["position_in_protein"].astype("float64"))

    records: Dict[tuple, set] = {}

    def _add(idx, classes):
        classes = {c for c in (canonical_ptm_class(x) for x in classes)
                   if c is not None}
        if not classes:
            return
        key = (df.at[idx, "id_prot"], int(df.at[idx, "_pos"]),
               str(df.at[idx, "_residue"]))
        records.setdefault(key, set()).update(classes)

    plain = df.index[~rescued_onto_db]
    for idx in plain:
        _add(idx, _split_classes(df.at[idx, "iptm_ptm_types"])
             if "iptm_ptm_types" in df.columns else [])
    for idx in df.index[rescued_onto_db]:
        _add(idx, _split_classes(df.at[idx, "perhapse_ptm_type"])
             if "perhapse_ptm_type" in df.columns else [])

    return _class_map(records)


def dbptm_db_classes_by_site(df: pd.DataFrame) -> pd.Series:
    """(id_prot, position, residue) -> dbPTM class set at the site.

    dbptm_ptm_types holds RAW dbPTM labels; every label is mapped to the
    shared user vocabulary (normalize_dbptm_type) before pairing, so both
    databases speak one language.  dbPTM positions are already the final
    (post-rescue) ones; window-only perhapse matches are ignored because
    they describe a different residue.
    """
    records: Dict[tuple, set] = {}
    if "_residue" not in df.columns:
        df = df.assign(_residue=ANY_RESIDUE)
    if "dbptm_ptm_types" not in df.columns:
        return _empty_class_map()
    for idx, row in df.iterrows():
        # dbPTM raw label -> dbPTM vocabulary mapping -> the pipeline's
        # Unimod normalization: both passes are needed, the dbPTM mapper
        # returns unmapped labels unchanged (e.g. 'Phosphotyrosine').
        classes = {canonical_ptm_class(normalize_dbptm_type(c))
                   for c in _split_classes(row["dbptm_ptm_types"])}
        classes.discard(None)
        if classes:
            key = (row["id_prot"], int(row["position_in_protein"]),
                   str(row["_residue"]))
            records.setdefault(key, set()).update(classes)
    return _class_map(records)


def merge_class_maps(*class_maps: pd.Series) -> pd.Series:
    """Union of several site -> class-set maps (site lattices may differ)."""
    merged: Dict[tuple, set] = {}
    for class_map in class_maps:
        for key, classes in class_map.items():
            if classes:
                merged.setdefault(key, set()).update(classes)
    return _class_map(merged)


# ---------------------------------------------------------------------------
# Pair counting with support source
# ---------------------------------------------------------------------------

def pair_source_counts(study_classes: pd.Series,
                       db_classes: pd.Series) -> Dict[tuple, Counter]:
    """pair -> Counter(study_only / study+db / db_only), counted per site.

    A site supports a pair from the study side when >= 2 classes were
    OBSERVED there; from the DB side when the databases list >= 2 classes
    at that residue.  A site whose pair is seen in both lands in
    'study+db'.
    """
    counts: Dict[tuple, Counter] = defaultdict(Counter)
    all_sites = set(study_classes.index) | set(db_classes.index)
    for site in all_sites:
        study_mods = study_classes.get(site, frozenset()) or frozenset()
        db_mods = db_classes.get(site, frozenset()) or frozenset()
        study_pairs = {tuple(sorted(p)) for p in combinations(sorted(study_mods), 2)}
        db_pairs = {tuple(sorted(p)) for p in combinations(sorted(db_mods), 2)}
        for pair in study_pairs | db_pairs:
            if pair in study_pairs and pair in db_pairs:
                counts[pair]["study_db"] += 1
            elif pair in study_pairs:
                counts[pair]["study_only"] += 1
            else:
                counts[pair]["db_only"] += 1
    return counts


def pairs_dataframe(counts: Dict[tuple, Counter],
                    min_count: int = 0) -> pd.DataFrame:
    """Return pair-level site counts, optionally filtered by total support.

    The default is the complete table.  Plot-specific thresholds are applied
    separately in build_crosstalk_report and never limit the exported table.
    """
    rows = [{"pair": f"{a} | {b}",
             "study_only": c["study_only"],
             "study_db": c["study_db"],
             "db_only": c["db_only"],
             "total": c["study_only"] + c["study_db"] + c["db_only"]}
            for (a, b), c in counts.items()]
    out = pd.DataFrame(rows, columns=["pair", "study_only", "study_db",
                                      "db_only", "total"])
    out = out[out["total"] >= min_count]
    return (out.sort_values("total", ascending=True, kind="stable")
               .reset_index(drop=True))


def crosstalk_sites_dataframe(study_classes: pd.Series,
                              db_classes: pd.Series,
                              min_classes: int = 2) -> pd.DataFrame:
    """Per-site export: sites with cross-talk on either side."""
    rows = []
    all_sites = set(study_classes.index) | set(db_classes.index)
    for prot, pos, residue in sorted(all_sites):
        study_mods = study_classes.get((prot, pos, residue), frozenset()) or frozenset()
        db_mods = db_classes.get((prot, pos, residue), frozenset()) or frozenset()
        if len(study_mods) < min_classes and len(db_mods) < min_classes:
            continue
        rows.append({"id_prot": prot, "position": int(pos), "residue": residue,
                     "n_study_classes": len(study_mods),
                     "study_classes": ";".join(sorted(study_mods)),
                     "n_db_classes": len(db_mods),
                     "db_classes": ";".join(sorted(db_mods))})
    return pd.DataFrame(rows, columns=["id_prot", "position", "residue",
                                       "n_study_classes", "study_classes",
                                       "n_db_classes", "db_classes"])


# ---------------------------------------------------------------------------
# Plotly figures
# ---------------------------------------------------------------------------

def plot_crosstalk(pairs: pd.DataFrame) -> go.Figure:
    """Stacked horizontal bars of site support for each PTM-class pair."""
    fig = go.Figure()
    for column, label, color in SEGMENTS:
        values = pairs[column].astype(int)
        fig.add_trace(go.Bar(
            y=pairs["pair"], x=values, orientation="h", name=label,
            marker_color=color, marker_line=dict(color="white", width=0.7),
            text=values.where(values > 0, ""), textposition="inside",
            hovertemplate="%{y}<br>" + label + ": %{x} sites<extra></extra>"))
    fig.update_layout(
        barmode="stack", xaxis_title="Number of sites", yaxis_title="",
        height=max(460, 28 * len(pairs) + 250),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="center", x=0.5, traceorder="normal"),
        margin=dict(t=100, b=65, l=20, r=35),
        template="plotly_white", font=dict(size=13, color="#334155"))
    fig.update_xaxes(rangemode="tozero", tickformat=",d")
    fig.update_yaxes(automargin=True)
    return fig


def save_crosstalk_svg(pairs: pd.DataFrame, output_svg: str) -> Optional[str]:
    """Save the displayed PTM-class support bars as an editable vector SVG."""
    if pairs is None or pairs.empty:
        return None
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(os.path.abspath(output_svg)), exist_ok=True)
    longest_label = max(len(str(label)) for label in pairs['pair'])
    height = max(4.6, 0.32 * len(pairs) + 2.4)
    width = max(8.0, min(18.0, 4.5 + 0.13 * longest_label))
    with plt.rc_context({'svg.fonttype': 'none'}):
        fig, ax = plt.subplots(figsize=(width, height))
        y = np.arange(len(pairs))
        left = np.zeros(len(pairs), dtype=float)
        for column, label, color in SEGMENTS:
            values = pairs[column].astype(int).to_numpy()
            ax.barh(y, values, left=left, color=color, edgecolor='white',
                    linewidth=0.7, label=label, height=0.82)
            for yi, value, start in zip(y, values, left):
                if value > 0:
                    ax.text(start + value / 2, yi, str(int(value)),
                            ha='center', va='center', fontsize=8,
                            color='#1f2937')
            left += values
        ax.set_yticks(y)
        ax.set_yticklabels(pairs['pair'], fontsize=9)
        ax.set_xlabel('Number of sites', fontsize=11)
        ax.set_xlim(left=0)
        ax.xaxis.grid(True, color='#e2e8f0', linewidth=0.7)
        ax.set_axisbelow(True)
        for side in ('top', 'right', 'left'):
            ax.spines[side].set_visible(False)
        ax.spines['bottom'].set_color('#94a3b8')
        ax.tick_params(axis='y', length=0)
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=3,
                  frameon=False, fontsize=9)
        fig.tight_layout()
        fig.savefig(output_svg, format='svg', bbox_inches='tight')
        plt.close(fig)
    return output_svg


# ---------------------------------------------------------------------------
# Co-occurrence enrichment (association-rule lift)
# ---------------------------------------------------------------------------

def _site_residue(site) -> str:
    """Residue component of a site key; '*' for legacy two-level keys."""
    return str(site[2]) if isinstance(site, tuple) and len(site) >= 3 \
        else ANY_RESIDUE


def cooccurrence_matrices(classes_by_site: pd.Series):
    """Observed site sharing and residue-adjusted log2 lift.

    Off-diagonal counts are sites carrying BOTH classes across the study;
    diagonal counts are sites carrying the class.  Expected overlap is
    calculated separately within every amino-acid stratum as
    n_class1_residue * n_class2_residue / n_sites_residue and then summed
    across residues.  Thus enrichment cannot arise merely because two PTM
    classes have different global amino-acid distributions.

    Cells without observed overlap are NaN (no pseudocount/infinities).
    The legacy index with residue='*' reduces exactly to the original
    unstratified association-rule lift.

    Returns (counts: DataFrame, log2_enrichment: DataFrame, n_sites: int).
    """
    mods_all = sorted({m for mods in classes_by_site for m in mods or ()})
    n_mods = len(mods_all)
    idx = {m: i for i, m in enumerate(mods_all)}
    co = np.zeros((n_mods, n_mods), dtype=float)
    expected = np.zeros((n_mods, n_mods), dtype=float)
    residue_data = {}
    n_sites = 0

    for site, mods in classes_by_site.items():
        if not mods:
            continue
        residue = _site_residue(site)
        data = residue_data.setdefault(
            residue, {"n_sites": 0,
                      "marginals": np.zeros(n_mods, dtype=float)})
        data["n_sites"] += 1
        n_sites += 1
        for m in mods:
            co[idx[m], idx[m]] += 1
            data["marginals"][idx[m]] += 1
        for a, b in combinations(sorted(mods), 2):
            co[idx[a], idx[b]] += 1
            co[idx[b], idx[a]] += 1

    for data in residue_data.values():
        n_residue = data["n_sites"]
        if n_residue:
            marginals = data["marginals"]
            expected += np.outer(marginals, marginals) / n_residue

    counts = pd.DataFrame(co, index=mods_all, columns=mods_all)
    log2_enr = np.full_like(co, np.nan)
    valid = (co > 0) & (expected > 0)
    log2_enr[valid] = np.log2(co[valid] / expected[valid])
    log2_enrichment = pd.DataFrame(log2_enr, index=mods_all, columns=mods_all)
    return counts, log2_enrichment, n_sites


def _bh_qvalues(pvalues: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR (monotone step-up)."""
    p = np.asarray(pvalues, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.minimum(ranked, 1.0)
    return q


def _cmh_test(tables):
    """Cochran-Mantel-Haenszel common OR and association p-value.

    Each table is [both, class1-only, class2-only, neither].  The CMH
    statistic tests association after stratifying by amino-acid residue.
    """
    from scipy.stats import chi2

    numerator_or = 0.0
    denominator_or = 0.0
    centered = 0.0
    variance = 0.0
    used = 0
    for both, only_a, only_b, neither in tables:
        n = both + only_a + only_b + neither
        if n <= 1:
            continue
        row_a = both + only_a
        row_b = only_b + neither
        col_a = both + only_b
        col_b = only_a + neither
        centered += both - row_a * col_a / n
        variance += row_a * row_b * col_a * col_b / (n * n * (n - 1))
        numerator_or += both * neither / n
        denominator_or += only_a * only_b / n
        used += 1
    p = float(chi2.sf(centered * centered / variance, 1)) if variance > 0 else np.nan
    if denominator_or > 0:
        odds = numerator_or / denominator_or
    else:
        odds = np.inf if numerator_or > 0 else np.nan
    return float(odds), p, used


def _format_residue_detail(details, key, digits=None):
    """Serialize per-residue values as 'K:value;S:value' for one CSV cell."""
    fields = []
    for detail in details:
        value = detail[key]
        if value is None or (isinstance(value, float) and not np.isfinite(value)):
            text = "NA"
        elif digits is not None:
            text = f"{value:.{digits}f}"
        else:
            text = str(int(value))
        fields.append(f"{detail['residue']}:{text}")
    return ";".join(fields)


def cooccurrence_stats(counts: pd.DataFrame, n_sites: int,
                       log2_enrichment: Optional[pd.DataFrame] = None,
                       alpha: float = 0.05,
                       min_count: int = 1,
                       classes_by_site: Optional[pd.Series] = None,
                       residue_aware: bool = True) -> pd.DataFrame:
    """Per-pair association test with BH adjustment.

    With residue_aware=True, a Cochran-Mantel-Haenszel test is calculated
    over residue-stratified 2x2 tables and the reported odds ratio is the
    CMH common odds ratio.  With residue_aware=False, the original pooled
    Fisher exact test is retained.  Pairs below min_count are not tested.
    Heatmap lift and the association test therefore use the same residue
    adjustment, but a displayed lift threshold is not itself evidence of
    statistical significance.

    Each output row remains one PTM-class pair.  The *_by_residue columns
    contain semicolon-separated 'residue:value' entries with observed
    overlap, class marginals, stratum sizes, and residue-specific log2 lift.
    'NA' denotes an undefined residue-specific lift
    (zero observed overlap or zero expectation).  expected_both is the sum
    of residue-specific expectations, so the overall log2_lift is directly
    reproducible as log2(n_both / expected_both).
    """
    from scipy.stats import fisher_exact

    if residue_aware and classes_by_site is None:
        raise ValueError("classes_by_site required for residue-stratified CMH tests")

    sites_by_residue = defaultdict(list)
    if residue_aware:
        for site, mods in classes_by_site.items():
            if mods:
                sites_by_residue[_site_residue(site)].append((site, mods))

    mods = list(counts.index)
    rows = []
    for i, a in enumerate(mods):
        n_a = int(counts.loc[a, a])
        for b in mods[i + 1:]:
            n_both = int(counts.loc[a, b])
            if n_both < min_count:
                continue
            n_b = int(counts.loc[b, b])
            residue_details = []
            if residue_aware:
                tables = []
                for residue in sorted(sites_by_residue):
                    residue_sites = sites_by_residue[residue]
                    n_residue = len(residue_sites)
                    shared_sites = [site for site, mods_at_site in residue_sites
                                    if a in mods_at_site and b in mods_at_site]
                    both = len(shared_sites)
                    n_a_residue = sum(a in mods_at_site
                                      for _, mods_at_site in residue_sites)
                    n_b_residue = sum(b in mods_at_site
                                      for _, mods_at_site in residue_sites)
                    if n_a_residue + n_b_residue == 0:
                        continue
                    only_a = n_a_residue - both
                    only_b = n_b_residue - both
                    neither = n_residue - both - only_a - only_b
                    expected_residue = n_a_residue * n_b_residue / n_residue
                    lift_residue = (np.log2(both / expected_residue)
                                    if both > 0 and expected_residue > 0 else np.nan)
                    tables.append((both, only_a, only_b, neither))
                    residue_details.append({
                        "residue": residue, "n_both": both,
                        "n_class_1": n_a_residue, "n_class_2": n_b_residue,
                        "n_sites": n_residue, "expected_both": expected_residue,
                        "log2_lift": lift_residue, "shared_sites": shared_sites})
                odds, p, n_strata = _cmh_test(tables)
                test_name = "CMH_residue"
                expected_both = sum(d["expected_both"] for d in residue_details)
            else:
                table = [[n_both, n_a - n_both],
                         [n_b - n_both, n_sites - n_a - n_b + n_both]]
                odds, p = fisher_exact(table)
                n_strata = 1
                test_name = "Fisher_exact"
                expected_both = n_a * n_b / n_sites if n_sites else np.nan
            log2_lift = (float(log2_enrichment.loc[a, b])
                         if log2_enrichment is not None else np.nan)
            row = {"class_1": a, "class_2": b, "pair": f"{a} | {b}",
                   "n_both": n_both, "n_class_1": n_a,
                   "n_class_2": n_b, "n_sites": n_sites,
                   "expected_both": expected_both,
                   "log2_lift": log2_lift, "odds_ratio": float(odds),
                   "p_value": float(p), "test": test_name,
                   "n_strata": n_strata}
            detail_columns = {
                "n_both_by_residue": ("n_both", None),
                "n_class_1_by_residue": ("n_class_1", None),
                "n_class_2_by_residue": ("n_class_2", None),
                "n_sites_by_residue": ("n_sites", None),
                "log2_lift_by_residue": ("log2_lift", 6),
            }
            for column, (key, digits) in detail_columns.items():
                row[column] = (_format_residue_detail(residue_details, key, digits)
                               if residue_aware else "")
            rows.append(row)
    columns = ["class_1", "class_2", "pair", "n_both", "n_class_1",
               "n_class_2", "n_sites", "expected_both", "log2_lift",
               "odds_ratio", "p_value", "test", "n_strata",
               "n_both_by_residue", "n_class_1_by_residue",
               "n_class_2_by_residue", "n_sites_by_residue",
               "log2_lift_by_residue", "q_value", "significant"]
    out = pd.DataFrame(rows)
    if out.empty:
        return pd.DataFrame(columns=columns)
    valid_p = np.isfinite(out["p_value"].to_numpy(dtype=float))
    out["q_value"] = np.nan
    if valid_p.any():
        out.loc[valid_p, "q_value"] = _bh_qvalues(
            out.loc[valid_p, "p_value"].to_numpy(dtype=float))
    out["significant"] = out["q_value"] < alpha
    return out[columns].sort_values(
        ["q_value", "n_both"], ascending=[True, False],
        na_position="last").reset_index(drop=True)


def plot_cooccurrence(counts: pd.DataFrame, log2_enrichment: pd.DataFrame,
                      min_count: int = 1, min_enrichment: float = 1.0,
                      vmax: float = 3.0,
                      residue_aware: bool = True) -> Optional[go.Figure]:
    """Lower-triangle Plotly heatmap of site-sharing log2 lift.

    Cells are displayed only when they pass both visual thresholds. Complete
    matrices and all pairwise tests remain available in the returned tables.
    """
    valid = ((counts >= min_count) &
             (log2_enrichment.abs() >= min_enrichment) &
             np.isfinite(log2_enrichment))
    np.fill_diagonal(valid.values, False)
    labels = [label for label in counts.index
              if valid.loc[label, :].any() or valid.loc[:, label].any()]
    if not labels:
        return None

    counts = counts.loc[labels, labels]
    plot_data = log2_enrichment.loc[labels, labels].where(
        valid.loc[labels, labels])
    upper = np.triu(np.ones(plot_data.shape, dtype=bool), k=0)
    plot_data = plot_data.mask(upper)
    cbar_label = ("Residue-adjusted log2 site-sharing lift"
                  if residue_aware else "log2 site-sharing lift")
    fig = go.Figure(go.Heatmap(
        z=plot_data.to_numpy(), x=labels, y=labels,
        customdata=counts.to_numpy(),
        colorscale="RdBu", reversescale=True,
        zmin=-vmax, zmax=vmax, zmid=0,
        xgap=1, ygap=1,
        colorbar=dict(
            title=dict(text=cbar_label, side="right", font=dict(size=12)),
            len=0.72, y=0.5, yanchor="middle"),
        hovertemplate=("Class 1: %{y}<br>Class 2: %{x}<br>"
                       "Shared sites: %{customdata}<br>"
                       "log2 lift: %{z:.2f}<extra></extra>")))
    fig.update_layout(
        title="Observed PTM site-sharing enrichment",
        height=max(460, 42 * len(labels) + 190),
        margin=dict(t=70, b=150, l=20, r=80),
        template="plotly_white", font=dict(size=13, color="#334155"),
        xaxis=dict(tickangle=90, automargin=True, scaleanchor="y",
                   scaleratio=1, constrain="domain"),
        yaxis=dict(automargin=True, autorange="reversed",
                   constrain="domain"))
    return fig


# ---------------------------------------------------------------------------
# Top-level entry point
# ---------------------------------------------------------------------------

def build_crosstalk_report(results_dir: str,
                           min_count: int = 5,
                           use_rescued: bool = False,
                           fasta_file: Optional[str] = None,
                           residue_aware: bool = True,
                           enrichment_side: str = "study",
                           min_enrichment: float = 1.0,
                           min_enrichment_count: int = 1,
                           fdr_alpha: float = 0.05,
                           include_db_only: bool = False) -> dict:
    """Compute site-sharing tables and Plotly figures.

    Display filters never reduce the complete result tables. ``use_rescued``
    must match the main pipeline's ``iptmnet_rescue`` setting so that the
    figure and differential analysis use the same final coordinates.

    Args:
        results_dir: Directory containing the database-annotation caches.
        min_count: Minimum total site support for a displayed bar.
        use_rescued: Use rescued iPTMnet coordinates and refined PTM classes.
        fasta_file: FASTA used to determine the residue at every final site.
        residue_aware: Stratify enrichment and tests by residue type. Requires
            ``fasta_file``; otherwise pooled Fisher tests are used.
        enrichment_side: Study, database, or no enrichment heatmap.
        min_enrichment: Minimum absolute log2 lift for a displayed cell.
        min_enrichment_count: Minimum shared-site count for a displayed cell.
        fdr_alpha: BH-FDR threshold in the complete pairwise statistics table.
        include_db_only: Include database-only pairs in the bar figure.

    Returns:
        Complete pair/site/matrix/statistics tables, display-specific pair
        rows, Plotly figures, site totals, and the analysis settings.
    """
    if min_count < 0 or min_enrichment_count < 0:
        raise ValueError("Display support thresholds must be non-negative")
    if not 0 < fdr_alpha < 1:
        raise ValueError("fdr_alpha must be between 0 and 1")

    iptm_path = os.path.join(results_dir, IPTMNET_CACHE)
    dbptm_path = os.path.join(results_dir, DBPTM_CACHE)
    have_iptm = os.path.isfile(iptm_path)
    have_dbptm = os.path.isfile(dbptm_path)
    if not (have_iptm or have_dbptm):
        raise FileNotFoundError(
            f"Neither {IPTMNET_CACHE} nor {DBPTM_CACHE} was found in {results_dir}")
    if residue_aware and not fasta_file:
        raise ValueError("fasta_file is required when residue_aware=True")
    sequences = load_fasta_sequences(fasta_file) if residue_aware else None

    study_classes = _empty_class_map()
    db_maps = []
    if have_iptm:
        iptm = _load_cache(iptm_path, "iPTMnet")
        iptm_pos = _final_position_iptmnet(iptm, use_rescued)
        iptm = attach_residue(
            iptm, iptm_pos, sequences, residue_aware, "iPTMnet")
        study_classes = experimental_classes_by_site(
            iptm, use_rescued=use_rescued)
        db_maps.append(iptmnet_db_classes_by_site(
            iptm, use_rescued=use_rescued))
    if have_dbptm:
        dbptm = _load_cache(dbptm_path, "dbPTM")
        dbptm = attach_residue(
            dbptm, dbptm["position_in_protein"], sequences,
            residue_aware, "dbPTM")
        db_maps.append(dbptm_db_classes_by_site(dbptm))
        if not have_iptm:
            # dbPTM positions are already final in a pipeline output. Catalogue
            # labels still provide the study side when iPTMnet was not run.
            study_classes = dbptm.groupby(
                ["id_prot", "position_in_protein", "_residue"])[
                "Modification"].agg(lambda values: frozenset(
                    c for c in (canonical_ptm_class(x)
                                for x in values.astype(str))
                    if c is not None))
            study_classes.index.set_names(SITE_INDEX_NAMES, inplace=True)
    db_classes = merge_class_maps(*db_maps)

    pairs = pairs_dataframe(pair_source_counts(study_classes, db_classes))
    pairs_plot = pairs[pairs["total"] >= min_count].reset_index(drop=True)
    if not include_db_only and not pairs_plot.empty:
        pairs_plot = pairs_plot[
            (pairs_plot["study_only"] + pairs_plot["study_db"]) > 0
        ].reset_index(drop=True)
    sites = crosstalk_sites_dataframe(study_classes, db_classes)

    study_sites = {
        key for key, value in study_classes.items() if value and len(value) >= 2
    }
    db_sites = {
        key for key, value in db_classes.items() if value and len(value) >= 2
    }
    n_sites = {
        "study": len(study_sites), "db": len(db_sites),
        "both": len(study_sites & db_sites),
    }
    fig = plot_crosstalk(pairs_plot) if not pairs_plot.empty else None

    co_counts = co_log2 = co_stats = fig_enrichment = None
    if enrichment_side != "none":
        side_map = {"study": study_classes, "db": db_classes}.get(
            enrichment_side)
        if side_map is None:
            raise ValueError(
                "enrichment_side must be 'study', 'db', or 'none'; "
                f"got {enrichment_side!r}")
        co_counts, co_log2, n_side_sites = cooccurrence_matrices(side_map)
        co_stats = cooccurrence_stats(
            co_counts, n_side_sites, log2_enrichment=co_log2,
            alpha=fdr_alpha, min_count=0, classes_by_site=side_map,
            residue_aware=residue_aware)
        fig_enrichment = plot_cooccurrence(
            co_counts, co_log2, min_count=min_enrichment_count,
            min_enrichment=min_enrichment, residue_aware=residue_aware)

    return {
        "pairs": pairs, "pairs_plot": pairs_plot, "sites": sites,
        "fig": fig, "n_sites": n_sites,
        "residue_aware": residue_aware, "use_rescued": use_rescued,
        "min_count": min_count, "include_db_only": include_db_only,
        "min_enrichment": min_enrichment,
        "min_enrichment_count": min_enrichment_count,
        "enrichment_side": enrichment_side, "fdr_alpha": fdr_alpha,
        "co_counts": co_counts, "co_log2_enrichment": co_log2,
        "co_stats": co_stats, "fig_enrichment": fig_enrichment,
    }


def export_crosstalk_tables(result: dict, output_dir: str) -> dict:
    """Write complete, unfiltered site-sharing tables and return their paths."""
    tables = {
        "pairs": (result["pairs"], "crosstalk_pairs.csv", False),
        "sites": (result["sites"], "crosstalk_sites.csv", False),
        "cooccurrence_counts": (
            result["co_counts"], "crosstalk_cooccurrence_counts.csv", True),
        "cooccurrence_log2_lift": (
            result["co_log2_enrichment"],
            "crosstalk_cooccurrence_log2_lift.csv", True),
        "cooccurrence_stats": (
            result["co_stats"], "crosstalk_cooccurrence_stats.csv", False),
    }
    written = {}
    for key, (frame, filename, keep_index) in tables.items():
        if frame is None:
            continue
        path = os.path.join(output_dir, filename)
        if keep_index:
            frame.rename_axis("Modification").to_csv(path)
        else:
            frame.to_csv(path, index=False)
        written[key] = path
    return written
