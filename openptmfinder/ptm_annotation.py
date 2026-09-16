"""
ptm_annotation.py — iPTMnet-based annotation and position rescue of PTM sites.

Runs BEFORE the statistical analysis (whole-proteome branch only):

  1. Unique modified sites are collected from the PSM table (annotation is
     per unique site, NOT per PSM — this is orders of magnitude faster than
     row-wise apply/explode on the full PSM table).
  2. iPTMnet substrate entries are fetched per protein (multithreaded REST
     API queries — or, offline, selected from a locally downloaded ptm.txt
     dump; the mode is chosen by the iptmnet_source parameter). Proteins
     that return nothing (typically obsolete/secondary UniProt accessions,
     which iPTMnet does not know) are resolved through the SHARED UniProt
     ID-mapping cache (<output_dir>/uniprot_idmap.csv, computed once and
     reused by the dbPTM/SIGNOR annotations as well): iPTMnet is queried
     with the current accession, and the rows are relabelled with the
     ORIGINAL accession so they merge with the experimental table.
  3. Typed matching: a site is 'in_iPTM' if an iPTMnet entry of the SAME
     normalized PTM class sits at the exact position; 'perhapse_*' describes
     the nearest same-class entry within +/- window residues. Database PTM
     types are mapped to the USER's class vocabulary
     (normalize_iptmnet_type) — 'SUMOYLATION'/'Sumoylation' becomes
     'SUMOylation', never the other way round — so the perhapse/rescued
     columns and the refined 'Modification' values downstream always speak
     the user's classes.
  4. Sequence-based rescue: the position is validated against the FASTA
     sequence using per-class allowed residues. Invalid positions are moved
     to the iPTMnet suggestion (if any) or to the nearest chemically
     plausible residue within the window.

Output columns (one row per unique site):
    id_prot, position_in_protein, modified_peptide_x, mods,
    in_iPTM, perhapse_in_iPTM, perhapse_position, perhapse_ptm_type,
    rescued_position, rescued_ptm_type, rescue_shift

Python 3.10 compatible.
"""

import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests

try:  # package import
    from .dbconnect import (fetch_protein, apply_idmap, resolve_unmapped_ids,
                            load_iptmnet_ptm_dump)
    from .sage_preprocessing import load_fasta_dict
except ImportError:  # standalone usage
    from dbconnect import (fetch_protein, apply_idmap, resolve_unmapped_ids,
                           load_iptmnet_ptm_dump)
    from sage_preprocessing import load_fasta_dict

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Modification-class normalization
# ---------------------------------------------------------------------------

MOD_MAPPING = {
    'Phospho': 'Phosphorylation',
    'Acetyl': 'Acetylation',
    'Methyl': 'Methylation',
    'di-Methylation': 'Methylation',
    'HexNAc@S': 'O-Glycosylation',
    'HexNAc2@S': 'O-Glycosylation',
    'Fuc@S': 'O-Glycosylation',
    'Hex(1)HexNAc(1)@S': 'O-Glycosylation',
    'Hex@S': 'O-Glycosylation',
    'HexNAc@T': 'O-Glycosylation',
    'HexNAc2@T': 'O-Glycosylation',
    'Fuc@T': 'O-Glycosylation',
    'Hex(1)HexNAc(1)@T': 'O-Glycosylation',
    'Hex@T@N': 'N-Glycosylation',
    'HexNAc@N': 'N-Glycosylation',
    'HexNAc2@N': 'N-Glycosylation',
    'Fuc@N': 'N-Glycosylation',
    'Hex(1)HexNAc(1)@N': 'N-Glycosylation',
    'Hex@N': 'N-Glycosylation',
    'pyrophospho': 'Phosphorylation',
    'Phospho+PL': 'Phosphorylation',
    'tri-Methylation': 'Methylation',
    'dihydroxy': 'Dihydroxylation',
    'SNO': 'S-Nitrosylation',
    'GlyGly': 'Ubiquitination',
    'Myristoyl': 'Myristoylation',
    'Farnesyl': 'Farnesylation',
    # --- extensions -----------------------------------------------------
    # 'Carbamidomethyl' CONTAINS 'Methyl' — without this guard key (it is
    # longer, so it is checked first) the fixed cysteine mod would be
    # misclassified as Methylation. It maps to itself, i.e. stays its own
    # class and simply never matches any DB PTM type.
    'Carbamidomethyl': 'Carbamidomethyl',
    'Trimethyl': 'Methylation',
    'Oxidation': 'Oxidation',
    'Palmitoyl': 'Palmitoylation',
    'Carboxy': 'Carboxylation',
    # 'Dihydroxy' must stay longer than 'Hydroxy' so that e.g.
    # 'Dihydroxylation@W' is not swallowed by the hydroxylation rule.
    'Dihydroxy': 'Dihydroxylation',
    'Hydroxy': 'Hydroxylation',
    # iPTMnet/dbPTM use 'Sumoylation'; site labels are typically 'SUMO@K'.
    'Sumoyl': 'SUMOylation',
    'SUMO': 'SUMOylation',
    'NEDD8': 'Neddylation',
    'Nedd': 'Neddylation',
    'Sulfo': 'Sulfation',
    'Citrull': 'Citrullination',
    'ADP-Ribosyl': 'ADP-ribosylation',
    'ADP-ribosyl': 'ADP-ribosylation',
    'Nitrosyl': 'S-Nitrosylation',
    # 'Nitration' is a class used downstream (RESIDUE_RULES, dbPTM mapping)
    # but had no key of its own — a label 'Nitration@Y' would otherwise
    # survive unnormalized and fragment the statistics.
    'Nitrat': 'Nitration',
    'Crotonyl': 'Crotonylation',
    'Succinyl': 'Succinylation',
    'Lactyl': 'Lactylation',
    'Malonyl': 'Malonylation',
    'Butyryl': 'Butyrylation',
    'Glutaryl': 'Glutarylation',
    'Propionyl': 'Propionylation',
    'Formyl': 'Formylation',
    'Deamidat': 'Deamidation',
    'Glutathionyl': 'Glutathionylation',
    # 'HN2_mustard' and 'HNE' denote the same adduct in this vocabulary and
    # are unified to one label (same self-mapping pattern as
    # 'Carbamidomethyl': the unified label stays its own class and simply
    # never matches any DB PTM type).
    'HN2_mustard': 'HN2_mustard',
    'HNE': 'HN2_mustard',
    # Project-specific labels (user's vocabulary):
    'Gal-Glu': 'O-Glycosylation',    # Gal-Glu disaccharide, O-linked
    'Delta:H(5)C(2)': 'Methylation',  # AA_stat delta-mass formula notation
}

# Substring matching is order-dependent: longer keys first so that e.g.
# 'di-Methylation' is checked before 'Methyl' and 'Carbamidomethyl' before
# 'Methyl'.
_MOD_KEYS = sorted(MOD_MAPPING, key=len, reverse=True)

# Glycan composition labels are open-ended ('Hex(2)HexNAc(4)dHex(1)@N', ...)
# — a static dictionary can never list them all. Labels not caught by
# MOD_MAPPING that still consist of glycan monosaccharide units are routed
# by the labelled residue: @N -> N-Glycosylation, @S/@T -> O-Glycosylation.
_GLYCAN_UNIT_RE = re.compile(r'HexNAc|Hex|dHex|Fuc|NeuAc|NeuGc|Kdn|Xyl')

# A PURE glycan-composition label (units with optional counts, nothing else):
# 'Hex', 'HexNAc2', 'Hex(2)HexNAc(4)dHex(1)' match; 'Hexanoyl' (an acylation,
# not a glycan) must NOT — a mere substring hit is not enough. Used to route
# residue-less composition labels to the generic 'Glycosylation' class.
_GLYCAN_COMPOSITION_RE = re.compile(
    r'(?:(?:HexNAc|Hex|dHex|Fuc|NeuAc|NeuGc|Kdn|Xyl)(?:\(\d+\)|\d+)?)+$')

RESIDUE_RULES = {
    'Phosphorylation': frozenset('STY'),
    'O-Glycosylation': frozenset('ST'),
    'N-Glycosylation': frozenset('N'),
    'S-Nitrosylation': frozenset('C'),
    'Ubiquitination': frozenset('K'),
    'Myristoylation': frozenset('G'),
    'Farnesylation': frozenset('C'),
    # --- extensions (well-established, single-residue-class PTMs) --------
    'Hydroxylation': frozenset('PK'),   # hydroxyproline / hydroxylysine
    'Sulfation': frozenset('Y'),        # tyrosine O-sulfation
    'Nitration': frozenset('Y'),        # 3-nitrotyrosine
    'Citrullination': frozenset('R'),
    # Deliberately NOT ruled (same as the original list): Methylation
    # (K/R — too permissive for a localization rescue), Oxidation (M/C),
    # Dihydroxylation (M/W/Y), ADP-ribosylation (many acceptor residues).
    # Classes without a rule keep their original position unchecked.
}

# Glycosylation family: the GENERIC class 'Glycosylation' — used by iPTMnet
# itself and by our type normalization when the linkage cannot be determined
# from the label/residue — is compatible with every specific linkage class
# on the OTHER side ('Glycosylation' vs 'N-Glycosylation' matches in both
# directions). Two DIFFERENT specific classes never match each other.
GLYCO_CLASSES = frozenset({'Glycosylation', 'N-Glycosylation',
                           'O-Glycosylation', 'C-Glycosylation',
                           'S-Glycosylation'})

# Every normalized class (MOD_MAPPING values + the glyco umbrella). A label
# whose type part already IS a class — possibly with a residue re-attached
# by site_mod_labels ('N-Glycosylation@N', 'Ubiquitination@K') — normalizes
# to that class; without this guard the re-attached residue broke the
# passthrough and glyco/ubiquitination sites never matched the databases.
_KNOWN_CLASSES = frozenset(MOD_MAPPING.values()) | GLYCO_CLASSES


def classes_compatible(db_class, site_class):
    """True if a database PTM class may annotate a site of the given class
    (exact match, or one side is the generic 'Glycosylation' umbrella)."""
    if not db_class or not site_class:
        return False
    if db_class == site_class:
        return True
    if db_class == 'Glycosylation' and site_class in GLYCO_CLASSES:
        return True
    if site_class == 'Glycosylation' and db_class in GLYCO_CLASSES:
        return True
    return False


def normalize_mod(mod):
    """Map a raw modification label to a broad PTM class (substring match,
    longest key first; glycan-composition fallback for unlisted glycans).
    Unmapped labels are returned unchanged."""
    if not isinstance(mod, str):
        return None
    # Already-normalized class, possibly with a re-attached residue
    # ('N-Glycosylation@N'): the class wins.
    base = mod.split('@')[0]
    if base in _KNOWN_CLASSES:
        return base
    for key in _MOD_KEYS:
        if key in mod:
            return MOD_MAPPING[key]
    if _GLYCAN_UNIT_RE.search(mod):
        if '@N' in mod:
            return 'N-Glycosylation'
        if '@S' in mod or '@T' in mod:
            return 'O-Glycosylation'
        # No residue marker: route to the generic glyco class only when the
        # type part is a PURE glycan composition ('Hex', 'HexNAc',
        # 'Hex(2)HexNAc(4)') — the class is compatible with every specific
        # linkage class in DB matching (classes_compatible) and is refined
        # to N-/O-Glycosylation as soon as the site residue is known (see
        # fill_glycan_residues_from_fasta).
        if _GLYCAN_COMPOSITION_RE.fullmatch(mod.split('@')[0]):
            return 'Glycosylation'
    return mod


def normalize_mod_types(mod_type: pd.Series, mod_aa: pd.Series = None) -> pd.Series:
    """Residue-aware normalization of a TYPE-level 'Modification' series.

    The class mapping (normalize_mod) needs the labelled residue for glycan
    linkage typing ('Hex@N' -> N-Glycosylation, 'Hex@S' -> O-Glycosylation),
    but in the type-level vocabulary the residue lives in the separate
    'mod_AA' column. The full 'type@AA' label is therefore rebuilt before
    the mapping (same convention as site_mod_labels). A passthrough result
    (unmapped label returned unchanged) keeps the TYPE-level label — the
    residue is never re-attached to 'Modification'. NA-safe, idempotent.
    """
    if mod_aa is None:
        return mod_type.map(lambda m: normalize_mod(m) if pd.notna(m) else m)
    out = []
    for t, a in zip(mod_type, mod_aa):
        if pd.isna(t):
            out.append(t)
            continue
        full = f"{t}@{a}" if pd.notna(a) else t
        res = normalize_mod(full)
        out.append(t if res is None or res == full else res)
    return pd.Series(out, index=mod_type.index, dtype='string')


# ---------------------------------------------------------------------------
# iPTMnet PTM-type normalization (database side)
# ---------------------------------------------------------------------------
# iPTMnet uses its own PTM-type vocabulary — Title case in API responses
# ('Phosphorylation', 'Sumoylation') and UPPERCASE in the downloadable dump
# ('PHOSPHORYLATION', 'SUMOYLATION'; load_iptmnet_ptm_dump title-cases it).
# The mapping below brings the DATABASE names to the USER's class vocabulary
# (the same broad classes normalize_mod produces for the experimental
# labels) — the user's names are never adjusted to the database. Exact
# case-insensitive matching is used on purpose: substring rules would
# misfire on e.g. 'N-Phosphorylation' or 'ADP-Ribosylation' after
# title-casing ('Adp-Ribosylation' contains no 'ADP-Ribosyl').
# Unknown types fall back to normalize_mod and are otherwise returned
# unchanged (they simply never match a site class).

IPTMNET_TYPE_MAPPING = {
    # release 6.2 dump vocabulary (15 types, verified against ptm.txt)
    'phosphorylation': 'Phosphorylation',
    'n-phosphorylation': 'Phosphorylation',
    'acetylation': 'Acetylation',
    'methylation': 'Methylation',
    'ubiquitination': 'Ubiquitination',
    'sumoylation': 'SUMOylation',
    'myristoylation': 'Myristoylation',
    'farnesylation': 'Farnesylation',
    's-nitrosylation': 'S-Nitrosylation',
    'n-glycosylation': 'N-Glycosylation',
    'o-glycosylation': 'O-Glycosylation',
    'c-glycosylation': 'C-Glycosylation',
    's-glycosylation': 'S-Glycosylation',
    'dihydroxylation': 'Dihydroxylation',
    'carboxylation': 'Carboxylation',
    # --- extensions (API vocabulary / foreseeable release additions) -----
    'glycosylation': 'Glycosylation',
    'neddylation': 'Neddylation',
    'hydroxylation': 'Hydroxylation',
    'adp-ribosylation': 'ADP-ribosylation',
    'sulfation': 'Sulfation',
    'citrullination': 'Citrullination',
    'oxidation': 'Oxidation',
    'nitration': 'Nitration',
    'amidation': 'Amidation',
    'deamidation': 'Deamidation',
    'palmitoylation': 'Palmitoylation',
    's-palmitoylation': 'Palmitoylation',
    'geranylgeranylation': 'Geranylgeranylation',
    'glutathionylation': 'Glutathionylation',
    'crotonylation': 'Crotonylation',
    'succinylation': 'Succinylation',
    'lactylation': 'Lactylation',
    'formylation': 'Formylation',
}


def normalize_iptmnet_type(ptm_type):
    """Map an iPTMnet PTM type (API Title case or dump UPPERCASE) to the
    shared PTM-class vocabulary. Exact case-insensitive lookup first;
    unmapped types fall back to the generic substring mapping and, failing
    that, are returned unchanged (mirrors normalize_mod semantics)."""
    if not isinstance(ptm_type, str):
        return None
    t = ptm_type.strip()
    mapped = IPTMNET_TYPE_MAPPING.get(t.lower())
    return mapped if mapped is not None else normalize_mod(t)


def _refined_class(db_class, site_class):
    """The class that replaces the site's class when a database entry
    annotates the site. Typed matching (classes_compatible) guarantees
    db_class == site_class or one side is the generic 'Glycosylation'
    umbrella; the SPECIFIC class wins (a generic database label never
    downgrades the user's specific glycosylation class). The result is
    always in the user's class vocabulary — never a raw database label."""
    if db_class == 'Glycosylation' and site_class in GLYCO_CLASSES:
        return site_class
    return db_class


def fill_glycan_residues_from_fasta(df: pd.DataFrame, fasta_dict: dict,
                                    modification_col: str = 'Modification') -> pd.DataFrame:
    """Fill the missing 'mod_AA' of glycan-composition labels from the FASTA.

    Glycan labels without a residue suffix ('Hex', 'HexNAc',
    'Hex(2)HexNAc(4)') cannot be linkage-typed from the label alone — that
    is why they survive the type normalization as pseudo-types and fragment
    the per-modification statistics. The residue at the reported site
    position decides the linkage: N -> N-Glycosylation, S/T ->
    O-Glycosylation (applied by the subsequent normalize_mod_types pass);
    any other residue leaves the generic 'Glycosylation' class.

    Only rows with a pure glycan-composition label, an empty 'mod_AA' and a
    known protein/in-range position are touched; everything else is kept
    as-is. Returns the (possibly modified) DataFrame; no-op when the
    required columns are missing or fasta_dict is empty.
    """
    if (df.empty or not fasta_dict
            or not {'id_prot', 'position_in_protein', modification_col}
            <= set(df.columns)):
        return df
    df = df.copy()
    if 'mod_AA' not in df.columns:
        df['mod_AA'] = pd.Series(pd.NA, index=df.index, dtype='string')
    mods = df[modification_col].astype('string')
    base = mods.str.split('@').str[0]
    aa = df['mod_AA'].astype('string')
    aa_missing = aa.isna() | (aa.str.strip().fillna('') == '')
    glycan = base.map(lambda b: bool(_GLYCAN_COMPOSITION_RE.fullmatch(str(b)))
                      if pd.notna(b) else False)
    has_no_residue = ~mods.str.contains('@', regex=False, na=False)
    todo = (aa_missing & glycan & has_no_residue).to_numpy()
    if not todo.any():
        return df

    # integer-position based: the input index is not guaranteed to be unique
    pos = pd.to_numeric(df['position_in_protein'], errors='coerce').to_numpy(dtype=float)
    prots = df['id_prot'].astype(str).to_numpy()
    aa_vals = df['mod_AA'].astype('string').to_numpy().copy()
    filled = 0
    for i in np.flatnonzero(todo):
        p = pos[i]
        if not np.isfinite(p):
            continue
        seq = fasta_dict.get(prots[i])
        if not seq:
            continue
        p0 = int(round(p)) - 1
        if 0 <= p0 < len(seq):
            aa_vals[i] = seq[p0]
            filled += 1
    if filled:
        df['mod_AA'] = pd.array(aa_vals, dtype='string')
        logger.info(f"Glycan labels without a residue: mod_AA filled from the "
                    f"FASTA site residue for {filled} rows (N -> N-Glycosylation, "
                    f"S/T -> O-Glycosylation).")
    return df


def get_allowed_residues(mod):
    """Allowed residues for a PTM class; None = no rule (position unchecked)."""
    return RESIDUE_RULES.get(normalize_mod(mod))


def site_mod_labels(sites: pd.DataFrame, modification_col: str = 'Modification'):
    """Return (mod_type, residue-aware label) Series for a site table.

    The modification vocabulary is TYPE-level: 'Modification' carries only
    the modification type and the labelled amino acid lives in the separate
    'mod_AA' column. The class mapping (normalize_mod) still needs the
    residue for glycan linkage typing ('Hex@N' -> N-Glycosylation,
    'Hex@S' -> O-Glycosylation), so the label is rebuilt as 'type@AA' when
    mod_AA is available and the type itself carries no '@'.
    """
    mods = sites[modification_col].astype(str)
    label = mods
    if 'mod_AA' in sites.columns:
        aa = sites['mod_AA'].fillna('').astype(str)
        need = aa.ne('') & ~mods.str.contains('@', regex=False)
        label = mods.where(~need, mods + '@' + aa)
    return label.str.split('@').str[0], label


# ---------------------------------------------------------------------------
# iPTMnet fetching (multithreaded, reuses dbconnect.fetch_protein)
# ---------------------------------------------------------------------------

def _fetch_iptmnet_parallel(ids, session, max_workers, query_plan=None):
    """Query iPTMnet for each id in parallel.

    query_plan: {original_id: query_id}; when the query accession differs
    from the original one (UniProt-remapped obsolete ids), the returned
    rows are relabelled with the original id (sub_form column).

    Genuine misses (accession unknown to iPTMnet / no substrate entries)
    are separated from transport FAILURES (persistent 5xx/connection
    errors after retries): only genuine misses are candidates for UniProt
    remapping, and a systemic outage is detected early — if over 90% of
    the first 50 completed requests fail, the fetch aborts with a
    RuntimeError instead of grinding through thousands of proteins against
    a dead server.

    Returns ({original_id: DataFrame}, [genuine misses], [failed ids]).
    """
    plan = query_plan or {p: p for p in ids}
    fetched, failed = {}, []
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch_protein, plan[prot], session): prot
                   for prot in ids}
        for future in as_completed(futures):
            prot = futures[future]
            try:
                df = future.result()
            except Exception as e:
                logger.warning(f"iPTMnet fetch failed for {prot}: {e}")
                failed.append(prot)
                df = None
            done += 1
            if df is not None and not df.empty:
                if plan[prot] != prot:
                    df['sub_form'] = prot  # relabel to the original accession
                fetched[prot] = df
            if done >= 50 and len(failed) >= 0.9 * done:
                # systemic outage (e.g. iPTMnet answering 503 to everything)
                for f in futures:
                    f.cancel()
                executor.shutdown(wait=False, cancel_futures=True)
                raise RuntimeError(
                    f"iPTMnet unreachable: {len(failed)} of the first {done} "
                    "requests failed with server/network errors. The run is "
                    "aborted so that no fake all-negative annotation is "
                    "cached — retry later.")
    missing = [p for p in ids if p not in fetched and p not in failed]
    return fetched, missing, failed


def _select_iptmnet_dump_rows(dump, ids, query_plan):
    """Select dump rows for the requested proteins.

    Returns (frames, misses): one frame per protein with columns site,
    ptm_type, sub_form — sub_form carries the ORIGINAL id (the same
    relabelling the API path applies for remapped accessions), so the
    result merges with the experimental table identically in both modes.

    Rows are matched by the EXACT accession (isoform ids included): the
    dump's substrate_UniProtAC corresponds to the API's sub_form, and the
    API merge semantics match the exact form only — a canonical id does
    not inherit isoform rows and vice versa.
    """
    by_ac = dict(tuple(dump.groupby('substrate_UniProtAC')))
    frames, misses = [], []
    for prot in ids:
        rows = by_ac.get(query_plan[prot])
        if rows is None or rows.empty:
            misses.append(prot)
            continue
        f = rows[['site', 'ptm_type']].copy()
        f['sub_form'] = prot
        frames.append(f)
    return frames, misses


def _fetch_iptmnet_from_dump(ptm_file, ids, query_plan, output_dir):
    """Offline equivalent of the API fetch against a local ptm.txt dump.

    Mirrors the API branch of fetch_iptmnet_long: the shared UniProt ID-map
    is applied first; genuine misses are resolved through the UniProt
    ID-mapping API once and looked up again in the dump (the iPTMnet server
    itself is never contacted).

    Returns a DataFrame with columns sub_form (original id), site, ptm_type.

    Raises RuntimeError when the dump file cannot be read (missing/corrupt)
    so that no fake all-negative annotation is cached — mirroring the API
    outage path.
    """
    try:
        dump = load_iptmnet_ptm_dump(ptm_file, set(query_plan.values()))
    except Exception as e:
        raise RuntimeError(f"Cannot read the local iPTMnet dump {ptm_file}: {e}")

    frames, misses = _select_iptmnet_dump_rows(dump, ids, query_plan)

    # Only GENUINE misses queried with their OWN accession are candidates
    # for remapping (already-remapped misses would fail again identically).
    retry_src = [p for p in misses if query_plan[p] == p]
    if retry_src:
        try:
            mapping = resolve_unmapped_ids(retry_src, output_dir)
        except RuntimeError as e:
            # API unreachable: nothing was cached as negative, so the
            # next run will retry these ids.
            logger.warning(f"{e}; proteins without iPTMnet data are left "
                           f"unannotated this run (not cached as unmappable).")
            mapping = None
        if mapping:
            logger.info(f"UniProt ID mapping resolved {len(mapping)} of "
                        f"{len(retry_src)} proteins without iPTMnet data: "
                        f"{mapping}")
            # The dump was loaded only for the ORIGINAL query ids — the
            # remapped current accessions are usually not in the loaded
            # subset, so load their rows now (a cheap re-read of the dump
            # filtered to the few mapped accessions).
            extra_ids = sorted(set(mapping.values())
                               - set(dump['substrate_UniProtAC'].unique()))
            if extra_ids:
                try:
                    dump = pd.concat(
                        [dump, load_iptmnet_ptm_dump(ptm_file, extra_ids)],
                        ignore_index=True)
                except Exception as e:
                    raise RuntimeError(
                        f"Cannot read the local iPTMnet dump {ptm_file}: {e}")
            re_frames, still_missing = _select_iptmnet_dump_rows(
                dump, sorted(mapping), mapping)
            frames.extend(re_frames)
            if still_missing:
                logger.info(f"No iPTMnet data even after ID remapping: "
                            f"{still_missing}")
        elif mapping is not None:
            logger.info(f"UniProt ID mapping found no current accession "
                        f"for {len(retry_src)} proteins without iPTMnet "
                        f"data (left unannotated).")

    if not frames:
        logger.warning(f"No iPTMnet data in the local dump {ptm_file} for "
                       f"any of the {len(ids)} proteins.")
        return pd.DataFrame(columns=['sub_form', 'site', 'ptm_type'])
    df_all = pd.concat(frames, ignore_index=True)
    sites = df_all['site'].str.strip()
    # keep well-formed sites ('S123') — the shared tail parses the position
    # as site.str[1:].astype(int)
    df_all = df_all[sites.str.match(r'^[A-Za-z]\d+$', na=False)]
    return df_all


def fetch_iptmnet_long(protein_ids, max_workers=10, output_dir=None,
                       source='api'):
    """Fetch iPTMnet substrate entries for all proteins in parallel.

    source: 'api' (default) queries the iPTMnet REST API per protein; any
        other value is treated as the path to a locally downloaded iPTMnet
        dump file ptm.txt (release 6.2+, tab-delimited, NO header row;
        download from
        https://research.bioinformatics.udel.edu/iptmnet/download) and is
        used OFFLINE — the iPTMnet server is never contacted. Both modes
        return the same long table.

    Substrate accessions are matched EXACTLY (isoform ids included): the
    API's sub_form column and the dump's substrate_UniProtAC correspond to
    each other, so a canonical id does not inherit isoform-specific rows
    and an isoform id ('Q15796-2') gets only its own rows — identically in
    both modes.

    Obsolete/secondary UniProt accessions (unknown to iPTMnet) go through
    the SHARED UniProt ID-mapping cache (<output_dir>/uniprot_idmap.csv,
    see dbconnect.apply_idmap / resolve_unmapped_ids): proteins already
    resolved by any previous database annotation are queried with the
    current accession right away; the remaining misses are resolved through
    the API once and retried. Rows fetched with a mapped accession are
    relabelled with the ORIGINAL id.

    Returns (long_df, failed_ids): long_df has columns id_prot,
    iptm_position (int), iptm_type (str); failed_ids lists the proteins that
    could not be queried at all (persistent server/network errors; always
    empty in the local-dump mode) — their sites must NOT be treated as
    confirmed negatives.

    Raises RuntimeError when NO protein could be fetched and at least one
    failure occurred (systemic iPTMnet outage or an unreadable dump file):
    the caller then skips the annotation entirely instead of caching an
    all-negative result.
    """
    ids = [str(p) for p in pd.unique(pd.Series(list(protein_ids))) if pd.notna(p)]
    query_plan = apply_idmap(ids, output_dir)  # {original_id: query_id}
    remapped = {p: q for p, q in query_plan.items() if q != p}
    if remapped:
        logger.info(f"UniProt ID-mapping cache: querying iPTMnet with "
                    f"current accessions for {len(remapped)} proteins: {remapped}")
    failed = []
    use_dump = bool(source) and str(source).strip().lower() != 'api'
    if use_dump:
        logger.info(f"iPTMnet source: local dump file {source}")
        df_all = _fetch_iptmnet_from_dump(str(source).strip(), ids,
                                          query_plan, output_dir)
    else:
        logger.info("iPTMnet source: REST API")
        with requests.Session() as session:
            session.headers.update({"Accept": "text/plain"})
            fetched, missing, failed = _fetch_iptmnet_parallel(ids, session, max_workers,
                                                               query_plan)

            # Only GENUINE misses queried with their OWN accession are candidates
            # for remapping (transport failures are not, and already-remapped
            # misses would fail again identically).
            retry_src = [p for p in missing if query_plan[p] == p]
            if retry_src:
                try:
                    mapping = resolve_unmapped_ids(retry_src, output_dir)
                except RuntimeError as e:
                    # API unreachable: nothing was cached as negative, so the
                    # next run will retry these ids.
                    logger.warning(f"{e}; proteins without iPTMnet data are left "
                                   f"unannotated this run (not cached as unmappable).")
                    mapping = None
                if mapping:
                    logger.info(f"UniProt ID mapping resolved {len(mapping)} of "
                                f"{len(retry_src)} proteins without iPTMnet data: "
                                f"{mapping}")
                    refetched, still_missing, still_failed = _fetch_iptmnet_parallel(
                        sorted(mapping), session, max_workers, mapping)
                    fetched.update(refetched)
                    failed.extend(still_failed)
                    if still_missing:
                        logger.info(f"No iPTMnet data even after ID remapping: "
                                    f"{still_missing}")
                elif mapping is not None:
                    logger.info(f"UniProt ID mapping found no current accession "
                                f"for {len(retry_src)} proteins without iPTMnet "
                                f"data (left unannotated).")

        df_list = list(fetched.values())
        if not df_list:
            if failed:
                raise RuntimeError(
                    f"iPTMnet returned no data: all {len(failed)} protein queries "
                    f"failed with server/network errors. No annotation was cached; "
                    f"retry the run later.")
            logger.warning("No data fetched from iPTMnet.")
            return (pd.DataFrame(columns=['id_prot', 'iptm_position', 'iptm_type']),
                    failed)
        df_all = pd.concat(df_list, ignore_index=True)

    df_all = df_all.dropna(subset=['site'])
    out = pd.DataFrame({
        'id_prot': df_all['sub_form'].astype(str),
        'iptm_position': df_all['site'].astype(str).str[1:].astype(int),
    })
    out['iptm_type'] = (df_all['ptm_type'].astype(str)
                        if 'ptm_type' in df_all.columns else None)
    # Database type names are brought to the USER's class vocabulary here
    # (never the other way round): everything downstream — typed matching,
    # perhapse/rescued columns, the refined Modification values in the
    # statistics table — speaks the user's PTM classes.
    out['iptm_norm'] = out['iptm_type'].map(normalize_iptmnet_type)
    return out, failed


# ---------------------------------------------------------------------------
# Typed site matching (vectorized)
# ---------------------------------------------------------------------------

def _match_iptmnet(sites: pd.DataFrame, iptm: pd.DataFrame, window: int) -> pd.DataFrame:
    """Add in_iPTM / perhapse_* columns to the unique-sites table.

    Typed matching: only iPTMnet entries whose normalized PTM class equals
    the site's normalized class are considered (an exact-position entry of a
    DIFFERENT PTM type does not make the site 'known'). perhapse_ptm_type
    carries the refined class in the USER's vocabulary (see _refined_class),
    not the raw database label.
    """
    sites = sites.copy()
    sites['in_iPTM'] = False
    sites['perhapse_in_iPTM'] = False
    sites['perhapse_position'] = np.nan
    sites['perhapse_ptm_type'] = None

    if iptm.empty:
        return sites

    # NB: merge resets the index, so carry the site row id explicitly.
    left = sites[['id_prot', 'position_in_protein', 'norm_mod']].copy()
    left['site_row'] = sites.index
    m = left.merge(iptm, on='id_prot', how='inner')
    # typed match only (a generic db-side 'Glycosylation' also annotates
    # O-/N-/C-glycosylation sites — see classes_compatible)
    m = m[[classes_compatible(d, s)
           for d, s in zip(m['iptm_norm'], m['norm_mod'])]]
    if m.empty:
        return sites

    m['dist'] = (m['iptm_position'] - m['position_in_protein'].astype(float)).abs()

    exact = m.groupby('site_row')['dist'].min()
    sites.loc[exact.index[exact == 0], 'in_iPTM'] = True

    near = m[m['dist'] <= window]
    if not near.empty:
        idx_min = near.groupby('site_row')['dist'].idxmin()
        closest = near.loc[idx_min]
        rows = closest['site_row'].to_numpy()
        sites.loc[rows, 'perhapse_in_iPTM'] = True
        sites.loc[rows, 'perhapse_position'] = \
            closest['iptm_position'].astype(float).to_numpy()
        # the refined USER class (not the raw database label): the database
        # names were brought to the user's vocabulary in fetch_iptmnet_long,
        # and a generic db-side 'Glycosylation' never downgrades the site's
        # specific glycosylation class (_refined_class). This value feeds
        # rescued_ptm_type and thereby the 'Modification' column of the
        # statistics table, so it must speak the user's vocabulary.
        sites.loc[rows, 'perhapse_ptm_type'] = [
            _refined_class(d, s)
            for d, s in zip(closest['iptm_norm'], closest['norm_mod'])]
    return sites


# ---------------------------------------------------------------------------
# Sequence-based rescue (vectorized per protein)
# ---------------------------------------------------------------------------

def _rescue_from_sequence(sites: pd.DataFrame, fasta_dict: dict, window: int) -> pd.DataFrame:
    """Validate/rescue positions against FASTA sequences.

    Logic (preserved from the original localize_ptm_from_sequence):
      - protein missing or position out of range  -> NaN (caller fills original);
      - class without a residue rule              -> keep original position;
      - current residue valid                     -> keep original position;
      - invalid + iPTMnet suggestion              -> take the suggestion;
      - invalid + no suggestion                   -> nearest allowed residue
        within +/- window (if none: keep original).
    rescued_ptm_type is always in the USER's class vocabulary: the site's
    own normalized class for sequence-based decisions, and the refined user
    class (never a raw database label) for the perhapse fallback.
    """
    sites = sites.copy()
    sites['rescued_position'] = sites['position_in_protein'].astype(float)
    sites['rescued_ptm_type'] = sites['norm_mod']

    pos0_all = pd.to_numeric(sites['position_in_protein'],
                             errors='coerce').to_numpy(dtype=float) - 1
    has_per = sites['perhapse_position'].notna().to_numpy()
    allowed = sites['norm_mod'].map(lambda m: RESIDUE_RULES.get(m))

    for prot, idx in sites.groupby('id_prot').groups.items():
        idx = np.asarray(list(idx))
        seq = fasta_dict.get(str(prot))
        if seq is None:
            sites.loc[idx, 'rescued_position'] = np.nan
            sites.loc[idx, 'rescued_ptm_type'] = None
            continue

        arr = np.fromiter(seq, dtype='U1', count=len(seq))
        n = len(arr)
        pos0 = pos0_all[sites.index.get_indexer(idx)]
        in_range = (pos0 >= 0) & (pos0 < n)

        # out-of-range positions -> NaN (original code returned None, None)
        bad = idx[~in_range]
        if len(bad):
            sites.loc[bad, 'rescued_position'] = np.nan
            sites.loc[bad, 'rescued_ptm_type'] = None

        # group the in-range rows by their residue rule
        sub_allowed = allowed.loc[idx[in_range]]
        for rkey, sub_idx in sub_allowed.groupby(sub_allowed).groups.items():
            if rkey is None:
                continue  # no residue rule -> keep original
            sub_idx = np.asarray(list(sub_idx))
            # NB: index into the FULL arrays — pos0 is the protein-level subset
            p0 = pos0_all[sites.index.get_indexer(sub_idx)].astype(int)
            residues = np.fromiter(rkey, dtype='U1', count=len(rkey))
            allowed_pos = np.flatnonzero(np.isin(arr, residues))

            cur_valid = np.isin(arr[p0], residues)
            per_here = has_per[sites.index.get_indexer(sub_idx)]

            # invalid current residue + iPTMnet suggestion -> take suggestion
            take_per = (~cur_valid) & per_here
            if take_per.any():
                rows = sub_idx[take_per]
                sites.loc[rows, 'rescued_position'] = \
                    sites.loc[rows, 'perhapse_position'].astype(float)
                sites.loc[rows, 'rescued_ptm_type'] = \
                    sites.loc[rows, 'perhapse_ptm_type']

            # invalid current residue + no suggestion -> nearest allowed residue
            need_near = (~cur_valid) & (~per_here)
            if need_near.any() and len(allowed_pos):
                rows = sub_idx[need_near]
                q = p0[need_near]
                ins = np.searchsorted(allowed_pos, q)
                right = np.clip(ins, 0, len(allowed_pos) - 1)
                left = np.clip(ins - 1, 0, len(allowed_pos) - 1)
                d_right = np.abs(allowed_pos[right] - q)
                d_left = np.abs(allowed_pos[left] - q)
                best = np.where(d_left <= d_right, allowed_pos[left], allowed_pos[right])
                dist = np.minimum(d_left, d_right)
                moved = dist <= window
                if moved.any():
                    sites.loc[rows[moved], 'rescued_position'] = \
                        (best[moved] + 1).astype(float)
    return sites


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def annotate_sites_with_iptmnet(psm_df: pd.DataFrame,
                                fasta_file: str,
                                window: int = 7,
                                max_workers: int = 10,
                                modification_col: str = 'Modification',
                                reference_label: str = 'reference',
                                output_dir: str = None,
                                iptmnet_source: str = 'api') -> pd.DataFrame:
    """Annotate unique modified sites with iPTMnet + sequence rescue.

    iptmnet_source: 'api' (default) or the path to a locally downloaded
        iPTMnet dump file ptm.txt (offline mode when the iPTMnet server is
        down — see fetch_iptmnet_long). Both modes produce the same output
        columns.

    Returns one row per unique (id_prot, position_in_protein,
    modified_peptide_x) site of a NON-reference modification.
    """
    keys = ['id_prot', 'position_in_protein', 'modified_peptide_x']
    missing = [c for c in keys + [modification_col] if c not in psm_df.columns]
    if missing:
        raise KeyError(f"Required columns missing for iPTMnet annotation: {missing}")

    mod_mask = psm_df[modification_col] != reference_label
    carry_cols = keys + [modification_col] + (
        ['mod_AA'] if 'mod_AA' in psm_df.columns else [])
    sites = (psm_df.loc[mod_mask, carry_cols]
             .dropna(subset=['position_in_protein'])
             .drop_duplicates(subset=keys)
             .reset_index(drop=True))
    if sites.empty:
        logger.warning("No modified sites to annotate.")
        return pd.DataFrame()

    sites['mods'], _mod_label = site_mod_labels(sites, modification_col)
    sites['norm_mod'] = _mod_label.map(normalize_mod)
    # Warn only about labels that are GENUINELY unmapped: already-normalized
    # classes ('Acetylation', 'Phosphorylation', ...) pass through
    # normalize_mod unchanged BY DESIGN and must not be listed.
    unmapped = sorted(sites.loc[(sites['norm_mod'] == sites['mods'])
                                & ~sites['mods'].isin(_KNOWN_CLASSES),
                                'mods'].unique())
    if unmapped:
        logger.info(f"Modifications without a class mapping (kept as-is, "
                    f"never DB-matched): {unmapped}")

    protein_ids = sites['id_prot'].unique()
    logger.info(f"iPTMnet annotation: {len(sites)} unique sites, "
                f"{len(protein_ids)} proteins, window=+/-{window}")

    # fetch_iptmnet_long raises RuntimeError on a total fetch outage —
    # the exception propagates to safe_execute in main.py, so nothing is
    # cached in that case (no fake all-negative iptmnet_positions.csv).
    iptm, failed_proteins = fetch_iptmnet_long(protein_ids,
                                               max_workers=max_workers,
                                               output_dir=output_dir,
                                               source=iptmnet_source)
    if failed_proteins:
        logger.warning(f"iPTMnet: {len(failed_proteins)} proteins could not "
                       f"be fetched due to server/network errors and are "
                       f"left unannotated this run; rerun with "
                       f"--recalc_results to retry them.")
    sites = _match_iptmnet(sites, iptm, window=window)

    fasta_dict = load_fasta_dict(fasta_file)
    sites = _rescue_from_sequence(sites, fasta_dict, window=window)

    sites['rescue_shift'] = (sites['rescued_position'] -
                             sites['position_in_protein'].astype(float))
    n_moved = int((sites['rescue_shift'].fillna(0) != 0).sum())
    logger.info(f"iPTMnet annotation done: in_iPTM={int(sites['in_iPTM'].sum())}, "
                f"perhapse={int(sites['perhapse_in_iPTM'].sum())}, "
                f"positions moved={n_moved}")

    return sites[['id_prot', 'position_in_protein', 'modified_peptide_x', 'mods',
                  'in_iPTM', 'perhapse_in_iPTM', 'perhapse_position',
                  'perhapse_ptm_type', 'rescued_position', 'rescued_ptm_type',
                  'rescue_shift']]
