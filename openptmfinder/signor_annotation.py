"""
signor_annotation.py — SIGNOR causal-network annotation of PTM sites.

SIGNOR (https://signor.uniroma2.it/) curates causal relationships between
proteins with the underlying mechanism. For PTM studies the valuable part is
the "PTM effect on a protein": edges of the form

    regulator (enzyme) --[phosphorylation @ Ser15]--> target protein
    EFFECT = up-regulates / down-regulates ...

i.e. which modification of which residue activates or inhibits the protein,
which enzyme is responsible, and on which evidence (PMID, direct/indirect,
curator score).

Programmatic access (documented at https://signor.uniroma2.it/APIs.php):

    getData.php?organism=<tax_id>&id=<UniProtKB AC>

returns a headerless TSV (29 columns, see SIGNOR_COLUMNS) with all curated
interactions of one protein. Querying per protein avoids downloading the
full multi-organism dump (~100 MB); results are cached by the caller
(main.py) in <output_dir>/signor_edges.csv / signor_sites.csv.

Runs AFTER the statistical analysis (results-level annotation, does not
affect testing), gated by config option signor_annotation=True.

Outputs
-------
1. Per-position table (one row per unique protein-position-modification,
   mirrors the iPTMnet/dbPTM annotation pattern, merge keys: id_prot,
   position_in_protein, Modification):
     all_ptm_classes           every normalized interpretation of the site
     in_SIGNOR                 site-exact causal PTM record exists
     signor_evidence           'site' (residue-exact) / 'protein' (mechanism
                               matches the PTM class but no residue is
                               annotated) / None
     signor_matched_ptm_classes  site classes with residue-exact evidence
     signor_effect_on_protein  'activate' / 'inhibit' / 'conflicting' /
                               'unknown' — what the PTM at this site does to
                               the protein according to SIGNOR
     signor_regulations        'PLK1 phosphorylation->down-regulates; ...'
     signor_regulators         upstream enzymes, ';'-joined
     signor_pmids              supporting PMIDs, ';'-joined

2. signor_network.html — interactive, interpretation-oriented network built
   from cached statistics and annotation tables. Each network represents ONE
   pairwise contrast, identified in the header together with its log2FC
   direction. Multiple contrasts produce separate numbered HTML files without
   an in-page contrast selector; the historical main filename shows the first
   contrast. Measured proteins show the experimental direction (including a
   mixed-direction class), upstream SIGNOR regulators are satellite nodes, and
   edges show effect, mechanism and residue. An interactive control can invert
   the displayed log2FC sign and recolor measured nodes without modifying the
   statistical results. Only differential sites with a residue-exact,
   PTM-type-compatible SIGNOR overlap color measured nodes. The degree filter
   hides nodes with fewer than the requested number of edges. Node tooltips
   report exact SIGNOR overlaps and the differential subset within them.
   PMID-only duplicate evidence rows are collapsed by source, target, PTM class
   and site position; genuinely different sites remain separate curved edges.
   Measured-site edges are prioritized, custom HTML tooltips
   report site-level evidence, and node/edge filters, focus, dragging and
   hide/delete controls are available. Works fully offline (vis-network is
   inlined).

3. signor_network_preview.png — static preview restricted to residue-exact
   causal PTM edges onto measured sites. Each preview title identifies its
   pairwise contrast; multiple contrasts produce separate numbered PNG files.

Python 3.10 compatible.
"""

import json
import logging
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from html import escape

import numpy as np
import pandas as pd
import requests

try:  # package import
    from .ptm_annotation import (classes_compatible, aggregate_site_labels,
                                 normalize_mod_types, CanonicalCoordinateMapper,
                                 COORDINATE_COLUMNS)
    from .dbconnect import (apply_idmap, resolve_unmapped_ids,
                            _request_with_retry)
except ImportError:  # standalone usage
    from ptm_annotation import (classes_compatible, aggregate_site_labels,
                                normalize_mod_types, CanonicalCoordinateMapper,
                                COORDINATE_COLUMNS)
    from dbconnect import (apply_idmap, resolve_unmapped_ids,
                           _request_with_retry)

logger = logging.getLogger(__name__)

SIGNOR_API_URL = "https://signor.uniroma2.it/getData.php"

# Headerless TSV column order, as documented on https://signor.uniroma2.it/APIs.php
SIGNOR_COLUMNS = [
    'ENTITYA', 'TYPEA', 'IDA', 'DATABASEA',
    'ENTITYB', 'TYPEB', 'IDB', 'DATABASEB',
    'EFFECT', 'MECHANISM', 'RESIDUE', 'SEQUENCE', 'TAX_ID',
    'CELL_DATA', 'TISSUE_DATA', 'MODULATOR_COMPLEX', 'TARGET_COMPLEX',
    'MODIFICATIONA', 'MODASEQ', 'MODIFICATIONB', 'MODBSEQ',
    'PMID', 'DIRECT', 'NOTES', 'ANNOTATOR', 'SENTENCE', 'SIGNOR_ID', 'SCORE',
]

# Entity types accepted as interaction endpoints. Chemicals / phenotypes /
# stimuli never carry a PTM mechanism relevant here and only add noise.
_ALLOWED_TYPES = {'protein', 'protein family', 'fusion protein', 'complex'}

# ---------------------------------------------------------------------------
# Mechanism / effect normalization
# ---------------------------------------------------------------------------
# SIGNOR mechanisms are lowercase free-ish strings ('phosphorylation',
# 'polyubiquitination', 'dephosphorylation', 'binding', ...). PTM mechanisms
# are mapped onto the same broad classes that ptm_annotation.normalize_mod
# produces for the experimental mod labels, so typed matching compares like
# with like. Non-PTM mechanisms (binding, transcriptional regulation, ...)
# map to None but are kept in the edge table for the network context layer.

SIGNOR_MECHANISM_MAP = {
    'phosphorylation': 'Phosphorylation',
    'dephosphorylation': 'Phosphorylation',
    'acetylation': 'Acetylation',
    'deacetylation': 'Acetylation',
    'methylation': 'Methylation',
    'trimethylation': 'Methylation',
    'demethylation': 'Methylation',
    'ubiquitination': 'Ubiquitination',
    'polyubiquitination': 'Ubiquitination',
    'deubiquitination': 'Ubiquitination',
    'sumoylation': 'SUMOylation',
    'desumoylation': 'SUMOylation',
    'neddylation': 'Neddylation',
    'deneddylation': 'Neddylation',
    'glycosylation': 'Glycosylation',
    'o-linked glycosylation': 'O-Glycosylation',
    'n-linked glycosylation': 'N-Glycosylation',
    'deglycosylation': 'Glycosylation',
    'palmitoylation': 'Palmitoylation',
    'depalmitoylation': 'Palmitoylation',
    'myristoylation': 'Myristoylation',
    'farnesylation': 'Farnesylation',
    's-nitrosylation': 'S-Nitrosylation',
    'nitrosylation': 'S-Nitrosylation',
    'oxidation': 'Oxidation',
    'hydroxylation': 'Hydroxylation',
    'adp-ribosylation': 'ADP-ribosylation',
    'carboxylation': 'Carboxylation',
    # --- extensions ------------------------------------------------------
    'sulfation': 'Sulfation',
    'citrullination': 'Citrullination',
    'nitration': 'Nitration',
    'glutathionylation': 'Glutathionylation',
    'glycation': 'Glycation',
    'geranylgeranylation': 'Geranylgeranylation',
    'crotonylation': 'Crotonylation',
    'succinylation': 'Succinylation',
    'lactylation': 'Lactylation',
    'formylation': 'Formylation',
}

# Mechanisms that REMOVE a modification (effect then refers to the
# de-modified state — important for interpretation).
SIGNOR_DEMOD_MECHANISMS = {
    'dephosphorylation', 'deacetylation', 'deubiquitination', 'demethylation',
    'desumoylation', 'deneddylation', 'deglycosylation', 'depalmitoylation',
}

# A SIGNOR 'glycosylation' record does not specify the linkage; the shared
# classes_compatible (ptm_annotation) lets it match any glycosylation site
# class from normalize_mod. Re-exported so existing imports keep working.


def normalize_effect(effect_raw):
    """SIGNOR EFFECT -> 'activate' / 'inhibit' / 'unknown'.

    EFFECT values are fine-grained ('up-regulates activity',
    'down-regulates quantity by destabilization', ...); the direction is
    carried by the prefix."""
    s = str(effect_raw).strip().lower()
    if s.startswith('up-regulates'):
        return 'activate'
    if s.startswith('down-regulates'):
        return 'inhibit'
    return 'unknown'


# Short edge-label abbreviations for the network (mechanism + residue).
_MECH_ABBR = {
    'phosphorylation': 'phos', 'dephosphorylation': 'dephos',
    'acetylation': 'ac', 'deacetylation': 'deac',
    'methylation': 'me', 'demethylation': 'deme',
    'ubiquitination': 'ub', 'polyubiquitination': 'polyUb',
    'deubiquitination': 'deub',
    'sumoylation': 'SUMO', 'desumoylation': 'deSUMO',
    'neddylation': 'NEDD8', 'deneddylation': 'deNEDD8',
    'glycosylation': 'glyc', 'deglycosylation': 'deglyc',
    'palmitoylation': 'palm', 'depalmitoylation': 'depalm',
    's-nitrosylation': 'SNO', 'nitrosylation': 'SNO',
    'oxidation': 'ox', 'hydroxylation': 'OH',
    'adp-ribosylation': 'ADPr', 'myristoylation': 'myr',
    'farnesylation': 'farn', 'carboxylation': 'carb',
    'sulfation': 'sulf', 'citrullination': 'citru', 'nitration': 'nitr',
    'glutathionylation': 'glut', 'glycation': 'glycat',
    'geranylgeranylation': 'gerger', 'crotonylation': 'crot',
    'succinylation': 'succ', 'lactylation': 'lact', 'formylation': 'form',
}

_RESIDUE_RE = re.compile(r'([A-Za-z]{3})[^0-9]{0,3}(\d+)')

# UniProt isoform suffix ('P04637-2' -> 'P04637'). Applied ONLY to
# UniProt-shaped accessions so complex ids like 'SIGNOR-C144' survive.
_ISOFORM_RE = re.compile(r'^([A-Z0-9]{6}(?:[A-Z0-9]{4})?)-\d+$')


def _base_accession(pid) -> str:
    m = _ISOFORM_RE.match(str(pid))
    return m.group(1) if m else str(pid)


def parse_residue(residue_str):
    """'Ser315' -> ('Ser', 315). Returns (None, None) if unparseable."""
    if not isinstance(residue_str, str) or not residue_str.strip():
        return None, None
    m = _RESIDUE_RE.search(residue_str)
    if not m:
        return None, None
    return m.group(1), int(m.group(2))


# ---------------------------------------------------------------------------
# Per-protein fetching (parallel)
# ---------------------------------------------------------------------------

def fetch_signor_protein(uniprot_id: str, session: requests.Session,
                         organism: int = 9606, retries: int = 3,
                         timeout: int = 60):
    """Fetch all curated interactions of one protein from SIGNOR.

    Returns a list of raw TSV rows (lists of 29 strings), or None ONLY for
    a genuine miss (SIGNOR answered successfully but has no interactions
    for the protein). A persistent server/network failure — including a
    repeatedly truncated response body — raises
    requests.exceptions.RequestException so the caller can tell an outage
    apart from a real negative."""
    params = {'organism': organism, 'id': uniprot_id}
    for attempt in range(retries + 1):
        r = _request_with_retry("GET", SIGNOR_API_URL, session=session,
                                retries=retries, timeout=timeout,
                                params=params)
        rows = [line.split('\t')
                for line in r.text.splitlines() if line.strip()]
        # Data rows carry a trailing empty field (trailing tab), i.e.
        # len(SIGNOR_COLUMNS)+1 fields; accept and trim to the header.
        rows = [row[:len(SIGNOR_COLUMNS)] for row in rows
                if len(row) >= len(SIGNOR_COLUMNS)]
        # The server occasionally drops the connection mid-body: the
        # response is then truncated and no complete rows survive —
        # treat that as a retryable failure, not as "no interactions".
        if not rows and len(r.text) > 2000:
            if attempt < retries:
                time.sleep(2 * (attempt + 1))
                continue
            raise requests.exceptions.ChunkedEncodingError(
                f"SIGNOR response for {uniprot_id} is truncated "
                f"({len(r.text)} bytes, no complete rows)")
        return rows if rows else None
    return None


def _fetch_signor_parallel(query_ids, session, organism, max_workers):
    """Query SIGNOR for each id in parallel.

    Returns ({query_id: raw TSV rows}, [genuine misses], [failed ids]).
    'Failed' means the request itself could not be completed (server or
    network error) — unlike a genuine miss it must not be treated as
    'SIGNOR has no data for this protein'.
    """
    fetched = {}
    failed = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(fetch_signor_protein, pid, session,
                                   organism=organism): pid
                   for pid in query_ids}
        done = 0
        for future in as_completed(futures):
            pid = futures[future]
            try:
                rows = future.result()
            except Exception as e:
                logger.warning(f"SIGNOR fetch failed for {pid}: {e}")
                failed.append(pid)
                done += 1
                continue
            if rows:
                fetched[pid] = rows
            done += 1
            if done % 50 == 0:
                logger.info(f"SIGNOR: fetched {done}/{len(query_ids)} proteins")
    missing = [p for p in query_ids if p not in fetched and p not in failed]
    return fetched, missing, failed


def fetch_signor_edges(protein_ids, organism: int = 9606,
                       max_workers: int = 6, output_dir: str = None) -> pd.DataFrame:
    """Fetch and clean SIGNOR interactions for all proteins in parallel.

    Obsolete/secondary UniProt accessions (no SIGNOR record under the old
    id) go through the SHARED UniProt ID-mapping cache
    (<output_dir>/uniprot_idmap.csv, see dbconnect.apply_idmap /
    resolve_unmapped_ids): proteins already resolved by any previous
    database annotation are queried with the current accession right away;
    the remaining misses are resolved through the API once and retried. In
    the returned edge table the mapped protein is relabelled with the
    ORIGINAL accession (ida/idb and their *_base variants) so that matching
    against the experimental table and the network view stay consistent.

    Returns the edge table with normalized columns:
      entitya, typea, ida, entityb, typeb, idb,
      effect_raw, effect ('activate'/'inhibit'/'unknown'),
      mechanism, ptm_class (shared vocabulary or None),
      mod_action ('add'/'remove'/None), residue ('Ser315'), position (Int64),
      sequence, tax_id, pmid, direct (bool), score (float),
      signor_id, sentence

    Raises RuntimeError when NO protein could be fetched and at least one
    failure occurred — an all-failure result must never reach the caller as
    an empty table, because the caller would cache it as a fake
    all-negative annotation. A genuine all-miss (SIGNOR answered every
    query successfully, but knows none of the proteins) still returns an
    empty DataFrame.
    """
    cols = ['entitya', 'typea', 'ida', 'entityb', 'typeb', 'idb',
            'effect_raw', 'effect', 'mechanism', 'ptm_class', 'mod_action',
            'residue', 'position', 'sequence', 'tax_id', 'pmid', 'direct',
            'score', 'signor_id', 'sentence']
    ids = [str(p) for p in pd.unique(pd.Series(list(protein_ids))) if pd.notna(p)]
    if not ids:
        return pd.DataFrame(columns=cols)

    # Isoform accessions ('P04637-2') are queried via the canonical accession.
    base_ids = sorted({_base_accession(p) for p in ids})

    # Shared UniProt ID-mapping cache: {original_base: query accession}.
    query_plan = apply_idmap(base_ids, output_dir)
    relabel = {q: b for b, q in query_plan.items() if q != b}
    if relabel:
        logger.info(f"UniProt ID-mapping cache: querying SIGNOR with current "
                    f"accessions for {len(relabel)} proteins.")

    all_rows = []
    session = requests.Session()
    session.headers.update({
        'User-Agent': 'OpenPtmFinder SIGNOR annotation (academic research use)'})
    all_failed = []
    try:
        query_ids = sorted(set(query_plan.values()))
        fetched, missing, failed = _fetch_signor_parallel(query_ids, session,
                                                          organism, max_workers)
        all_failed.extend(failed)
        for rows in fetched.values():
            all_rows.extend(rows)

        # Only proteins queried with their OWN accession are candidates for
        # remapping (already-remapped misses would fail again identically);
        # proteins lost to network/server failures are excluded — remapping
        # would not have helped them and they must not be cached as negatives.
        missing = set(missing)
        retry_src = [b for b, q in query_plan.items() if q in missing and q == b]
        if retry_src:
            try:
                # raises RuntimeError if the UniProt API is unreachable —
                # nothing is cached in that case
                mapping = resolve_unmapped_ids(sorted(retry_src), output_dir)
            except RuntimeError as e:
                logger.warning(f"{e}; proteins without SIGNOR data are left "
                               f"unannotated this run (not cached as "
                               f"unmappable).")
                mapping = None
            if mapping:
                logger.info(f"SIGNOR: UniProt ID mapping resolved {len(mapping)} "
                            f"of {len(retry_src)} proteins without SIGNOR data.")
                refetched, still, still_failed = _fetch_signor_parallel(
                    sorted(set(mapping.values())), session, organism, max_workers)
                all_failed.extend(still_failed)
                for q, rows in refetched.items():
                    all_rows.extend(rows)
                for old, new in mapping.items():
                    if new in refetched:
                        relabel[new] = old  # relabel edges to the original id
                if still:
                    n_still = sum(n in still for n in mapping.values())
                    logger.info(f"SIGNOR: no data even after ID remapping for "
                                f"{n_still} proteins.")
            else:
                logger.info(f"SIGNOR: UniProt ID mapping found no current "
                            f"accession for {len(retry_src)} proteins without "
                            f"SIGNOR data (left unannotated).")
    finally:
        session.close()

    if not all_rows:
        if all_failed:
            # Everything we got back is a failure, not a genuine 'no data':
            # caching an all-negative annotation now would be wrong, and the
            # cache-coverage check would happily reuse it next run.
            raise RuntimeError(
                f"SIGNOR returned no data: all {len(all_failed)} failed "
                f"protein queries ended with server/network errors. No "
                f"annotation was cached; retry the run later.")
        logger.warning("No data fetched from SIGNOR.")
        return pd.DataFrame(columns=cols)

    if all_failed:
        logger.warning(f"SIGNOR: {len(all_failed)} proteins could not be "
                       f"fetched due to server/network errors and are left "
                       f"unannotated this run; rerun with --recalc_results "
                       f"to retry them.")

    raw = pd.DataFrame(all_rows, columns=SIGNOR_COLUMNS)

    # The same edge appears in the ego-network of every queried endpoint —
    # deduplicate on the curated relation id.
    raw['SIGNOR_ID'] = raw['SIGNOR_ID'].replace('', np.nan)
    raw = (raw.drop_duplicates(subset=['SIGNOR_ID'], keep='first')
              if raw['SIGNOR_ID'].notna().any()
              else raw.drop_duplicates(keep='first'))

    edges = pd.DataFrame({
        'entitya': raw['ENTITYA'],
        'typea': raw['TYPEA'],
        'ida': raw['IDA'],
        'entityb': raw['ENTITYB'],
        'typeb': raw['TYPEB'],
        'idb': raw['IDB'],
        'effect_raw': raw['EFFECT'],
        'mechanism': raw['MECHANISM'].replace('', np.nan),
        'residue': raw['RESIDUE'].replace('', np.nan),
        'sequence': raw['SEQUENCE'].replace('', np.nan),
        'tax_id': raw['TAX_ID'],
        'pmid': raw['PMID'].replace('', np.nan),
        'direct': raw['DIRECT'].str.strip().str.lower().eq('t'),
        'score': pd.to_numeric(raw['SCORE'], errors='coerce'),
        'signor_id': raw['SIGNOR_ID'],
        'sentence': raw['SENTENCE'],
    })
    edges['effect'] = edges['effect_raw'].map(normalize_effect)
    mech_norm = edges['mechanism'].str.strip().str.lower()
    edges['ptm_class'] = mech_norm.map(SIGNOR_MECHANISM_MAP)
    edges['mod_action'] = np.where(
        edges['ptm_class'].isna(), None,
        np.where(mech_norm.isin(SIGNOR_DEMOD_MECHANISMS), 'remove', 'add'))
    parsed = edges['residue'].map(parse_residue)
    edges['position'] = pd.array([p[1] for p in parsed], dtype='Int64')

    # Endpoint-type filter: proteins/families/complexes only.
    keep = edges['typea'].isin(_ALLOWED_TYPES) & edges['typeb'].isin(_ALLOWED_TYPES)
    edges = edges[keep].reset_index(drop=True)

    # Base (canonical) accessions for matching against isoform-bearing ids.
    edges['ida_base'] = edges['ida'].map(_base_accession)
    edges['idb_base'] = edges['idb'].map(_base_accession)

    # UniProt-remapped queries: relabel the mapped protein back to the
    # ORIGINAL accession everywhere it appears as an edge endpoint.
    if relabel:
        for col in ('ida', 'idb', 'ida_base', 'idb_base'):
            edges[col] = edges[col].replace(relabel)

    edges = _deduplicate_ptm_edges(edges)
    logger.info(f"SIGNOR: {len(edges)} unique interactions for "
                f"{len(query_ids)} queried proteins (organism={organism}); "
                f"PTM-mechanism edges: {int(edges['ptm_class'].notna().sum())}")
    return edges[cols + ['ida_base', 'idb_base']]


# ---------------------------------------------------------------------------
# Site-level annotation: what does the PTM at this site do to the protein
# ---------------------------------------------------------------------------

def _aggregate_effect(effects: pd.Series) -> str:
    s = set(effects.dropna())
    if 'activate' in s and 'inhibit' in s:
        return 'conflicting'
    if 'activate' in s:
        return 'activate'
    if 'inhibit' in s:
        return 'inhibit'
    return 'unknown'


def _deduplicate_ptm_edges(edges: pd.DataFrame) -> pd.DataFrame:
    """Collapse evidence rows that describe the same causal PTM edge.

    Edge identity is ONLY source node + target node + PTM class + residue
    position. PMID, SIGNOR_ID, score and curator evidence do not create new
    edges. Supporting identifiers are retained as semicolon-joined values;
    opposing effects become ``conflicting``. Non-PTM context rows are unchanged.
    """
    if edges is None or edges.empty:
        return edges
    required = ['ida_base', 'idb_base', 'ptm_class', 'position']
    missing = [c for c in required if c not in edges.columns]
    if missing:
        raise KeyError(f"Required SIGNOR edge columns missing: {missing}")

    ptm = edges[edges['ptm_class'].notna()].copy()
    context = edges[edges['ptm_class'].isna()].copy()
    if ptm.empty:
        return edges.copy()
    ptm['position'] = pd.to_numeric(ptm['position'], errors='coerce').astype('Int64')

    def _joined(values):
        result = []
        for value in values:
            if pd.isna(value):
                continue
            if isinstance(value, (float, np.floating)) and float(value).is_integer():
                text = str(int(value))
            else:
                text = str(value).strip()
            if text and text.lower() not in {'none', 'nan', '<na>'} \
                    and text not in result:
                result.append(text)
        return ';'.join(result) if result else np.nan

    rows = []
    for _, grp in ptm.groupby(['ida_base', 'idb_base', 'ptm_class', 'position'],
                              dropna=False, sort=False):
        row = grp.iloc[0].copy()
        for col in ('pmid', 'signor_id', 'effect_raw', 'mod_action', 'sentence'):
            if col in grp.columns:
                row[col] = _joined(grp[col])
        row['effect'] = _aggregate_effect(grp['effect'])
        if 'direct' in grp.columns:
            row['direct'] = bool(_optional_bool(grp['direct'])
                                 .fillna(False).astype(bool).any())
        if 'score' in grp.columns:
            scores = pd.to_numeric(grp['score'], errors='coerce')
            row['score'] = scores.max() if scores.notna().any() else np.nan
        rows.append(row)

    unique = pd.DataFrame(rows, columns=ptm.columns)
    unique['position'] = pd.to_numeric(
        unique['position'], errors='coerce').astype('Int64')
    if 'direct' in unique.columns:
        unique['direct'] = unique['direct'].astype(bool)
    combined = pd.concat([unique, context], ignore_index=True)
    combined = combined[edges.columns]
    if len(combined) < len(edges):
        logger.info("SIGNOR edge identity: collapsed %d evidence rows into %d "
                    "edges; PMID-only duplicates no longer create parallel edges.",
                    len(edges), len(combined))
    return combined


def _format_regulations(df: pd.DataFrame) -> pd.Series:
    """'PLK1 phosphorylation->down-regulates' per edge row."""
    direction = df['effect'].map({'activate': 'up-regulates',
                                  'inhibit': 'down-regulates'}).fillna('?')
    return (df['entitya'].astype(str) + ' ' +
            df['mechanism'].fillna('?').astype(str) + '->' + direction)


def _match_signor(sites: pd.DataFrame, edges: pd.DataFrame,
                  position_tolerance: int = 0) -> pd.DataFrame:
    """Add exact or position-tolerant SIGNOR annotation to unique sites.

    ``position_tolerance=0`` retains residue-exact matching. Any positive
    integer N allows near matches within ±N residues; distance is always
    recorded. For each site/PTM class only closest SIGNOR positions aggregate.
    """
    position_tolerance = int(position_tolerance)
    if position_tolerance < 0:
        raise ValueError("SIGNOR position_tolerance must be a non-negative integer.")
    sites = sites.copy()
    for col, default in [('in_SIGNOR', False), ('signor_evidence', None),
                         ('signor_matched_ptm_classes', None),
                         ('signor_effect_on_protein', None),
                         ('signor_regulations', None), ('signor_regulators', None),
                         ('signor_pmids', None), ('signor_match_distance', pd.NA)]:
        sites[col] = default
    sites['signor_match_distance'] = sites['signor_match_distance'].astype('Int64')

    if edges.empty:
        return sites

    # Only causal PTM edges INTO the measured proteins can annotate a site.
    ptm_in = edges[edges['ptm_class'].notna()].copy()
    if ptm_in.empty:
        return sites

    left = sites[['id_prot_base', 'canonical_position',
                  'canonical_residue_match']].copy()
    left['site_row'] = sites.index
    # Multi-label sites: explode into (site, class) pairs so every
    # interpretation label participates in the typed matching.
    left['norm_mod'] = sites['norm_mods'] if 'norm_mods' in sites.columns \
        else sites['norm_mod'].map(lambda c: (c,))
    left = left.explode('norm_mod')
    m = left.merge(
        ptm_in[['idb_base', 'position', 'ptm_class', 'entitya', 'mechanism',
                'effect', 'pmid']],
        left_on='id_prot_base', right_on='idb_base', how='inner')
    # Typed matching: SIGNOR mechanism class vs site PTM class.
    compat = [classes_compatible(sc, mc)
              for sc, mc in zip(m['ptm_class'], m['norm_mod'])]
    m = m[pd.Series(compat, index=m.index)]
    if m.empty:
        return sites

    m = m.copy()
    m['regulation'] = _format_regulations(m)
    m['match_distance'] = (
        m['position'].astype('Float64')
        - m['canonical_position'].astype('Float64')).abs()
    site_match = (m['position'].notna() & m['canonical_position'].notna()
                  & m['canonical_residue_match'].fillna(False).astype(bool)
                  & m['match_distance'].le(position_tolerance))
    matched = m[site_match].copy()
    if not matched.empty:
        # Exact evidence wins over near evidence for the same site/PTM class.
        closest = matched.groupby(['site_row', 'norm_mod'])['match_distance'].transform('min')
        matched = matched[matched['match_distance'].eq(closest)]

    def _aggregate(sub: pd.DataFrame) -> pd.Series:
        return pd.Series({
            'effect': _aggregate_effect(sub['effect']),
            'regulations': ';'.join(sorted(set(sub['regulation']))),
            'regulators': ';'.join(sorted(set(sub['entitya'].astype(str)))),
            'pmids': ';'.join(sorted({str(p) for p in sub['pmid'].dropna()} - {''})) or None,
        })

    # 1) residue matches -> 'site' (distance 0) or 'near' (distance 1/2)
    if not matched.empty:
        # groupby(external key) instead of groupby(col).apply(...,
        # include_groups=False): the include_groups kwarg only exists in
        # pandas >= 2.2, and this form warns on none of the versions.
        agg = (matched.drop(columns='site_row')
               .groupby(matched['site_row']).apply(_aggregate))
        rows = agg.index.to_numpy()
        distances = matched.groupby('site_row')['match_distance'].min()
        sites.loc[rows, 'in_SIGNOR'] = True
        sites.loc[rows, 'signor_evidence'] = [
            'site' if int(distances.loc[row]) == 0 else 'near' for row in rows]
        sites.loc[rows, 'signor_match_distance'] = [
            int(distances.loc[row]) for row in rows]
        # Record exactly which interpretations of a multi-class site have a
        # residue-level SIGNOR record. in_SIGNOR alone would otherwise look
        # like evidence for every class at that residue.
        hit = matched.groupby('site_row')['norm_mod'].agg(set)
        order = sites['norm_mods'] if 'norm_mods' in sites.columns \
            else sites['norm_mod'].map(lambda c: (c,))
        sites.loc[hit.index, 'signor_matched_ptm_classes'] = [
            ';'.join(c for c in order.loc[sr] if c in hit.loc[sr])
            for sr in hit.index]
        sites.loc[rows, 'signor_effect_on_protein'] = agg['effect'].to_numpy()
        sites.loc[rows, 'signor_regulations'] = agg['regulations'].to_numpy()
        sites.loc[rows, 'signor_regulators'] = agg['regulators'].to_numpy()
        sites.loc[rows, 'signor_pmids'] = agg['pmids'].to_numpy()

    # 2) protein-level matches (right PTM class, no/unknown residue) for the
    #    remaining sites -> signor_evidence='protein'
    rest = m[~m['site_row'].isin(sites.index[sites['in_SIGNOR']])]
    rest = rest[rest['position'].isna()]
    if not rest.empty:
        agg = (rest.drop(columns='site_row')
               .groupby(rest['site_row']).apply(_aggregate))
        rows = agg.index.to_numpy()
        sites.loc[rows, 'signor_evidence'] = 'protein'
        sites.loc[rows, 'signor_effect_on_protein'] = agg['effect'].to_numpy()
        sites.loc[rows, 'signor_regulations'] = agg['regulations'].to_numpy()
        sites.loc[rows, 'signor_regulators'] = agg['regulators'].to_numpy()
        sites.loc[rows, 'signor_pmids'] = agg['pmids'].to_numpy()

    return sites


def annotate_sites_with_signor(psm_df: pd.DataFrame,
                               organism: int = 9606,
                               max_workers: int = 6,
                               modification_col: str = 'Modification',
                               reference_label: str = 'reference',
                               output_dir: str = None,
                               canonical_mapper=None,
                               fasta_file: str = None,
                               position_tolerance: int = 0):
    """Annotate unique modified sites with SIGNOR causal PTM interactions.

    Returns (sites_df, edges_df):
      sites_df — one row per unique (id_prot, position_in_protein,
                 Modification) position with SIGNOR annotation columns
                 (different PTMs at one residue remain separate rows;
                 a representative peptide is observational detail only);
      edges_df — the full cleaned SIGNOR edge table (for the network and
                 for caching in <output_dir>/signor_edges.csv).
    """
    keys = ['id_prot', 'position_in_protein', modification_col]
    missing = [c for c in keys if c not in psm_df.columns]
    if missing:
        raise KeyError(f"Required columns missing for SIGNOR annotation: {missing}")

    # Modification is part of the key, so multiple PTMs at the same residue
    # produce separate annotation rows and receive only their own evidence.
    sites = aggregate_site_labels(psm_df, keys, modification_col,
                                  reference_label)
    if sites.empty:
        logger.warning("No modified sites to annotate with SIGNOR.")
        return pd.DataFrame(), pd.DataFrame()

    if canonical_mapper is None:
        if fasta_file:
            canonical_mapper = CanonicalCoordinateMapper.from_fasta(
                fasta_file, sites['id_prot'].unique())
        else:
            if sites['id_prot'].map(CanonicalCoordinateMapper.is_isoform).any():
                raise ValueError(
                    "SIGNOR annotation of isoform sites requires a shared "
                    "canonical_mapper or fasta_file.")
            canonical_mapper = CanonicalCoordinateMapper({})
    sites = canonical_mapper.annotate_frame(sites)
    sites['id_prot_base'] = sites['canonical_protein']

    protein_ids = sites['id_prot'].unique()
    logger.info(f"SIGNOR annotation: {len(sites)} unique modification positions, "
                f"{len(protein_ids)} proteins, organism={organism}")

    edges = fetch_signor_edges(protein_ids, organism=organism,
                               max_workers=max_workers, output_dir=output_dir)
    if edges.empty:
        # Total fetch failure — return empty so the caller does NOT cache
        # a fake all-negative annotation (next run will retry the fetch).
        logger.warning("SIGNOR returned no interactions; annotation skipped.")
        return pd.DataFrame(), edges

    sites = _match_signor(sites, edges, position_tolerance=position_tolerance)
    sites['all_ptm_classes'] = sites['norm_mods'].map(
        lambda t: ';'.join(t) if t else None)

    logger.info(f"SIGNOR annotation done: site-level={int(sites['in_SIGNOR'].sum())}, "
                f"protein-level={int((sites['signor_evidence'] == 'protein').sum())} "
                f"of {len(sites)} sites")

    sites['signor_coordinate_system'] = 'canonical'
    sites['signor_position_tolerance'] = int(position_tolerance)
    out_cols = ['id_prot', 'position_in_protein', modification_col,
                'all_ptm_classes']
    if 'mod_AA' in sites.columns:
        out_cols.append('mod_AA')  # residue-aware normalization on cache reuse
    if 'modified_peptide_x' in sites.columns:
        out_cols.append('modified_peptide_x')  # representative observation
    out_cols += ['mods', 'in_SIGNOR', 'signor_evidence',
                 'signor_match_distance', 'signor_matched_ptm_classes',
                 'signor_effect_on_protein',
                 'signor_regulations', 'signor_regulators', 'signor_pmids',
                 'signor_coordinate_system', 'signor_position_tolerance'] + COORDINATE_COLUMNS
    return sites[out_cols], edges


# ---------------------------------------------------------------------------
# Network visualization
# ---------------------------------------------------------------------------

# Node and edge palettes remain distinct: red/blue = measured up/down,
# purple = mixed-site proteins, orange/purple = activation/inhibition edges.
_EFFECT_COLORS = {'activate': '#ff5722', 'inhibit': '#8e44ad',
                  'unknown': '#97a3ae', 'conflicting': '#d33682'}
_CONTEXT_COLOR = 'rgba(151,163,174,0.45)'
_SEED_COLORS = {'up': '#e74c3c', 'down': '#3498db', 'ns': '#b8c2cc',
                'mixed': '#6c5ce7'}
_REGULATOR_COLOR = '#8d99a6'
_BORDER_COLOR = '#1b2a41'


def _optional_bool(values: pd.Series) -> pd.Series:
    """Parse differential-call columns while preserving missing values.

    Numeric parsing comes first so CSV float representations ('1.0'/'0.0')
    are equivalent to booleans and integer flags. Non-numeric textual labels
    are handled separately; unrecognised values remain missing.
    """
    out = pd.Series(pd.NA, index=values.index, dtype='boolean')
    numeric = pd.to_numeric(values, errors='coerce')
    numeric_mask = numeric.notna()
    out.loc[numeric_mask] = numeric.loc[numeric_mask].ne(0).to_numpy()

    truth = {'true', 't', 'yes', 'y', 'diff', 'de', 'significant', 'sig'}
    falsity = {'false', 'f', 'no', 'n', 'ns', 'not significant', 'none', ''}
    text = values.astype('string').str.strip().str.lower()
    text_mask = out.isna()
    out.loc[text_mask & text.isin(truth)] = True
    out.loc[text_mask & text.isin(falsity)] = False
    return out


def _network_contrasts(output_dir: str) -> list:
    """Return the pairwise comparisons available in current final CSVs."""
    if not output_dir:
        return []
    try:
        try:
            from .report import _load_stat_results_csv
        except ImportError:
            from report import _load_stat_results_csv
        stats = _load_stat_results_csv(output_dir)
    except Exception:
        # _network_statistics() emits the detailed loading warning later.
        return []
    if stats is None or stats.empty or 'contrast' not in stats.columns:
        return []
    values = stats['contrast'].astype('string').str.strip()
    return sorted(v for v in values.dropna().unique() if v)


def _contrast_description(contrast: str):
    """Human-readable comparison and the direction of its log2 fold change."""
    if contrast is None or not str(contrast).strip():
        return '', ''
    contrast = str(contrast).strip()
    parts = contrast.split('_vs_', 1)
    if len(parts) == 2:
        numerator, denominator = parts
        return (f'{numerator} vs {denominator}',
                f'log2FC = {numerator} − {denominator}; '
                f'positive log2FC = higher in {numerator}')
    return contrast, 'log2FC direction is defined by the contrast column'


def _contrast_output_path(output_html: str, contrast: str, index: int) -> str:
    """Stable, filesystem-safe output name for one pairwise comparison."""
    token = re.sub(r'[^A-Za-z0-9._-]+', '_', str(contrast)).strip('._-')
    token = token or 'contrast'
    root, ext = os.path.splitext(output_html)
    return f'{root}_{index:02d}_{token}{ext or ".html"}'


def _network_statistics(output_dir: str, contrast: str = None) -> pd.DataFrame:
    """Read cached statistics and choose one display row per original site.

    No model is refitted. Peptide-level positions are expanded before the best
    row is selected. A user-provided is_diff call takes precedence; otherwise
    the report's adjusted-P/logFC thresholds are used later as the fallback.
    Exactly one pairwise contrast is selected before de-duplicating site rows:
    effects from different comparisons must never be mixed in one network.
    """
    empty = pd.DataFrame(columns=[
        'id_prot', 'position_in_protein', 'Modification', 'logFC', 'pval',
        'contrast', 'is_diff', '_has_stat', '_generic_mod'])
    if not output_dir:
        return empty
    try:
        try:
            from .report import _load_stat_results_csv, _normalized_ptm_labels
        except ImportError:
            from report import _load_stat_results_csv, _normalized_ptm_labels
        # Read the current final CSVs, not report_data/stat_results.parquet:
        # during a recalculation this network is built BEFORE the Parquet data
        # layer is refreshed, so the latter can still contain the previous run
        # without the newly calculated is_diff column.
        stats = _load_stat_results_csv(output_dir)
    except Exception as e:
        logger.warning(f"Could not load cached statistics for SIGNOR network: {e}")
        return empty
    if stats is None or stats.empty or 'protein' not in stats.columns:
        return empty

    stats = stats.copy()
    stats['id_prot'] = stats['protein'].astype('string')
    mod_aa = stats['mod_AA'].astype('string') if 'mod_AA' in stats.columns else None
    stats['Modification'] = _normalized_ptm_labels(stats['modification'], mod_aa)
    parsed = (stats['position'] if 'position' in stats.columns
              else pd.Series(pd.NA, index=stats.index))
    exported = (stats['position_in_protein'] if 'position_in_protein' in stats.columns
                else pd.Series(pd.NA, index=stats.index))
    position = parsed.astype('string').mask(parsed.isna(), exported.astype('string'))
    stats['_position_parts'] = position.map(
        lambda value: str(value).split(';') if pd.notna(value) else [])
    stats = stats.explode('_position_parts')
    stats['position_in_protein'] = (pd.to_numeric(
        stats['_position_parts'], errors='coerce').round().astype('Int64'))
    stats['logFC'] = pd.to_numeric(stats.get('logFC'), errors='coerce')
    stats['pval'] = pd.to_numeric(stats.get('adj.P.Val'), errors='coerce')
    stats['contrast'] = (stats['contrast'].astype('string').str.strip()
                         if 'contrast' in stats.columns else '')
    available = sorted(v for v in stats['contrast'].dropna().unique() if v)
    if contrast is not None:
        contrast = str(contrast).strip()
        if contrast not in available:
            raise ValueError(
                f"SIGNOR contrast {contrast!r} is absent from the final "
                f"statistical tables. Available contrasts: {available}")
        stats = stats[stats['contrast'] == contrast].copy()
        logger.info("SIGNOR contrast selected: %s (%d site-contrast rows).",
                    contrast, len(stats))
    elif len(available) > 1:
        raise ValueError(
            "SIGNOR cannot select one site result across multiple contrasts: "
            f"{available}. Build a separate network for each contrast or pass "
            "contrast explicitly; mixing their logFC/is_diff values would be "
            "ambiguous.")
    stats['is_diff'] = (_optional_bool(stats['is_diff'])
                        if 'is_diff' in stats.columns
                        else pd.Series(pd.NA, index=stats.index, dtype='boolean'))
    logger.info(
        "SIGNOR statistics loaded: %d site-contrast rows; is_diff present for "
        "%d rows (%d differential).", len(stats),
        int(stats['is_diff'].notna().sum()),
        int(stats['is_diff'].fillna(False).sum()))
    stats['_has_stat'] = True
    stats['_generic_mod'] = stats['Modification'].str.lower().isin(
        {'common', 'common pool', 'common_pool'})
    family = (stats['mod_family'].astype('string') if 'mod_family' in stats.columns
              else pd.Series('', index=stats.index, dtype='string'))
    stats['_family_rank'] = (family.str.contains('no protein adj', regex=False)
                             | family.str.endswith('_unadjusted')).astype(int)
    stats['_de_rank'] = (~stats['is_diff'].fillna(False)).astype(int)
    stats = stats.dropna(subset=['id_prot', 'position_in_protein', 'Modification'])
    stats = stats.sort_values(
        ['_de_rank', '_family_rank', 'pval'], na_position='last')
    keep = ['id_prot', 'position_in_protein', 'Modification', 'logFC', 'pval',
            'contrast', 'is_diff', '_has_stat', '_generic_mod']
    specific = stats[~stats['_generic_mod']].drop_duplicates(
        ['id_prot', 'position_in_protein', 'Modification'])[keep]
    generic = stats[stats['_generic_mod']].drop_duplicates(
        ['id_prot', 'position_in_protein'])[keep]
    return pd.concat([frame for frame in (specific, generic) if not frame.empty],
                     ignore_index=True) if not stats.empty else empty


def _prepare_network_sites(sites_df: pd.DataFrame, output_dir: str,
                           contrast: str = None) -> pd.DataFrame:
    """Attach one contrast's cached quantitative results to SIGNOR sites."""
    sites = sites_df.copy().reset_index(drop=True)
    sites['id_prot_base'] = sites['id_prot'].map(_base_accession)
    if 'canonical_protein' not in sites.columns:
        sites['canonical_protein'] = sites['id_prot_base']
    sites['canonical_protein'] = sites['canonical_protein'].fillna(sites['id_prot_base'])
    if 'canonical_position' not in sites.columns:
        sites['canonical_position'] = sites['position_in_protein']
    sites['canonical_position'] = pd.to_numeric(
        sites['canonical_position'], errors='coerce').astype('Int64')

    # Use the same normalized PTM vocabulary on BOTH sides of the statistics
    # join and in the DE-edge keys. In particular, phospho-enrichment caches
    # may retain 'Phospho' while final statistics use 'Phosphorylation'; an
    # exact join on the raw labels silently discarded every is_diff value.
    try:
        try:
            from .report import _normalized_ptm_labels
        except ImportError:
            from report import _normalized_ptm_labels
        mod_aa = (sites['mod_AA'].astype('string')
                  if 'mod_AA' in sites.columns else None)
        normalized_mod = _normalized_ptm_labels(sites['Modification'], mod_aa)
        if 'all_ptm_classes' in sites.columns:
            classes = sites['all_ptm_classes'].astype('string').str.strip()
            single_class = classes.where(
                classes.notna() & classes.ne('')
                & ~classes.str.contains(';', regex=False))
            normalized_mod = single_class.where(
                single_class.notna(), normalized_mod)
        sites['Modification'] = normalized_mod.astype('string')
    except Exception as e:
        # Do not silently fall back to raw labels: that would recreate the
        # difficult-to-diagnose threshold-only network. Missing annotations
        # are preferable to attaching a result to the wrong PTM class.
        raise ValueError(
            f"Could not normalize SIGNOR modification labels: {e}") from e
    sites['ptm_class'] = sites['Modification']
    sites['site_aa'] = ''

    stats = _network_statistics(output_dir, contrast=contrast)
    value_cols = ['logFC', 'pval', 'contrast', 'is_diff', '_has_stat']
    for col in value_cols:
        sites[col] = (pd.Series(pd.NA, index=sites.index, dtype='boolean')
                      if col == 'is_diff' else pd.NA)
    if not stats.empty:
        specific = stats[~stats['_generic_mod']]
        merged = sites[['id_prot', 'position_in_protein', 'Modification']].merge(
            specific, on=['id_prot', 'position_in_protein', 'Modification'],
            how='left', sort=False)
        # The left keys are unique in signor_sites.csv; guard against an
        # accidental many-to-many expansion before assigning by row position.
        if len(merged) == len(sites):
            for col in value_cols:
                sites[col] = merged[col].to_numpy()
        else:
            logger.warning(
                "SIGNOR statistics join produced %d rows for %d unique sites; "
                "specific statistics were not assigned because the join keys "
                "are ambiguous.", len(merged), len(sites))
        missing = ~sites['_has_stat'].fillna(False).astype(bool)
        generic = stats[stats['_generic_mod']]
        if missing.any() and not generic.empty:
            recovered = sites.loc[missing, ['id_prot', 'position_in_protein']].merge(
                generic, on=['id_prot', 'position_in_protein'], how='left', sort=False)
            if len(recovered) == int(missing.sum()):
                for col in value_cols:
                    sites.loc[missing, col] = recovered[col].to_numpy()
    sites['is_diff'] = _optional_bool(sites['is_diff'])
    sites['logFC'] = pd.to_numeric(sites['logFC'], errors='coerce')
    sites['pval'] = pd.to_numeric(sites['pval'], errors='coerce')

    n_matched = int(sites['_has_stat'].fillna(False).astype(bool).sum())
    n_with_diff = int(sites['is_diff'].notna().sum())
    n_diff = int(sites['is_diff'].fillna(False).sum())
    logger.info(
        "SIGNOR statistics join: %d/%d sites matched; is_diff assigned to %d "
        "sites (%d differential).", n_matched, len(sites), n_with_diff, n_diff)
    if stats.empty:
        logger.warning(
            "SIGNOR network: no final statistical rows were available. Node "
            "colors and DE-edge calls will use the adjusted-P/logFC fallback.")
    elif n_with_diff == 0:
        logger.warning(
            "SIGNOR network: statistical rows were loaded, but no is_diff "
            "values reached the network sites. Node colors and DE-edge calls "
            "will use the adjusted-P/logFC fallback. Check the run log above "
            "and the protein/position/modification join keys.")
    elif n_matched < len(sites):
        logger.info(
            "SIGNOR network: %d identified sites have no matching statistical "
            "result (for example, they were not tested or lacked coverage).",
            len(sites) - n_matched)
    return sites


def _signor_exact_site_mask(sites: pd.DataFrame,
                            position_tolerance: int = 0) -> pd.Series:
    """PTM-compatible residue overlap within the selected position tolerance.

    Exact evidence has distance 0; near evidence has distance 1/2 and is used
    only when that tolerance is enabled. Protein-level evidence never colors.
    """
    if 'in_SIGNOR' in sites.columns:
        in_signor = _optional_bool(sites['in_SIGNOR']).fillna(False).astype(bool)
    else:
        in_signor = pd.Series(False, index=sites.index, dtype=bool)
    evidence = (sites['signor_evidence'].astype('string').str.strip().str.lower()
                if 'signor_evidence' in sites.columns
                else pd.Series('', index=sites.index, dtype='string'))
    residue_evidence = evidence.isin(['site', 'near'])
    if 'signor_match_distance' in sites.columns:
        distance = pd.to_numeric(
            sites['signor_match_distance'], errors='coerce')
        # Older exact-only caches have no distance column value: evidence
        # 'site' is unambiguously zero, whereas 'near' requires an explicit value.
        distance = distance.where(distance.notna(), evidence.eq('site').map(
            {True: 0.0, False: np.nan}))
        return (in_signor & residue_evidence
                & distance.le(position_tolerance)).fillna(False).astype(bool)
    return in_signor & evidence.eq('site')


def rematch_signor_sites_with_tolerance(sites_df: pd.DataFrame,
                                        edges_df: pd.DataFrame,
                                        position_tolerance: int = 0) -> pd.DataFrame:
    """Rebuild a SIGNOR site cache from existing edges without network access.

    The original cache columns and row order are preserved; SIGNOR fields are
    replaced by exact/near annotations for the selected non-negative tolerance.
    Statistical columns are neither required nor added.
    """
    sites = sites_df.copy().reset_index(drop=True)
    original_columns = list(sites.columns)
    sites['id_prot_base'] = sites['id_prot'].map(_base_accession)
    if 'canonical_protein' not in sites.columns:
        sites['canonical_protein'] = sites['id_prot_base']
    sites['canonical_protein'] = sites['canonical_protein'].fillna(
        sites['id_prot_base'])
    if 'canonical_position' not in sites.columns:
        sites['canonical_position'] = sites['position_in_protein']
    sites['canonical_position'] = pd.to_numeric(
        sites['canonical_position'], errors='coerce').astype('Int64')
    try:
        try:
            from .report import _normalized_ptm_labels
        except ImportError:
            from report import _normalized_ptm_labels
        mod_aa = (sites['mod_AA'].astype('string')
                  if 'mod_AA' in sites.columns else None)
        normalized_mod = _normalized_ptm_labels(sites['Modification'], mod_aa)
        if 'all_ptm_classes' in sites.columns:
            classes = sites['all_ptm_classes'].astype('string').str.strip()
            single_class = classes.where(
                classes.notna() & classes.ne('')
                & ~classes.str.contains(';', regex=False))
            normalized_mod = single_class.where(
                single_class.notna(), normalized_mod)
        sites['Modification'] = normalized_mod.astype('string')
    except Exception as exc:
        raise ValueError(
            f"Could not normalize SIGNOR modification labels: {exc}") from exc
    sites['ptm_class'] = sites['Modification']
    matched = _rematch_network_sites(
        sites, _deduplicate_ptm_edges(edges_df.copy()),
        position_tolerance=position_tolerance)
    matched['signor_position_tolerance'] = int(position_tolerance)
    new_columns = [c for c in matched.columns if c.startswith('signor_')
                   and c not in original_columns]
    return matched[original_columns + new_columns]


def _rematch_network_sites(sites: pd.DataFrame, edges: pd.DataFrame,
                           position_tolerance: int) -> pd.DataFrame:
    """Recreate exact/near annotation from caches before network rendering.

    This makes --report_only tolerant even when signor_sites.csv was produced
    by an older exact-only version. Quantitative columns are retained.
    """
    match_input = sites.copy()
    match_input['id_prot_base'] = match_input['canonical_protein']
    if 'canonical_residue_match' not in match_input.columns:
        match_input['canonical_residue_match'] = True
    if 'norm_mods' not in match_input.columns:
        def _classes(row):
            labels = row.get('all_ptm_classes')
            if pd.notna(labels) and str(labels).strip():
                return tuple(x.strip() for x in str(labels).split(';') if x.strip())
            label = row.get('ptm_class')
            return (str(label),) if pd.notna(label) and str(label).strip() else tuple()
        match_input['norm_mods'] = match_input.apply(_classes, axis=1)
    return _match_signor(match_input, edges,
                         position_tolerance=position_tolerance)


def _match_edges_to_sites(core: pd.DataFrame, sites: pd.DataFrame,
                          position_tolerance: int) -> pd.DataFrame:
    """Attach measured flags, nearest distance and matched study-site keys."""
    core = core.copy()
    records = {}
    overlap = sites[_signor_exact_site_mask(sites, position_tolerance)]
    for _, srow in overlap.iterrows():
        pos = srow['canonical_position']
        if pd.isna(pos):
            continue
        prot = srow['canonical_protein']
        ptm = srow['ptm_class']
        key = (prot, int(pos), ptm)
        records.setdefault(prot, []).append((int(pos), ptm, key))

    core['measured'] = False
    core['match_distance'] = pd.Series(pd.NA, index=core.index, dtype='Int64')
    core['_matched_site_keys'] = pd.Series(
        [[] for _ in range(len(core))], index=core.index, dtype=object)
    for idx, row in core.iterrows():
        pos = pd.to_numeric(pd.Series([row['position']]), errors='coerce').iloc[0]
        if pd.isna(pos):
            continue
        matches = []
        for site_pos, site_ptm, key in records.get(row['idb_base'], []):
            if not classes_compatible(row['ptm_class'], site_ptm):
                continue
            distance = abs(int(pos) - site_pos)
            if distance <= position_tolerance:
                matches.append((distance, key))
        if matches:
            core.at[idx, 'measured'] = True
            core.at[idx, 'match_distance'] = min(d for d, _ in matches)
            core.at[idx, '_matched_site_keys'] = [key for _, key in matches]
    return core


def _protein_regulation(sites: pd.DataFrame, alpha: float,
                        logfc_thr: float) -> dict:
    """Choose the display row per canonical protein from cached site results."""
    reg = {}
    sub = sites.dropna(subset=['pval'])
    if sub.empty:
        sub = sites.copy()
    if sub.empty:
        return reg
    has_diff = 'is_diff' in sub.columns and sub['is_diff'].notna().any()
    for prot, grp in sub.groupby('canonical_protein'):
        grp = grp.sort_values('pval', na_position='last')
        if has_diff:
            cand = grp[grp['is_diff'].fillna(False)]
            row = cand.iloc[0] if not cand.empty else grp.iloc[0]
            sig = not cand.empty
        else:
            row = grp.iloc[0]
            fc, pv = row.get('logFC'), row.get('pval')
            sig = bool(pd.notna(fc) and pd.notna(pv)
                       and pv < alpha and abs(fc) >= logfc_thr)
        logfc, pval = row.get('logFC'), row.get('pval')
        reg[prot] = {
            'logfc': float(logfc) if pd.notna(logfc) else None,
            'pval': float(pval) if pd.notna(pval) else None,
            'contrast': str(row.get('contrast', '')),
            'sig': sig,
        }
    return reg


def predict_activity_change(sites: pd.DataFrame, has_diff: bool = None,
                            alpha: float = 0.05,
                            logfc_thr: float = 1.0) -> pd.Series:
    """Heuristic activity direction from the measured site and SIGNOR effect.

    This is a visualization aid, not a new statistical test or a direct activity
    measurement. Missing/non-DE sites and unknown effects remain 'unknown'.
    """
    if has_diff is None:
        has_diff = ('is_diff' in sites.columns
                    and sites['is_diff'].notna().any())

    def _one(row):
        if has_diff:
            de = row.get('is_diff')
            if pd.isna(de) or not de:
                return 'unknown'
        else:
            logfc, pval = row.get('logFC'), row.get('pval')
            if not (pd.notna(logfc) and pd.notna(pval)
                    and pval < alpha and abs(logfc) >= logfc_thr):
                return 'unknown'
        eff = row.get('signor_effect_on_protein')
        if pd.isna(eff) or eff == 'unknown':
            return 'unknown'
        if eff == 'conflicting':
            return 'conflicting'
        logfc = row.get('logFC')
        if pd.isna(logfc):
            return 'unknown'
        site_up = logfc > 0
        activates = eff == 'activate'
        return 'up' if site_up == activates else 'down'

    return sites.apply(_one, axis=1)


def _site_directions(sites: pd.DataFrame, has_diff: bool, alpha: float,
                     logfc_thr: float) -> dict:
    """Directions of DE sites, keyed by canonical protein, position and PTM."""
    s = sites
    if has_diff:
        s = s[s['is_diff'].fillna(False)]
    else:
        s = s[s['pval'].lt(alpha) & s['logFC'].abs().ge(logfc_thr)]
    dirs = {}
    for _, row in s.iterrows():
        if pd.notna(row['logFC']) and pd.notna(row['canonical_position']):
            key = (row['canonical_protein'], int(row['canonical_position']),
                   row['ptm_class'])
            dirs[key] = 'up' if row['logFC'] > 0 else 'down'
    return dirs


def _parallel_edge_curvature(edges: pd.DataFrame) -> pd.Series:
    """Signed curvature separating parallel edges between the same node pair.

    Alternating signs send successive edges to opposite sides; every second
    edge on the same side receives a larger radius. Non-parallel edges retain
    the renderer's ordinary geometry (zero in this auxiliary column).
    """
    grouped = edges.groupby(['ida_base', 'idb_base'], sort=False)
    rank = grouped.cumcount()
    count = grouped['ida_base'].transform('size')
    values = []
    for i, n in zip(rank, count):
        if n <= 1:
            values.append(0.0)
            continue
        magnitude = 0.18 + 0.10 * (int(i) // 2)
        values.append(magnitude if int(i) % 2 == 0 else -magnitude)
    return pd.Series(values, index=edges.index, dtype=float)


def _edge_label(mechanism, residue):
    abbr = _MECH_ABBR.get(str(mechanism).strip().lower(),
                          str(mechanism)[:8] if pd.notna(mechanism) else '')
    if pd.notna(residue) and str(residue).strip():
        return f"{abbr} {residue}"
    return abbr or None


def _edge_title(row: pd.Series) -> str:
    """Structured HTML tooltip stored for the custom overlay renderer."""
    direct = 'direct' if row['direct'] else 'indirect'
    mech = row['mechanism'] if pd.notna(row['mechanism']) else '—'
    res = f" ({row['residue']})" if pd.notna(row['residue']) else ''
    pmid = f"PMID {row['pmid']}" if pd.notna(row['pmid']) else 'PMID —'
    score = f"{row['score']:.2f}" if pd.notna(row['score']) else '—'
    measured = ('<br><span style="color:#1c7a4d"><b>&#10004; the curated '
                'site and PTM type were measured in the experiment</b></span>'
                if bool(row.get('measured', False)) else '')
    distance = row.get('match_distance')
    match_note = ''
    if bool(row.get('measured', False)) and pd.notna(distance):
        match_note = ('<br>Position match: exact (distance 0)' if int(distance) == 0
                      else f'<br>Position match: near (distance {int(distance)} aa)')
    return (f"<div style='font-size:13px'><b>{row['entitya']} &rarr; "
            f"{row['entityb']}</b></div>"
            f"Mechanism: {mech}{res}<br>"
            f"Effect: {row['effect_raw']} ({row['effect']})<br>"
            f"Type: {direct} edge &middot; score {score}<br>"
            f"Evidence: {pmid}{match_note}{measured}")


def build_signor_network(edges_df: pd.DataFrame, sites_df: pd.DataFrame,
                         output_html: str, output_dir: str = None,
                         alpha: float = 0.05, logfc_thr: float = 1.0,
                         max_neighbors: int = 25,
                         title: str = 'SIGNOR: PTM effects on measured proteins',
                         static_preview: bool = True, contrast: str = None,
                         position_tolerance: int = 0):
    """Build interactive SIGNOR networks exclusively from supplied caches.

    Quantitative values are joined from existing final statistics through
    ``output_dir``. The function performs no database queries and no model
    fitting. Every HTML/PNG represents exactly ONE pairwise contrast. If final
    tables contain several contrasts and ``contrast`` is not specified, separate
    numbered outputs are generated for all of them. There is deliberately no
    in-page contrast switcher: each file has one unambiguous comparison. The
    requested ``output_html`` remains a copy of the first contrast for backward
    compatibility. It adds measured-site-prioritized edges, mixed-direction
    proteins, predicted-activity tooltips, node/edge filters and an optional PNG
    preview. The interactive layout selector switches between the default
    directed top-down hierarchy and the original free spring layout. The
    interactive "invert log2FC sign" control recolors measured nodes for
    display only and never changes cached statistical values.
    """
    position_tolerance = int(position_tolerance)
    if position_tolerance < 0:
        raise ValueError("SIGNOR position_tolerance must be a non-negative integer.")
    if edges_df is None or edges_df.empty or sites_df is None or sites_df.empty:
        logger.warning("SIGNOR network: no edges or sites to draw.")
        return None

    available_contrasts = _network_contrasts(output_dir)
    if contrast is not None:
        contrast = str(contrast).strip()
        if available_contrasts and contrast not in available_contrasts:
            raise ValueError(
                f"SIGNOR contrast {contrast!r} is absent from the final "
                f"statistical tables. Available contrasts: {available_contrasts}")
    elif len(available_contrasts) > 1:
        logger.info("SIGNOR network: %d contrasts found; building a separate "
                    "HTML/PNG for each comparison: %s",
                    len(available_contrasts), available_contrasts)
        outputs = {
            c: _contrast_output_path(output_html, c, i)
            for i, c in enumerate(available_contrasts, start=1)
        }
        results = {}
        for c, path in outputs.items():
            results[c] = build_signor_network(
                edges_df, sites_df, path, output_dir=output_dir,
                alpha=alpha, logfc_thr=logfc_thr, max_neighbors=max_neighbors,
                title=title, static_preview=static_preview, contrast=c,
                position_tolerance=position_tolerance)
        first = available_contrasts[0]
        if results.get(first):
            # Keep the historical main filename, but never leave it ambiguous:
            # it is an exact copy of the first explicitly labelled contrast.
            shutil.copyfile(outputs[first], output_html)
            if static_preview and output_dir:
                source_preview = os.path.join(
                    output_dir,
                    os.path.splitext(os.path.basename(outputs[first]))[0]
                    + '_preview.png')
                if os.path.isfile(source_preview):
                    shutil.copyfile(
                        source_preview,
                        os.path.join(output_dir, 'signor_network_preview.png'))
            logger.info("SIGNOR main network %s shows contrast %s; every "
                        "other contrast is saved in its own numbered HTML/PNG.",
                        output_html, first)
            return output_html
        return None
    elif available_contrasts:
        contrast = available_contrasts[0]

    contrast_label, contrast_direction = _contrast_description(contrast)

    import networkx as nx
    from pyvis.network import Network

    def _to_bool(s):
        if s.dtype == bool:
            return s
        return s.astype(str).str.strip().str.lower().isin({'true', 't', '1'})

    edges_df = edges_df.copy()
    edges_df['direct'] = _to_bool(edges_df['direct'])
    edges_df['score'] = pd.to_numeric(edges_df['score'], errors='coerce')
    # Existing caches may contain one row per PMID. Collapse those evidence
    # rows before filtering, edge counting and parallel-curve assignment.
    edges_df = _deduplicate_ptm_edges(edges_df)

    sites = _prepare_network_sites(sites_df, output_dir, contrast=contrast)
    sites = sites.dropna(subset=['canonical_protein'])
    sites = _rematch_network_sites(
        sites, edges_df, position_tolerance=position_tolerance)
    sites['in_SIGNOR'] = _to_bool(sites['in_SIGNOR'])
    sites['_signor_exact'] = _signor_exact_site_mask(
        sites, position_tolerance=position_tolerance)
    seeds = set(sites['canonical_protein'])
    n_sites = sites.groupby('canonical_protein').size().to_dict()
    n_signor_sites = (sites[sites['_signor_exact']]
                      .groupby('canonical_protein').size().to_dict())
    has_diff = ('is_diff' in sites.columns and sites['is_diff'].notna().any())

    # Node colors and predicted directions may use ONLY residue-exact,
    # PTM-type-compatible SIGNOR overlaps. A DE site without such an overlap
    # remains visible in the tooltip but cannot recolor its protein node.
    color_sites = sites[sites['_signor_exact']].copy()
    reg = _protein_regulation(color_sites, alpha, logfc_thr)
    site_dir = _site_directions(color_sites, has_diff, alpha, logfc_thr)
    sites['_dir'] = [site_dir.get((p, int(pos), mod)) if pd.notna(pos) else None
                     for p, pos, mod in zip(sites['canonical_protein'],
                                            sites['canonical_position'],
                                            sites['ptm_class'])]
    sites['predicted_activity_change'] = 'unknown'
    if not color_sites.empty:
        sites.loc[color_sites.index, 'predicted_activity_change'] = (
            predict_activity_change(
                color_sites, has_diff, alpha, logfc_thr).to_numpy())
    n_color_diff = (int(color_sites['is_diff'].fillna(False).sum())
                    if has_diff else int((
                        color_sites['pval'].lt(alpha)
                        & color_sites['logFC'].abs().ge(logfc_thr)).sum()))
    logger.info(
        "SIGNOR node coloring: %d protein-position-PTM overlaps "
        "(position_tolerance=%d); %d of them are differential in this contrast.",
        len(color_sites), position_tolerance, n_color_diff)
    pred_by_prot = {}
    for prot, grp in sites.groupby('canonical_protein'):
        vals = [v for v in grp['predicted_activity_change'] if v in ('up', 'down')]
        n_up, n_dn = vals.count('up'), vals.count('down')
        agg = ('conflicting' if n_up and n_dn else 'up' if n_up
               else 'down' if n_dn else 'unknown')
        pred_by_prot[prot] = (agg, n_up, n_dn)

    # Causal PTM edges into measured proteins plus optional measured-measured
    # context. A residue-exact measured edge is never removed by the density cap.
    ptm_edges = edges_df[edges_df['ptm_class'].notna()]
    core = ptm_edges[ptm_edges['idb_base'].isin(seeds)].copy()
    context = edges_df[edges_df['ptm_class'].isna()
                       & edges_df['ida_base'].isin(seeds)
                       & edges_df['idb_base'].isin(seeds)].copy()
    # Use the same exact/near site set for edges, colors and tooltips. Matching
    # compares canonical positions and compatible PTM classes, never PMID.
    core = _match_edges_to_sites(
        core, sites, position_tolerance=position_tolerance)
    # Differential status is specific to the matched study sites. Near sites
    # participate only when their tolerance is enabled for this view.
    core['de'] = [any(key in site_dir for key in keys)
                  for keys in core['_matched_site_keys']]
    context['measured'] = False
    context['de'] = False
    context['match_distance'] = pd.Series(
        pd.NA, index=context.index, dtype='Int64')
    context['_matched_site_keys'] = pd.Series(
        [[] for _ in range(len(context))], index=context.index, dtype=object)

    dropped, keep_idx = 0, []
    for _, grp in core.groupby('idb_base'):
        if len(grp) <= max_neighbors:
            keep_idx.extend(grp.index)
            continue
        must = grp[grp['measured']]
        rest = grp[~grp['measured']].sort_values(
            ['direct', 'score'], ascending=[False, False])
        keep_idx.extend(must.index)
        keep_idx.extend(rest.index[:max(0, max_neighbors - len(must))])
        dropped += len(grp) - min(len(grp), max(max_neighbors, len(must)))
    if dropped:
        logger.info("SIGNOR network: %d weaker non-measured regulator edges "
                    "hidden (max_neighbors=%d per protein).", dropped, max_neighbors)
    core = core.loc[sorted(keep_idx)]
    if core.empty and context.empty:
        logger.warning("SIGNOR network: no causal edges between SIGNOR and "
                       "the measured proteins.")
        return None

    core['context'] = False
    context['context'] = True
    net_edges = pd.concat([core, context], ignore_index=True)
    net_edges['_parallel_curve'] = _parallel_edge_curvature(net_edges)
    node_ids = set(net_edges['ida_base']) | set(net_edges['idb_base'])
    graph_seeds = sorted(node_ids & seeds)
    regulators = sorted(node_ids - seeds)
    edge_counts = {node: 0 for node in node_ids}
    for source, target in zip(net_edges['ida_base'], net_edges['idb_base']):
        edge_counts[source] += 1
        edge_counts[target] += 1
    label_map = {}
    for _, row in net_edges.iterrows():
        label_map.setdefault(row['ida_base'], str(row['entitya']))
        label_map.setdefault(row['idb_base'], str(row['entityb']))

    prot_dirs = {}
    for (prot, _, _), direction in site_dir.items():
        prot_dirs.setdefault(prot, set()).add(direction)
    mixed = [p for p in graph_seeds if prot_dirs.get(p) == {'up', 'down'}]
    mixed_set = set(mixed)
    side_counts = {p: {'up': 0, 'down': 0} for p in graph_seeds}
    for (prot, _, _), direction in site_dir.items():
        if prot in side_counts:
            side_counts[prot][direction] += 1

    nodes_meta = {}
    for prot in graph_seeds:
        if prot in mixed_set:
            cat = 'mixed'
        else:
            r = reg.get(prot)
            cat = (('up' if r['logfc'] > 0 else 'down')
                   if r and r['sig'] else 'ns')
        nodes_meta[prot] = {
            'cat': cat, 'sites': int(n_sites.get(prot, 0)),
            'edges': int(edge_counts.get(prot, 0))}
    for reg_id in regulators:
        nodes_meta[reg_id] = {
            'cat': 'regulator', 'sites': 0,
            'edges': int(edge_counts.get(reg_id, 0))}

    def _site_label(srow):
        pos = srow['canonical_position']
        pos_s = str(int(pos)) if pd.notna(pos) else '?'
        residue = srow.get('mod_AA')
        residue_s = (str(residue).strip()
                     if pd.notna(residue) and str(residue).strip() else '')
        ptm = (str(srow['ptm_class'])
               if pd.notna(srow['ptm_class']) else 'PTM')
        return escape(f'{ptm} {residue_s}{pos_s}')

    # Node tooltips intentionally contain quantitative values ONLY for exact
    # SIGNOR overlaps. DE sites outside SIGNOR must not leak into either list.
    # Both lists are complete: no six-row display cap is applied.
    if has_diff:
        de_mask = sites['is_diff'].fillna(False).astype(bool)
    else:
        de_mask = sites['pval'].lt(alpha) & sites['logFC'].abs().ge(logfc_thr)

    def _site_values(srow):
        logfc, pval = srow.get('logFC'), srow.get('pval')
        logfc_s = f"{logfc:+.2f}" if pd.notna(logfc) else '—'
        p_s = f"{pval:.2g}" if pd.notna(pval) else '—'
        return f"logFC {logfc_s}, adj.P={p_s}"

    def _site_match_note(srow):
        distance = srow.get('signor_match_distance')
        if pd.isna(distance):
            return ''
        if int(distance) == 0:
            return ' [exact]'
        return (f' <span style="color:#8d5a00;font-weight:600">'
                f'[near, distance {int(distance)} aa]</span>')

    tooltip_overlap = {}
    overlap_sites = sites[sites['_signor_exact']].sort_values(
        'canonical_position', na_position='last')
    for prot, grp in overlap_sites.groupby('canonical_protein'):
        lines = []
        for _, srow in grp.iterrows():
            eff = {'activate': 'activation', 'inhibit': 'inhibition',
                   'conflicting': 'conflicting', 'unknown': 'unknown'}.get(
                       srow['signor_effect_on_protein'], 'unknown')
            regs = [r for r in str(srow.get('signor_regulators', '')).split(';')
                    if r and r not in ('None', '<NA>')]
            regs_s = ', '.join(regs)
            lines.append(
                f"&bull; {_site_label(srow)} — {_site_values(srow)}"
                f"{_site_match_note(srow)}; "
                f"<span style='color:#5d6b78'>{eff}"
                + (f" ({escape(regs_s)})" if regs_s else '') + "</span>")
        tooltip_overlap[prot] = lines

    tooltip_de = {}
    de_sites = sites[de_mask & sites['_signor_exact']].sort_values(
        'pval', na_position='last')
    for prot, grp in de_sites.groupby('canonical_protein'):
        tooltip_de[prot] = [
            f"&bull; <b>{_site_label(srow)}</b> — {_site_values(srow)}"
            f"{_site_match_note(srow)}"
            for _, srow in grp.iterrows()]

    G = nx.DiGraph()
    G.add_nodes_from(node_ids)
    G.add_edges_from(zip(net_edges['ida_base'], net_edges['idb_base']))
    pos = nx.spring_layout(G, seed=42, k=3.0 / np.sqrt(max(len(G), 1)), scale=760)
    net = Network(height='900px', width='100%', bgcolor='#ffffff',
                  font_color='#1b2a41', directed=True, cdn_resources='in_line')
    net.set_options(json.dumps({
        # Directed UD hierarchy: upstream regulators are placed above their
        # targets. ``directed`` also supports converging chains and cycles,
        # unlike a strict tree layout. The original spring coordinates are
        # retained separately so the overlay can restore the free layout.
        'layout': {'hierarchical': {
            'enabled': True, 'direction': 'UD', 'sortMethod': 'directed',
            'nodeSpacing': 130, 'levelSeparation': 170, 'treeSpacing': 220,
            'blockShifting': True, 'edgeMinimization': True,
            'parentCentralization': True}},
        'physics': {'enabled': False},
        'interaction': {'hover': True, 'hoverConnectedEdges': False,
                        'selectConnectedEdges': False, 'multiselect': True,
                        'tooltipDelay': 100}}))

    def _seed_title(prot):
        counts = side_counts.get(prot, {'up': 0, 'down': 0})
        color_part = (
            f"<b>Node color</b>: "
            f"<span style='color:{_SEED_COLORS['up']}'>up-regulated sites: "
            f"<b>{counts['up']}</b></span> · "
            f"<span style='color:{_SEED_COLORS['down']}'>down-regulated sites: "
            f"<b>{counts['down']}</b></span>")
        overlap_lines = tooltip_overlap.get(prot, [])
        overlap_part = (
            '<hr style="margin:4px 0"><b>SIGNOR-overlapping sites — '
            'all values (same protein, position and PTM type; '
            f'{len(overlap_lines)}):</b><br>'
            + ('<br>'.join(overlap_lines) if overlap_lines
               else '<span style="color:#8d99a6">none</span>'))
        de_lines = tooltip_de.get(prot, [])
        de_part = (
            '<hr style="margin:4px 0"><b>Differentially expressed among '
            f'SIGNOR overlaps ({len(de_lines)}):</b><br>'
            + ('<br>'.join(de_lines) if de_lines
               else '<span style="color:#8d99a6">none</span>'))
        p_dir, p_up, p_dn = pred_by_prot.get(prot, ('unknown', 0, 0))
        if p_dir == 'conflicting':
            pred_txt = (f"<b style='color:#d33682'>conflicting</b> "
                        f"({p_up} site(s) predict up, {p_dn} down)")
        elif p_dir in ('up', 'down'):
            p_col = '#1c7a4d' if p_dir == 'up' else '#b3392b'
            p_arrow = '&#8593;' if p_dir == 'up' else '&#8595;'
            pred_txt = (f"<b style='color:{p_col}'>{p_arrow} {p_dir}</b> "
                        f"(from {p_up or p_dn} DE site(s) with a SIGNOR effect)")
        else:
            pred_txt = ("<span style='color:#8d99a6'>unknown</span> "
                        "(no DE site with a SIGNOR effect)")
        overlap_title = ('Exact SIGNOR site overlaps' if position_tolerance == 0
                         else 'SIGNOR site overlaps (exact + near)')
        return (f"<div style='font-size:14px'><b>{label_map[prot]}</b> "
                f"<span style='color:#5d6b78'>({prot})</span></div>"
                f"{overlap_title}: <b>{n_signor_sites.get(prot, 0)}</b><br>"
                f"Differentially expressed among them: <b>{len(de_lines)}</b><br>"
                f"Network edges: <b>{edge_counts.get(prot, 0)}</b>"
                f"<hr style='margin:4px 0'>{color_part}<br>"
                f"<b>Predicted activity change</b> = {pred_txt}"
                f"{overlap_part}{de_part}")

    tips_nodes, tips_edges = {}, {}
    for prot in graph_seeds:
        if prot in mixed_set:
            fill = _SEED_COLORS['mixed']
        else:
            r = reg.get(prot)
            fill = ((_SEED_COLORS['up'] if r['logfc'] > 0 else _SEED_COLORS['down'])
                    if r and r['sig'] else _SEED_COLORS['ns'])
        size = min(30.0, 13.0 + 4.0 * np.sqrt(n_sites.get(prot, 1)))
        x, y = pos[prot]
        tips_nodes[prot] = _seed_title(prot)
        net.add_node(prot, label=label_map[prot],
                     color={'background': fill, 'border': _BORDER_COLOR},
                     borderWidth=2.5, size=size, shape='dot',
                     x=float(x), y=float(y), physics=False)
    for reg_id in regulators:
        x, y = pos[reg_id]
        tips_nodes[reg_id] = (
            f"<div style='font-size:13px'><b>{label_map[reg_id]}</b> "
            f"<span style='color:#5d6b78'>({reg_id})</span></div>"
            "SIGNOR regulator<br><span style='color:#5d6b78'>not measured "
            f"in the experiment</span><br>Network edges: "
            f"<b>{edge_counts.get(reg_id, 0)}</b>")
        net.add_node(reg_id, label=label_map[reg_id],
                     color={'background': _REGULATOR_COLOR, 'border': '#5d6b78'},
                     borderWidth=1.5, size=7, shape='diamond',
                     x=float(x), y=float(y), physics=False)

    for i, (_, row) in enumerate(net_edges.iterrows()):
        u, v = row['ida_base'], row['idb_base']
        edge_id = f"sg_e{i}"
        if row['context']:
            color, width, label = _CONTEXT_COLOR, 1.0, None
        else:
            color = _EFFECT_COLORS.get(row['effect'], _EFFECT_COLORS['unknown'])
            width = 1.6 + (2.4 * row['score'] if pd.notna(row['score']) else 0.0)
            if row['measured']:
                width += 1.6
            label = _edge_label(row['mechanism'], row['residue'])
        tips_edges[edge_id] = _edge_title(row)
        kwargs = dict(id=edge_id, color=color, width=width,
                      dashes=not bool(row['direct']), arrows='to',
                      effect=row['effect'], direct=bool(row['direct']),
                      context=bool(row['context']), measured=bool(row['measured']),
                      de=bool(row['de']),
                      matchDistance=(int(row['match_distance'])
                                     if bool(row['measured'])
                                     and pd.notna(row['match_distance']) else None))
        curve = float(row['_parallel_curve'])
        if curve:
            # vis-network keeps these as independent edge IDs; explicit curves
            # prevent multiple PTM sites on the same protein pair from overlap.
            kwargs['smooth'] = {
                'enabled': True,
                'type': 'curvedCW' if curve > 0 else 'curvedCCW',
                'roundness': abs(curve)}
        if label:
            kwargs['label'] = label
            kwargs['font'] = {'size': 9, 'color': '#37424d',
                              'background': 'rgba(255,255,255,0.78)',
                              'strokeWidth': 0}
            if curve:
                kwargs['font']['align'] = 'top' if curve > 0 else 'bottom'
        net.add_edge(u, v, **kwargs)

    os.makedirs(os.path.dirname(os.path.abspath(output_html)), exist_ok=True)
    html_doc = net.generate_html()
    if not isinstance(html_doc, str) or not html_doc:
        html_doc = getattr(net, "html", "")
    with open(output_html, "w", encoding="utf-8") as fh:
        fh.write(html_doc)

    if position_tolerance == 0:
        color_rule = ('node color = exact SIGNOR overlap (same position and PTM '
                      'type) with is_diff = 1' if has_diff else
                      'node color = most significant exact SIGNOR overlap<br>'
                      f"(adj.P &lt; {alpha} and |logFC| &ge; {logfc_thr})")
    else:
        color_rule = (
            f'node color = exact + near (±{position_tolerance} aa) SIGNOR '
            'overlap (compatible PTM type) with is_diff = 1' if has_diff else
            'node color = most significant exact + near SIGNOR overlap<br>'
            f"(adj.P &lt; {alpha} and |logFC| &ge; {logfc_thr})")
    _inject_overlay(
        output_html, title=title, seeds=graph_seeds, label_map=label_map,
        tips={'nodes': tips_nodes, 'edges': tips_edges}, nodes_meta=nodes_meta,
        free_positions={
            str(node): {'x': float(xy[0]), 'y': float(xy[1])}
            for node, xy in pos.items()},
        stats=dict(seeds=len(graph_seeds), mixed=len(mixed),
                   total_seeds=len(seeds), regulators=len(regulators),
                   core=len(core), context=len(context), dropped=dropped,
                   max_edges=max(edge_counts.values(), default=1),
                   color_rule=color_rule, contrast=contrast,
                   contrast_label=contrast_label,
                   contrast_direction=contrast_direction,
                   position_tolerance=position_tolerance))

    if static_preview and output_dir:
        preview_name = (os.path.splitext(os.path.basename(output_html))[0]
                        + '_preview.png')
        preview_path = os.path.join(output_dir, preview_name)
        try:
            render_static_preview(edges_df, sites, preview_path,
                                  alpha=alpha, logfc_thr=logfc_thr,
                                  max_neighbors=max_neighbors,
                                  contrast=contrast,
                                  position_tolerance=position_tolerance)
        except Exception as e:
            logger.warning(f"SIGNOR static preview failed: {e}")
    logger.info(f"SIGNOR network saved to {output_html} "
                f"(contrast={contrast or 'not available'}, "
                f"{len(graph_seeds)} measured proteins, {len(regulators)} "
                f"regulators, {len(core)} PTM edges, {len(context)} context "
                f"edges, {len(mixed)} mixed-direction proteins; DE call "
                f"source={'is_diff' if has_diff else 'adjusted-P/logFC fallback'})")
    return output_html


# ---------------------------------------------------------------------------
# HTML overlay: legend, filters, protein focus (injected into the pyvis page)
# ---------------------------------------------------------------------------

_OVERLAY_CSS = """
<style>
.sg-panel{position:fixed;z-index:1000;background:rgba(255,255,255,.94);
  border:1px solid #d8dee6;border-radius:10px;padding:10px 14px;
  font:13px/1.45 "Segoe UI",Arial,sans-serif;color:#1b2a41;
  box-shadow:0 2px 10px rgba(27,42,65,.12);}
#sg_header{top:12px;left:50%;transform:translateX(-50%);text-align:center;
  max-width:560px;width:max-content}
#sg_header b{font-size:15px}
#sg_header span{color:#5d6b78;font-size:12px}
#sg_header .sg_contrast{margin:4px 0 6px;color:#1b2a41;font-size:13px}
#sg_header .sg_direction{color:#5d6b78;font-size:12px}
#sg_invert_note{display:none;color:#8d5a00;font-size:11px;line-height:1.3;
  margin:4px 0 2px;cursor:default}
#sg_legend{top:12px;left:12px;max-width:295px}
#sg_legend h4,#sg_controls h4{margin:0 0 6px;font-size:13px}
#sg_legend .sw{display:inline-block;width:11px;height:11px;border-radius:50%;
  margin-right:6px;vertical-align:-1px;border:1px solid #1b2a41}
#sg_legend .dm{border-radius:2px}
#sg_legend .ln{display:inline-block;width:22px;height:0;border-top:3px solid;
  margin-right:6px;vertical-align:3px}
#sg_legend .dash{border-top-style:dashed}
#sg_controls{top:12px;right:12px;max-width:240px;
  max-height:calc(100vh - 24px);overflow-y:auto}
#sg_controls label{display:block;margin:3px 0;cursor:pointer;user-select:none}
#sg_controls select,#sg_controls button{width:100%;margin:4px 0;padding:4px 6px;
  border:1px solid #c3ccd6;border-radius:6px;background:#fff;font-size:13px}
#sg_controls button{cursor:pointer;background:#eef2f6}
#sg_controls button:hover{background:#dde6ee}
#sg_tip{position:fixed;z-index:1200;display:none;pointer-events:none;
  background:rgba(255,255,255,.97);border:1px solid #c3ccd6;border-radius:8px;
  padding:9px 12px;font:12.5px/1.5 "Segoe UI",Arial,sans-serif;color:#1b2a41;
  box-shadow:0 4px 16px rgba(27,42,65,.18);max-width:380px;max-height:72vh;
  overflow:hidden;text-align:left}
#sg_tip hr{border:none;border-top:1px solid #d8dee6}
.sg_collapse{float:right;border:none;background:transparent;cursor:pointer;
  font-size:15px;font-weight:bold;color:#5d6b78;padding:0 0 0 8px;
  line-height:1.2}
.sg_collapse:hover{color:#1b2a41}
.sg_collapsed .sg_body{display:none}
.sg_collapsed{padding:6px 10px}
</style>
"""


def _inject_overlay(output_html: str, title: str, seeds, label_map: dict,
                    tips: dict, nodes_meta: dict, free_positions: dict,
                    stats: dict):
    """Inject the legend, layout/filter/focus controls and custom multi-line
    HTML tooltips into the pyvis page."""
    with open(output_html, 'r', encoding='utf-8') as fh:
        html = fh.read()

    # make the page fully self-contained (no CDN leftovers)
    html = re.sub(r'<link[^>]+bootstrap[^>]*>', '', html)
    html = re.sub(r'<script[^>]+bootstrap[^>]*></script>', '', html)

    tips_json = json.dumps(tips, ensure_ascii=False)
    meta_json = json.dumps(nodes_meta, ensure_ascii=False)
    free_positions_json = json.dumps(free_positions, ensure_ascii=False)
    colors_json = json.dumps(
        {key: _SEED_COLORS[key] for key in ('up', 'down')})

    options = ''.join(
        f'<option value="{p}">{label_map[p]} ({p})</option>' for p in seeds)
    hidden_note = (f" · weak edges hidden: {stats['dropped']}"
                   if stats['dropped'] else '')

    mixed_note = ''
    if stats.get('mixed'):
        mixed_note = (
          f'<div><span class="sw" style="background:{_SEED_COLORS["mixed"]}">'
          f'</span>measured, sites change in both directions '
          f'({stats["mixed"]})</div>')

    contrast_block = ''
    if stats.get('contrast'):
        contrast_block = (
            '<div class="sg_contrast">Comparison: <b>'
            + escape(str(stats['contrast_label'])) + '</b><br>'
            + '<span class="sg_direction">'
            + escape(str(stats['contrast_direction'])) + '</span></div>')
    tolerance_block = ''
    if stats.get('position_tolerance', 0) > 0:
        tolerance_block = (
            '<div class="sg_direction" style="color:#8d5a00">'
            f"Position tolerance enabled: ±{stats['position_tolerance']} aa; "
            'near sites are highlighted in node descriptions.</div>')
    panel = f"""
<div id="sg_header" class="sg-panel">
  <button class="sg_collapse" onclick="sgToggle('sg_header',this)"
          title="collapse / expand">–</button>
  <div class="sg_body">
  <b>{title}</b>
  {contrast_block}{tolerance_block}<br>
  <span>{stats['seeds']} of {stats['total_seeds']} measured proteins ·
  SIGNOR regulators: {stats['regulators']} ·
  PTM edges: {stats['core']} · context: {stats['context']}{hidden_note}</span>
  </div>
</div>
<div id="sg_legend" class="sg-panel">
  <button class="sg_collapse" onclick="sgToggle('sg_legend',this)"
          title="collapse / expand">–</button>
  <div class="sg_body">
  <h4>Nodes</h4>
  <div><span class="sw" style="background:{_SEED_COLORS['up']}"></span>measured protein, up-regulated</div>
  <div><span class="sw" style="background:{_SEED_COLORS['down']}"></span>measured protein, down-regulated</div>
  <div><span class="sw" style="background:{_SEED_COLORS['ns']}"></span>measured, no significant change</div>
  {mixed_note}
  <div><span class="sw dm" style="background:{_REGULATOR_COLOR}"></span>SIGNOR regulator (not measured)</div>
  <div style="color:#5d6b78;font-size:12px;margin-top:2px">node size ∝ number of measured PTM sites</div>
  <div style="color:#5d6b78;font-size:12px;margin-top:2px">{stats['color_rule']}</div>
  <h4 style="margin-top:8px">Edges (PTM effects)</h4>
  <div><span class="ln" style="border-color:{_EFFECT_COLORS['activate']}"></span>protein activation</div>
  <div><span class="ln" style="border-color:{_EFFECT_COLORS['inhibit']}"></span>protein inhibition</div>
  <div><span class="ln" style="border-color:{_EFFECT_COLORS['unknown']}"></span>effect unknown</div>
  <div><span class="ln dash" style="border-color:#97a3ae"></span>indirect (solid = direct)</div>
  <div><span class="ln" style="border-color:#1b2a41;border-top-width:5px"></span>edge to a measured site (thick)</div>
  <div style="color:#5d6b78;font-size:12px;margin-top:4px">
  edge label — mechanism and site (phos Ser15);<br>
  hover an edge — effect, PMID, score.</div>
  </div>
</div>
<div id="sg_controls" class="sg-panel">
  <h4>Edge filters</h4>
  <label><input type="checkbox" id="sg_de"> DE among SIGNOR overlaps only</label>
  <label><input type="checkbox" id="sg_meas" checked> measured SIGNOR overlaps only</label>
  <label><input type="checkbox" id="sg_act" checked> activation</label>
  <label><input type="checkbox" id="sg_inh" checked> inhibition</label>
  <label><input type="checkbox" id="sg_unk" checked> effect unknown</label>
  <label><input type="checkbox" id="sg_dir"> direct edges only</label>
  <label><input type="checkbox" id="sg_ctx" checked> context (non-PTM) edges</label>
  <h4 style="margin-top:8px">PTM display</h4>
  <label><input type="checkbox" id="sg_invert"> invert log2FC sign (recolor nodes)</label>
  <div id="sg_invert_note">Node colors and up/down filters are inverted.
    Numerical log2FC values and statistical calls are unchanged.</div>
  <h4 style="margin-top:8px">Node filters</h4>
  <label><input type="checkbox" id="sg_nup" checked> up-regulated (red)</label>
  <label><input type="checkbox" id="sg_ndown" checked> down-regulated (blue)</label>
  <label><input type="checkbox" id="sg_nns" checked> not differentially expressed (grey)</label>
  <label style="margin-top:4px">min edges per node:
    <input type="number" id="sg_minedges" min="1" max="{stats['max_edges']}" value="1"
           style="width:58px;margin-left:4px;padding:2px 4px;border:1px solid #c3ccd6;border-radius:5px">
  </label>
  <h4 style="margin-top:8px">Graph layout</h4>
  <select id="sg_layout" title="Choose directed top-down hierarchy or free spring layout">
    <option value="hierarchical" selected>hierarchical (top-down)</option>
    <option value="free">free</option>
  </select>
  <div style="color:#5d6b78;font-size:12px;margin:2px 0 4px">
    Hierarchy follows arrow direction; free restores the original node positions.
  </div>
  <h4 style="margin-top:8px">Dragging moves</h4>
  <select id="sg_dragmode">
    <option value="single">single node</option>
    <option value="neighbors">node + its neighbours</option>
    <option value="component">whole connected component</option>
  </select>
  <h4 style="margin-top:8px">Focus on a protein</h4>
  <select id="sg_focus"><option value="">— select a protein —</option>{options}</select>
  <button id="sg_fit">show the whole graph</button>
  <h4 style="margin-top:8px">Hide / delete</h4>
  <button id="sg_hide_sel">hide selected</button>
  <button id="sg_del_sel">delete selected</button>
  <button id="sg_restore">restore hidden (0)</button>
</div>
<div id="sg_tip"></div>
"""

    script = """
<script>
function sgToggle(id, btn){
  var el = document.getElementById(id);
  el.classList.toggle('sg_collapsed');
  btn.textContent = el.classList.contains('sg_collapsed') ? '+' : '–';
}
var SG_TIPS = """ + tips_json + """;
var SG_NODE_META = """ + meta_json + """;
var SG_FREE_POSITIONS = """ + free_positions_json + """;
var SG_SEED_COLORS = """ + colors_json + """;
(function(){
  function boot(){
    if (typeof network === 'undefined' || !network.body){ setTimeout(boot, 150); return; }
    var edgesDS = network.body.data.edges;
    var nodesDS = network.body.data.nodes;
    var allEdges = edgesDS.get();
    var allNodes = nodesDS.get();
    // --- manual hide / delete ------------------------------------------
    // hidden = excluded until «restore hidden»; deleted = removed from the
    // datasets entirely (a deleted node takes its edges with it)
    var hiddenNodes = {}, hiddenEdges = {};
    function updateHideBadge(){
      var n = Object.keys(hiddenNodes).length + Object.keys(hiddenEdges).length;
      document.getElementById('sg_restore').textContent = 'restore hidden (' + n + ')';
    }
    function hideIds(nodeIds, edgeIds){
      nodeIds.forEach(function(id){ hiddenNodes[id] = true; });
      edgeIds.forEach(function(id){ hiddenEdges[id] = true; });
      applyFilters();
      updateHideBadge();
    }
    function deleteIds(nodeIds, edgeIds){
      edgeIds.forEach(function(id){
        edgesDS.remove(id);
        allEdges = allEdges.filter(function(e){ return e.id !== id; });
        delete hiddenEdges[id];
      });
      nodeIds.forEach(function(id){
        allEdges.filter(function(e){ return e.from === id || e.to === id; })
                .forEach(function(e){ edgesDS.remove(e.id); });
        allEdges = allEdges.filter(function(e){ return e.from !== id && e.to !== id; });
        nodesDS.remove(id);
        allNodes = allNodes.filter(function(n){ return n.id !== id; });
        delete hiddenNodes[id];
      });
      applyFilters();
      updateHideBadge();
    }
    var tip = document.getElementById('sg_tip');
    function hideTip(){ tip.style.display = 'none'; }
    function showTip(html, x, y){
      tip.innerHTML = html;
      tip.style.display = 'block';
      var w = tip.offsetWidth, h = tip.offsetHeight;
      var left = Math.min(x + 16, window.innerWidth - w - 12);
      var top = Math.min(y + 14, window.innerHeight - h - 12);
      tip.style.left = Math.max(8, left) + 'px';
      tip.style.top = Math.max(8, top) + 'px';
    }
    network.on('hoverNode', function(p){
      var h = SG_TIPS.nodes[p.node];
      if (h) showTip(h, p.pointer.DOM.x, p.pointer.DOM.y);
    });
    network.on('blurNode', hideTip);
    network.on('hoverEdge', function(p){
      var h = SG_TIPS.edges[p.edge];
      if (h) showTip(h, p.pointer.DOM.x, p.pointer.DOM.y);
    });
    network.on('blurEdge', hideTip);
    network.on('zoom', hideTip);
    // --- group dragging: edges cannot be grabbed directly, so dragging a
    // node can also translate its neighbours / whole component, which
    // carries the edges along
    var dragSet = null, dragStart = null, dragOrig = null;
    network.on('dragStart', function(p){
      hideTip();
      if (!p.nodes || !p.nodes.length) { dragSet = null; return; }
      var mode = document.getElementById('sg_dragmode').value;
      var base = p.nodes.slice();
      var ids = {};
      base.forEach(function(id){ ids[id] = true; });
      if (mode !== 'single'){
        var adj = {};
        edgesDS.get().forEach(function(e){
          (adj[e.from] = adj[e.from] || []).push(e.to);
          (adj[e.to] = adj[e.to] || []).push(e.from);
        });
        if (mode === 'neighbors'){
          base.forEach(function(id){ (adj[id] || []).forEach(function(nb){ ids[nb] = true; }); });
        } else { // component: breadth-first flood through visible edges
          var q = base.slice();
          while (q.length){
            var c = q.pop();
            (adj[c] || []).forEach(function(nb){
              if (!ids[nb]){ ids[nb] = true; q.push(nb); }
            });
          }
        }
      }
      dragSet = Object.keys(ids);
      dragStart = {x: p.pointer.canvas.x, y: p.pointer.canvas.y};
      dragOrig = network.getPositions(dragSet);
    });
    network.on('dragging', function(p){
      if (!dragSet || !dragStart) return;
      var dx = p.pointer.canvas.x - dragStart.x;
      var dy = p.pointer.canvas.y - dragStart.y;
      nodesDS.update(dragSet.map(function(nid){
        var o = dragOrig[nid];
        return o ? {id: nid, x: o.x + dx, y: o.y + dy} : {id: nid};
      }));
    });
    network.on('dragEnd', function(){ dragSet = null; dragStart = null; dragOrig = null; });
    function applyLayout(){
      hideTip();
      var hierarchical = document.getElementById('sg_layout').value === 'hierarchical';
      network.setOptions({
        layout: {hierarchical: {
          enabled: hierarchical,
          direction: 'UD',
          sortMethod: 'directed',
          nodeSpacing: 130,
          levelSeparation: 170,
          treeSpacing: 220,
          blockShifting: true,
          edgeMinimization: true,
          parentCentralization: true
        }},
        physics: {enabled: false}
      });
      if (!hierarchical){
        // Restore the deterministic NetworkX spring coordinates rather than
        // retaining whichever positions the hierarchical engine last used.
        nodesDS.update(allNodes.map(function(n){
          var p = SG_FREE_POSITIONS[n.id];
          return p ? {id: n.id, x: p.x, y: p.y, physics: false}
                   : {id: n.id, physics: false};
        }));
      }
      network.redraw();
      network.fit({animation: {duration: 400}});
    }
    function invertEnabled(){
      return document.getElementById('sg_invert').checked;
    }
    function displayedCat(id){
      var meta = SG_NODE_META[id];
      if (!meta) return null;
      if (invertEnabled() && meta.cat === 'up') return 'down';
      if (invertEnabled() && meta.cat === 'down') return 'up';
      return meta.cat;
    }
    function updateNodeColors(){
      var updates = [];
      allNodes.forEach(function(n){
        var meta = SG_NODE_META[n.id];
        if (!meta || (meta.cat !== 'up' && meta.cat !== 'down')) return;
        var cat = displayedCat(n.id);
        if (n.color && typeof n.color === 'object'){
          var color = Object.assign({}, n.color);
          color.background = SG_SEED_COLORS[cat];
          updates.push({id: n.id, color: color});
        } else {
          updates.push({id: n.id, color: SG_SEED_COLORS[cat]});
        }
      });
      if (updates.length) nodesDS.update(updates);
      document.getElementById('sg_invert_note').style.display =
        invertEnabled() ? 'block' : 'none';
    }
    function nodeOk(id){
      var meta = SG_NODE_META[id];
      if (!meta) return true;
      var cat = displayedCat(id);
      if (cat === 'up' && !document.getElementById('sg_nup').checked) return false;
      if (cat === 'down' && !document.getElementById('sg_ndown').checked) return false;
      if (cat === 'ns' && !document.getElementById('sg_nns').checked) return false;
      if (cat === 'mixed' &&
          !document.getElementById('sg_nup').checked &&
          !document.getElementById('sg_ndown').checked) return false;
      var minEdges = parseInt(document.getElementById('sg_minedges').value, 10) || 1;
      if ((meta.edges || 0) < minEdges) return false;
      return true;
    }
    function applyFilters(){
      hideTip();
      updateNodeColors();
      var deOnly = document.getElementById('sg_de').checked;
      var m = document.getElementById('sg_meas').checked;
      var a = document.getElementById('sg_act').checked;
      var i = document.getElementById('sg_inh').checked;
      var u = document.getElementById('sg_unk').checked;
      var d = document.getElementById('sg_dir').checked;
      var c = document.getElementById('sg_ctx').checked;
      var visEdges = allEdges.filter(function(e){
        if (hiddenEdges[e.id]) return false;
        if (hiddenNodes[e.from] || hiddenNodes[e.to]) return false;
        if (deOnly && !e.de) return false;
        if (m && !e.measured) return false;
        if (e.context && !c) return false;
        if (d && !e.direct) return false;
        if (e.effect === 'activate' && !a) return false;
        if (e.effect === 'inhibit' && !i) return false;
        if (e.effect !== 'activate' && e.effect !== 'inhibit' && !u) return false;
        if (!nodeOk(e.from) || !nodeOk(e.to)) return false;
        return true;
      });
      edgesDS.clear();
      edgesDS.add(visEdges);
      // hide nodes left without a single visible edge
      var used = {};
      visEdges.forEach(function(e){ used[e.from] = true; used[e.to] = true; });
      nodesDS.update(allNodes.map(function(n){
        return {id: n.id, hidden: hiddenNodes[n.id] ? true : !used[n.id]};
      }));
      network.fit({animation: {duration: 400}});
    }
    ['sg_de','sg_meas','sg_act','sg_inh','sg_unk','sg_dir','sg_ctx',
     'sg_invert','sg_nup','sg_ndown','sg_nns'].forEach(function(id){
      document.getElementById(id).addEventListener('change', applyFilters);
    });
    document.getElementById('sg_minedges').addEventListener('input', applyFilters);
    document.getElementById('sg_layout').addEventListener('change', applyLayout);
    document.getElementById('sg_focus').addEventListener('change', function(){
      if (!this.value) return;
      network.selectNodes([this.value]);
      network.focus(this.value, {scale: 1.05,
        animation: {duration: 600, easingFunction: 'easeInOutQuad'}});
    });
    document.getElementById('sg_fit').addEventListener('click', function(){
      network.fit({animation: {duration: 500}});
    });
    document.getElementById('sg_hide_sel').addEventListener('click', function(){
      hideIds(network.getSelectedNodes(), network.getSelectedEdges());
      network.unselectAll();
    });
    document.getElementById('sg_del_sel').addEventListener('click', function(){
      deleteIds(network.getSelectedNodes(), network.getSelectedEdges());
      network.unselectAll();
    });
    document.getElementById('sg_restore').addEventListener('click', function(){
      hiddenNodes = {}; hiddenEdges = {};
      applyFilters();
      updateHideBadge();
    });
    // right-click on a node or an edge hides it (browser menu suppressed)
    var cont = document.querySelector('.vis-network');
    if (cont) cont.addEventListener('contextmenu', function(e){ e.preventDefault(); });
    network.on('oncontext', function(p){
      hideTip();
      var nid = network.getNodeAt(p.pointer.DOM);
      if (nid !== undefined && nid !== null){ hideIds([nid], []); return; }
      var eid = network.getEdgeAt(p.pointer.DOM);
      if (eid !== undefined && eid !== null){ hideIds([], [eid]); }
    });
    network.once('stabilized', function(){ network.fit(); });
    // Start with ALL measured exact SIGNOR overlaps. DE-only is opt-in so a
    // non-differential measured overlap (for example P14136 S393) stays visible.
    applyFilters();
  }
  if (document.readyState === 'complete') boot();
  else window.addEventListener('load', boot);
})();
</script>
"""

    html = html.replace('</head>', _OVERLAY_CSS + '</head>')
    html = html.replace('</body>', panel + script + '</body>')
    with open(output_html, 'w', encoding='utf-8') as fh:
        fh.write(html)


# ---------------------------------------------------------------------------
# Static PNG preview (matplotlib)
# ---------------------------------------------------------------------------

def render_static_preview(edges_df, sites_df, output_png,
                          alpha=0.05, logfc_thr=1.0, max_neighbors=25,
                          contrast=None, position_tolerance=0):
    """Static preview of the most interpretable layer: only the edges whose
    curated SIGNOR residue IS a measured site (site-exact evidence). The
    full regulator context stays in the interactive HTML. The title identifies
    the exact pairwise comparison and the numerator/denominator of log2FC."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import networkx as nx

    edges_df = _deduplicate_ptm_edges(edges_df)
    seeds = set(sites_df['canonical_protein'])
    overlap_sites = sites_df[
        _signor_exact_site_mask(sites_df, position_tolerance)].copy()
    ptm_edges = edges_df[edges_df['ptm_class'].notna()]
    core = ptm_edges[ptm_edges['idb_base'].isin(seeds)].copy()
    core = _match_edges_to_sites(
        core, sites_df, position_tolerance=position_tolerance)
    core = core[core['measured']].copy()
    if core.empty:
        logger.warning("Static preview: no site-exact edges to draw.")
        return None
    core = core.copy()
    core['_parallel_curve'] = _parallel_edge_curvature(core)

    reg = _protein_regulation(overlap_sites, alpha, logfc_thr)
    n_sites = sites_df.groupby('canonical_protein').size().to_dict()
    has_diff = ('is_diff' in sites_df.columns
                and sites_df['is_diff'].notna().any())
    site_dir = _site_directions(overlap_sites, has_diff, alpha, logfc_thr)
    prot_dirs = {}
    for (pp, _, _), dr in site_dir.items():
        prot_dirs.setdefault(pp, set()).add(dr)
    mixed = {pp for pp, ds in prot_dirs.items() if ds == {'up', 'down'}}

    label_map = {}
    for _, row in core.iterrows():
        label_map.setdefault(row['ida_base'], str(row['entitya']))
        label_map.setdefault(row['idb_base'], str(row['entityb']))

    # A MultiDiGraph is essential here: DiGraph silently keeps only the last
    # of several PTM edges between the same regulator and target protein.
    G = nx.MultiDiGraph()
    for _, row in core.iterrows():
        G.add_edge(row['ida_base'], row['idb_base'],
                   effect=row['effect'], direct=bool(row['direct']),
                   label=_edge_label(row['mechanism'], row['residue']))
    pos = nx.spring_layout(G, seed=42, k=4.5 / np.sqrt(len(G)), scale=7)

    fig, ax = plt.subplots(figsize=(max(11, len(G) * 0.55), 10), dpi=170)
    fig.patch.set_facecolor('white')

    for node in G.nodes:
        x, y = pos[node]
        if node in seeds:
            r = reg.get(node)
            sig = bool(r and r['sig'])
            if sig:
                c = _SEED_COLORS['up'] if r['logfc'] > 0 \
                    else _SEED_COLORS['down']
            else:
                c = _SEED_COLORS['ns']
            if node in mixed:
                # sites of this protein change in both directions:
                # dedicated color between red and blue
                c = _SEED_COLORS['mixed']
            size = 800 + 900 * np.sqrt(n_sites.get(node, 1))
            ax.scatter(x, y, s=size, c=c, edgecolors=_BORDER_COLOR,
                       linewidths=1.6, zorder=3)
            ax.annotate(label_map.get(node, node), (x, y),
                        textcoords='offset points', xytext=(0, 16),
                        ha='center', fontsize=10.5 if sig else 9,
                        fontweight='bold' if sig else 'normal',
                        color='#1b2a41', zorder=4)
        else:
            ax.scatter(x, y, s=140, marker='D', c=_REGULATOR_COLOR,
                       edgecolors='#5d6b78', linewidths=0.8, zorder=2)
            ax.annotate(label_map.get(node, node), (x, y),
                        textcoords='offset points', xytext=(0, 9),
                        ha='center', fontsize=7, color='#5d6b78', zorder=4)

    for _, row in core.iterrows():
        u, v = row['ida_base'], row['idb_base']
        color = _EFFECT_COLORS.get(row['effect'], _EFFECT_COLORS['unknown'])
        style = 'solid' if bool(row['direct']) else (0, (4, 3))
        curve = float(row['_parallel_curve'])
        radius = curve if curve else 0.08
        ax.annotate('', xy=pos[v], xytext=pos[u],
                    arrowprops=dict(arrowstyle='-|>', color=color, lw=2.0,
                                    linestyle=style, shrinkA=11, shrinkB=11,
                                    alpha=0.95,
                                    connectionstyle=f'arc3,rad={radius}'),
                    zorder=1)
        label = _edge_label(row['mechanism'], row['residue'])
        if label:
            dx = pos[v][0] - pos[u][0]
            dy = pos[v][1] - pos[u][1]
            # Match the perpendicular displacement of arc3, so labels of
            # parallel PTM sites are separated together with their edges.
            mx = (pos[u][0] + pos[v][0]) / 2 + curve * dy
            my = (pos[u][1] + pos[v][1]) / 2 - curve * dx
            ax.annotate(label, (mx, my), fontsize=6.5,
                        color='#37424d', ha='center', zorder=2,
                        bbox=dict(fc='white', ec='none', alpha=0.75, pad=0.6))

    # Mixed-direction proteins form a separate visual class and must not be
    # counted again as up- or down-regulated in the title.
    n_up = sum(1 for nn in G.nodes if nn in seeds and nn not in mixed
               and reg.get(nn) and reg[nn]['sig'] and reg[nn]['logfc'] > 0)
    n_dn = sum(1 for nn in G.nodes if nn in seeds and nn not in mixed
               and reg.get(nn) and reg[nn]['sig'] and reg[nn]['logfc'] < 0)

    n_mixed = len(mixed & set(G.nodes))
    ns_label = ('not differentially expressed' if has_diff
                else 'not significant')
    handles = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=_SEED_COLORS['up'],
                   markeredgecolor=_BORDER_COLOR, markersize=11, label='up-regulated (measured)'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=_SEED_COLORS['down'],
                   markeredgecolor=_BORDER_COLOR, markersize=11, label='down-regulated (measured)'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=_SEED_COLORS['ns'],
                   markeredgecolor=_BORDER_COLOR, markersize=11, label=ns_label),
        plt.Line2D([0], [0], marker='D', color='w', markerfacecolor=_REGULATOR_COLOR,
                   markeredgecolor='#5d6b78', markersize=8, label='SIGNOR regulator'),
        plt.Line2D([0], [0], color=_EFFECT_COLORS['activate'], lw=2, label='activation'),
        plt.Line2D([0], [0], color=_EFFECT_COLORS['inhibit'], lw=2, label='inhibition'),
        plt.Line2D([0], [0], color=_EFFECT_COLORS['unknown'], lw=2, label='effect unknown'),
        plt.Line2D([0], [0], color='#97a3ae', lw=2, linestyle='--', label='indirect edge'),
    ]
    if n_mixed:
        handles.insert(3, plt.Line2D(
            [0], [0], marker='o', color='w',
            markerfacecolor=_SEED_COLORS['mixed'],
            markeredgecolor=_BORDER_COLOR, markersize=11,
            label='both directions (up + down)'))
    ax.legend(handles=handles, loc='upper left', frameon=True, fontsize=9)
    contrast_label, contrast_direction = _contrast_description(contrast)
    match_label = ('site-exact' if position_tolerance == 0
                   else f'site exact/near ±{position_tolerance} aa')
    title_lines = [f'SIGNOR: causal PTM edges onto measured sites '
                   f'({match_label}, canonical coordinates)']
    if contrast_label:
        title_lines.append(f'Comparison: {contrast_label} · '
                           f'{contrast_direction}')
    title_lines.append(
        f'{len(G.edges())} {match_label} edges · '
        f'{n_up} up- / {n_dn} down-regulated measured proteins'
        + (f' · {n_mixed} in both directions' if n_mixed else ''))
    ax.set_title('\n'.join(title_lines), fontsize=12, color='#1b2a41')
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(output_png, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    logger.info(f"Static preview saved to {output_png}")
    return output_png
