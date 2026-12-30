"""
ptm_annotation.py — iPTMnet-based annotation and position rescue of PTM sites.

Runs BEFORE the statistical analysis (whole-proteome branch only):

  1. Unique modified positions are collected from the PSM table (one row per
     modification type at a protein position, NOT per PSM — this is orders
     of magnitude faster than row-wise apply/explode on the full PSM table).
     Different modifications at the same residue remain separate positions,
     matching the identification catalogue.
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

Output columns (one row per unique protein-position-modification):
    id_prot, position_in_protein, Modification, modified_peptide_x, mods,
    all_ptm_classes, n_label_classes,
    in_iPTM, perhapse_in_iPTM, perhapse_position, perhapse_ptm_type,
    rescued_position, rescued_ptm_type, rescue_shift,
    canonical_protein, canonical_position, coordinate_mapping_status,
    canonical_residue_match, coordinate_schema_version,
    perhapse_database_protein/position/coordinate_system

Python 3.10 compatible.
"""

import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests
import edlib

try:  # package import
    from .dbconnect import (fetch_protein, apply_idmap, resolve_unmapped_ids,
                            load_iptmnet_ptm_dump)
    from .sage_preprocessing import load_fasta_dict
except ImportError:  # standalone usage
    from dbconnect import (fetch_protein, apply_idmap, resolve_unmapped_ids,
                           load_iptmnet_ptm_dump)
    from sage_preprocessing import load_fasta_dict

logger = logging.getLogger(__name__)

COORDINATE_SCHEMA_VERSION = 1
COORDINATE_COLUMNS = [
    'canonical_protein', 'canonical_position', 'coordinate_mapping_status',
    'canonical_residue_match', 'coordinate_schema_version',
]
_ISOFORM_SUFFIX_RE = re.compile(r'-\d+$')


class CanonicalCoordinateMapper:
    """Reusable isoform/canonical coordinate conversion from FASTA sequences.

    Each distinct isoform is aligned to its canonical UniProt sequence at most
    once. Complete forward and inverse position maps are retained, so later
    annotations and sequence-rescued positions reuse the same alignment.
    Original statistical site keys are never modified by this class.
    """

    def __init__(self, fasta_dict):
        self.fasta = fasta_dict or {}
        # Accession -> compact aligned blocks, not one Python dict entry per
        # residue. This keeps whole-proteome FASTA runs memory-efficient.
        self._forward = {}
        self._identical = set()
        self._failed = set()
        self._prepared = set()

    @classmethod
    def from_fasta(cls, fasta_file, protein_ids=()):
        mapper = cls(load_fasta_dict(fasta_file))
        mapper.prepare(protein_ids)
        return mapper

    @staticmethod
    def is_isoform(accession):
        return bool(_ISOFORM_SUFFIX_RE.search(str(accession)))

    @classmethod
    def canonical_accession(cls, accession):
        return _ISOFORM_SUFFIX_RE.sub('', str(accession))

    @staticmethod
    def _aa(sequence, position):
        if not isinstance(sequence, str) or pd.isna(position):
            return None
        p = int(position)
        return sequence[p - 1] if 1 <= p <= len(sequence) else None

    def prepare(self, protein_ids):
        """Align each new isoform once and cache complete position maps."""
        todo = sorted({str(p) for p in protein_ids if self.is_isoform(p)}
                      - self._prepared)
        if not todo:
            return
        n_aligned = 0
        for accession in todo:
            self._prepared.add(accession)
            canonical = self.canonical_accession(accession)
            iso_seq = self.fasta.get(accession)
            canon_seq = self.fasta.get(canonical)
            if not iso_seq or not canon_seq:
                self._failed.add(accession)
                continue
            if iso_seq == canon_seq:
                self._identical.add(accession)
                continue
            try:
                # Edlib computes an optimal global alignment without storing a
                # full dynamic-programming matrix. Only compact aligned blocks
                # are retained, including blocks that contain mismatches.
                alignment = edlib.align(iso_seq, canon_seq, mode='NW', task='path')
                nice = edlib.getNiceAlignment(alignment, iso_seq, canon_seq)
                blocks = []
                current = None
                iso_pos = 0
                canon_pos = 0
                for iso_aa, canon_aa in zip(nice['query_aligned'],
                                            nice['target_aligned']):
                    if iso_aa != '-':
                        iso_pos += 1
                    if canon_aa != '-':
                        canon_pos += 1
                    if iso_aa != '-' and canon_aa != '-':
                        # Store zero-based, end-exclusive aligned blocks.
                        block = (iso_pos - 1, iso_pos, canon_pos - 1, canon_pos)
                        if (current is not None and current[1] == block[0]
                                and current[3] == block[2]):
                            current = (current[0], block[1], current[2], block[3])
                        else:
                            if current is not None:
                                blocks.append(current)
                            current = block
                    elif current is not None:
                        blocks.append(current)
                        current = None
                if current is not None:
                    blocks.append(current)
                self._forward[accession] = blocks
                n_aligned += 1
            except Exception as exc:
                logger.warning(f"Canonical alignment failed for {accession}: {exc}")
                self._failed.add(accession)
        logger.info(
            f"Canonical coordinate map: {n_aligned} isoform sequences aligned; "
            f"{len(self._prepared)} isoforms prepared in total.")

    def _lookup_isoform(self, accession, position, inverse=False):
        """Map one 1-based position through cached aligned blocks."""
        for iso_start, iso_end, canon_start, canon_end in self._forward.get(
                accession, ()):
            if inverse:
                start, end, target = canon_start, canon_end, iso_start
            else:
                start, end, target = iso_start, iso_end, canon_start
            if start < position <= end:
                return target + (position - start)
        return None

    def map_frame(self, frame, accession_col='id_prot',
                  position_col='position_in_protein'):
        """Return canonical coordinates aligned to the input frame's index."""
        frame = frame.copy()
        self.prepare(frame[accession_col].dropna().unique())
        records = []
        for accession, position in zip(frame[accession_col], frame[position_col]):
            accession = str(accession)
            numeric_pos = pd.to_numeric(pd.Series([position]), errors='coerce').iloc[0]
            position = int(numeric_pos) if pd.notna(numeric_pos) else None
            iso_seq = self.fasta.get(accession)
            original_aa = self._aa(iso_seq, position) if position is not None else None
            if not self.is_isoform(accession):
                canonical = accession
                canonical_position = position
                canonical_aa = original_aa
                status = 'canonical_or_unsuffixed'
                residue_match = True
            else:
                canonical = self.canonical_accession(accession)
                canon_seq = self.fasta.get(canonical)
                if position is None:
                    canonical_position = None
                    status = 'missing_original_position'
                elif accession in self._failed:
                    canonical_position = None
                    status = 'sequence_or_alignment_unavailable'
                elif original_aa is None:
                    canonical_position = None
                    status = 'out_of_isoform_range'
                elif accession in self._identical:
                    canonical_position = position
                    status = 'identical_sequence'
                else:
                    canonical_position = self._lookup_isoform(accession, position)
                    status = ('inserted_in_isoform' if canonical_position is None
                              else 'aligned')
                canonical_aa = self._aa(canon_seq, canonical_position) \
                    if canonical_position is not None else None
                residue_match = bool(
                    canonical_position is not None and original_aa is not None
                    and original_aa == canonical_aa)
                if status == 'aligned' and not residue_match:
                    status = 'residue_mismatch'
            records.append({
                'canonical_protein': canonical,
                'canonical_position': canonical_position,
                'coordinate_mapping_status': status,
                'canonical_residue_match': residue_match,
                'original_aa': original_aa,
                'canonical_aa': canonical_aa,
                'coordinate_schema_version': COORDINATE_SCHEMA_VERSION,
            })
        result = pd.DataFrame(records, index=frame.index)
        result['canonical_position'] = pd.array(
            result['canonical_position'], dtype='Int64')
        return result

    def annotate_frame(self, frame, accession_col='id_prot',
                       position_col='position_in_protein'):
        """Attach fresh canonical coordinates without changing original keys."""
        coordinates = self.map_frame(frame, accession_col, position_col)
        drop = [c for c in COORDINATE_COLUMNS + ['original_aa', 'canonical_aa']
                if c in frame.columns]
        return pd.concat([frame.drop(columns=drop), coordinates], axis=1)

    def inverse_positions(self, original_accessions, database_proteins,
                          database_positions):
        """Map database suggestions back to original experimental coordinates."""
        original_accessions = pd.Series(original_accessions).astype(str).tolist()
        database_proteins = pd.Series(database_proteins).astype(str).tolist()
        positions = pd.to_numeric(pd.Series(database_positions), errors='coerce')
        self.prepare(original_accessions)
        converted = []
        for original, database, position in zip(original_accessions,
                                                database_proteins, positions):
            if pd.isna(position):
                converted.append(pd.NA)
                continue
            position = int(position)
            if original == database and not self.is_isoform(original):
                converted.append(position)
            elif (self.is_isoform(original) and
                  database == self.canonical_accession(original)):
                converted.append(self._lookup_isoform(
                    original, position, inverse=True) or pd.NA)
            else:
                converted.append(pd.NA)
        return pd.array(converted, dtype='Int64')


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
    # Deamidation ('Deamidated', N/Q) and citrullination ('Citrullination',
    # R) are SEPARATE classes again; UniMod labels citrullination as
    # 'Deamidated@R' — the split is done residue-aware in normalize_mod.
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
    # Unified-name note: the class is called 'Deamidated' (N/Q); the '@R'
    # case (citrullination) is redirected in normalize_mod.
    'Deamidat': 'Deamidated',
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
    # --- catalogue labels fixed after the dataset audit --------------------
    'Amide': 'Amidation',            # C-terminal amidation; DB side: 'amidation'
    # 'carboxyl' (lowercase) never matched the 'Carboxy' key — substring
    # matching is case-sensitive.
    'carboxyl': 'Carboxylation',
    'Carboxyl': 'Carboxylation',
    'lactic': 'Lactylation',         # lactylation label of the catalogue
    # glucosylgalactosyl = Glc-Gal disaccharide on hydroxylysine (O-linked).
    'glucosylgalactosyl': 'O-Glycosylation',
    'Glucosylgalactosyl': 'O-Glycosylation',
    # 'Acetylhypusine' CONTAINS 'Acetyl' — without the longer key it was
    # misclassified as Acetylation. Hypusine stays its own class (same
    # self-mapping pattern as 'Carbamidomethyl').
    'Acetylhypusine': 'Hypusine',
    'hypusine': 'Hypusine',
    'Hypusine': 'Hypusine',
    # Catalogue-specific classes with no counterpart in the PTM databases:
    # self-mapped so they stay distinct classes in the statistics instead of
    # fragmenting as unmapped labels (they simply never match a DB type).
    'quinone': 'quinone',
    'didehydro': 'didehydro',
    'semialdehyde': 'semialdehyde',
    'b-methylthiol': 'b-methylthiol',
    'amidino': 'amidino',
    '-Glu-': '-Glu-',
    'Bacillosamine': 'Bacillosamine',
    # --- second dataset audit ----------------------------------------------
    # 'Methyl+Deamidated' is a COMPOSITE label (two mass shifts on one
    # peptide). It must stay its own class: without this key the longer
    # 'Deamidat' rule swallowed the whole label into Deamidation.
    'Methyl+Deamidated': 'Methyl+Deamidated',
    # Case fix: lowercase 'trimethyl' never matched the 'Trimethyl' key.
    'trimethyl': 'Methylation',
    'glyoxalAGE': 'glyoxalAGE',          # glyoxal-derived AGE (K/R)
    'persulfide': 'persulfide',          # S-sulfhydration (C); dbPTM calls it
                                         # 'persulfidation' / 'sulfhydration'
    'cyano': 'cyano',
    'Pyridoxal-phos': 'Pyridoxal-phos',
    'hydroxymethyl': 'hydroxymethyl',    # NOT Methylation (there is no
                                         # lowercase 'methyl' key — deliberate)
    'Diphthamide': 'Diphthamide',
    'DimethylArsino': 'DimethylArsino',
    'glycerophospho': 'glycerophospho',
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

# Sequence-rescue acceptor residues.  Where UniMod gives a residue-specific
# Post-translational (or established PTM/'Other') specificity, the rule below
# follows it instead of a hand-picked subset.  Terminal-only specificities are
# necessarily broader in this residue-level table; database-supported sites
# are still preferred over a sequence-only move.
RESIDUE_RULES = {
    # UniMod:21 — S/T/Y plus the less frequent D/H/C/R/K/E acceptors.
    'Phosphorylation': frozenset('STYDHCRKE'),
    # O-linked glycans also occur on hydroxylysine (for example Gal-Glu and
    # glucosylgalactosyl labels), so an ST-only rule incorrectly moved K sites.
    'O-Glycosylation': frozenset('STK'),
    'N-Glycosylation': frozenset('N'),
    'C-Glycosylation': frozenset('W'),
    'S-Glycosylation': frozenset('C'),
    'S-Nitrosylation': frozenset('C'),       # UniMod:275
    # UniMod:121 (GlyGly remnant): K/S/T/C; UniMod:45: G/K/C.
    'Ubiquitination': frozenset('KSTC'),
    'Myristoylation': frozenset('GKC'),
    'Farnesylation': frozenset('C'),          # UniMod:44
    'SUMOylation': frozenset('K'),
    'Acetylation': frozenset('KCST'),         # UniMod:1 (K/C/S/T)
    # UniMod:35, Post-translational specificity only.  F/H/M/W/E/I/L/Q/S/T/V
    # are excluded where UniMod marks them artefact/chemical derivative.
    'Hydroxylation': frozenset('DKNPYRC'),
    'Sulfation': frozenset('STYC'),           # UniMod:40
    'Nitration': frozenset('Y'),              # biological 3-nitrotyrosine
    # UniMod:425, Post-translational specificity (P/R/K/M/Y/C).
    'Dihydroxylation': frozenset('PRKMYC'),
    # UniMod:34 acceptor residues, including I/L as well as the previously
    # covered K/R/D/E/H/N/Q/C/S/T sites.
    'Methylation': frozenset('CHKILNQRSTDE'),
    'Carboxylation': frozenset('KDE'),        # UniMod:299, internal sites
    # Deamidation (N->D / Q->E) and citrullination (Arg deimination —
    # UniMod's 'Deamidated@R') are separate classes with separate rules.
    'Deamidated': frozenset('NQ'),
    'Citrullination': frozenset('R'),
    # Composite label (methyl + deamidation on one residue, UniMod
    # 'Methyl+Deamidated'): the deamidation part restricts it to N/Q.
    'Methyl+Deamidated': frozenset('NQ'),
    'persulfide': frozenset('C'),         # S-sulfhydration is Cys-specific
    # Deliberately NOT ruled: Oxidation (M/C — near-ubiquitous),
    # ADP-ribosylation (many acceptor residues).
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
    Unmapped labels keep their name, but the trailing residue marker
    ('persulfide@C' -> 'persulfide') is stripped: it carried no extra
    information and fragmented the per-class statistics.

    UniMod quirk: 'Deamidated@R' (Arg +0.9840) IS citrullination (Arg
    deimination), not N/Q deamidation. The residue marker redirects the
    class: Deamidated/Deamidation@R -> Citrullination, so deamidation
    statistics are not inflated and the sites can match DB citrullination
    entries."""
    if not isinstance(mod, str):
        return None
    # Already-normalized class, possibly with a re-attached residue
    # ('N-Glycosylation@N'): the class wins.
    base = mod.split('@')[0]
    # Residue marker of the label ('Deamidated@R' -> 'R') — needed for the
    # citrullination redirect below.
    residue = None
    if '@' in mod:
        tail = mod.rsplit('@', 1)[1]
        if len(tail) == 1 and tail.isalpha():
            residue = tail.upper()
    if base in _KNOWN_CLASSES:
        cls = base
    else:
        cls = None
        for key in _MOD_KEYS:
            if key in mod:
                cls = MOD_MAPPING[key]
                break
        if cls is None and _GLYCAN_UNIT_RE.search(mod):
            if '@N' in mod:
                cls = 'N-Glycosylation'
            elif '@S' in mod or '@T' in mod:
                cls = 'O-Glycosylation'
            # No residue marker: route to the generic glyco class only when
            # the type part is a PURE glycan composition ('Hex', 'HexNAc',
            # 'Hex(2)HexNAc(4)') — the class is compatible with every
            # specific linkage class in DB matching (classes_compatible)
            # and is refined to N-/O-Glycosylation as soon as the site
            # residue is known (see fill_glycan_residues_from_fasta).
            elif _GLYCAN_COMPOSITION_RE.fullmatch(base):
                cls = 'Glycosylation'
        if cls is None:
            # Unmapped label: strip the '@residue' suffix so statistics and
            # DB matching see a single label ('persulfide@C' == '@S').
            cls = base
    if cls == 'Deamidated' and residue == 'R':
        cls = 'Citrullination'
    return cls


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
    'deamidation': 'Deamidated',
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


def aggregate_site_labels(psm_df: pd.DataFrame, keys,
                          modification_col: str = 'Modification',
                          reference_label: str = 'reference') -> pd.DataFrame:
    """One row per unique modification position, with labels preserved.

    Callers pass ``keys = ['id_prot', 'position_in_protein', 'Modification']``
    so different modification types at the same residue remain separate rows,
    exactly as in the identification catalogue. Within such a group, several
    residue interpretations of one mass shift ('Phospho@S' vs 'Phospho@ST')
    are pooled instead of being silently discarded by drop_duplicates:

      mods       — primary (first-seen) type label, as before;
      norm_mod   — normalized class of the primary label (rescue default);
      norm_mods  — tuple of ALL normalized classes in the group, primary
                   first; the typed DB matching considers every one of them.
      _labels/_mods — the full per-group label/type lists (internal).

    'modified_peptide_x' and 'mod_AA', when present and not part of the
    keys, are carried as a representative observation ('first'). In addition,
    'observed_peptides' contains every peptide observed for the site; these
    intervals constrain sequence-based rescue to experimentally visible
    residues. Peptides are observational detail, not site identity.

    'excluded', when present (exclude_modifications sites kept for the
    annotation), is aggregated with 'min': a site is marked excluded only
    when EVERY observation of it is excluded — a site that also carries a
    non-excluded label stays in the statistics and must not be flagged.

    Rows with a NaN key component are kept (groupby dropna=False), matching
    the previous drop_duplicates semantics.
    """
    mod_mask = psm_df[modification_col] != reference_label
    extra = [c for c in ('mod_AA', 'modified_peptide_x')
             if c in psm_df.columns and c not in keys]
    # Modification is normally already present in keys; do not select it
    # twice (a duplicated column would turn sub[modification_col] into a
    # DataFrame and break residue-aware label construction).
    carry_cols = list(dict.fromkeys(list(keys) + [modification_col] + extra))
    has_peptide_evidence = ('observed_peptides' in psm_df.columns
                            and 'observed_peptides' not in keys)
    if has_peptide_evidence:
        carry_cols.append('observed_peptides')
    has_excl = 'excluded' in psm_df.columns and 'excluded' not in keys
    if has_excl:
        carry_cols.append('excluded')
    sub = psm_df.loc[mod_mask, carry_cols].dropna(subset=['position_in_protein'])
    if sub.empty:
        return pd.DataFrame()
    sub = sub.copy()
    _mods, _label = site_mod_labels(sub, modification_col)
    sub['_mods'] = _mods.to_numpy()
    sub['_label'] = _label.to_numpy()

    # Keep EVERY observed peptide, not only the representative exported for
    # display.  Overlapping/missed-cleavage peptides define the experimentally
    # visible region in which a sequence-only rescue is defensible.
    def _row_peptides(row):
        values = []
        if has_peptide_evidence:
            evidence = row['observed_peptides']
            if isinstance(evidence, (list, tuple, set, np.ndarray)):
                values.extend(evidence)
            elif pd.notna(evidence):
                values.append(evidence)
        if 'modified_peptide_x' in row and pd.notna(row['modified_peptide_x']):
            values.append(row['modified_peptide_x'])
        return tuple(dict.fromkeys(str(v) for v in values if pd.notna(v)))

    sub['_peptide_evidence'] = list(sub.apply(_row_peptides, axis=1))
    agg = {'_labels': ('_label', lambda s: list(dict.fromkeys(s))),
           '_mods': ('_mods', lambda s: list(dict.fromkeys(s))),
           '_peptide_evidence': ('_peptide_evidence',
                                 lambda s: tuple(dict.fromkeys(
                                     p for peptides in s for p in peptides))),
           **{c: (c, 'first') for c in extra}}
    if has_excl:
        agg['excluded'] = ('excluded', 'min')  # excluded only if ALL obs are
    sites = (sub.groupby(list(keys), sort=False, dropna=False)
             .agg(**agg)
             .reset_index())
    sites['mods'] = sites['_mods'].str[0]
    sites['observed_peptides'] = sites['_peptide_evidence']
    # all normalized classes per site, primary first, duplicates removed
    sites['norm_mods'] = sites['_labels'].map(
        lambda labs: tuple(dict.fromkeys(
            c for c in (normalize_mod(l) for l in labs) if c)))
    sites['norm_mod'] = sites['norm_mods'].map(lambda t: t[0] if t else None)
    return sites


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
                if 'sub_form' not in df.columns:
                    df['sub_form'] = plan[prot]
                # Preserve the actual form supplying the database coordinates
                # before relabelling rows with the experimental accession.
                df['database_protein'] = df['sub_form'].astype(str)
                df['database_coordinate_system'] = np.where(
                    df['database_protein'].str.contains(r'-\d+$', regex=True),
                    'isoform', 'canonical')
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
    not inherit isoform rows and vice versa. The canonical fallback for
    isoforms without own rows happens in the CALLER
    (_fetch_iptmnet_from_dump), which invokes this function with a
    canonical query plan.
    """
    by_ac = dict(tuple(dump.groupby('substrate_UniProtAC')))
    frames, misses = [], []
    for prot in ids:
        rows = by_ac.get(query_plan[prot])
        if rows is None or rows.empty:
            misses.append(prot)
            continue
        f = rows[['site', 'ptm_type']].copy()
        f['database_protein'] = query_plan[prot]
        f['database_coordinate_system'] = (
            'isoform' if _ISOFORM_SUFFIX_RE.search(str(query_plan[prot]))
            else 'canonical')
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
                        f"{len(retry_src)} proteins without iPTMnet data.")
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
                logger.info(f"No iPTMnet data even after ID remapping for "
                            f"{len(still_missing)} proteins.")
        elif mapping is not None:
            logger.info(f"UniProt ID mapping found no current accession "
                        f"for {len(retry_src)} proteins without iPTMnet "
                        f"data (left unannotated).")

    # Isoform fallback (same semantics as the API branch): isoform ids with
    # no dump rows of their own are looked up by the CANONICAL accession,
    # mirroring the dbPTM resolution and keeping both databases consistent.
    covered = {f['sub_form'].iloc[0] for f in frames}
    iso_src = [p for p in ids
               if '-' in p and p not in covered and query_plan[p] == p]
    if iso_src:
        iso_plan = {p: p.split('-')[0] for p in iso_src}
        extra_ids = sorted(set(iso_plan.values())
                           - set(dump['substrate_UniProtAC'].unique()))
        if extra_ids:
            try:
                dump = pd.concat(
                    [dump, load_iptmnet_ptm_dump(ptm_file, extra_ids)],
                    ignore_index=True)
            except Exception as e:
                raise RuntimeError(
                    f"Cannot read the local iPTMnet dump {ptm_file}: {e}")
        logger.info(f"Isoform fallback: canonical accessions for "
                    f"{len(iso_src)} isoform ids without own dump rows.")
        iso_frames, iso_missing = _select_iptmnet_dump_rows(
            dump, iso_src, iso_plan)
        frames.extend(iso_frames)
        if iso_missing:
            logger.info(f"No iPTMnet data even for the canonical accession "
                        f"for {len(iso_missing)} proteins.")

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

    Substrate accessions are matched EXACTLY first (isoform ids included):
    the API's sub_form column and the dump's substrate_UniProtAC correspond
    to each other, so a canonical id does not inherit isoform-specific
    rows. An isoform id ('Q15796-2') with no entries of its own then falls
    back to the CANONICAL accession — the same semantics the dbPTM
    annotation applies — so both databases cover isoforms identically.
    Caveat (shared with dbPTM): positions of such rows are canonical-
    sequence coordinates.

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
                    f"current accessions for {len(remapped)} proteins.")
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
                                f"{len(retry_src)} proteins without iPTMnet data.")
                    refetched, still_missing, still_failed = _fetch_iptmnet_parallel(
                        sorted(mapping), session, max_workers, mapping)
                    fetched.update(refetched)
                    failed.extend(still_failed)
                    if still_missing:
                        logger.info(f"No iPTMnet data even after ID remapping for "
                                    f"{len(still_missing)} proteins.")
                elif mapping is not None:
                    logger.info(f"UniProt ID mapping found no current accession "
                                f"for {len(retry_src)} proteins without iPTMnet "
                                f"data (left unannotated).")

            # Isoform accessions ('P04637-2') without entries of their own
            # fall back to the CANONICAL accession — the same semantics the
            # dbPTM annotation applies (dbPTM pages exist for canonical
            # entries only). This makes the coverage of both databases
            # consistent for the same site set. Caveat (shared with dbPTM):
            # positions are canonical-sequence coordinates.
            iso_src = [p for p in ids
                       if '-' in p and p not in fetched and p not in failed
                       and query_plan[p] == p]
            if iso_src:
                iso_plan = {p: p.split('-')[0] for p in iso_src}
                logger.info(f"Isoform fallback: querying canonical accessions "
                            f"for {len(iso_src)} isoform ids without own "
                            f"iPTMnet data.")
                refetched, iso_missing, iso_failed = _fetch_iptmnet_parallel(
                    iso_src, session, max_workers, iso_plan)
                fetched.update(refetched)
                failed.extend(iso_failed)
                if iso_missing:
                    logger.info(f"No iPTMnet data even for the canonical "
                                f"accession for {len(iso_missing)} proteins.")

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
    out['database_protein'] = (df_all['database_protein'].astype(str)
                               if 'database_protein' in df_all.columns
                               else out['id_prot'])
    out['database_coordinate_system'] = (
        df_all['database_coordinate_system'].astype(str)
        if 'database_coordinate_system' in df_all.columns
        else np.where(out['database_protein'].str.contains(r'-\d+$', regex=True),
                      'isoform', 'canonical'))
    # Database type names are brought to the USER's class vocabulary here
    # (never the other way round): everything downstream — typed matching,
    # perhapse/rescued columns, the refined Modification values in the
    # statistics table — speaks the user's PTM classes.
    out['iptm_norm'] = out['iptm_type'].map(normalize_iptmnet_type)
    return out, failed


# ---------------------------------------------------------------------------
# Typed site matching (vectorized)
# ---------------------------------------------------------------------------

def _match_iptmnet(sites: pd.DataFrame, iptm: pd.DataFrame, window: int,
                   canonical_mapper=None) -> pd.DataFrame:
    """Add in_iPTM / perhapse_* / iptm_ptm_types / matched_ptm_classes columns
    to the unique-sites table.

    Typed matching: only iPTMnet entries whose normalized PTM class is
    compatible with one of the site's classes are considered (an
    exact-position entry of a DIFFERENT PTM type does not make the site
    'known'). A multi-label site is exploded into (site, class) pairs, so
    EVERY interpretation label of the site participates in the matching.
    perhapse_ptm_type carries the refined class in the USER's vocabulary
    (see _refined_class), not the raw database label.

    Two informational columns expose the per-site detail of the matching:
      iptm_ptm_types     — ALL database classes at the exact position,
                           type-compatibility ignored (';'-joined; mirrors
                           dbptm_ptm_types on the dbPTM side);
      matched_ptm_classes — the INTERSECTION: the site's own classes (in the
                           site's class order) that have at least one
                           compatible database entry at the exact position.
    """
    sites = sites.copy()
    sites['in_iPTM'] = False
    sites['perhapse_in_iPTM'] = False
    sites['perhapse_position'] = np.nan
    sites['perhapse_database_position'] = np.nan
    sites['perhapse_database_protein'] = None
    sites['perhapse_database_coordinate_system'] = None
    sites['perhapse_ptm_type'] = None
    sites['iptm_ptm_types'] = None
    sites['matched_ptm_classes'] = None

    if canonical_mapper is None:
        raise ValueError("canonical_mapper is required for coordinate-safe matching")
    sites = canonical_mapper.annotate_frame(sites)
    if iptm.empty:
        return sites

    # NB: merge resets the index, so carry the site row id explicitly.
    # Native isoform records use original coordinates. Canonical fallback
    # records use the shared FASTA-aligned canonical coordinates instead of
    # being compared numerically with an unrelated isoform position.
    left = sites[['id_prot', 'position_in_protein', 'canonical_protein',
                  'canonical_position', 'canonical_residue_match']].copy()
    left['site_row'] = sites.index
    left['norm_mod'] = sites['norm_mods'] if 'norm_mods' in sites.columns \
        else sites['norm_mod'].map(lambda c: (c,))
    left = left.explode('norm_mod')
    iptm = iptm.copy()
    if 'database_protein' not in iptm.columns:
        iptm['database_protein'] = iptm['id_prot'].astype(str)
    if 'database_coordinate_system' not in iptm.columns:
        iptm['database_coordinate_system'] = np.where(
            iptm['database_protein'].str.contains(r'-\d+$', regex=True),
            'isoform', 'canonical')

    iso_db = iptm[iptm['database_coordinate_system'] == 'isoform']
    can_db = iptm[iptm['database_coordinate_system'] != 'isoform']
    matches = []
    if not iso_db.empty:
        m_iso = left.merge(iso_db, on='id_prot', how='inner')
        # Only the native form is eligible for isoform-coordinate matching;
        # other proteoforms returned by the same API response are excluded.
        m_iso = m_iso[m_iso['database_protein'].astype(str)
                      == m_iso['id_prot'].astype(str)]
        m_iso['dist'] = (m_iso['iptm_position'] -
                         m_iso['position_in_protein'].astype(float)).abs()
        matches.append(m_iso)
    if not can_db.empty:
        left_can = left[left['canonical_position'].notna()
                        & left['canonical_residue_match'].fillna(False)]
        m_can = left_can.merge(
            can_db, left_on='canonical_protein', right_on='database_protein',
            how='inner', suffixes=('', '_db'))
        m_can['dist'] = (m_can['iptm_position'] -
                         m_can['canonical_position'].astype(float)).abs()
        matches.append(m_can)
    matches = [x for x in matches if not x.empty]
    if not matches:
        return sites
    m = pd.concat(matches, ignore_index=True, sort=False)

    # ALL database classes at the exact position — the typed filter is NOT
    # applied here: the column reports what the database knows about this
    # residue regardless of the site's own classes.
    exact_all = m[m['dist'] == 0]
    if not exact_all.empty:
        db_types = exact_all.groupby('site_row')['iptm_norm'].agg(
            lambda s: ';'.join(dict.fromkeys(x for x in s if x)))
        sites.loc[db_types.index, 'iptm_ptm_types'] = db_types

    # typed match only (a generic db-side 'Glycosylation' also annotates
    # O-/N-/C-glycosylation sites — see classes_compatible)
    m = m[[classes_compatible(d, s)
           for d, s in zip(m['iptm_norm'], m['norm_mod'])]]
    if m.empty:
        return sites

    exact = m[m['dist'] == 0]
    if not exact.empty:
        sites.loc[exact['site_row'].unique(), 'in_iPTM'] = True
        # The intersection: site classes with >= 1 compatible exact-position
        # database entry, listed in the site's own class order.
        hit = exact.groupby('site_row')['norm_mod'].agg(set)
        order = sites['norm_mods'] if 'norm_mods' in sites.columns \
            else sites['norm_mod'].map(lambda c: (c,))
        sites.loc[hit.index, 'matched_ptm_classes'] = [
            ';'.join(c for c in order.loc[sr] if c in hit.loc[sr])
            for sr in hit.index]

    near = m[m['dist'] <= window]
    if not near.empty:
        idx_min = near.groupby('site_row')['dist'].idxmin()
        # A multi-class site can have one closest entry per class.  The
        # scalar perhapse_* columns carry one representative only; choose it
        # deterministically instead of assigning duplicate site indices.
        closest = (near.loc[idx_min]
                   .sort_values(['site_row', 'dist'], kind='stable')
                   .drop_duplicates('site_row', keep='first'))
        rows = closest['site_row'].to_numpy()
        sites.loc[rows, 'perhapse_in_iPTM'] = True
        # Raw database coordinates are exported explicitly. The legacy
        # perhapse_position used by sequence rescue remains in the ORIGINAL
        # experimental coordinate system, obtained through the inverse map.
        sites.loc[rows, 'perhapse_database_position'] = \
            closest['iptm_position'].astype(float).to_numpy()
        sites.loc[rows, 'perhapse_database_protein'] = \
            closest['database_protein'].astype(str).to_numpy()
        sites.loc[rows, 'perhapse_database_coordinate_system'] = \
            closest['database_coordinate_system'].astype(str).to_numpy()
        original_suggestions = canonical_mapper.inverse_positions(
            closest['id_prot'], closest['database_protein'],
            closest['iptm_position'])
        sites.loc[rows, 'perhapse_position'] = \
            pd.to_numeric(original_suggestions, errors='coerce').to_numpy(
                dtype=float, na_value=np.nan)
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

def _plain_peptide_sequence(peptide) -> str:
    """Strip modification masses and N/C-terminal flanks from a peptide."""
    if not isinstance(peptide, str):
        return ''
    text = peptide.strip()
    # Standard 'K.PEPTIDE.R' / '-.PEPTIDE.-' representation.  Only flanks
    # outside the two dots are removed; terminal mass labels inside are then
    # discarded together with all other non-amino-acid characters.
    m = re.match(r'^[A-Za-z-]\.(.*)\.[A-Za-z-]$', text)
    if m:
        text = m.group(1)
    return re.sub(r'[^A-Z]', '', text.upper())


def _observed_coverage_mask(protein_seq: str, original_position,
                            observed_peptides) -> np.ndarray:
    """Boolean protein-length mask visible in peptides covering the OLD site.

    A peptide occurrence is used only when its interval contains the original
    reported position.  This both resolves repeated peptide occurrences in a
    protein and prevents an unrelated occurrence from expanding the rescue
    region.  If no peptide can be aligned consistently, the all-False mask
    conservatively blocks automatic relocation.
    """
    covered = np.zeros(len(protein_seq), dtype=bool)
    if not np.isfinite(original_position):
        return covered
    if observed_peptides is None or (
            not isinstance(observed_peptides, (list, tuple, set, np.ndarray))
            and pd.isna(observed_peptides)):
        observed_peptides = ()
    elif isinstance(observed_peptides, str):
        observed_peptides = (observed_peptides,)
    original = int(round(float(original_position)))
    for raw_peptide in observed_peptides:
        peptide = _plain_peptide_sequence(raw_peptide)
        if not peptide:
            continue
        start = protein_seq.find(peptide)
        while start >= 0:
            end = start + len(peptide)  # zero-based, exclusive
            if start < original <= end:
                covered[start:end] = True
            start = protein_seq.find(peptide, start + 1)
    return covered


def _rescue_from_sequence(sites: pd.DataFrame, fasta_dict: dict, window: int) -> pd.DataFrame:
    """Validate/rescue positions against FASTA sequences.

    Logic (preserved from the original localize_ptm_from_sequence):
      - protein missing or position out of range  -> NaN (caller fills original);
      - class without a residue rule              -> keep original position;
      - current residue valid                     -> keep original position;
      - invalid + chemically valid, peptide-covered iPTMnet suggestion ->
        take the suggestion;
      - invalid + no valid suggestion -> nearest allowed residue within
        +/- window AND inside an observed peptide covering the original site
        (if none: keep original).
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
    coverage_blocked = 0
    # Multi-label sites: the allowed-residue set is the UNION of the rules
    # of all the site's classes — a residue valid for ANY interpretation of
    # the site is a valid localization.
    if 'norm_mods' in sites.columns:
        allowed = sites['norm_mods'].map(
            lambda cls: (frozenset().union(
                *(RESIDUE_RULES[c] for c in cls if c in RESIDUE_RULES)) or None)
            if cls else None)
    else:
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

            # Compute experimental visibility only for rows whose original
            # residue is invalid.  Each mask is the UNION of all consistently
            # aligned peptides covering the original reported position.
            coverage_by_row = {}
            for j, r in enumerate(sub_idx):
                if cur_valid[j]:
                    continue
                peptides = sites.at[r, 'observed_peptides'] \
                    if 'observed_peptides' in sites.columns else ()
                coverage_by_row[r] = _observed_coverage_mask(
                    seq, p0[j] + 1, peptides)

            # Invalid current residue + iPTMnet suggestion -> accept only a
            # chemically allowed AND experimentally visible suggestion.
            per_pos = pd.to_numeric(
                sites.loc[sub_idx, 'perhapse_position'], errors='coerce'
            ).to_numpy(dtype=float)
            per0 = np.full(len(sub_idx), -1, dtype=int)
            per_ok = np.isfinite(per_pos)
            per0[per_ok] = per_pos[per_ok].astype(int) - 1
            per_ok &= (per0 >= 0) & (per0 < n)
            per_valid = np.zeros(len(sub_idx), dtype=bool)
            if per_ok.any():
                per_valid[per_ok] = np.isin(arr[per0[per_ok]], residues)
            for j, r in enumerate(sub_idx):
                if per_valid[j] and not cur_valid[j]:
                    per_valid[j] = bool(coverage_by_row[r][per0[j]])
            take_per = (~cur_valid) & per_here & per_valid
            if take_per.any():
                rows = sub_idx[take_per]
                sites.loc[rows, 'rescued_position'] = \
                    sites.loc[rows, 'perhapse_position'].astype(float)
                sites.loc[rows, 'rescued_ptm_type'] = \
                    sites.loc[rows, 'perhapse_ptm_type']

            # Invalid current residue + no VALID suggestion -> nearest allowed
            # residue inside the observed peptide coverage.  A closer residue
            # elsewhere in the protein must never win over a slightly more
            # distant but actually observable residue.
            need_near = (~cur_valid) & (~take_per)
            if need_near.any() and len(allowed_pos):
                for j in np.flatnonzero(need_near):
                    r = sub_idx[j]
                    q = p0[j]
                    visible_allowed = allowed_pos[coverage_by_row[r][allowed_pos]]
                    distances = np.abs(visible_allowed - q)
                    reachable = distances <= window
                    if not reachable.any():
                        coverage_blocked += 1
                        continue
                    candidates = visible_allowed[reachable]
                    candidate_distances = distances[reachable]
                    min_dist = candidate_distances.min()
                    # Stable tie-breaking toward the N-terminal (left) site.
                    b = candidates[candidate_distances == min_dist][0]
                    sites.at[r, 'rescued_position'] = float(b + 1)
                    # Multi-label sites: the new position may be justified by
                    # a NON-primary class — record its compatible class.
                    if 'norm_mods' in sites.columns:
                        aa = arr[b]
                        for c in sites.at[r, 'norm_mods']:
                            rule = RESIDUE_RULES.get(c)
                            if rule and aa in rule:
                                sites.at[r, 'rescued_ptm_type'] = c
                                break
            elif need_near.any():
                coverage_blocked += int(need_near.sum())
    if coverage_blocked:
        logger.info(f"Peptide-aware rescue: {coverage_blocked} site(s) kept at "
                    "their original positions because no allowed residue was "
                    "visible in an observed peptide within the rescue window.")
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
                                iptmnet_source: str = 'api',
                                canonical_mapper=None) -> pd.DataFrame:
    """Annotate unique modified sites with iPTMnet + sequence rescue.

    iptmnet_source: 'api' (default) or the path to a locally downloaded
        iPTMnet dump file ptm.txt (offline mode when the iPTMnet server is
        down — see fetch_iptmnet_long). Both modes produce the same output
        columns.

    Returns one row per unique (id_prot, position_in_protein, Modification)
    position of a NON-reference modification. Consequently, two modification
    types at the same residue produce two annotation rows and the total row
    count agrees with the unique-position count of the identification
    catalogue. 'n_label_classes' counts distinct normalized PTM classes
    pooled within one such group; 'all_ptm_classes' lists them all.
    """
    keys = ['id_prot', 'position_in_protein', modification_col]
    missing = [c for c in keys if c not in psm_df.columns]
    if missing:
        raise KeyError(f"Required columns missing for iPTMnet annotation: {missing}")

    # Modification is part of the position identity: pooling different PTM
    # types at one residue into a single row undercounts annotated positions
    # and assigns one type's database evidence to every other type.
    sites = aggregate_site_labels(psm_df, keys, modification_col,
                                  reference_label)
    if canonical_mapper is None and not sites.empty:
        canonical_mapper = CanonicalCoordinateMapper.from_fasta(
            fasta_file, sites['id_prot'].unique())
    if sites.empty:
        logger.warning("No modified sites to annotate.")
        return pd.DataFrame()

    # Warn only about labels that are GENUINELY unmapped: already-normalized
    # classes ('Acetylation', 'Phosphorylation', ...) pass through
    # normalize_mod unchanged BY DESIGN and must not be listed.
    unmapped = set()
    for types, labels in zip(sites['_mods'], sites['_labels']):
        for t, l in zip(types, labels):
            if normalize_mod(l) == t and t not in _KNOWN_CLASSES:
                unmapped.add(t)
    if unmapped:
        logger.info(f"Modifications without a class mapping (kept as-is, "
                    f"never DB-matched): {sorted(unmapped)}")

    n_multi = int((sites['norm_mods'].map(len) > 1).sum())
    protein_ids = sites['id_prot'].unique()
    logger.info(f"iPTMnet annotation: {len(sites)} unique modification positions "
                f"({n_multi} with several interpretation labels), "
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
    sites = _match_iptmnet(sites, iptm, window=window,
                           canonical_mapper=canonical_mapper)

    fasta_dict = load_fasta_dict(fasta_file)
    sites = _rescue_from_sequence(sites, fasta_dict, window=window)

    sites['rescue_shift'] = (sites['rescued_position'] -
                             sites['position_in_protein'].astype(float))
    # Number of distinct normalized PTM classes pooled at the site: the
    # caller needs it to keep the OTHER interpretation labels of a
    # multi-label site untouched when refining modification types.
    sites['n_label_classes'] = sites['norm_mods'].map(len)
    # ALL normalized classes of the site (primary first, ';'-joined): the
    # secondary interpretations of multi-label sites (e.g. 'Sulfation' next
    # to 'Phosphorylation' for the +79.97 Da mass shift) must survive in the
    # output file, not just in the internal matching.
    sites['all_ptm_classes'] = sites['norm_mods'].map(
        lambda t: ';'.join(t) if t else None)
    n_moved = int((sites['rescue_shift'].fillna(0) != 0).sum())
    logger.info(f"iPTMnet annotation done: in_iPTM={int(sites['in_iPTM'].sum())}, "
                f"perhapse={int(sites['perhapse_in_iPTM'].sum())}, "
                f"positions moved={n_moved}")

    # 'mods' (the first-seen label) and 'modified_peptide_x' (one arbitrary
    # observation) are NOT exported: for multi-label sites they mislead —
    # the site-level truth is all_ptm_classes, and the peptide is not part
    # of the site identity. main.py merges only the site key + flags/rescue
    # columns, so nothing downstream needs them.
    out_cols = ['id_prot', 'position_in_protein', modification_col,
                'all_ptm_classes', 'n_label_classes', 'in_iPTM',
                'iptm_ptm_types', 'matched_ptm_classes',
                'perhapse_in_iPTM', 'perhapse_position', 'perhapse_ptm_type',
                'perhapse_database_protein', 'perhapse_database_position',
                'perhapse_database_coordinate_system',
                'rescued_position', 'rescued_ptm_type', 'rescue_shift'] + COORDINATE_COLUMNS
    if 'excluded' in sites.columns:
        # exclude_modifications sites kept for the annotation: True when ALL
        # labels of the site are excluded (site absent from the statistics).
        out_cols.append('excluded')
    return sites[out_cols]
