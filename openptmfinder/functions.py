import ast
import re
import gc
import json
import logging
import pickle
import shutil
import tempfile
import time
import pandas as pd
import numpy as np
import os
import glob
from multiprocessing import cpu_count
from pyteomics import pepxml, mzml, fasta
from xml.etree import ElementTree as ET
from deeplc import DeepLC
from scipy import stats as scipy_stats
from concurrent.futures import ProcessPoolExecutor, as_completed, wait, FIRST_COMPLETED
from concurrent.futures.process import BrokenProcessPool
from scipy.optimize import curve_fit
from tqdm import tqdm
from Bio import pairwise2
from typing import List, Literal, Optional, Sequence


logger = logging.getLogger(__name__)


def add_modification_amino_acid(df: pd.DataFrame,
                                split_modification: bool = False) -> pd.DataFrame:
    """Annotate the residue suffix of ``Modification`` as ``mod_AA``.

    Existing residue annotations are retained, which makes the function safe
    for cached tables. When ``split_modification`` is true, ``Modification``
    is additionally reduced to its type-level label. Splitting only at the
    first ``@`` preserves multi-residue labels such as ``Hex@T@N``.
    """
    if 'Modification' not in df.columns:
        return df
    mod_split = df['Modification'].astype('string').str.split('@', n=1)
    extracted = mod_split.str[1]
    if 'mod_AA' in df.columns:
        df['mod_AA'] = df['mod_AA'].astype('string').fillna(extracted)
    else:
        df['mod_AA'] = extracted
    if split_modification:
        df['Modification'] = mod_split.str[0]
    return df


def _process_pool(n_workers, max_tasks=None, **kwargs):
    """ProcessPoolExecutor with optional worker recycling.

    max_tasks_per_child (Python 3.11+) restarts a worker after that many
    tasks, returning its (possibly bloated/fragmented) RSS to the OS: a
    worker that parsed a 2 GB pepXML otherwise keeps that heap high-water
    mark for the rest of the stage. On older interpreters the argument does
    not exist — degrade silently to the plain pool.
    """
    if max_tasks:
        try:
            return ProcessPoolExecutor(max_workers=n_workers,
                                       max_tasks_per_child=max_tasks, **kwargs)
        except TypeError:
            pass
    return ProcessPoolExecutor(max_workers=n_workers, **kwargs)


def _release_memory():
    """Return freed memory to the OS, not just to the Python allocator.

    gc.collect() breaks reference cycles; malloc_trim(0) then releases the
    free pages at the top of the glibc heap. Without this, peak RSS of the
    pipeline stays at its historical maximum for the whole run, which is
    what blows up the memory footprint of LATER parallel stages.
    """
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _shutdown_pool(executor):
    """Shut down a (possibly broken) pool without waiting for dead workers."""
    try:
        executor.shutdown(wait=False, cancel_futures=True)
    except TypeError:  # very old interpreters have no cancel_futures
        try:
            executor.shutdown(wait=False)
        except Exception:
            pass
    except Exception:
        pass


def _bounded_completed(executor, call_iter, max_inflight):
    """Lazily submit (key, fn, args) tasks, keeping at most `max_inflight`
    queued in the executor; yield (key, future) in completion order.

    A submitted-but-not-yet-started work item holds STRONG references to its
    arguments in the parent process, so submitting hundreds of tasks that
    carry DataFrame chunks pins the whole dataset in memory until the last
    task starts. Bounding the in-flight window caps the parent-side pending
    memory at ~max_inflight chunks; completed futures are popped (and their
    results released) as soon as they are consumed.
    """
    pending = {}
    exhausted = False
    while pending or not exhausted:
        while not exhausted and len(pending) < max_inflight:
            try:
                key, fn, args = next(call_iter)
            except StopIteration:
                exhausted = True
            else:
                pending[executor.submit(fn, *args)] = key
        if not pending:
            break
        done, _ = wait(list(pending), return_when=FIRST_COMPLETED)
        for fut in done:
            key = pending.pop(fut)
            yield key, fut


def load_unimod_interpretations(interpretation_file):
    """Loads data from a Unimod interpretation file."""
    unimod = {}
    isotope = {}
    fcc_data = {}
    try:
        with open(interpretation_file, 'r', encoding='utf-8') as f:
            fcc_data = json.load(f)
            for section, commands in fcc_data.items():
                for mass in commands:
                    if mass['type'] == 'unimod':
                        unimod[section] = commands
                    elif mass['type'] == 'isotope':
                        isotope[section] = commands
    except FileNotFoundError:
        logger.error(f"Error: File not found at {interpretation_file}.")
        return None, None, None
    except json.JSONDecodeError:
        logger.error(f"Error: Invalid JSON in file {interpretation_file}.")
        return None, None, None
    except Exception as e:
        logger.error(f"Error loading file {interpretation_file}: {e}")
        return None, None, None
    return unimod, isotope, fcc_data

def unimod_name(n, xml_text):
    """Extracts the modification name and corresponding data from XML."""
    try:
        subline = re.search(f'modifications_row.*record_id="{n}".*?>', xml_text).group(0)
        mod=subline.split(' code_name=')[1].split(' ')[0][1:-1]
        mod = mod.replace('&gt;', '')
        
        t = {}
        for match in re.finditer(f'specificity_row.*mod_key="{n}".*?>', xml_text, re.IGNORECASE):
            classifications_key = re.sub(r'\D', '', match.group().split('classifications_key=')[1].split(' ')[0])
            one_letter = re.sub(r'[^a-zA-Z]', '', match.group().split('one_letter=')[1].split(' ')[0])
            t[one_letter] = classifications_key
        
        return mod, t
    except AttributeError:
        # raised when the regular expression finds no match
        logger.warning(f"Unable to find information about unimod with record_id={n}. Skipped.")
        return None, None
    except Exception as e:
        logger.error(f"Error retrieving data for unimod with record_id={n}: {e}")
        return None, None

def unimod_reads(xml_file):
    """Reads an XML file and returns its contents as a string."""
    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()
        return ET.tostring(root, encoding='unicode')
    except Exception as e:
        logger.error(f"Error reading XML file {xml_file}: {e}")
        return ""

def create_unimod_dataframe(interpretation_file, xml_file):
    """Creates a DataFrame with unimod information."""
    unimod, isotope, fcc_data = load_unimod_interpretations(interpretation_file)
    if unimod is None or isotope is None or fcc_data is None:
        return pd.DataFrame()
        
    line = unimod_reads(xml_file)
    if not line:
        return pd.DataFrame()

    rows_data = []

    def process_modifications(mass_dict, mod_type):
        for section, commands in mass_dict.items():
            for command in commands:
                if command['type'] == 'unimod':
                    n = command['label'].split('=')[2].split('"')[0]
                    mod_data = unimod_name(n, line)
                    if mod_data is not None:
                        mod, t = mod_data
                        rows_data.append({
                            'unimod_name': [mod],
                            'type_modification': [t],
                            'accession': [n],
                            'massmod': section,
                            'interpretations': [commands]
                        })

    def process_isotopes(isotope_dict):
        for mass, interpret in isotope_dict.items():
            for inter in interpret:
                if inter['type'] == 'isotope' and inter['ref']:
                    iso_list = fcc_data.get(str(inter['ref'][0]))
                    if iso_list:
                        mods = []
                        types = []
                        accessions = []
                        for val in iso_list:
                            if val['type'] == 'unimod':
                                n = val['label'].split('=')[2].split('"')[0]
                                mod_data = unimod_name(n, line)
                                if mod_data:
                                    mod, t = mod_data
                                    mods.append(mod)
                                    types.append(t)
                                    accessions.append(n)
                        if mods:
                            rows_data.append({
                                'unimod_name': mods,
                                'type_modification': types,
                                'accession': accessions,
                                'massmod': mass,
                                'interpretations': [interpret]
                            })
    
    process_modifications(unimod, 'unimod')
    process_isotopes(isotope)

    df = pd.DataFrame(rows_data)
    
    # Drop rows with an empty unimod_name
    df = df[df['unimod_name'].apply(lambda x: len(x) > 0 and x != [''])]

    logger.info(f"A DataFrame with {len(df)} rows is created.")
    return df

def _read_aastat_csv(link_data, file):
    """Read an AA_stat per-mass CSV.

    Primary layout: <link_data>/<file>. Fallback for per-batch AA_stat runs
    (e.g. Sage run batch-wise): <link_data>/<subdir>/<file> — all matching
    files are concatenated. Returns None when nothing is found.
    """
    file_path = os.path.join(link_data, file)
    if os.path.isfile(file_path):
        return pd.read_csv(file_path, sep="\t")
    sub_files = sorted(f for f in glob.glob(os.path.join(link_data, "*", file))
                       if os.path.isfile(f))
    if not sub_files:
        return None
    logger.info(f"AA_stat file {file} found in {len(sub_files)} subdirectories of "
                f"{link_data}; concatenating (per-batch AA_stat layout).")
    return pd.concat([pd.read_csv(f, sep="\t") for f in sub_files],
                     ignore_index=True)


def dataframe_start(mod1, file, name_modifications, link_data, localization_score_threshold):
    """Creates a DataFrame for a catalog based on localization rating and modifications."""
    try:
        file_reader = _read_aastat_csv(link_data, file)
        if file_reader is None:
            raise FileNotFoundError(f"File not found: {os.path.join(link_data, file)}")

        if  localization_score_threshold != 0:
            file_reader = file_reader[file_reader['localization score'] > localization_score_threshold]
        file_reader['select'] = file_reader['top isoform'].apply(lambda x: re.findall(mod1, x))
        file_reader = file_reader[file_reader['select'].apply(len) > 0].reset_index(drop=True)

        cataloque = file_reader.copy()
        cataloque['Modification'] = name_modifications

        try:
            cataloque['file_mass'] = float(file.replace('.csv', ''))  
        except ValueError:
            logger.error(f"Error: Cannot convert file name '{file}' to a number. Check the file name format.")
            return None

        return cataloque
    except Exception as e:
        logger.error(f"Error creating directory for file {file}: {e}")
        return None

def unimod_search_create(unimod, name_of_modification, type_of_modification):
    """Build the UniMod search-pattern table without reading AA_stat files.

    This table is an independent cache: an existing catalogue can be reused
    even when ``unimod_search.csv`` alone is missing and must be restored.
    """
    rows = []
    try:
        for line in unimod.itertuples():
            mass_shift = line.massmod
            for ind, mod in enumerate(line.unimod_name):
                if mod is None or pd.isna(mod):
                    continue
                name_modifications = mod if '"' not in mod else mod[:-1]
                if not ((name_modifications in name_of_modification)
                        or (name_of_modification == ['all'])):
                    continue
                for amino, number in line.type_modification[ind].items():
                    if number not in type_of_modification:
                        continue
                    full = int(round(float(mass_shift), 0))
                    sign = '+' if full > 0 else ''
                    if amino == 'Cterm':
                        pattern = rf"\[\{sign}{full}\]\.-"
                    elif amino == 'Nterm':
                        pattern = rf"-\.[A-Z]\[\{sign}{full}\]"
                    else:
                        pattern = rf"{amino}\[\{sign}{full}\]"
                    rows.append({
                        'modifiction': name_modifications,
                        'aminoacid': pattern,
                        'mass_shift': mass_shift,
                        'type': number,
                        'accession_unimod': line.accession[ind],
                    })
    except Exception as e:
        logger.error(f"Error creating UniMod search table: {e}", exc_info=True)
        return None
    return pd.DataFrame(rows)


def cataloque_create(unimod, name_of_modification, type_of_modification, link_data, localization_score_threshold):
    """Build the catalogue of modification candidates and amino-acid patterns."""
    cataloque = pd.DataFrame()
    unimod_search_list = []

    try:
        for line in unimod.itertuples():
            a = line.massmod
            file = f'{a}.csv'
            for ind, mod in enumerate(line.unimod_name):
                if mod is None or pd.isna(mod):
                    continue
                name_modifications = mod if '"' not in mod else mod[:-1]
                if (name_modifications in name_of_modification) or (name_of_modification == ['all']):
                    for amino, number in line.type_modification[ind].items():
                        if number in type_of_modification:
                            full = int(round(float(a), 0))
                            sign = '+' if full > 0 else ''
                            if amino == 'Cterm':
                                mod1 = rf"\[\{sign}{full}\]\.-"
                            elif amino == 'Nterm':
                                mod1 = rf"-\.[A-Z]\[\{sign}{full}\]"
                            else:
                                mod1 = rf"{amino}\[\{sign}{full}\]"

                            new_row = {'modifiction': name_modifications, 'aminoacid': mod1, 'mass_shift': a,
                                       'type': number, 'accession_unimod':line.accession[ind]}
                            unimod_search_list.append(new_row)

                            df = dataframe_start(mod1, file, name_modifications + '@' + amino, link_data, localization_score_threshold)
                            if df is not None and not df.empty:
                                df['accession_unimod'] = line.accession[ind]
                                cataloque = pd.concat([cataloque, df], ignore_index=True)

        unimod_search = pd.DataFrame(unimod_search_list)
        # Process the reference (zero mass shift) file
        file_reader = _read_aastat_csv(link_data, '+0.0000.csv')
        if file_reader is None:
            raise FileNotFoundError(
                f"Reference file '+0.0000.csv' not found in {link_data} "
                "(or its per-batch subdirectories).")
        if 'peptide' not in file_reader.columns:
            # Sage-flavoured AA_stat CSVs carry only
            # ('top isoform', 'localization score', 'spectrum'); the peptide
            # is derived from the isoform string exactly like below.
            file_reader['peptide'] = file_reader['top isoform']
        file_reader['peptide'] = file_reader['peptide'].apply(
            lambda x: re.sub(r'[^A-Z]', '', x[1:-1]) if (x[-3] == 'R' or x[-3] == 'K' or x[-3] == ']') else re.sub(r'[^A-Z]', '', x[1:])
        )
        cataloque['peptide'] = cataloque['top isoform'].apply(
            lambda x: re.sub(r'[^A-Z]', '', x[1:-1]) if (x[-3] == 'R' or x[-3] == 'K' or x[-3] == ']') else re.sub(r'[^A-Z]', '', x[1:])
        )
        file_reader = file_reader[file_reader['peptide'].isin(cataloque['peptide'].unique())]
        file_reader['Modification'] = 'reference'
        file_reader['file_mass'] = 0

        cataloque.rename(columns={'top isoform': 'modified_peptide'}, inplace=True)
        cataloque = pd.concat([file_reader, cataloque], ignore_index=True)

        # Compute modification positions within the peptide.
        # A peptide may carry several modifications of the same type;
        # each modification gets its own row so that no site is lost.
        expanded_rows = []
        for ind, line in enumerate(cataloque.itertuples()):
            base_row = cataloque.iloc[ind].to_dict()
            if line.file_mass == 0:
                base_row['position_mod'] = 0
                expanded_rows.append(base_row)
                continue
            if 'Nterm' in line.Modification:
                base_row['position_mod'] = 0
                expanded_rows.append(base_row)
                continue
            if 'Cterm' in line.Modification:
                base_row['position_mod'] = -1
                expanded_rows.append(base_row)
                continue

            find_pep = re.sub(r'\{[^}]*\}', '', line.modified_peptide)
            search_start = 0
            for sel in line.select:
                idx = find_pep.find(sel, search_start)
                if idx == -1:
                    continue
                prefix = find_pep[:idx]
                # Drop the N-terminal FLANKING residue ('K.' / '-.' in the
                # 'K.PEPTIDE.Y' format): it is not part of the peptide, and
                # counting it shifted every internal position by +1.
                prefix = re.sub(r'^[A-Z-]\.', '', prefix)
                prefix_clean = re.sub(r'[^A-Z]', '', prefix)
                pos = len(prefix_clean) + 1   # 1-based position inside peptide
                row_copy = base_row.copy()
                row_copy['position_mod'] = pos
                expanded_rows.append(row_copy)
                search_start = idx + len(sel)

        cataloque = pd.DataFrame(expanded_rows)
        cataloque = add_modification_amino_acid(cataloque)
        # drop duplicates — include position_mod so multiply-modified peptides survive
        cataloque['mod_name'] = cataloque['Modification'].apply(lambda x: x.split('@')[0])
        cataloque['mod_name'] = cataloque['mod_name'].astype('category')
        cataloque = (cataloque.sort_values("localization score", ascending=False)
                       .drop_duplicates(subset=["spectrum", "peptide", "file_mass",
                                                "mod_name", "position_mod"], keep="first")
                       .reset_index(drop=True)
                      )
        logger.info(f"Catalog with modifications created, total entries: {len(cataloque)}.")
        return cataloque, unimod_search

    except Exception as e:
        logger.error(f"Error creating modifications directory: {e}", exc_info=True)
        return None, None


# 13C isotope mass difference: an isotope-error satellite of a modification
# sits at base + n * ISOTOPE_MASS (AA_stat reports such satellites as
# separate mass bins, e.g. +80.9697 for phospho +79.9667 + one 13C).
ISOTOPE_MASS = 1.003355

# Bracketed mass token in a modified-peptide string — tolerates both the
# plain '[+79.9667]' and the AA_stat '[{+80}]' bracket styles.
_BRACKET_MASS_RE = re.compile(r'([\[{]+)([+-]?\d+(?:\.\d+)?)([\]}]+)')


def unify_isotope_error_peptides(df, peptide_col='modified_peptide_x',
                                 mod_col='Modification',
                                 isotope_mass=ISOTOPE_MASS, tol=0.01,
                                 max_isotope=3):
    """Merge isotope-error mass-bin variants into the base modification.

    AA_stat reports the isotope-error satellites of a modification as
    separate mass bins (e.g. +80.9697 = phospho +79.9667 + one 13C), and the
    catalogue rows from such a bin carry the SHIFTED mass in the peptide
    bracket ('S[{+81}]' instead of 'S[{+80}]'). Protein position and
    modification type are identical, but the peptide STRING differs, so
    peptide-level grouping (the median statistics modes, the DB-annotation
    keys) fragments one site into several rows.

    For every (Modification, bracket mass M) this looks for an observed base
    mass B < M of the SAME modification type with M - B ~= n * 1.003355
    (n = 1..max_isotope) and rewrites the bracket to the base mass; chains
    (M = B + 2*iso) resolve to the root base. A mass without an observed
    base is left untouched rather than guessed, and a satellite ambiguous
    between two different bases is skipped with a warning. Reference rows
    carry no brackets and pass through unchanged.

    Returns a copy with rewritten peptide strings.
    """
    if df.empty or peptide_col not in df.columns:
        return df
    out = df.copy()
    mods = (out[mod_col].astype('string') if mod_col in out.columns
            else pd.Series([''] * len(out), index=out.index, dtype='string'))
    pep = out[peptide_col].astype('string')

    # distinct bracket masses per modification type
    mass_sets = {}
    for mod_val, sub in pep.groupby(mods, dropna=False):
        found = set()
        for tup in sub.dropna().str.findall(_BRACKET_MASS_RE).explode().dropna():
            try:
                found.add(round(float(tup[1]), 4))
            except (TypeError, ValueError, IndexError):
                continue
        if found:
            mass_sets[str(mod_val)] = found

    # (mod, shifted mass) -> base mass; chains resolve to the root base
    remap = {}
    ambiguous = []
    for mod_val, masses in mass_sets.items():
        root = {}
        for m in sorted(masses):
            candidates = []
            for b in sorted(masses):
                if b >= m:
                    break
                n_float = (m - b) / isotope_mass
                n = int(round(n_float))
                if 1 <= n <= max_isotope and abs(m - b - n * isotope_mass) <= tol:
                    candidates.append((n, abs(m - b - n * isotope_mass), b))
            if not candidates:
                root[m] = m
                continue
            candidates.sort()
            best_root = root.get(candidates[0][2], candidates[0][2])
            roots = {root.get(b, b) for _, _, b in candidates}
            if len(roots) > 1:
                ambiguous.append((mod_val, m, sorted(roots)))
                root[m] = m
                continue
            root[m] = best_root
            if best_root != m:
                remap[(mod_val, m)] = best_root

    for mod_val, m, roots in ambiguous:
        logger.warning(f"Isotope-error unification: mass {m:+.4f} of "
                       f"'{mod_val}' could be a satellite of several bases "
                       f"{roots} — left unchanged.")

    if not remap:
        return out

    def _rewrite_peptide(p, m_val):
        def _sub(match):
            open_run, num, close_run = match.groups()
            base = remap.get((m_val, round(float(num), 4)))
            if base is None:
                return match.group(0)
            if '.' in num:
                new_num = f"{base:.{len(num.split('.', 1)[1])}f}"
            else:
                new_num = str(int(round(base)))
            if num[0] in '+-' and new_num[0] not in '+-':
                new_num = num[0] + new_num
            return f"{open_run}{new_num}{close_run}"
        return _BRACKET_MASS_RE.sub(_sub, p)

    pair_frame = pd.DataFrame({'_m': mods, '_p': pep}).dropna(subset=['_p'])
    pair_frame = pair_frame[pair_frame['_m'].astype(str).isin(
        {k[0] for k in remap})].drop_duplicates()
    # keyed by (modification, peptide): the same shifted string under a
    # DIFFERENT modification type must stay untouched
    mapping = {}
    for m_val, p in zip(pair_frame['_m'], pair_frame['_p']):
        new_p = _rewrite_peptide(str(p), str(m_val))
        if new_p != p:
            mapping[(str(m_val), p)] = new_p
    if not mapping:
        return out

    pair_keys = list(zip(mods.astype(str), pep))
    new_pep = pd.Series([mapping.get(k, p) for k, p in zip(pair_keys, pep)],
                        index=out.index, dtype='string')
    affected = (new_pep != pep).to_numpy()
    out.loc[affected, peptide_col] = new_pep[affected]
    examples = ', '.join(f"{mod} {sh:+.4f}->{base:+.4f}"
                         for (mod, sh), base in sorted(remap.items())[:10])
    logger.info(f"Isotope-error unification: {int(affected.sum())} row(s), "
                f"{len(mapping)} peptide string(s) rewritten to the base "
                f"modification mass ({len(remap)} mass pair(s): {examples}"
                f"{' ...' if len(remap) > 10 else ''}).")
    return out


# Block-wise write thresholds for process_single_mzml: the per-file
# m/z+intensity arrays are the largest worker-side payload of the pipeline,
# so they are flushed to the per-file pickle in blocks instead of
# accumulating the whole file in worker RAM. ~6M peaks ~= <=100 MB of
# float64 arrays per block.
_MZML_BLOCK_PEAKS = 6_000_000
_MZML_BLOCK_ROWS = 8192

# How often a file whose WORKER was killed by a signal (OOM-killer,
# segfault) is sent back into the pool before its last, isolated attempt.
_MZML_MAX_POOL_RETRIES = 2


def process_single_mzml(file_path, spectrum_indices, file_name, output_temp_file):
    """Extract m/z and intensity arrays for 1-based spectrum indices.

    Arguments are deliberately compact (int array + strings): the per-file
    catalogue slice is materialized lazily at submission time, and the worker
    receives only the spectrum indices it needs instead of a pickled
    sub-DataFrame copy.

    The result is written to `output_temp_file` as one or several
    back-to-back pickled DataFrames (blocks of at most _MZML_BLOCK_ROWS
    spectra / _MZML_BLOCK_PEAKS peaks): the per-file peak arrays are the
    largest worker-side payload of the pipeline, and accumulating the whole
    file in RAM before a single write is what pushed workers into the
    OOM-killer on large mzML files. Writing goes through a private temporary
    name renamed at the end (os.replace is atomic on the same filesystem),
    so a worker killed mid-write never leaves a half-written pickle at the
    final path — a resumed run can trust every '<file>.pkl' it finds.
    """
    tmp_file = f"{output_temp_file}.{os.getpid()}.tmp"
    result_rows = []
    n_peaks = 0
    n_written = 0
    fh = None
    try:
        fh = open(tmp_file, 'wb')
        with mzml.read(file_path, use_index=True) as file:
            # np.unique sorts and deduplicates: sequential-offset access is
            # faster for the indexed mzML reader than jumping back and forth,
            # and a duplicated index would otherwise extract (and later merge)
            # the same spectrum twice.
            for spectrum_index in np.unique(np.asarray(spectrum_indices)):
                spectrum_index = int(spectrum_index)
                try:
                    spectrum = file[spectrum_index - 1]
                except IndexError:
                    logger.error(f"Spectrum index {spectrum_index - 1} out of range "
                                 f"in file {os.path.basename(file_path)}.")
                    continue
                mz_arr = spectrum.get('m/z array')
                int_arr = spectrum.get('intensity array')
                result_rows.append({
                    'file_name': file_name,
                    'index spectrum': spectrum_index,
                    'intensity': int_arr,
                    'm/z': mz_arr
                })
                n_peaks += ((len(mz_arr) if mz_arr is not None else 0)
                            + (len(int_arr) if int_arr is not None else 0))
                if len(result_rows) >= _MZML_BLOCK_ROWS or n_peaks >= _MZML_BLOCK_PEAKS:
                    pickle.dump(pd.DataFrame(result_rows), fh,
                                protocol=pickle.HIGHEST_PROTOCOL)
                    n_written += len(result_rows)
                    result_rows = []
                    n_peaks = 0
        if result_rows:
            pickle.dump(pd.DataFrame(result_rows), fh,
                        protocol=pickle.HIGHEST_PROTOCOL)
            n_written += len(result_rows)
            result_rows = []
        fh.close()
        fh = None
        if not n_written:
            # nothing extracted (e.g. all indices out of range) — as before
            try:
                os.remove(tmp_file)
            except OSError:
                pass
            return None
        os.replace(tmp_file, output_temp_file)
        _release_memory()  # gc + malloc_trim: return the block heap to the OS
        return output_temp_file
    except Exception as e:
        logger.error(f"Error processing file {file_path}: {e}")
        try:
            if fh is not None:
                fh.close()
            os.remove(tmp_file)
        except OSError:
            pass
        return None


def _read_mzml_result_pickle(path):
    """Read a per-file intensity pickle.

    Workers write results block-wise as several back-to-back pickled
    DataFrames; a pickle left by an older version holds a single DataFrame
    payload. Both forms read back to the same table."""
    frames = []
    with open(path, 'rb') as fh:
        while True:
            try:
                frames.append(pickle.load(fh))
            except EOFError:
                break
    if not frames:
        raise ValueError(f"no data in {path}")
    if len(frames) == 1:
        return frames[0]
    out = pd.concat(frames, ignore_index=True)
    del frames
    return out


def _mzml_pickle_matches(pkl_path, spectrum_indices) -> bool:
    """True when an existing per-file pickle holds EXACTLY the spectra the
    current catalogue asks for — i.e. it can safely be reused instead of
    re-reading the mzML (resume after a crashed run). The pickle is matched
    by file name and its content is validated against the requested spectrum
    indices, so results computed for a DIFFERENT catalogue are never reused
    silently; truncated/corrupt pickles (a worker killed mid-write) fail the
    read and are recomputed."""
    try:
        df = _read_mzml_result_pickle(pkl_path)
        got = np.unique(np.asarray(df['index spectrum'].to_numpy()))
        want = np.unique(np.asarray(spectrum_indices))
        match = got.shape == want.shape and bool((got == want).all())
        del df
        return match
    except Exception:
        return False


def _mzml_pool_round(files, link_mzml, temp_dir, file_indices, n_proc, pbar):
    """Process `files` with ONE pool generation; return the per-file outcome.

    Returns (ok_paths, abrupt_files, error_dict, untouched_files):
      - ok_paths: temp pickles successfully written;
      - abrupt_files: the file whose worker was KILLED BY A SIGNAL first
        (OOM-killer, segfault) — a BrokenProcessPool, which poisons the
        whole pool, so the round stops early after that;
      - error_dict: file -> message for ordinary (deterministic) errors;
      - untouched_files: files that never reported a result (collateral
        futures of the killed pool plus never-submitted ones) — they are
        simply retried in the next generation with fresh workers.

    Only the first observed death counts as the victim: everything after it
    is collateral of the same kill event and is retried without penalty.

    The pool is created WITHOUT max_tasks_per_child on purpose: that
    argument forces the 'spawn' start method on Python >= 3.11 (CPython
    refuses fork for dynamically recycled workers), and with a spawn per
    file the worker bootstrap would dominate the runtime. Recycling is
    instead done by the CALLER replacing the whole pool between generations
    (cheap with the default fork context) — the same RSS bound on every
    Python version.
    """
    ok_paths, abrupt, errors = [], [], {}
    collateral = []
    executor = _process_pool(n_proc)
    inflight = {}
    pos = 0
    pool_broken = False
    try:
        while pos < len(files) or inflight:
            while pos < len(files) and len(inflight) < 2 * n_proc and not pool_broken:
                f = files[pos]
                try:
                    fut = executor.submit(
                        process_single_mzml,
                        os.path.join(link_mzml, f + '.mzML'),
                        file_indices[f], f,
                        os.path.join(temp_dir, f"{f}.pkl"))
                except BrokenProcessPool:
                    pool_broken = True
                    break
                except Exception as e:
                    errors[f] = f"could not be submitted: {e}"
                    pbar.update(1)
                else:
                    inflight[fut] = f
                pos += 1
            if not inflight:
                break
            done, _ = wait(list(inflight), return_when=FIRST_COMPLETED)
            for fut in done:
                f = inflight.pop(fut)
                try:
                    temp_file_path = fut.result()
                    if temp_file_path:
                        ok_paths.append(temp_file_path)
                    else:
                        # read/save errors were already logged inside
                        # process_single_mzml
                        errors[f] = "no spectra extracted (see errors above)"
                    pbar.update(1)
                except BrokenProcessPool:
                    # no pbar update: the file is retried in a later round
                    if not pool_broken:
                        # the victim: its worker was killed mid-file
                        abrupt.append(f)
                        logger.error(
                            f"Worker killed while processing {f}.mzML "
                            f"(out-of-memory kill or crash); the file will "
                            f"be retried with fresh workers.")
                    else:
                        # collateral of the same kill event: retried for free
                        collateral.append(f)
                    pool_broken = True
                except Exception as e:
                    logger.error(f"An unexpected error occurred for file {f}: {e}")
                    errors[f] = str(e)
                    pbar.update(1)
            if pool_broken:
                # every future still in flight will report BrokenProcessPool;
                # do not wait for the cascade — the files are simply retried
                break
    finally:
        _shutdown_pool(executor)
    untouched = collateral + list(inflight.values()) + files[pos:]
    return ok_paths, abrupt, errors, untouched


def intensity(link_mzml, cataloque, output_dir, n_processes=None):
    if cataloque.empty:
        logger.warning("Input DataFrame is empty. Skipping intensity calculation.")
        return cataloque

    # Temporary directory for per-file results
    temp_dir = os.path.join(output_dir, 'temp_intensity_results')
    os.makedirs(temp_dir, exist_ok=True)

    # Per-file spectrum indices as small int arrays (the only payload the
    # workers need). The slices are picked up lazily at submission time, so
    # the parent never holds more than ~2*n_proc task payloads at once.
    file_indices = {f: g.to_numpy()
                    for f, g in cataloque.groupby('file_name', sort=False)['index spectrum']}

    valid_files = []
    for f in file_indices:
        if os.path.isfile(os.path.join(link_mzml, f + '.mzML')):
            valid_files.append(f)
        else:
            logger.warning(f"File not found: {os.path.join(link_mzml, f + '.mzML')}, skipping.")

    results_files = []
    hard_errors = {}

    # --- resume: reuse per-file pickles left by a previous (crashed) run ---
    # A pickle is reused only when its content matches EXACTLY the spectra
    # the current catalogue asks for; stale or truncated files are recomputed.
    todo_files = []
    n_reused = 0
    for f in valid_files:
        pkl = os.path.join(temp_dir, f"{f}.pkl")
        if os.path.isfile(pkl):
            if _mzml_pickle_matches(pkl, file_indices[f]):
                results_files.append(pkl)
                n_reused += 1
                continue
            try:
                os.remove(pkl)  # stale/corrupt — will be rewritten
            except OSError:
                pass
        todo_files.append(f)
    # drop half-written temporaries of killed workers from a previous run
    for leftover in glob.glob(os.path.join(temp_dir, '*.tmp')):
        try:
            os.remove(leftover)
        except OSError:
            pass
    if n_reused:
        logger.info(f"Reusing {n_reused} per-file result(s) left in {temp_dir} "
                    f"by a previous run; {len(todo_files)} file(s) to process.")

    n_proc = max(1, min(n_processes or os.cpu_count(), len(valid_files) or 1))
    # Worker recycling bounds the RSS high-water mark that otherwise grows
    # with every parsed file until the OOM-killer steps in. It is done by
    # REPLACING the whole pool after each bounded generation of files
    # (~2 files per worker): a fresh pool's workers start with a clean heap,
    # so the accumulated RSS of parsed mzML files is returned to the OS on
    # every Python version (max_tasks_per_child exists only on >= 3.11 and,
    # worse, forces the 'spawn' start method there — a full interpreter
    # bootstrap per recycled worker; pool replacement with the default fork
    # context costs a few milliseconds per generation instead).
    # A worker killed by a signal (OOM-killer, segfault) raises
    # BrokenProcessPool, which poisons the whole pool; the stage then
    # recreates the pool and goes on with the remaining files instead of
    # dying. After each such event the worker count is halved — slower, but
    # under continued memory pressure survival beats speed. A file that keeps
    # killing its worker gets a last, isolated attempt (a fresh single-worker
    # pool) and is then reported — the run is never aborted silently.
    abrupt_deaths = {f: 0 for f in todo_files}
    final_alone = []
    remaining = list(todo_files)
    cur_n_proc = n_proc
    pbar = tqdm(total=len(valid_files), initial=n_reused,
                desc="Processing mzML files")
    try:
        while remaining:
            gen_size = max(1, 2 * cur_n_proc)
            gen, tail = remaining[:gen_size], remaining[gen_size:]
            ok, abrupt, errors, untouched = _mzml_pool_round(
                gen, link_mzml, temp_dir, file_indices, cur_n_proc, pbar)
            results_files.extend(ok)
            hard_errors.update(errors)
            for f in abrupt:
                abrupt_deaths[f] += 1
            if abrupt:
                cur_n_proc = max(1, cur_n_proc // 2)
                logger.warning(
                    f"Recreating the worker pool after an abrupt worker "
                    f"termination; continuing with {cur_n_proc} worker(s). "
                    f"{len(abrupt) + len(untouched)} file(s) will be retried.")
                time.sleep(5)  # let the OS reap the killed workers first
            elif not ok and not errors:
                # nothing ran at all — the pool could not even start; do not
                # spin forever
                for f in untouched + tail:
                    hard_errors[f] = "worker pool could not be started"
                    pbar.update(1)
                logger.error("The worker pool could not be started; "
                             f"{len(untouched) + len(tail)} file(s) were not processed.")
                break
            back = abrupt + untouched + tail
            remaining = []
            for f in back:
                if abrupt_deaths[f] > _MZML_MAX_POOL_RETRIES:
                    if f not in final_alone:
                        final_alone.append(f)
                else:
                    remaining.append(f)

        # Last, isolated attempt for files that repeatedly killed their
        # worker (e.g. a corrupt mzML segfaulting the XML parser): a fresh
        # single-worker pool per file, so only that worker can die.
        for f in final_alone:
            logger.warning(f"Last, isolated attempt for repeatedly killed file {f}.mzML...")
            try:
                with _process_pool(1) as ex:
                    temp_file_path = ex.submit(
                        process_single_mzml,
                        os.path.join(link_mzml, f + '.mzML'),
                        file_indices[f], f,
                        os.path.join(temp_dir, f"{f}.pkl")).result()
                if temp_file_path:
                    results_files.append(temp_file_path)
                else:
                    hard_errors[f] = "no spectra extracted (see errors above)"
            except Exception as e:
                logger.error(f"Isolated attempt failed for file {f}.mzML: {e}")
                hard_errors[f] = str(e)
            pbar.update(1)
    finally:
        pbar.close()
    del file_indices

    if hard_errors:
        logger.error(
            f"mzML intensity extraction FAILED for {len(hard_errors)} "
            f"file(s) — their spectra are missing from the result: "
            f"{sorted(hard_errors)}")

    # Combine results from the temporary files
    if not results_files:
        logger.warning("No results were generated.")
        return pd.DataFrame()

    logger.info("Combining results from temporary files...")
    chunks = []
    for file in results_files:
        try:
            chunks.append(_read_mzml_result_pickle(file))
        except Exception as e:
            logger.error(f"Error reading temporary file {file}: {e}")
        finally:
            try:
                os.remove(file)  # remove the temporary file
            except OSError:
                pass
    # single concat instead of an O(n^2) accumulate-in-loop
    all_results_df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    del chunks
    _release_memory()

    # Remove the temporary directory if it is empty
    if os.path.exists(temp_dir) and not os.listdir(temp_dir):
        os.rmdir(temp_dir)

    logger.info("Processing of all mzML files completed.")
    return all_results_df


def _mod_tol(mod, mass_tolerance):
    # the unmodified (zero) shift is allowed a wider window because
    # systematic calibration offsets affect all PSMs alike
    return 0.05 if mod == 0 else mass_tolerance


def collect_mod_scores(file, modmass, mass_tolerance, decoy_regex=r'DECOY_',
                       peptide=None, scans=None, candidate_path=None):
    """
    Pass 1 of the pooled FDR scheme: read one pepXML file and return only the
    (expect, is_decoy) vectors per modification bin.

    Full PSM tables never leave the worker: the memory footprint is
    ~16 bytes per PSM, so experiment-wide FDR estimation works without
    concatenating huge per-file DataFrames.

    When candidate_path is given, the worker additionally writes the pass-2
    input subsets to that pickle — the mass-bin candidates BEFORE score
    filtering, the catalogue-spectra rows and the catalogue-peptide rows.
    Pass 2 then works on these small pickles and never parses the XML a
    second time (pepXML parsing is the dominant cost of the whole stage).
    `peptide` and `scans` select the latter two subsets exactly as
    process_single_pepxml does; the numeric columns and 'is_decoy' are
    coerced once here so pass 2 operates on arrays, not strings.
    """
    try:
        ftf = pepxml.DataFrame(file)
    except Exception as e:
        return file, None, f"Error reading {os.path.basename(file)} in FDR pass 1: {e}"
    is_decoy = ftf['protein'].astype(str).str.contains(decoy_regex, case=False, na=False).to_numpy(dtype=bool)
    expect = pd.to_numeric(ftf['expect'], errors='coerce').to_numpy(dtype=float)
    massdiff = pd.to_numeric(ftf['massdiff'], errors='coerce').to_numpy(dtype=float)
    per_mod = {}
    mask_all = np.zeros(len(ftf), dtype=bool)
    for mod in modmass:
        m = np.abs(massdiff - mod) <= _mod_tol(mod, mass_tolerance)
        if m.any():
            per_mod[float(mod)] = (expect[m], is_decoy[m])
            mask_all |= m
    if candidate_path is not None:
        try:
            ftf['is_decoy'] = is_decoy
            ftf['massdiff'] = massdiff
            ftf['expect'] = expect
            payload = {
                'candidates': ftf[mask_all],
                'catal': (ftf[ftf['start_scan'].isin(scans)]
                          if scans else pd.DataFrame()),
                'unique': (ftf[ftf['peptide'].isin(peptide)]
                           if peptide is not None else pd.DataFrame()),
            }
            pd.to_pickle(payload, candidate_path)
            del payload
        except Exception as e:
            del ftf
            gc.collect()
            return file, None, f"Error caching candidates of {os.path.basename(file)}: {e}"
    del ftf
    gc.collect()
    return file, per_mod, None


def _fdr_score_threshold(scores, is_decoy, fdr, correction=1.0):
    """
    Pooled target-decoy q-values over expect scores (lower = better) with the
    "+1" pseudo-decoy correction (Levitsky et al., J. Proteome Res. 2017):

        FDR(t) = (D(t) + 1) / T(t);   q(t) = min over thresholds >= t of FDR(t)

    Returns the largest expect score whose q-value does not exceed `fdr`,
    or None when the curve cannot resolve the requested level (too few decoys).
    """
    scores = np.asarray(scores, dtype=float)
    is_decoy = np.asarray(is_decoy, dtype=bool)
    ok = ~np.isnan(scores)
    scores, is_decoy = scores[ok], is_decoy[ok]
    if scores.size == 0:
        return None
    order = np.argsort(scores, kind='mergesort')  # ascending: lower expect is better
    s, d = scores[order], is_decoy[order]
    T = np.cumsum(~d)
    D = np.cumsum(d)
    fdr_est = (D + correction) / np.maximum(T, 1)
    q = np.minimum.accumulate(fdr_est[::-1])[::-1]
    good = q <= fdr
    if not good.any():
        return None
    return float(s[good][-1])


def build_mod_thresholds(per_mod_scores, fdr_threshold, min_hits_for_fdr_calc,
                         default_hyperscore_threshold, default_expect_threshold,
                         correction=1.0):
    """
    Choose the filtering rule for every modification bin from pooled scores.

    - abundant bins (>= min_hits_for_fdr_calc PSM, >= 1 decoy) get their own
      pooled q-value curve ('pooled_own_curve');
    - rare bins inherit the global (all-bin) expect threshold, i.e. the
      transferred subgroup FDR of Fu & Qian (Mol. Cell. Proteomics 2014)
      ('transferred_global');
    - if the global curve has no usable decoys at all, FDR is not estimable
      and the default score thresholds are applied ('score_default').

    Note: a PSM whose massdiff falls within tolerance of several bins is
    counted in each of them; for well-separated mass shifts this overlap is
    negligible and does not distort the curves.
    """
    all_scores, all_decoy = [], []
    for s, d in per_mod_scores.values():
        if s.size:
            all_scores.append(s)
            all_decoy.append(d)
    global_thr = None
    if all_scores:
        global_thr = _fdr_score_threshold(np.concatenate(all_scores),
                                          np.concatenate(all_decoy),
                                          fdr_threshold, correction)
    thresholds = {}
    for mod, (s, d) in per_mod_scores.items():
        ok = ~np.isnan(s)
        s, d = s[ok], d[ok]
        n_targets = int((~d).sum())
        n_decoys = int(d.sum())
        entry = None
        if s.size >= min_hits_for_fdr_calc and n_decoys >= 1:
            thr = _fdr_score_threshold(s, d, fdr_threshold, correction)
            if thr is not None:
                entry = {'method': 'pooled_own_curve', 'expect_threshold': thr}
        if entry is None and global_thr is not None:
            entry = {'method': 'transferred_global', 'expect_threshold': global_thr}
        if entry is None:
            entry = {'method': 'score_default',
                     'expect_threshold': default_expect_threshold,
                     'hyperscore_threshold': default_hyperscore_threshold}
        entry.setdefault('hyperscore_threshold', default_hyperscore_threshold)
        entry['n_targets'] = n_targets
        entry['n_decoys'] = n_decoys
        thresholds[mod] = entry
    return thresholds


# Worker-global context for the pepXML pass-2 pool. The large catalogue
# structures (spectra_map, the peptide list, thresholds) are injected ONCE
# per worker process via the pool initializer instead of being pickled with
# every per-file task; with the fork start method they are inherited
# copy-on-write and never serialized at all.
_PEPXML_CTX: dict = {}


def _init_pepxml_worker(modmass, spectra_map, peptide, mass_tolerance,
                        fdr_threshold, min_hits_for_fdr_calc,
                        default_hyperscore_threshold, default_expect_threshold,
                        mod_thresholds, decoy_regex, cand_paths=None):
    global _PEPXML_CTX
    _PEPXML_CTX = {
        'modmass': modmass,
        'spectra_map': spectra_map,
        'peptide': frozenset(peptide),   # O(1) membership test in isin()
        'mass_tolerance': mass_tolerance,
        'fdr_threshold': fdr_threshold,
        'min_hits_for_fdr_calc': min_hits_for_fdr_calc,
        'default_hyperscore_threshold': default_hyperscore_threshold,
        'default_expect_threshold': default_expect_threshold,
        'mod_thresholds': mod_thresholds,
        'decoy_regex': decoy_regex,
        'cand_paths': cand_paths or {},
    }


def _collect_mod_scores_entry(task):
    """Pool entry point for pass 1: the shared context comes from worker
    globals, a task carries only (file, candidate_pickle_path)."""
    if not _PEPXML_CTX:
        raise RuntimeError("pepXML worker context is not initialized")
    file, cand_path = task
    ctx = _PEPXML_CTX
    return collect_mod_scores(file, ctx['modmass'], ctx['mass_tolerance'],
                              ctx['decoy_regex'], ctx['peptide'],
                              ctx['spectra_map'].get(file), cand_path)


def _process_single_pepxml_entry(file):
    """Pool entry point: pulls the shared context from worker globals, so a
    task carries only the file path across the process boundary.

    Uses the on-disk candidate cache written by pass 1 (no second XML
    parse); falls back to reading the pepXML directly when the cache entry
    for this file is missing (e.g. the pass-1 read failed)."""
    if not _PEPXML_CTX:
        raise RuntimeError("pepXML worker context is not initialized")
    ctx = _PEPXML_CTX
    cand_path = ctx['cand_paths'].get(file)
    if cand_path and os.path.isfile(cand_path):
        try:
            payload = pd.read_pickle(cand_path)
        except Exception as e:
            return None, f"Error reading cached candidates of {file}: {e}", None, None
        out, catal_df, uniq = _filter_pepxml_candidates(
            payload['candidates'], payload['catal'], payload['unique'],
            ctx['modmass'], ctx['mass_tolerance'], ctx['fdr_threshold'],
            ctx['default_hyperscore_threshold'],
            ctx['default_expect_threshold'], ctx['mod_thresholds'], file)
        del payload
        gc.collect()
        return out, None, catal_df, uniq
    return process_single_pepxml(
        file, ctx['modmass'], ctx['spectra_map'], ctx['peptide'],
        ctx['mass_tolerance'], ctx['fdr_threshold'],
        ctx['min_hits_for_fdr_calc'], ctx['default_hyperscore_threshold'],
        ctx['default_expect_threshold'], ctx['mod_thresholds'],
        ctx['decoy_regex'])


def _filter_pepxml_candidates(filtered_ftf, catal_df, df_mods_unique,
                              modmass, mass_tolerance, fdr_threshold,
                              default_hyperscore_threshold,
                              default_expect_threshold, mod_thresholds,
                              file='?'):
    """Apply the pooled per-modification thresholds to the candidate subsets
    of one pepXML file — pure table operations, no file IO.

    filtered_ftf: PSMs whose massdiff matches any analysed mass bin (BEFORE
        score/FDR filtering); must already carry the 'is_decoy' column.
    catal_df: catalogue-spectra rows (returned unchanged).
    df_mods_unique: PSMs of catalogue peptides regardless of the mass shift
        (FDR-filtered here for the unique-mass table).

    Returns (out, catal_df, df_mods_unique_filter) with out=None when no
    candidate survived — the same contract as process_single_pepxml.
    """
    if not df_mods_unique.empty:
        try:
            df_mods_unique_filter = pepxml.filter_df(df_mods_unique, fdr=fdr_threshold)
        except Exception as e:
            logger.warning(f"FDR filtering of unique-modification PSMs failed "
                           f"in {os.path.basename(str(file))}: {e}")
            df_mods_unique_filter = pd.DataFrame()
    else:
        df_mods_unique_filter = pd.DataFrame()

    dfs = []
    massdiff = pd.to_numeric(filtered_ftf['massdiff'], errors='coerce').to_numpy(dtype=float)
    for mod in modmass:
        mod_mask = np.abs(massdiff - mod) <= _mod_tol(mod, mass_tolerance)
        current_mod_df = filtered_ftf[mod_mask].copy()

        if current_mod_df.empty:
            continue

        # FDR filtering uses the experiment-wide thresholds decided in
        # pass 1 (pooled own curve for abundant mods, transferred global
        # threshold for rare ones); only when FDR was not estimable at
        # all do we fall back to the default score thresholds.
        info = (mod_thresholds or {}).get(float(mod))
        if info is None:
            info = {'method': 'score_default'}
        if info['method'] == 'score_default':
            df1 = current_mod_df[(current_mod_df['hyperscore'] >= default_hyperscore_threshold) &
                                 (current_mod_df['expect'] <= default_expect_threshold) &
                                 (~current_mod_df['is_decoy'])]
        else:
            df1 = current_mod_df[(current_mod_df['expect'] <= info['expect_threshold']) &
                                 (~current_mod_df['is_decoy'])]

        if df1.empty:
            continue

        df1 = df1.copy()
        df1['file_mass'] = mod
        dfs.append(df1)

    out = pd.concat(dfs, ignore_index=True) if dfs else None
    del dfs
    return out, catal_df, df_mods_unique_filter


def process_single_pepxml(file, modmass, spectra_map, peptide, mass_tolerance, fdr_threshold,
                          min_hits_for_fdr_calc, default_hyperscore_threshold, default_expect_threshold,
                          mod_thresholds=None, decoy_regex=r'DECOY_'):
    error_message = None
    try:
        ftf = pepxml.DataFrame(file)
        ftf['is_decoy'] = ftf['protein'].astype(str).str.contains(decoy_regex, case=False, na=False)
        massdiff = pd.to_numeric(ftf['massdiff'], errors='coerce').to_numpy(dtype=float)

        # catalogue-spectra subset (files outside spectra_map keep an empty
        # catal_df instead of failing with an unbound variable)
        scans = spectra_map.get(file)
        catal_df = ftf[ftf['start_scan'].isin(scans)] if scans else pd.DataFrame()

        # catalogue-peptide subset (unique-mass table), FDR-filtered later
        df_mods_unique = ftf[ftf['peptide'].isin(peptide)]

        # search different mass shifts
        mask = np.zeros(len(ftf), dtype=bool)
        for mod in modmass:
            mask |= (np.abs(massdiff - mod) <= _mod_tol(mod, mass_tolerance))
        filtered_ftf = ftf[mask]

        # free the full per-file pepXML table BEFORE the filtering: the
        # subsets above are copies, so the raw table must not linger in the
        # worker's RSS while the filters run
        del ftf, massdiff
        gc.collect()

        out, catal_df, df_mods_unique_filter = _filter_pepxml_candidates(
            filtered_ftf, catal_df, df_mods_unique, modmass, mass_tolerance,
            fdr_threshold, default_hyperscore_threshold,
            default_expect_threshold, mod_thresholds, file)
        del filtered_ftf, df_mods_unique
        gc.collect()

        return out, error_message, catal_df, df_mods_unique_filter

    except Exception as e:
        error_message = f"Error processing file {file}: {e}"
        return None, error_message, None, None

    
def process_pepxml_files(cataloque, pepxml_dir, mass_tolerance=0.012, fdr_threshold=0.05, n_processes=1,
                         min_hits_for_fdr_calc=20, default_hyperscore_threshold=20.0, default_expect_threshold=0.05,
                         decoy_regex=r'DECOY_', temp_dir=None):
    if cataloque.empty:
        logger.warning("Input DataFrame is empty. Skipping pepXML processing.")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    
    spectra_map = {}
    modmass = cataloque['file_mass'].unique()
    peptide = cataloque['peptide'].unique()
    for spec in cataloque['spectrum'].unique():
        parts = spec.split(".")
        filename, scan = parts[0], parts[1]
        filepath = os.path.join(pepxml_dir[0],f"{filename}.pepXML")
        if not os.path.isfile(filepath):
            logger.warning(f"File {filepath} was not found.")
            continue
        spectra_map.setdefault(str(filepath), set()).add(int(scan))

    if len(pepxml_dir) == 1 and '.pepXML' not in pepxml_dir[0]:
        xml_files = glob.glob(os.path.join(pepxml_dir[0], '*.pepXML'))
    else:
        xml_files = pepxml_dir

    if not xml_files:
        logger.warning(f"No pepXML files found in directory: {pepxml_dir}")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    logger.info(f"Total {len(xml_files)} pepxml files found.")

    # On-disk candidate cache: pass 1 writes the pass-2 input subsets per
    # file, so each pepXML is XML-parsed exactly ONCE (the dominant cost of
    # this stage) and pass-2 workers only load small pickles. A stale cache
    # from a crashed previous run is wiped first.
    if temp_dir is None:
        temp_dir = tempfile.mkdtemp(prefix='pepxml_candidates_')
    else:
        shutil.rmtree(temp_dir, ignore_errors=True)
    os.makedirs(temp_dir, exist_ok=True)
    cand_paths = {file: os.path.join(temp_dir, f'cand_{i}.pkl')
                  for i, file in enumerate(xml_files)}

    # ---- Pass 1: pooled (score, is_decoy) vectors per modification bin ----
    # Only ~16 bytes per PSM are kept, so experiment-wide FDR estimation does
    # not require holding the huge pepXML tables in memory. Workers are
    # recycled every few files (max_tasks_per_child): a worker that parsed a
    # large XML otherwise keeps that heap high-water mark for the whole pass.
    logger.info("Pass 1/2: collecting pooled scores for experiment-wide FDR estimation...")
    pooled_lists = {}
    with _process_pool(n_processes, max_tasks=4,
                       initializer=_init_pepxml_worker,
                       initargs=(modmass, spectra_map, peptide,
                                 mass_tolerance, fdr_threshold,
                                 min_hits_for_fdr_calc,
                                 default_hyperscore_threshold,
                                 default_expect_threshold,
                                 None, decoy_regex)) as executor:
        futures = {
            executor.submit(_collect_mod_scores_entry,
                            (file, cand_paths[file])): file
            for file in xml_files
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="Collecting scores (pass 1)"):
            # pop the future: while it sits in the dict it pins its result
            file = futures.pop(future)
            try:
                _, per_mod, error = future.result()
            except Exception as e:
                logger.error(f"Score collection failed for file {file}: {e}")
                continue
            if error:
                logger.error(error)
                continue
            for mod, (s, d) in per_mod.items():
                pooled_lists.setdefault(mod, ([], []))
                pooled_lists[mod][0].append(s)
                pooled_lists[mod][1].append(d)
            del per_mod

    pooled_scores = {mod: (np.concatenate(sl), np.concatenate(dl))
                     for mod, (sl, dl) in pooled_lists.items()}
    del pooled_lists

    mod_thresholds = build_mod_thresholds(pooled_scores, fdr_threshold, min_hits_for_fdr_calc,
                                          default_hyperscore_threshold, default_expect_threshold)
    del pooled_scores
    _release_memory()  # drop the pooled-score heap before the second pool forks
    logger.info("Per-modification FDR decisions (pooled across all files):")
    for mod in sorted(mod_thresholds):
        info = mod_thresholds[mod]
        logger.info(f"  mass shift {mod:+.4f}: method={info['method']}, "
                    f"targets={info['n_targets']}, decoys={info['n_decoys']}, "
                    f"expect_threshold={info['expect_threshold']:.4g}")

    # ---- Pass 2: per-file filtering with the pooled thresholds ----
    # The shared structures (spectra_map, peptide list, thresholds) are passed
    # to the pool via the initializer — once per worker instead of once per
    # file. Workers read the pass-1 candidate pickles (NO second XML parse)
    # and fall back to the XML only when a file's pickle is missing (pass-1
    # read error). Accumulate per-file results in lists and concat ONCE at
    # the end: the previous concat-in-loop rewrote the growing table for
    # every file (O(n^2) memory traffic and a second full copy alive at all
    # times).
    n_proc = max(1, min(n_processes or 1, len(xml_files)))
    parts, catal_parts, unique_parts = [], [], []
    try:
        with _process_pool(n_proc, max_tasks=8,
                           initializer=_init_pepxml_worker,
                           initargs=(modmass, spectra_map, peptide,
                                     mass_tolerance, fdr_threshold,
                                     min_hits_for_fdr_calc,
                                     default_hyperscore_threshold,
                                     default_expect_threshold,
                                     mod_thresholds, decoy_regex,
                                     cand_paths)) as executor:
            futures = {executor.submit(_process_single_pepxml_entry, file): file
                       for file in xml_files}
            for future in tqdm(as_completed(futures), total=len(futures), desc="Processing pepXML files"):
                # pop the future so its (large) result is released right after use
                file = futures.pop(future)
                try:
                    df, error, catal_df, df_mods_unique = future.result()
                    if error:
                        logger.error(f"Error from child process for file {file}: {error}")
                    if df is not None and not df.empty:
                        parts.append(df)
                    if catal_df is not None and not catal_df.empty:
                        catal_parts.append(catal_df)
                    if df_mods_unique is not None and not df_mods_unique.empty:
                        unique_parts.append(df_mods_unique)
                except Exception as e:
                    logger.error(f"An unexpected error occurred for file {file}: {e}")
    finally:
        # the candidate cache is single-use: it must never outlive the stage
        shutil.rmtree(temp_dir, ignore_errors=True)

    if not parts:
        logger.warning("No matching records found after processing all files.")
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    df = pd.concat(parts, ignore_index=True)
    results_catal = (pd.concat(catal_parts, ignore_index=True)
                     if catal_parts else
                     pd.DataFrame(columns=['spectrum', 'retention_time_sec',
                                           'massdiff', 'protein']))
    results_unique_mods = (pd.concat(unique_parts, ignore_index=True)
                           if unique_parts else pd.DataFrame())
    del parts, catal_parts, unique_parts
    _release_memory()

    df['index spectrum'] = df['spectrum'].str.split('.').str[1].astype(int)
    df['file_name'] = df['spectrum'].str.split('.').str[0]

    # keep only columns the pepXML actually carried (retention_time_sec is
    # optional in the format)
    cat_cols = ['spectrum'] + [c for c in ['retention_time_sec', 'massdiff', 'protein']
                               if c in results_catal.columns]
    cataloque_pos = cataloque.merge(results_catal[cat_cols], how='inner', on='spectrum')

    return df, cataloque_pos, results_unique_mods

def spectra_merge(cataloque, all_psms_df, unimod, max_ref_psms_per_protein_file=25):
    
    psms_without_zero = all_psms_df[all_psms_df['file_mass'] != 0].copy()
    psms_zero = all_psms_df[all_psms_df['file_mass'] == 0].copy()
    del all_psms_df
    columns = ['Modification','id_prot','modified_peptide_x','position_in_protein',
               'peptide_x','peptide_y','spectrum_x','spectrum_y',
               'file_name','charge','sequence_y','index spectrum']
    unimod.rename(columns={
        'modifiction': 'mod_name',
        'mass_shift': 'file_mass'
    }, inplace=True)
    
    unimod['file_mass'] = unimod['file_mass'].astype('float32')
    psms_without_zero['file_mass'] = psms_without_zero['file_mass'].astype('float32')
    mod_map = dict(zip(unimod['file_mass'].values,
                       unimod['mod_name'].values))
    psms_without_zero['mod_name'] = psms_without_zero['file_mass'].map(mod_map)
    
    merged = cataloque.merge(psms_without_zero, 
                            on=["id_prot","mod_name"], 
                            how="inner"
                           )
    logger.debug("spectra_merge: catalogue merged with modified PSMs")
    mask = (merged["position_in_protein"] >= merged["peptide_start_y"]) & (merged["position_in_protein"] <= merged["peptide_end_y"])
    filtered = merged[mask]
    del merged
    del psms_without_zero
    psms_zero['charge'] = psms_zero['spectrum'].str.split('.').str[3].astype('int8')
    filtered['charge'] = filtered['spectrum_y'].str.split('.').str[3].astype('int8')
    filtered['index spectrum'] = filtered['index spectrum'].astype('int32')
    psms_zero = psms_zero.drop_duplicates(subset='spectrum')
    logger.debug("spectra_merge: position filtering done")

    # ---- reference PSMs for the protein-abundance correction ----
    # The reference is the UNMODIFIED PORTION of each modified protein: all
    # zero-shift PSMs of proteins carrying an analysed modification, EXCLUDING
    # peptides that span a modified site (those peptides scale with
    # (1 - occupancy) and would contaminate the protein estimate).
    # Restricting the reference to the unmodified "twins" of modified peptides
    # (the previous behaviour) makes the protein estimate a single-peptide one
    # and drops highly occupied sites; the all-peptides reference follows the
    # MSstatsPTM protein adjustment (Kohler et al., MCP 2023).
    # To bound memory/time, at most max_ref_psms_per_protein_file best-scoring
    # PSMs per (protein, raw file) are kept.
    ref = psms_zero[psms_zero['id_prot'].isin(filtered['id_prot'].unique())].copy()
    del psms_zero

    if not ref.empty:
        site_map = {p: np.sort(g['position_in_protein'].unique())
                    for p, g in filtered.groupby('id_prot')}
        ref = ref.reset_index(drop=True)
        grp_idx = ref.groupby('id_prot', sort=False).indices
        starts_all = ref['peptide_start'].to_numpy()
        ends_all = ref['peptide_end'].to_numpy()
        keep = np.ones(len(ref), dtype=bool)
        # a reference peptide is excluded iff start <= site <= end for some
        # analysed site of its protein (bisection on sorted site positions)
        for prot, idx in grp_idx.items():
            pos = site_map.get(prot)
            if pos is None or len(pos) == 0:
                continue
            st = starts_all[idx]
            en = ends_all[idx]
            j = np.searchsorted(pos, st)  # first site >= peptide start
            valid = j < len(pos)
            spans = np.zeros(len(idx), dtype=bool)
            spans[valid] = pos[j[valid]] <= en[valid]
            keep[idx[spans]] = False
        logger.debug(f"spectra_merge: excluded {int((~keep).sum())} site-spanning reference PSMs")
        ref = ref[keep]

    if max_ref_psms_per_protein_file and not ref.empty and 'expect' in ref.columns:
        ref = (ref.sort_values('expect')
                  .groupby(['id_prot', 'file_name'], sort=False, group_keys=False)
                  .head(max_ref_psms_per_protein_file))

    # protein-level reference rows: site-level fields get neutral values
    # (position 0 never matches a real 1-based site downstream)
    psms_zero_filtered = pd.DataFrame({
        'Modification': 'reference',
        'id_prot': ref['id_prot'],
        'modified_peptide_x': ref['peptide'],
        'position_in_protein': np.int32(0),
        'peptide_x': ref['peptide'],
        'peptide_y': ref['peptide'],
        'spectrum_x': ref['spectrum'],
        'spectrum_y': ref['spectrum'],
        'file_name': ref['file_name'],
        'charge': ref['charge'],
        'sequence_y': ref['sequence'] if 'sequence' in ref.columns else ref['peptide'],
        'index spectrum': ref['index spectrum'],
    })
    logger.debug("spectra_merge: reference (zero-shift) PSMs collected")

    psms_zero_filtered['charge'] = psms_zero_filtered['charge'].astype('int8')
    psms_zero_filtered['index spectrum'] = psms_zero_filtered['index spectrum'].astype('int32')
    psms_zero_filtered['position_in_protein'] = psms_zero_filtered['position_in_protein'].astype('int32')
    psms_zero_filtered['id_prot'] = psms_zero_filtered['id_prot'].astype('category')
    psms_zero_filtered['Modification'] = psms_zero_filtered['Modification'].astype('category')

    return filtered, psms_zero_filtered[columns].drop_duplicates()


def map_mod_position(peptide1: str, mod_position1: int, peptide2: str) -> int:
    
    mod_position2 = 0
    if mod_position1 == -1:
        mod_position2 = -1
    elif mod_position1 == 0:
        mod_position2 = 0
    else:
        aln1, aln2, *_ = pairwise2.align.globalxx(peptide1, peptide2)[0]

        pos_in_aln1 = 0
        aa_counter = 0
        for i, aa in enumerate(aln1):
            if aa != "-":
                aa_counter += 1
            if aa_counter == mod_position1:
                pos_in_aln1 = i
                break

        aa_counter2 = 0
        for i, aa in enumerate(aln2):
            if aa != "-":
                aa_counter2 += 1
            if i == pos_in_aln1:
                mod_position2 = aa_counter2
                break
    return mod_position2


def prediction_rt(pepxml_psms: pd.DataFrame) -> pd.DataFrame:
    if pepxml_psms.empty:
        logger.warning("Input DataFrame is empty. Skipping RT prediction.")
        return None

    # Select the data used for calibration and prediction
    pepxml_psms.rename(columns={'file_mass_y':'file_mass'}, inplace=True)
    calibration_set = pepxml_psms[
        (pepxml_psms['file_mass'] != 0) & 
        (pepxml_psms['spectrum_x'] == pepxml_psms['spectrum_y'])
    ][['peptide_x', 'for_prediction', 'retention_time_sec_x']]

    if len(calibration_set) < 50:
        logger.warning("Not enough PSMs for calibration. Skipping RT prediction.")
        return None

    df_for_calib = pd.DataFrame({
        'seq': calibration_set['peptide_x'],
        'modifications': calibration_set['for_prediction'],
        'tr': calibration_set['retention_time_sec_x']
    }).drop_duplicates()

    logger.info(f'Create a dataframe for calibration {len(df_for_calib)}')

    dlc = DeepLC(verbose=False, pygam_calibration=False)
    dlc.calibrate_preds(seq_df=df_for_calib)
    logger.info('The model is calibrated.')
    
    predict_set = pepxml_psms[(pepxml_psms['file_mass'] != 0) & (pepxml_psms['spectrum_x']!=pepxml_psms['spectrum_y'])]
    
    predict_set['predicted_RT'] = dlc.make_preds(seq_df=pd.DataFrame({
        'seq': predict_set['peptide_y'],
        'modifications': predict_set['for_prediction']
    }))
    
    rt_diff_df = predict_set[['for_prediction', 'retention_time_sec_y', 'predicted_RT','file_mass']].copy()
    rt_diff_df['rt_diff'] = rt_diff_df['predicted_RT'] - rt_diff_df['retention_time_sec_y']
    
    calibration_params = {}
    
    # Calibrate and filter each modification separately
    mod_types = rt_diff_df['file_mass'].unique()
    for mod in mod_types:
        mod_df = rt_diff_df[rt_diff_df['file_mass'] == mod]
        rt_diff_tmp = mod_df['rt_diff'].dropna().values
        try:
            XRT_shift, XRT_sigma, _ = _calibrate_single_mod_rt_gaus(rt_diff_tmp)
            calibration_params[mod] = {'shift': XRT_shift, 'sigma': XRT_sigma}
        except Exception as e:
            logger.error(f"Error during RT calibration for modification '{mod}': {e}. Skipping specific calibration.")
            continue
    
    outlier_indices = []
    
    for mod, params in calibration_params.items():
        mod_df = rt_diff_df[rt_diff_df['file_mass'] == mod].copy()
        rt_diff_col = mod_df['rt_diff']
        outliers = rt_diff_col[abs(rt_diff_col - params['shift']) >= 3 * params['sigma']].index
        outlier_indices.extend(outliers.tolist())
        logger.info(f"Modification '{mod}': Found {len(outliers)} outliers.")

    if outlier_indices:
        pepxml_psms_filtered = pepxml_psms.drop(index=outlier_indices).reset_index(drop=True)
        logger.info(f"Total number of filtered PSMs: {len(outlier_indices)}. Retained {len(pepxml_psms_filtered)} PSMs.")
        return pepxml_psms_filtered
    else:
        logger.info("No outliers found or not enough data to calibrate. Returning original DataFrame.")
        return pepxml_psms


def _calibrate_single_mod_rt_gaus(rt_diff_tmp):
    RT_left = -min(rt_diff_tmp)
    RT_right = max(rt_diff_tmp)
    try:
        start_width = (scipy_stats.scoreatpercentile(rt_diff_tmp, 95) - scipy_stats.scoreatpercentile(rt_diff_tmp, 5)) / 100
        XRT_shift, XRT_sigma, covvalue = calibrate_RT_gaus(start_width, RT_left, RT_right, rt_diff_tmp)
    except:
        start_width = (scipy_stats.scoreatpercentile(rt_diff_tmp, 95) - scipy_stats.scoreatpercentile(rt_diff_tmp, 5)) / 50
        XRT_shift, XRT_sigma, covvalue = calibrate_RT_gaus(start_width, RT_left, RT_right, rt_diff_tmp)
    if np.isinf(covvalue):
        XRT_shift, XRT_sigma, covvalue = calibrate_RT_gaus(0.1, RT_left, RT_right, rt_diff_tmp)
    if np.isinf(covvalue):
        XRT_shift, XRT_sigma, covvalue = calibrate_RT_gaus(1.0, RT_left, RT_right, rt_diff_tmp)
    return XRT_shift, XRT_sigma, covvalue

def noisygaus(x, a, x0, sigma, b):
    return a * np.exp(-(x - x0) ** 2 / (2 * sigma ** 2)) + b

def calibrate_RT_gaus(bwidth, mass_left, mass_right, true_md):

    bbins = np.arange(-mass_left, mass_right, bwidth)
    H1, b1 = np.histogram(true_md, bins=bbins)
    b1 = b1 + bwidth
    b1 = b1[:-1]


    popt, pcov = curve_fit(noisygaus, b1, H1, p0=[1, np.median(true_md), bwidth * 5, 1])
    mass_shift, mass_sigma = popt[1], abs(popt[2])
    return mass_shift, mass_sigma, pcov[0][0]


_TMT_KEYS = ['126', '127N', '127C', '128N', '128C',
             '129N', '129C', '130N', '130C', '131', '131N', '131C']


def _tmt_windows(type_tmt: str):
    """(lower, upper, tag) reporter-ion windows — the exact bounds of
    The 131 region is plex-dependent ('131' for TMT10plex,
    '131N'/'131C' for TMT11plex, no window for the other plexes). All
    windows lie strictly inside (126, 132), so the outer mass gate of the
    loop version is subsumed by the windows themselves."""
    wins = [(126.125226, 126.130226, '126'),
            (127.122261, 127.127261, '127N'),
            (127.128581, 127.133581, '127C'),
            (128.125616, 128.130616, '128N'),
            (128.131936, 128.136936, '128C'),
            (129.128971, 129.133971, '129N'),
            (129.13529, 129.14029, '129C'),
            (130.132325, 130.137325, '130N'),
            (130.138645, 130.143645, '130C')]
    if type_tmt == 'TMT10plex':
        wins.append((131.13568, 131.14068, '131'))
    elif type_tmt == 'TMT11plex':
        wins.append((131.13568, 131.14068, '131N'))
        wins.append((131.141999, 131.146999, '131C'))
    return wins


def _numeric_array(arr) -> np.ndarray:
    """numpy array from a per-spectrum peak list, KEEPING the native float
    dtype (np.round on float32 rounds like Python's round() on np.float32 —
    casting to float64 first could flip a window-boundary decision in the
    last ulp). Object arrays with stray None values are coerced to NaN: they
    never match a window, exactly like the 'mz is None: continue' guard of
    the loop version."""
    a = np.asarray(arr)
    if a.dtype == object:
        a = np.array([np.nan if v is None else v for v in a], dtype=float)
    return a


def annotate_tmt_chunk(chunk: pd.DataFrame, type_tmt: str, output_temp_file: str, r: int = 4) -> str:
    """Vectorized reporter-ion extraction for one chunk.

    The old implementation iterated rows via iterrows() and EVERY peak of
    every spectrum in pure Python, with a scalar chunk.loc[i, col] = value
    assignment per reporter hit — the three slowest pandas patterns at once.
    Here the per-peak work is a single numpy round + boolean mask +
    searchsorted into the precomputed window bounds (np.round is
    half-to-even, exactly like the round() of the loop version, and the
    window bounds are shared by all rows), and the result columns
    are assembled once per chunk instead of cell by cell. Multiple peaks
    hitting the same window keep the LAST intensity, as before.

    Only the index plus the 12 intensity_* columns are written to the
    pickle: the heavy 'm/z'/'intensity' array columns stay in the parent and
    are re-attached by tags_annotation via an index join, so the largest
    data of the pipeline no longer round-trips through per-chunk pickles.
    """
    windows = _tmt_windows(type_tmt)
    lo = np.array([w[0] for w in windows])
    hi = np.array([w[1] for w in windows])
    tags = [w[2] for w in windows]

    cols = {k: np.full(len(chunk), np.nan) for k in _TMT_KEYS}
    for row_pos, (mzs, intensities) in enumerate(
            zip(chunk['m/z'].to_numpy(), chunk['intensity'].to_numpy())):
        if mzs is None or intensities is None:
            continue
        try:
            masses = np.round(_numeric_array(mzs), r)
            vals = _numeric_array(intensities)
            in_range = (masses > 126) & (masses < 132)
            if not in_range.any():
                continue
            mi = np.flatnonzero(in_range)
            slot = np.searchsorted(lo, masses[mi], side='right') - 1
            ok = slot >= 0
            if not ok.any():
                continue
            mi_ok, slot_ok = mi[ok], slot[ok]
            inside = masses[mi_ok] <= hi[slot_ok]
            for j, w in zip(mi_ok[inside], slot_ok[inside]):
                cols[tags[w]][row_pos] = vals[j]  # last write wins, as before
        except Exception as e:
            logger.error(f"Error processing row at position {row_pos}: {e}")
            continue

    res = pd.DataFrame({f'intensity_{k}': cols[k] for k in _TMT_KEYS},
                       index=chunk.index)
    res.to_pickle(output_temp_file)
    return output_temp_file


def tags_annotation(cataloque: pd.DataFrame, type_tmt: str, output, n_proc: int = None) -> pd.DataFrame:
    if cataloque.empty:
        logger.warning("Input DataFrame is empty. Skipping TMT annotation.")
        return cataloque

    temp_dir = os.path.join(output, 'temp_tmt_results')
    os.makedirs(temp_dir, exist_ok=True)

    # The index join at the end needs unique labels (the caller's table has
    # been boolean-filtered, so gaps are fine — duplicates are not).
    if not cataloque.index.is_unique:
        cataloque = cataloque.reset_index(drop=True)

    n_workers = max(1, n_proc or cpu_count())
    chunk_size = max(1, -(-len(cataloque) // n_workers))   # ceil
    n_chunks = -(-len(cataloque) // chunk_size)

    # Chunks are sliced lazily at submission time and the in-flight window is
    # bounded: the previous implementation materialized .copy() of EVERY chunk
    # up front (a full second copy of the catalogue) and then kept all of them
    # alive as pending work-item arguments until the last task started.
    # Only the two columns the workers actually read are submitted — the rest
    # of the (wide) table never crosses the process boundary.
    def _calls():
        for i in range(n_chunks):
            chunk = cataloque[['m/z', 'intensity']].iloc[
                i * chunk_size:(i + 1) * chunk_size]
            temp_file_path = os.path.join(temp_dir, f"chunk_{i}.pkl")
            yield i, annotate_tmt_chunk, (chunk, type_tmt, temp_file_path)

    results_files = []
    with _process_pool(n_workers, max_tasks=8) as executor:
        with tqdm(total=n_chunks, desc="TMT annotation chunks") as pbar:
            for i, future in _bounded_completed(executor, _calls(),
                                                max_inflight=2 * n_workers):
                try:
                    temp_file_path = future.result()
                    if temp_file_path:
                        results_files.append(temp_file_path)
                except Exception as e:
                    logger.error(f"An error occurred in a worker process: {e}")
                pbar.update(1)

    # Combine results from the temporary files
    if not results_files:
        logger.warning("No results were generated.")
        return pd.DataFrame()

    logger.info("Combining results from temporary files...")
    chunks = []
    for file in results_files:
        try:
            chunks.append(pd.read_pickle(file))
        except Exception as e:
            logger.error(f"Error reading temporary file {file}: {e}")
        finally:
            try:
                os.remove(file)  # remove the temporary file
            except OSError:
                pass
    # The chunk pickles carry only the index plus the 12 light intensity_*
    # columns: the heavy 'm/z'/'intensity' arrays are NOT read back from
    # disk but re-attached from the in-memory table via the index join.
    # keep_indexed concat (NOT ignore_index) so the join can align rows.
    annot = pd.concat(chunks) if chunks else pd.DataFrame()
    del chunks
    all_results_df = cataloque.join(annot).reset_index(drop=True)
    del annot
    _release_memory()

    # Remove the temporary directory if it is empty
    if os.path.exists(temp_dir) and not os.listdir(temp_dir):
        os.rmdir(temp_dir)

    logger.info('TMT annotation completed.')
    return all_results_df


def samples_annotation(full_df: pd.DataFrame, group_df_link: str) -> pd.DataFrame:
    if full_df.empty:
        logger.warning("Input DataFrame is empty. Skipping samples annotation.")
        return full_df
        
    try:
        # Try the default separator (',') first
        group_df = pd.read_csv(group_df_link)
    except Exception:
        # Fall back to the ';' separator
        try:
            group_df = pd.read_csv(group_df_link, sep=';')
        except Exception as e:
            logger.error(f"Error reading grouping file {group_df_link}: {e}")
            return full_df.copy()
        
    # Dynamic set of experimental-group columns: TMT_group1, TMT_group2, ...
    # (works for 2, 3 or more groups; column names are kept unchanged).
    group_cols = sorted(
        [c for c in group_df.columns if re.fullmatch(r"TMT_group\d+", str(c))],
        key=lambda c: int(re.search(r"\d+", str(c)).group())
    )
    if not group_cols:
        logger.error(f"Grouping file {group_df_link} has no TMT_groupN columns.")
        return full_df.copy()
    parse_cols = group_cols + (["mix_channels"] if "mix_channels" in group_df.columns else [])

    # Drop stale annotation columns carried over from a previous run (e.g.
    # a cached annotated_df.pickle written when the grouping file had other
    # groups). Otherwise the merge below renames them to TMT_group1_x/_y,
    # the fresh annotation is lost and every later lookup of the plain
    # column names fails with KeyError.
    stale = [c for c in full_df.columns
             if re.fullmatch(r"TMT_group\d+", str(c)) or str(c) == "mix_channels"]
    if stale:
        logger.info(f"Replacing stale sample-annotation columns from a "
                    f"previous run: {stale}")
        full_df = full_df.drop(columns=stale)

    full_df = full_df.drop_duplicates(subset=['id_prot','position_in_protein','modified_peptide_x','Modification','spectrum_y'])
    full_df['batch'] = full_df['file_name'].str.split('_').str[1].str[1:]
    full_df['batch'] = full_df['batch'].astype('int')
    group_df['batch'] = group_df['batch'].astype('int')
    full_df_group = full_df.merge(group_df, how='left', on=['file_name','batch'])

    missing_cols = [c for c in group_cols if c not in full_df_group.columns]
    if missing_cols:
        logger.error(f"Sample annotation failed: columns {missing_cols} are "
                     f"missing after merging the grouping file.")
        return full_df.copy()

    missing_annotations_count = len(set(full_df_group['file_name'][full_df_group[group_cols[0]].isna()]))
    if missing_annotations_count > 0:
        logger.warning(f"There are no annotations for {missing_annotations_count} files.")

    full_df_group = full_df_group[full_df_group[group_cols[0]].notna()].copy()

    for c in parse_cols:
        full_df_group[c] = full_df_group[c].apply(
            lambda x: re.split(r'\s*,\s*', re.sub(r"[\'\[\]]", "", str(x))))

    logger.info(f"Samples annotation completed ({len(group_cols)} experimental groups).")

    return full_df_group


def _unique_preserve_order(items: Sequence[str]) -> List[str]:
    seen = set()
    out = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _parse_channel_cell(x) -> List[str]:
    """Parse list-like annotation cells ("['126','127']", "126,127", [126, 127])."""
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
        parts = [p.strip().strip("'").strip('"') for p in s.split(",")]
        return [p for p in parts if p]
    return [str(x).strip()]


# Canonical reporter-ion order of the TMT plexes. Sage numbers its
# tmt_1..tmt_N intensity columns in exactly this order, so a reporter mass
# label from the grouping file ('126', '127N', ...) can be translated to the
# ordinal when the intensity columns are Sage-style ordinals.
_TMT_PLEX_ORDERS = {
    2:  ['126', '127'],
    6:  ['126', '127', '128', '129', '130', '131'],
    10: ['126', '127N', '127C', '128N', '128C', '129N', '129C', '130N', '130C',
         '131'],
    11: ['126', '127N', '127C', '128N', '128C', '129N', '129C', '130N', '130C',
         '131N', '131C'],
    16: ['126', '127N', '127C', '128N', '128C', '129N', '129C', '130N', '130C',
         '131N', '131C', '132N', '132C', '133N', '133C', '134N'],
    18: ['126', '127N', '127C', '128N', '128C', '129N', '129C', '130N', '130C',
         '131N', '131C', '132N', '132C', '133N', '133C', '134N', '134C', '135N'],
}


def normalize_tmt_token(token) -> str:
    """Canonical form of a channel token from the grouping file: quotes,
    whitespace, a '.0' float tail and a 'TMT' prefix are stripped, the
    N/C suffix is uppercased ('127n' -> '127N')."""
    t = str(token).strip().strip("'\"")
    t = re.sub(r'\.0$', '', t)
    t = re.sub(r'(?i)^tmt[\s_\-]*', '', t)
    return t.upper()


def tmt_label_ordinal_map(channel_tokens: Sequence[str]) -> Optional[dict]:
    """If the channel tokens are Sage-style ordinals '1'..'N', return
    {reporter mass label: ordinal} for the canonical plex order; else None.

    The sorted-integers check disambiguates all-digit label sets (a TMT6plex
    MSFragger run has channels literally named '126'..'131', which must NOT
    be treated as ordinals).
    """
    toks = [str(t).strip() for t in channel_tokens]
    if not toks or not all(re.fullmatch(r'\d+', t) for t in toks):
        return None
    n = len(set(toks))
    order = _TMT_PLEX_ORDERS.get(n)
    if order is None or sorted(int(t) for t in set(toks)) != list(range(1, n + 1)):
        return None
    return {lbl: str(i + 1) for i, lbl in enumerate(order)}


def _hashable_cell(v):
    """Convert an unhashable cell value into a hashable equivalent."""
    if isinstance(v, (list, tuple, set, frozenset)):
        return tuple(_hashable_cell(x) for x in v)
    if isinstance(v, np.ndarray):
        return tuple(_hashable_cell(x) for x in v.tolist())
    if isinstance(v, dict):
        return tuple(sorted((k, _hashable_cell(x)) for k, x in v.items()))
    try:
        hash(v)
    except TypeError:
        return repr(v)
    return v


def drop_duplicates_list_safe(df: pd.DataFrame) -> pd.DataFrame:
    """Full-frame drop_duplicates that tolerates unhashable cells.

    The sample-annotation columns (TMT_group*, mix_channels) are stored as
    Python lists; the pandas hashtable cannot hash them, so a plain
    drop_duplicates() raises "TypeError: unhashable type: 'list'". The same
    applies to numpy arrays, sets and dicts — all are converted to hashable
    tuples for the duplicate key; the returned frame keeps the original
    values.
    """
    if df.empty:
        return df
    try:
        return df.drop_duplicates()
    except TypeError:
        pass
    obj_cols = [c for c in df.columns if df[c].dtype == object]
    if not obj_cols:
        raise  # no object columns — the TypeError came from somewhere else
    key = df.copy()
    key[obj_cols] = key[obj_cols].apply(lambda col: col.map(_hashable_cell))
    return df.loc[~key.duplicated()]


def _raw_intensity_columns(df: pd.DataFrame, intensity_prefix: str, norm_suffix: str) -> List[str]:
    cols = []
    for c in df.columns:
        c = str(c)
        if not c.startswith(intensity_prefix):
            continue
        if c.endswith(norm_suffix) or c.endswith("_var") or c.endswith("_prec"):
            continue
        cols.append(c)
    return cols


def _map_to_raw_intensity(tokens: Sequence[str], intensity_cols: Sequence[str], intensity_prefix: str) -> List[str]:
    available = set(intensity_cols)
    # Sage tmt.tsv channels are tmt_1..tmt_N (ordinals): reporter mass labels
    # from the grouping file ('126', '127N', ...) are translated via the
    # canonical plex order. Direct name matches always win, so an MSFragger
    # run (intensity_126, ...) is unaffected.
    label_to_ord = tmt_label_ordinal_map(
        [str(c)[len(intensity_prefix):] for c in intensity_cols
         if str(c).startswith(intensity_prefix)])
    mapped = []
    for tok in tokens:
        s = normalize_tmt_token(tok)
        if not s:
            continue
        candidates = [s, f"{intensity_prefix}{s}"]
        if label_to_ord and s in label_to_ord:
            candidates.append(f"{intensity_prefix}{label_to_ord[s]}")
        for cand in candidates:
            if cand in available:
                mapped.append(cand)
                break
    return _unique_preserve_order(mapped)


def _batch_series(df: pd.DataFrame, batch_col: Optional[str] = None) -> pd.Series:
    if batch_col is not None and batch_col in df.columns:
        return df[batch_col]
    if "batch" in df.columns:
        return df["batch"]
    if "file_name" in df.columns:
        return df["file_name"]
    return pd.Series(["__all__"] * len(df), index=df.index)


def tmt_normalization(df: pd.DataFrame,
                      intensity_prefix: str = "intensity_",
                      min_fraction_valid: float = 0.5,
                      gis_column: str = "mix_channels",
                      normalize_target: Literal["auto", "median", "gis"] = "auto",
                      type_experiment: str = "whole proteome",
                      return_suffix: str = "_norm") -> pd.DataFrame:
    """
    Log2-transform and normalize TMT reporter intensities.

    Normalization modes (normalize_target):
      - 'gis': per-PSM ratio to the plex's global-internal-standard (bridge)
        channel, followed by median centering of the ratios per channel within
        each plex. The ratio corrects per-spectrum ion-yield differences;
        centering removes constant channel-loading and labeling offsets.
      - 'median': within-plex robust median centering + cross-batch median
        alignment (whole-proteome default; assumes most features unchanged).
      - 'auto': 'gis' for phospho enrichment when bridge channels are
        annotated (mix_channels), otherwise 'median'.

    Returns a copy of df with added `<intensity_*><return_suffix>` columns.
    Original intensity columns are left untouched. Rows failing
    min_fraction_valid receive NaN in normalized columns; the table shape is
    never changed.
    """
    out = df.copy()
    intensity_cols = _raw_intensity_columns(out, intensity_prefix, return_suffix)
    norm_cols = [f"{c}{return_suffix}" for c in intensity_cols]
    for c in norm_cols:
        out[c] = np.nan

    if out.empty:
        logger.warning("Input DataFrame is empty. Skipping TMT normalization.")
        return out
    if not intensity_cols:
        logger.warning("No raw intensity columns found. Skipping TMT normalization.")
        return out

    # Zeros are missing reporter signals in TMT, not measured values.
    X = out[intensity_cols].apply(pd.to_numeric, errors="coerce").replace(0, np.nan)
    min_valid = max(1, int(np.ceil(len(intensity_cols) * float(min_fraction_valid))))
    valid_mask = X.notna().sum(axis=1) >= min_valid
    work_idx = out.index[valid_mask]
    if len(work_idx) == 0:
        logger.warning("All PSMs filtered by min_fraction_valid; normalized columns left as NaN.")
        return out

    with np.errstate(divide="ignore", invalid="ignore"):
        X_log = np.log2(X.loc[work_idx, intensity_cols])

    batches = _batch_series(out.loc[work_idx])
    batch_levels = list(pd.unique(batches))

    # GIS channels per batch, using the first non-empty annotation in the batch.
    batch_gis = {}
    gis_unmapped_tokens = set()
    if gis_column in out.columns:
        for b in batch_levels:
            idx = batches[batches == b].index
            cols = []
            for cell in out.loc[idx, gis_column].dropna():
                tokens = _parse_channel_cell(cell)
                cols = _map_to_raw_intensity(tokens, intensity_cols, intensity_prefix)
                if cols:
                    break
                gis_unmapped_tokens.update(normalize_tmt_token(t) for t in tokens)
            batch_gis[b] = cols
    has_gis = any(len(v) > 0 for v in batch_gis.values())
    if has_gis:
        logger.info(f"GIS channels per batch: "
                    f"{ {b: v for b, v in batch_gis.items()} }")

    phospho = str(type_experiment).strip().lower() == "phospho enrichment"
    requested = str(normalize_target or "auto").strip().lower()
    if requested not in {"auto", "median", "gis"}:
        logger.warning(f"Unknown normalize_target={normalize_target!r}; using 'auto'.")
        requested = "auto"

    if requested == "auto":
        mode = "gis" if (phospho and has_gis) else "median"
    elif requested == "gis":
        mode = "gis" if has_gis else "median"
        if not has_gis:
            logger.warning("normalize_target='gis' requested but no GIS channels were found; falling back to median.")
    else:
        mode = "median"

    n_gis_batches = sum(1 for v in batch_gis.values() if len(v) > 0)
    if mode == "gis" and n_gis_batches < 2:
        logger.warning("GIS normalization needs GIS channels in at least two batches; falling back to median.")
        mode = "median"

    if not has_gis:
        if gis_column not in out.columns:
            logger.warning(f"GIS batch alignment is enabled, but the "
                           f"'{gis_column}' column is missing from the data — check the grouping file "
                           f"(the column must be named exactly '{gis_column}').")
        else:
            logger.warning(f"GIS normalization is enabled but no channel from '{gis_column}' could be "
                           f"mapped to the intensity columns {intensity_cols[:4]}{'...' if len(intensity_cols) > 4 else ''}; "
                           f"annotation tokens seen: {sorted(gis_unmapped_tokens) or 'none'}. "
                           f"Channel tokens must match the reporter intensity columns: mass labels "
                           f"('126', '127N', ...) for MSFragger, ordinals ('1'..'{len(intensity_cols)}') "
                           f"or mass labels for Sage (tmt_1..tmt_{len(intensity_cols)}).")
    elif mode == "gis":
        no_gis_batches = [b for b in batch_levels if not batch_gis.get(b)]
        if no_gis_batches:
            logger.warning(f"Batches {no_gis_batches} have no usable GIS channels and will NOT be "
                           f"cross-batch aligned; add '{gis_column}' for them or use norm_target=median.")

    if phospho and mode == "median":
        logger.warning(
            "Phospho-enrichment data without usable GIS are median-normalized. "
            "This assumes most phosphosites are unchanged across channels and can "
            "remove real global phosphorylation differences. Prefer a global "
            "internal standard (mix_channels) for enrichment designs."
        )

    if mode == "median":
        # Within-plex channel centering: correct unequal loading/labeling while
        # keeping batch-specific scale separate before cross-batch alignment.
        for b in batch_levels:
            idx = batches[batches == b].index
            ch_med = X_log.loc[idx, intensity_cols].median(axis=0, skipna=True)
            if ch_med.notna().sum() == 0:
                continue
            center = float(np.nanmedian(ch_med.to_numpy(dtype=float)))
            X_log.loc[idx, intensity_cols] = X_log.loc[idx, intensity_cols].subtract(ch_med, axis=1).add(center)

        # Cross-batch alignment: prefer GIS scalar if available, otherwise the
        # all-channel median of the already within-batch-centered values.
        shifts = {}
        for b in batch_levels:
            idx = batches[batches == b].index
            gis_cols = batch_gis.get(b, [])
            source_cols = gis_cols if gis_cols else intensity_cols
            vals = X_log.loc[idx, source_cols].to_numpy(dtype=float)
            shift = np.nanmedian(vals)
            if np.isfinite(shift):
                shifts[b] = float(shift)
        if len(shifts) > 1:
            global_shift = float(np.nanmedian(list(shifts.values())))
            for b, shift in shifts.items():
                idx = batches[batches == b].index
                X_log.loc[idx, intensity_cols] = X_log.loc[idx, intensity_cols].subtract(shift - global_shift, axis=0)

    elif mode == "gis":
        # Enrichment design with a global internal standard (bridge/pool
        # channel) in every plex: express each PSM as the log2-ratio to its
        # OWN plex's bridge signal, i.e. subtract the per-PSM bridge value
        # (the mean of the bridge channels when several are annotated).
        #
        # This is the standard bridge normalization for TMT enrichment
        # workflows: the ratio corrects per-spectrum ion-yield differences
        # within the plex AND aligns plexes with each other, because the
        # bridge channel contains the same pooled sample in every plex.
        # Unlike median centering it makes NO "most sites unchanged"
        # assumption, so real global phosphorylation shifts between
        # conditions are preserved.
        n_ref_fallback = 0
        for b in batch_levels:
            gis_cols = batch_gis.get(b, [])
            if not gis_cols:
                continue
            idx = batches[batches == b].index
            ref = X_log.loc[idx, gis_cols].mean(axis=1, skipna=True)
            if ref.isna().any():
                # Rows without a measured bridge signal cannot be ratio-
                # normalized; borrow the batch-median bridge level for the
                # NORMALIZATION factor only (quantification is untouched).
                batch_ref = float(np.nanmedian(ref.to_numpy(dtype=float)))
                if np.isfinite(batch_ref):
                    n_ref_fallback += int(ref.isna().sum())
                    ref = ref.fillna(batch_ref)
                else:
                    logger.warning(f"Batch {b}: no measurable GIS signal at all; "
                                   f"its channels are left in raw log2 scale.")
                    continue
            X_log.loc[idx, intensity_cols] = \
                X_log.loc[idx, intensity_cols].sub(ref, axis=0)
            # Remove constant per-channel offsets left over by the bridge ratio.
            ch_med = X_log.loc[idx, intensity_cols].median(axis=0, skipna=True)
            center = float(np.nanmedian(ch_med.to_numpy(dtype=float)))
            if np.isfinite(center):
                X_log.loc[idx, intensity_cols] = \
                    X_log.loc[idx, intensity_cols].subtract(ch_med, axis=1).add(center)
        if n_ref_fallback:
            logger.info(f"GIS normalization: {n_ref_fallback} PSMs had no bridge "
                        f"signal and were normalized with the batch-median bridge level.")

    out.loc[work_idx, norm_cols] = X_log[intensity_cols].to_numpy(dtype=float)
    return out



def fasta_concat(df,fasta_file):
    if df.empty:
        logger.warning("Input DataFrame is empty. Skipping FASTA concat.")
        return df
        
    pr=[]
    se=[]
    df['id_prot']=df['protein'].apply(lambda x: str(x).split('|')[1])
    try:
        with fasta.read(fasta_file) as db:
            for descr, seq in db:
                if ('DECOY_' not in descr) and (('rev_' not in descr)):
                    pr.append(descr)
                    se.append(seq)
    except FileNotFoundError:
        logger.error(f"FASTA file not found at {fasta_file}. Skipping FASTA concat.")
        return df

    fasta_df=pd.DataFrame()
    fasta_df['protein']=pr
    fasta_df['sequence']=se
    fasta_df['id_prot']=fasta_df['protein'].apply(lambda x: x.split('|')[1])
    
    df=pd.merge(df,fasta_df,on='id_prot',how='left')
    
    if 'sequence' in df.columns and 'peptide' in df.columns:
        df['peptide_start'] = df.apply(
            lambda row: (row['sequence'].find(row['peptide']) + 1) if pd.notna(row['sequence']) and pd.notna(row['peptide']) else pd.NA,
            axis=1
        )
        df['peptide_end'] = df['peptide_start'] + df['peptide'].apply(lambda x: len(x)) - 1
        if 'position_mod' in df.columns:
            # position_mod exists only in catalogue-like tables (created by
            # cataloque_create); the PSM-level pepXML table legitimately has
            # no such column — its site positions come from the catalogue
            # side of spectra_merge.
            try:
                df['position_in_protein'] = df.apply(
                    lambda row: (
                        0 if str(row.get('Modification', '')) == 'reference'
                        else row['peptide_start'] if pd.notna(row['peptide_start']) and row.get('position_mod') == 0
                        else row['peptide_end'] if pd.notna(row['peptide_end']) and row.get('position_mod') == -1
                        else (row.get('position_mod') + row['peptide_start'] - 1)
                             if pd.notna(row.get('position_mod')) and pd.notna(row['peptide_start'])
                        else pd.NA
                    ),
                    axis=1
                )

            except Exception as e:
                logger.warning(f"Positions weren't calculated: {e}")
        elif 'Modification' in df.columns or 'mod_name' in df.columns:
            # a catalogue-like table WITHOUT position_mod (e.g. a stale
            # cached cataloque.csv): positions genuinely cannot be computed.
            logger.warning("Positions weren't calculated: the table has no "
                           "'position_mod' column.")
        else:
            logger.debug("No 'position_mod' column (PSM-level pepXML table) "
                         "— position_in_protein is not computed here; site "
                         "positions are taken from the catalogue in "
                         "spectra_merge.")
    try:
        df.drop(columns=['protein_x', 'protein_descr','Unnamed: 0'], errors='ignore', inplace=True)
        if 'protein_y' in df.columns:
            df.rename(columns={'protein_y':'protein'}, inplace=True)
    except Exception as e:
        logger.warning(f"Columns weren't deleted or renamed: {e}")
    return df


def load_catalogue_sites(cataloque_csv_path: str,
                         exclude_modifications: Sequence[str] = (),
                         modification_aliases: str = '',
                         fasta_file: str = None) -> pd.DataFrame:
    """Load the identification catalogue (cataloque.csv) as a unique-site table.

    The catalogue is the complete identification set (all modified peptides
    found by AA_stat and confirmed in pepXML); downstream tables
    (psm_filtered.pickle, annotated_df.pickle, normalization_df.pickle) are
    progressively filtered subsets of it. Summaries and database annotation
    are therefore based on the catalogue so that NO identified modification
    is silently dropped from the analysis.

    `exclude_modifications` (plain substring match) and
    `modification_aliases` (comma-separated "regex=replacement" pairs) are
    applied exactly as in the statistics input, so the catalogue and the
    quantified table share the same modification vocabulary. Excluded
    modifications are NOT dropped here: their sites are kept with the flag
    excluded=True so they still reach the database annotation (a site
    confirmed by an exact database match is reinstated into the statistics
    by main.py). `fasta_file` (optional) provides the protein sequences
    used to linkage-type glycan labels that carry no residue suffix ('Hex'
    at an N position -> N-Glycosylation), exactly as in the statistics
    input.

    Returns one row per unique (Modification, id_prot, position_in_protein)
    site with non-reference modifications only — site identity is the
    modification TYPE at a protein position, everything else is
    observational detail. 'Modification' is the TYPE-level label and
    'mod_AA' the labelled amino acid (NaN when the raw label had no '@AA'
    suffix); 'modified_peptide_x'/'mod_AA' carry a representative
    observation, while 'observed_peptides' preserves ALL peptides of the site
    for peptide-aware position rescue. Column names match the PSM tables
    (modified_peptide -> modified_peptide_x) so the result can be passed
    directly to the DB-annotation functions.
    An empty DataFrame is returned when the catalogue is missing/unreadable
    or has no usable site columns (e.g. the Sage branch has no catalogue).
    """
    keys = ['id_prot', 'position_in_protein', 'modified_peptide_x']
    empty = pd.DataFrame(columns=keys + ['Modification'])

    if not cataloque_csv_path or not os.path.isfile(cataloque_csv_path):
        return empty
    try:
        cat = pd.read_csv(cataloque_csv_path, low_memory=False)
    except Exception as e:
        logger.warning(f"Could not read the catalogue {cataloque_csv_path}: {e}")
        return empty
    if cat.empty or 'Modification' not in cat.columns:
        return empty

    # catalogue column names -> PSM-table names used downstream
    if 'modified_peptide_x' not in cat.columns and 'modified_peptide' in cat.columns:
        cat = cat.rename(columns={'modified_peptide': 'modified_peptide_x'})
    missing = [c for c in keys if c not in cat.columns]
    if missing:
        logger.warning(f"Catalogue {cataloque_csv_path} lacks columns {missing}; "
                       "catalogue-based summaries/annotation are skipped.")
        return empty

    cat = cat[cat['Modification'] != 'reference'].copy()
    cat = cat.dropna(subset=['id_prot', 'position_in_protein',
                             'modified_peptide_x', 'Modification'])

    # same modification vocabulary as the statistics input
    if modification_aliases:
        for alias in re.split(r'\s*,\s*', modification_aliases):
            if '=' in alias:
                pattern, repl = alias.split('=', 1)
                cat['Modification'] = cat['Modification'].astype(str).str.replace(
                    pattern.strip(), repl.strip(), regex=True)
    # Excluded modifications are NOT dropped: the flag is computed on the
    # RAW label (patterns like 'Methyl@E' carry the residue) and the sites
    # stay in the table with excluded=True. They reach the database
    # annotation (iptmnet_positions.csv / dbptm_positions.csv); main.py
    # removes the corresponding PSM rows from the statistics unless an
    # exact database match reinstates the site.
    cat['excluded'] = False
    for ex_mod in exclude_modifications or ():
        cat['excluded'] = (cat['excluded']
                           | cat['Modification'].str.contains(
                               ex_mod, regex=False, na=False))
    n_excluded = int(cat['excluded'].sum())
    if n_excluded:
        logger.info(f"Catalogue: {n_excluded} row(s) flagged excluded "
                    f"(exclude_modifications={list(exclude_modifications or ())}); "
                    "they are annotated but stay out of the statistics unless "
                    "an exact database match reinstates them.")

    # Type-level vocabulary: 'Modification' keeps only the modification
    # type, the labelled amino acid moves to a separate 'mod_AA' column.
    cat = add_modification_amino_acid(cat, split_modification=True)

    # Reassign the modification types to normalized PTM classes — ALWAYS
    # (independent of db_annotation), exactly as in the statistics input
    # (_prepare_stats_df in main.py), so the funnel check and the DB
    # annotation compare the same vocabulary. The mapping is residue-aware
    # via 'mod_AA': glycan labels are linkage-typed ('Hex'@N ->
    # N-Glycosylation, 'HexNAc'@S -> O-Glycosylation); labels WITHOUT a
    # residue suffix are typed by the FASTA residue at the site position
    # when fasta_file is given.
    try:
        from .ptm_annotation import (normalize_mod_types,
                                     fill_glycan_residues_from_fasta)
        from .sage_preprocessing import load_fasta_dict
    except ImportError:  # standalone usage
        from ptm_annotation import (normalize_mod_types,
                                    fill_glycan_residues_from_fasta)
        from sage_preprocessing import load_fasta_dict
    if fasta_file:
        try:
            cat = fill_glycan_residues_from_fasta(cat, load_fasta_dict(fasta_file))
        except Exception as e:
            logger.warning(f"Could not type residue-less glycan labels from "
                           f"the FASTA ({e}); they fall back to the generic "
                           f"'Glycosylation' class.")
    cat['Modification'] = normalize_mod_types(cat['Modification'],
                                              cat['mod_AA']).astype('string')

    cat['position_in_protein'] = pd.to_numeric(cat['position_in_protein'],
                                               errors='coerce')
    cat = cat.dropna(subset=['position_in_protein'])
    cat['position_in_protein'] = cat['position_in_protein'].round().astype('int64')

    # Site identity is (Modification, id_prot, position_in_protein) — the
    # modification TYPE at a protein position. Everything else (peptide
    # sequence, bracket mass, labelled residue) is an attribute of the
    # observation, not of the site: isotope-error mass-bin variants (e.g.
    # +80.9697 = phospho +79.9667 + one 13C) carry the SHIFTED bracket mass
    # but the same type and position, so they collapse into one site here
    # automatically — no mass unification is needed for site counting
    # (their PSMs still aggregate into the site's statistics downstream).
    # A representative peptide/residue is kept for the output schema only.
    site_keys = ['Modification', 'id_prot', 'position_in_protein']
    cat = cat.sort_values(site_keys + ['modified_peptide_x'], kind='stable')
    # excluded is aggregated with 'min': a site is flagged only when EVERY
    # raw label collapsing into it is excluded (a site that also carries a
    # non-excluded interpretation stays in the statistics).
    sites = (cat.groupby(site_keys, sort=False, dropna=False, as_index=False)
             .agg(modified_peptide_x=('modified_peptide_x', 'first'),
                  observed_peptides=('modified_peptide_x',
                                     lambda s: tuple(dict.fromkeys(s.dropna()))),
                  mod_AA=('mod_AA', 'first'),
                  excluded=('excluded', 'min')))
    logger.info(f"Catalogue: {len(sites)} unique modified sites "
                f"(Modification, protein, position), "
                f"{sites['modified_peptide_x'].nunique()} unique modified peptides, "
                f"{sites['Modification'].nunique()} modification types"
                + (f", {int(sites['excluded'].sum())} excluded sites"
                   if sites['excluded'].any() else "") + ".")
    return sites