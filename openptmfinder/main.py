import sys
import numpy as np
import pandas as pd
import argparse
import glob
import json
import logging
import os
import re
import configparser
import multiprocessing as mp
from functools import lru_cache, partial

from .calc_stats import normalize_calculation_method, statistics

from .functions import (
    create_unimod_dataframe,
    cataloque_create,
    unimod_search_create,
    process_pepxml_files,
    intensity,
    prediction_rt,
    tags_annotation,
    samples_annotation,
    fasta_concat,
    tmt_normalization,
    spectra_merge,
    map_mod_position,
    load_catalogue_sites,
    drop_duplicates_list_safe,
    unify_isotope_error_peptides,
    add_modification_amino_acid,
    _release_memory
)
from .sage_preprocessing import prepare_sage_phospho, load_fasta_dict, samples_annotation_sage
from .sage_opensearch import process_sage_files, merge_sage_tmt
from .ptm_annotation import (annotate_sites_with_iptmnet, normalize_mod_types,
                             fill_glycan_residues_from_fasta,
                             CanonicalCoordinateMapper, COORDINATE_COLUMNS)
from .dbptm_annotation import annotate_sites_with_dbptm
from .report import export_report_data, generate_report
from .signor_annotation import (annotate_sites_with_signor, build_signor_network,
                                rematch_signor_sites_with_tolerance)

DEFAULT_LOG_FILE = 'openptmfinder.log'
DEFAULT_NPROC = 1
DEFAULT_VERBOSITY = 'INFO'
SAGE_RESULTS_FILENAME = 'results.sage.tsv'
SAGE_TMT_FILENAME = 'tmt.tsv'
SAGE_INTENSITY_PREFIX = 'tmt_'
SAGE_SCORE_COLUMN = 'sage_discriminant_score'
STATS_OUTPUT_SCHEMA = 4


def _grouping_signature(grouping_file: str) -> dict:
    """Signature of the grouping file, used to detect edits between runs.

    The normalized table (normalization_df.pickle) embeds the TMT_group*
    sample annotation, so a grouping-file edit (e.g. adding a third
    experimental group) must invalidate it — otherwise the statistics step
    silently keeps the old group definitions and builds the wrong contrasts.
    """
    sig = {"path": os.path.abspath(str(grouping_file))}
    try:
        st = os.stat(grouping_file)
        sig["mtime"] = st.st_mtime
        sig["size"] = st.st_size
    except (OSError, TypeError):
        sig["mtime"] = None
        sig["size"] = None
    return sig


def _norm_cache_reusable(norm_df_path: str, norm_meta_path: str,
                         grouping_file: str,
                         force_recalc: bool = False) -> bool:
    """Decide whether the cached normalized table matches the CURRENT
    grouping file. False (recompute) when: recalculation is forced, the
    cache or its meta file is missing, the meta is unreadable, or the
    grouping file changed since the cache was written. A cache without meta
    cannot prove it matches and is recomputed once (the meta is then
    written alongside the new cache)."""
    if force_recalc or not os.path.exists(norm_df_path):
        return False
    if not os.path.exists(norm_meta_path):
        return False
    try:
        with open(norm_meta_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
    except Exception:
        return False
    return meta.get("grouping") == _grouping_signature(grouping_file)


def _site_key_set(df: pd.DataFrame) -> set:
    """Set of (id_prot, position_in_protein, Modification) tuples,
    normalized for dtype-safe comparison of cached DB-annotation tables.

    Modification type is part of the position identity, exactly as in the
    identification catalogue: different PTMs at one residue must not share
    one cache row or one annotation result. Old caches without a
    Modification column do not cover the current input and are recomputed.
    """
    keys = ['id_prot', 'position_in_protein', 'Modification']
    if df is None or df.empty or any(k not in df.columns for k in keys):
        return set()
    d = df[keys].copy()
    d['position_in_protein'] = pd.to_numeric(d['position_in_protein'],
                                             errors='coerce')
    d = d.dropna(subset=['position_in_protein', 'Modification'])
    return set(zip(d['id_prot'].astype(str),
                   d['position_in_protein'].round().astype('int64'),
                   d['Modification'].astype(str)))


def _db_cache_covers(cache_df: pd.DataFrame, sites_df: pd.DataFrame) -> bool:
    """True when the cached DB annotation covers every site that must be
    annotated now. The annotation input is the full identification
    catalogue, so a cache written for an older (smaller) site set is
    recomputed instead of silently leaving catalogue-only sites
    unannotated."""
    needed = _site_key_set(sites_df)
    if not needed:
        return True  # nothing to annotate — any cache (even empty) suffices
    return needed <= _site_key_set(cache_df)


def _load_or_compute_annotation(cache_path, annotate_func, args, kwargs,
                                db_input, recalc=False, read_kwargs=None,
                                cover_check_index=None, required_columns=None):
    """Load a cached DB annotation or compute, store and return it.

    Parameters
    ----------
    cache_path : str or list[str]
        File path(s) for the cached annotation CSV(s).
    annotate_func : callable
        The annotation function to call on a cache miss.
    args, kwargs :
        Passed to ``annotate_func``.
    db_input : pd.DataFrame
        Current site set; used to verify that a cached table still covers
        every site (via `_db_cache_covers`).
    recalc : bool
        When True the cache is ignored.
    read_kwargs : dict or list[dict]
        Extra arguments for ``pd.read_csv`` (e.g. dtype).  If ``cache_path``
        is a list, this can be a list of dicts, one per path.
    cover_check_index : int or None
        When the cached result is a tuple (e.g. SIGNOR returns sites+edges),
        this index selects the DataFrame that carries the site keys.

    Returns
    -------
    The annotation result (DataFrame or tuple), or None when annotation
    produced no results.
    """
    _logger = logging.getLogger(__name__)
    if read_kwargs is None:
        read_kwargs = {}
    if isinstance(cache_path, str):
        cache_exists = os.path.isfile(cache_path)
    else:
        cache_exists = all(os.path.isfile(p) for p in cache_path)

    res = None
    if cache_exists and not recalc:
        try:
            if isinstance(cache_path, str):
                res = pd.read_csv(cache_path, **read_kwargs)
            else:
                if isinstance(read_kwargs, list):
                    res = tuple(pd.read_csv(p, **read_kwargs[i])
                                for i, p in enumerate(cache_path))
                else:
                    res = tuple(pd.read_csv(p, **read_kwargs)
                                for p in cache_path)
            check_df = res if cover_check_index is None else res[cover_check_index]
            missing_required = [c for c in (required_columns or [])
                                if c not in check_df.columns]
            if missing_required:
                _logger.info(
                    f"Cached annotation {cache_path} lacks current coordinate fields "
                    f"{missing_required}; re-annotating all sites.")
                res = None
            elif _db_cache_covers(check_df, db_input):
                _logger.info(f"Loading cached annotation from {cache_path}")
                return res
            else:
                _logger.info("Cached annotation does not cover the current catalogue — "
                             "re-annotating all sites.")
                res = None
        except (OSError, pd.errors.ParserError) as e:
            _logger.warning(f"Could not read cached annotation ({e}); re-fetching.")
            res = None

    if res is None:
        try:
            res = annotate_func(*args, **kwargs)
        except Exception as e:
            _logger.error(f"Annotation failed: {e}", exc_info=True)
            return None
        # Normalise "empty" results to None so the caller handles them uniformly
        if res is None:
            return None
        if isinstance(res, tuple):
            if res[0] is None or res[0].empty:
                _logger.warning("Annotation produced no results.")
                return None
        elif getattr(res, 'empty', False):
            _logger.warning("Annotation produced no results.")
            return None

        if isinstance(cache_path, str):
            res.to_csv(cache_path, index=False)
            _logger.info(f"Annotation saved in {cache_path}")
        else:
            for i, p in enumerate(cache_path):
                res[i].to_csv(p, index=False)
            _logger.info(f"Annotation saved in {cache_path}")
    return res


def _site_key_series(df: pd.DataFrame) -> pd.Series:
    """Per-row key tuple (id_prot, position, Modification), normalized
    exactly like `_site_key_set`; rows without a complete key map to None.
    The index-aligned all-None result for old caches is important: it makes
    the incremental loader discard their residue-only rows instead of
    merging them into the new modification-aware table.
    """
    keys = ['id_prot', 'position_in_protein', 'Modification']
    if df is None:
        return pd.Series([], dtype=object)
    if df.empty or any(k not in df.columns for k in keys):
        return pd.Series([None] * len(df), index=df.index, dtype=object)
    pos = pd.to_numeric(df['position_in_protein'], errors='coerce')
    out = [None if pd.isna(p) or pd.isna(m) else (str(i), int(round(float(p))), str(m))
           for i, p, m in zip(df['id_prot'], pos, df['Modification'])]
    return pd.Series(out, index=df.index, dtype=object)


def _collapse_site_key_rows(df: pd.DataFrame, context: str = '') -> pd.DataFrame:
    """One row per (id_prot, position, Modification) before a merge.

    Duplicate observations of the SAME modification position are collapsed,
    preferring rows with positive evidence. Different modification types at
    one residue are never collapsed into each other. Frames without the full
    key (including old residue-only caches and the SIGNOR edge table) pass
    through unchanged; the cache-coverage check recomputes old caches.
    """
    keys = ['id_prot', 'position_in_protein', 'Modification']
    if df is None or df.empty or any(k not in df.columns for k in keys):
        return df
    n0 = len(df)
    sig = pd.Series(False, index=df.index)
    for c in df.columns:
        if c.startswith('in_') or c.startswith('perhapse_in_'):
            sig |= df[c].fillna(False).astype(bool)
    out = (df.assign(_sig=sig)
             .sort_values('_sig', ascending=False, kind='stable')
             .drop_duplicates(subset=keys, keep='first')
             .drop(columns='_sig'))
    if len(out) != n0:
        logging.getLogger(__name__).info(
            f"{context}collapsed {n0 - len(out)} duplicate "
            f"(protein, position, modification) row(s) from a DB-annotation table.")
    return out


def _load_or_compute_annotation_incremental(cache_path, annotate_func, args, kwargs,
                                            db_input, recalc=False, read_kwargs=None,
                                            required_columns=None):
    """Incrementally cached variant of `_load_or_compute_annotation`
    (single-DataFrame results only).

    A PARTIALLY covering cache is kept: only the sites missing from the
    cache are sent to ``annotate_func``, and the new rows are appended to
    the cached table. This is essential for web-scraped annotations
    (dbPTM): re-fetching ALL proteins from the server because of a few new
    sites means thousands of HTTP requests and looks like an infinite hang.

    STALE rows are pruned: cached sites that are absent from the CURRENT
    db_input (e.g. removed from the catalogue after a catalogue rebuild)
    are dropped from the cache and never leak into the merge — the cache
    is the annotation of the current input set, nothing more.

    Failure semantics: when the incremental fetch raises, the PARTIAL
    cached table is returned with a warning (the pipeline keeps the
    existing annotation for the covered sites); when no usable cache
    exists, this behaves like the plain variant (full compute, None on
    failure).
    """
    _logger = logging.getLogger(__name__)
    if read_kwargs is None:
        read_kwargs = {}
    _key_cols = ['id_prot', 'position_in_protein', 'Modification']

    cache_df = None
    if os.path.isfile(cache_path) and not recalc:
        try:
            cache_df = pd.read_csv(cache_path, **read_kwargs)
        except (OSError, pd.errors.ParserError) as e:
            _logger.warning(f"Could not read cached annotation ({e}); re-fetching.")
            cache_df = None
        if cache_df is not None and cache_df.empty:
            cache_df = None  # an empty cache covers nothing — treat as absent
        if cache_df is not None:
            missing_required = [c for c in (required_columns or [])
                                if c not in cache_df.columns]
            if missing_required:
                _logger.info(
                    f"Cached annotation {cache_path} lacks current coordinate fields "
                    f"{missing_required}; re-annotating all sites.")
                cache_df = None

    # Prune stale rows BEFORE the coverage check: cached sites absent from
    # the current input must not leak into the merge (an older catalogue
    # version would otherwise contribute phantom annotation rows).
    n_stale = 0
    if cache_df is not None:
        needed_now = _site_key_set(db_input)
        keep_mask = _site_key_series(cache_df).map(
            lambda k: k is not None and k in needed_now)
        n_stale = int((~keep_mask).sum())
        if n_stale:
            cache_df = cache_df.loc[keep_mask].reset_index(drop=True)
            _logger.info(f"Pruned {n_stale} stale row(s) from {cache_path}: "
                         f"those sites are absent from the current input.")
            if cache_df.empty:
                cache_df = None  # nothing reusable left

    def _with_current_excluded(df):
        """Refresh the 'excluded' flag from the CURRENT input.

        The flag is derived from the exclude_modifications config, not
        fetched from a database — a cached table written before the flagging
        was introduced (or under a different config) must not keep a stale
        or missing mark. Site-level semantics: a site is excluded only when
        EVERY input row of it is excluded (min over rows).
        """
        if df is None or df.empty or 'excluded' not in db_input.columns:
            return df
        excl = {}
        for k, e in zip(_site_key_series(db_input), db_input['excluded']):
            if k is not None:
                e = bool(e) if pd.notna(e) else False
                excl[k] = e and excl.get(k, True)
        df = df.copy()
        df['excluded'] = [excl.get(k, False) if k is not None else False
                          for k in _site_key_series(df)]
        return df

    if cache_df is not None and _db_cache_covers(cache_df, db_input):
        _logger.info(f"Loading cached annotation from {cache_path}")
        out = _with_current_excluded(cache_df)
        if n_stale or 'excluded' in out.columns:
            # persist the pruned/refreshed table so the changes stay
            out.to_csv(cache_path, index=False)
        return out

    # Sites not yet covered by the cache — only these need the network.
    todo_input = db_input
    if cache_df is not None:
        have = _site_key_set(cache_df)
        needed = _site_key_set(db_input)
        row_keys = _site_key_series(db_input)
        todo_mask = row_keys.map(lambda k: k is not None and k not in have)
        todo_input = db_input.loc[todo_mask]
        _logger.info(f"Cached annotation covers {len(needed & have)}/{len(needed)} "
                     f"sites — annotating only the {int(todo_mask.sum())} "
                     f"missing site row(s) incrementally.")

    try:
        res = annotate_func(todo_input, *args[1:], **kwargs)
    except Exception as e:
        if cache_df is not None:
            _logger.error(f"Incremental annotation failed: {e}", exc_info=True)
            _logger.warning(f"Keeping the partial cached annotation from "
                            f"{cache_path} for this run; the missing sites "
                            f"will be retried on the next run.")
            return _with_current_excluded(cache_df)
        _logger.error(f"Annotation failed: {e}", exc_info=True)
        return None

    if res is None or getattr(res, 'empty', False):
        if cache_df is not None:
            _logger.info("No new annotation rows; keeping the existing cache.")
            return _with_current_excluded(cache_df)
        _logger.warning("Annotation produced no results.")
        return None

    if cache_df is not None:
        # Normalize the position dtype before deduplication (cached CSV rows
        # come back as int64, fresh rows may be Int64/float).
        parts = []
        for _df in (cache_df, res):
            _df = _df.copy()
            _df['position_in_protein'] = pd.to_numeric(
                _df['position_in_protein'], errors='coerce').astype('Int64')
            parts.append(_df)
        merged = (pd.concat(parts, ignore_index=True)
                  .drop_duplicates(subset=_key_cols, keep='first'))
    else:
        merged = res

    # the flag comes from the current input, not from either table part
    merged = _with_current_excluded(merged)
    merged.to_csv(cache_path, index=False)
    _logger.info(f"Annotation saved in {cache_path} "
                 f"({len(merged)} rows total"
                 + (f", {len(res)} newly annotated" if cache_df is not None else "")
                 + ").")
    return merged


def setup_logger(log_file_path, verbosity=DEFAULT_VERBOSITY):
    log_level = getattr(logging, verbosity.upper(), logging.INFO)

    logger = logging.getLogger()
    logger.setLevel(log_level)

    if logger.hasHandlers():
        logger.handlers.clear()

    formatter = logging.Formatter(
        fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='[%H:%M:%S]')

    os.makedirs(os.path.dirname(log_file_path), exist_ok=True)

    # File handler: always UTF-8 so the log file is readable regardless of
    # the system locale and never raises UnicodeEncodeError.
    file_handler = logging.FileHandler(log_file_path, encoding='utf-8',
                                       errors='replace')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Console handler. On misconfigured locales (e.g. LC_ALL=C) sys.stdout
    # may be ASCII-only and would crash on characters like '±' or '—';
    # errors='replace' degrades such characters to '?' instead of raising.
    try:
        sys.stdout.reconfigure(errors='replace')  # Python >= 3.7
    except (AttributeError, ValueError):
        pass  # not a real text stream (e.g. redirected/replaced stdout)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    return logger

def find_default_file(file):
    """Find a default file, including resources in the package data directory."""
    # os.getcwd() raises FileNotFoundError when the shell's current directory
    # was deleted or moved (e.g. the launch folder was recreated between
    # runs) — fall back to the other locations instead of crashing at
    # argument parsing.
    try:
        cwd = os.getcwd()
    except FileNotFoundError:
        cwd = None
    package_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = ([os.path.join(cwd, file)] if cwd else []) + [
        os.path.expanduser(f'~/.config/OpenPtmFinder/{file}'),
        f'/etc/OpenPtmFinder/{file}',
        os.path.join(package_dir, 'data', file),
        # Backward compatibility with the former package-root location.
        os.path.join(package_dir, file),
    ]
    for path in candidates:
        abs_path = os.path.abspath(path)
        if os.path.isfile(abs_path):
            return abs_path
    return None

def parse_command():
    """Parse command-line arguments; paths override config.ini values."""
    parser = argparse.ArgumentParser(
        description="Open-search PTM identification and statistical analysis",
        prog='OpenPtmFinder',
        epilog='Documentation: https://github.com/Anchovy-bio/OpenPtmFinder/')
    parser.add_argument(
        '-c', '--config', default=find_default_file('config.ini'),
        help='Path to config.ini. By default, searches working, user, system, '
             'and package-data configuration locations.')
    parser.add_argument(
        '-o', '--output_dir',
        help='Result directory. Overrides PATHS.output_dir.')
    parser.add_argument(
        '-p', '--pepxml', nargs='+',
        help='MSFragger pepXML files or directories. Overrides PATHS.pepxml_dir.')
    parser.add_argument(
        '-m', '--mzml', help='Directory containing mzML files.')
    parser.add_argument(
        '-a', '--AAstat_dir',
        help='Directory containing AA_stat CSV files and interpretations.json.')
    parser.add_argument(
        '-d', '--protein_db', help='Protein FASTA file, including decoys.')
    parser.add_argument(
        '-u', '--unimod_db', help='Unimod XML database file.')
    parser.add_argument(
        '-g', '--grouping_file',
        help='CSV assigning TMT channels to experimental groups and batches.')
    parser.add_argument(
        '-s', '--sage_dir',
        help='Sage result directory or parent of result directories.')
    parser.add_argument(
        '--no_report', action='store_true',
        help='Skip the self-contained HTML report for this run.')
    parser.add_argument(
        '--recalc_results', action='store_true',
        help='Rebuild cached annotations, normalization, and statistical results.')
    parser.add_argument(
        '--report_only', action='store_true',
        help='Rebuild HTML outputs exclusively from cached statistics and database '
             'annotations; no preprocessing, statistical refitting, or database queries.')
    parser.add_argument(
        '-n', '--nproc', type=int, help='Number of worker processes.')
    parser.add_argument(
        '-v', '--verbosity', default=DEFAULT_VERBOSITY,
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
        help=f'Logging level (default: {DEFAULT_VERBOSITY}).')

    args = parser.parse_args()
    if args.report_only and args.recalc_results:
        parser.error("--report_only and --recalc_results are mutually exclusive.")
    if args.report_only and args.no_report:
        parser.error("--report_only and --no_report are mutually exclusive.")
    if not args.config:
        parser.error("config.ini was not found; specify its path with --config.")
    if not os.path.isfile(args.config):
        parser.error(f"Configuration file not found: {args.config}")
    return args

def get_final_paths(args, config):
    """Resolve command-line overrides and configured input/output paths."""
    return {
        'output_dir': args.output_dir or config.get(
            'PATHS', 'output_dir', fallback=os.getcwd()),
        'pepxml_dir': args.pepxml or config.get(
            'PATHS', 'pepxml_dir', fallback='').split(),
        'sage_dir': args.sage_dir or config.get(
            'PATHS', 'sage_dir', fallback=None),
        'mzml_dir': args.mzml or config.get(
            'PATHS', 'mzml_dir', fallback=None),
        'aa_stat_dir': args.AAstat_dir or config.get(
            'PATHS', 'aa-stat_dir', fallback=None),
        'protein_db': args.protein_db or config.get(
            'PATHS', 'protein_db', fallback=None),
        'unimod_db': args.unimod_db or config.get(
            'PATHS', 'unimod_db', fallback=None),
        'grouping_file': args.grouping_file or config.get(
            'PATHS', 'grouping_file', fallback=None),
        'nproc': args.nproc if args.nproc is not None else config.getint(
            'PARAMETERS', 'nproc', fallback=DEFAULT_NPROC),
    }

def _assemble_annotated_psms(intens_pickle_path, intens_zero_path,
                             sage_open_search, type_tmt, output_dir, nproc):
    """Combine modified and reference PSMs into the shared annotation schema.

    Sage already supplies one reporter intensity per tmt_* column. MSFragger
    instead supplies extracted peak lists, which tags_annotation converts to
    the same per-channel layout.
    """
    filtered_df = pd.read_pickle(intens_pickle_path)
    reference_df = pd.read_pickle(intens_zero_path)
    columns = [
        'Modification', 'id_prot', 'modified_peptide_x', 'position_in_protein',
        'peptide_x', 'peptide_y', 'spectrum_x', 'spectrum_y', 'file_name',
        'charge', 'sequence_y',
    ]

    def select_columns(frame, base_columns):
        optional = ['mod_AA'] if 'mod_AA' in frame.columns else []
        return frame[base_columns + optional]

    if sage_open_search:
        tmt_cols = [c for c in filtered_df.columns
                    if str(c).startswith(SAGE_INTENSITY_PREFIX)]
        return pd.concat(
            [select_columns(reference_df, columns + tmt_cols),
             select_columns(filtered_df, columns + tmt_cols)],
            ignore_index=True)

    peak_columns = columns[:-2] + ['intensity', 'm/z'] + columns[-2:]
    combined = pd.concat(
        [select_columns(reference_df, peak_columns),
         select_columns(filtered_df, peak_columns)],
        ignore_index=True)
    combined = combined[combined['m/z'].notna()]
    del filtered_df, reference_df
    _release_memory()
    annot_df = tags_annotation(combined, type_tmt, output_dir, nproc)
    del combined
    _release_memory()
    return annot_df.drop(
        columns=[c for c in ('m/z', 'intensity', 'Unnamed: 0')
                 if c in annot_df.columns])


def safe_execute(logger, description, func, *args, **kwargs):
    logger.info(f"Starting: {description}...")
    try:
        result = func(*args, **kwargs)
        logger.info(f"Successfully completed: {description}")
        return result
    except Exception as e:
        logger.error(f"Error while {description}: {e}", exc_info=True)
        return None

def run_report_only(config, output_dir: str, fasta_file: str, logger):
    """Rebuild HTML outputs and SIGNOR cache without statistical recalculation.

    Only cached result/annotation tables are read. Raw inputs are not inspected,
    the statistics marker is preserved and no database API is called. Existing
    SIGNOR edges are used to rewrite signor_sites.csv with the configured exact/
    near tolerance before the optional visualization is rebuilt.
    """
    stat_files = [path for path in glob.glob(
        os.path.join(output_dir, "final_stat_result_*.csv"))
        if os.path.basename(path) != "final_stat_result_with_dbs.csv"]
    stat_parquet = os.path.join(
        output_dir, "report_data", "stat_results.parquet")
    if not stat_files and not os.path.isfile(stat_parquet):
        raise FileNotFoundError(
            "No cached statistical results found. Expected final_stat_result_*.csv "
            f"or {stat_parquet} in {output_dir}.")

    plotlyjs = config.get(
        'PARAMETERS', 'report_plotlyjs', fallback='inline').strip().lower()
    top_proteins = config.getint(
        'PARAMETERS', 'report_top_proteins', fallback=10)
    alpha = config.getfloat('PARAMETERS', 'report_alpha', fallback=0.05)
    logfc_thr = config.getfloat('PARAMETERS', 'report_logfc', fallback=1.0)
    use_rescued = config.getboolean(
        'PARAMETERS', 'iptmnet_rescue', fallback=False)

    logger.info("Report-only mode: using cached statistics and annotations; "
                "raw inputs, statistical recalculation and database queries "
                "are disabled.")
    safe_execute(logger, "export report data layer (parquet)",
                 export_report_data, output_dir)

    # SIGNOR must be rebuilt BEFORE generate_report(): the report embeds the
    # complete signor_network.html as an iframe srcdoc. Generating the report
    # first would permanently embed the previous network in this report-only
    # run, even when the standalone network file was updated successfully.
    network_path = None
    signor_enabled = config.getboolean(
        'PARAMETERS', 'signor_network', fallback=True)
    signor_position_tolerance = config.getint(
        'PARAMETERS', 'signor_position_tolerance', fallback=0)
    if signor_position_tolerance < 0:
        raise ValueError("signor_position_tolerance must be a non-negative integer.")
    signor_sites_path = os.path.join(output_dir, 'signor_sites.csv')
    signor_edges_path = os.path.join(output_dir, 'signor_edges.csv')
    if signor_enabled and os.path.isfile(signor_sites_path) \
            and os.path.isfile(signor_edges_path):
        signor_sites = pd.read_csv(
            signor_sites_path,
            dtype={'signor_regulations': 'string',
                   'signor_regulators': 'string', 'signor_pmids': 'string'})
        signor_edges = pd.read_csv(signor_edges_path)
        refreshed_sites = safe_execute(
            logger, "SIGNOR site-cache refresh with configured position tolerance",
            rematch_signor_sites_with_tolerance,
            signor_sites, signor_edges,
            position_tolerance=signor_position_tolerance)
        if refreshed_sites is not None:
            signor_sites = refreshed_sites
            temporary_sites = signor_sites_path + '.tmp'
            signor_sites.to_csv(temporary_sites, index=False)
            os.replace(temporary_sites, signor_sites_path)
            logger.info(
                "Updated %s from cached SIGNOR edges with position_tolerance=%d; "
                "no database query or statistical recalculation was performed.",
                signor_sites_path, signor_position_tolerance)
        network_path = safe_execute(
            logger, "SIGNOR network (cached annotation)", build_signor_network,
            signor_edges, signor_sites,
            os.path.join(output_dir, 'signor_network.html'),
            output_dir=output_dir, alpha=alpha, logfc_thr=logfc_thr,
            position_tolerance=signor_position_tolerance)
    elif signor_enabled:
        logger.info("SIGNOR cache tables are absent or incomplete; the main "
                    "HTML report will be rebuilt without a database query.")

    # Keep this after the SIGNOR call so the embedded and standalone networks
    # always come from the same cached statistical results and code version.
    report_path = safe_execute(
        logger, "HTML report generation (cached results)", generate_report,
        output_dir, fasta_file=fasta_file, plotlyjs=plotlyjs,
        top_proteins=top_proteins, alpha=alpha, logfc_thr=logfc_thr,
        crosstalk_use_rescued=use_rescued)
    return {'report': report_path, 'signor_network': network_path}


def main():
    args = parse_command()
    config = configparser.ConfigParser()
    config_path = os.path.abspath(args.config)
    config.read(config_path, encoding='utf-8')

    paths = get_final_paths(args, config)
    output_dir = os.path.abspath(paths['output_dir'])
    os.makedirs(output_dir, exist_ok=True)

    nproc = paths['nproc']

    logger = setup_logger(os.path.join(output_dir, DEFAULT_LOG_FILE), verbosity=args.verbosity)
    logger.info("Starting OpenPtmFinder...")
    logger.info(f'Configuration file: {config_path}')
    logger.info(f"Using {nproc} process(es)")

    fasta_file = paths['protein_db']
    xml_file = paths['unimod_db']
    group_df_link = paths['grouping_file']
    data_dir = paths['aa_stat_dir']
    mzml_dir = paths['mzml_dir']
    pepxml_dir = paths['pepxml_dir']
    sage_dir = paths['sage_dir']

    logger.info(f"Paths:\n  - output_dir: {output_dir}\n  - protein_db: {fasta_file}\n  - unimod_db: {xml_file}\n  - grouping_file: {group_df_link}\n  - aa_stat_dir: {data_dir}\n  - mzml_dir: {mzml_dir}\n  - pepxml_dir: {pepxml_dir}\n  - sage_dir: {sage_dir}")

    if args.report_only:
        run_report_only(config, output_dir, fasta_file, logger)
        logger.info("Report-only run complete; statistical results were not "
                    "recalculated. The SIGNOR site cache was refreshed from "
                    "existing interactions when available.")
        return

    search_engine = config.get('PARAMETERS', 'search_engine', fallback='msfragger').strip().lower()
    if search_engine not in {'msfragger', 'sage'}:
        logger.warning(f"Unknown search_engine={search_engine!r}; falling back to 'msfragger'.")
        search_engine = 'msfragger'

    # Sage has two branches:
    #  - search_engine=sage + type_experiment='phospho enrichment': the
    #    enriched-PTM preprocessing (prepare_sage_phospho, no reference PSMs);
    #  - search_engine=sage + type_experiment='whole proteome': the OPEN-
    #    SEARCH branch — the same AA_stat -> catalogue -> per-bin pooled FDR
    #    -> spectra_merge -> RT-prediction pipeline as MSFragger, but PSMs
    #    are read from results.sage.tsv and reporter intensities from tmt.tsv.
    type_experiment = config.get('STATISTICS', 'type_experiment', fallback='whole proteome')
    sage_open_search = (search_engine == 'sage'
                        and type_experiment.strip().lower() == 'whole proteome')

    # Check required input files
    required_files = {}
    if search_engine == 'msfragger' or sage_open_search:
        if not data_dir:
            logger.error("aa-stat_dir is required for the open-search preprocessing "
                         "(AA_stat interpretations + per-mass CSVs). Exiting.")
            sys.exit(1)
        interpretation_candidate = os.path.join(data_dir, 'interpretations.json')
        if not os.path.isfile(interpretation_candidate) and data_dir:
            # per-batch AA_stat layout: interpretations.json lives one level
            # down; the mass-bin interpretations are expected to coincide
            # across batches, so the first one is used.
            sub = sorted(glob.glob(os.path.join(data_dir, '*', 'interpretations.json')))
            if sub:
                interpretation_candidate = sub[0]
                logger.info(f"interpretations.json not found directly in {data_dir}; "
                            f"using {interpretation_candidate} (per-batch AA_stat layout).")
        required_files['interpretation_file'] = interpretation_candidate
    if search_engine == 'sage':
        for name, path in {'grouping_file': group_df_link, 'protein_db': fasta_file, 'sage_dir': sage_dir}.items():
            if not path or not os.path.exists(path):
                logger.error(f"Required Sage input {name} not found at {path}. Exiting.")
                sys.exit(1)
    for name, path in required_files.items():
        if not os.path.isfile(path):
            logger.error(f"Required file {name} not found at {path}. Exiting.")
            sys.exit(1)

    if search_engine == 'msfragger' or sage_open_search:
        interpretation_file = required_files['interpretation_file']
        logger.info('File interpretations.json was found.')

    type_of_modification = re.split(r'\s*,\s*', config.get('PARAMETERS', 'type_of_modifications', fallback=''))
    name_of_modification = re.split(r'\s*,\s*', config.get('PARAMETERS', 'name_of_modifications', fallback=''))
    localization_score_threshold = float(config.get('PARAMETERS', 'localization_score_threshold', fallback=0.75))
    mass_tolerance = float(config.get('PARAMETERS', 'mass_tolerance', fallback=10))
    fdr_threshold = float(config.get('PARAMETERS', 'fdr_threshold', fallback=0.01))
    type_tmt = config.get('PARAMETERS', 'type_tmt', fallback='tmt10plex')
    min_group_for_stats = int(config.get('STATISTICS', 'min_group_for_stats', fallback=2))
    # Optional separate gate for the number of SAMPLES per contrast group
    # (min_group_for_stats gates PSMs per site). Defaults to
    # min_group_for_stats when not set.
    min_samples_per_group = int(config.get('STATISTICS', 'min_samples_per_group',
                                           fallback=min_group_for_stats))
    min_batches = int(config.get('STATISTICS', 'min_batches', fallback=1))

    # --- database site annotation (before statistics) ---
    db_annotation = config.getboolean('PARAMETERS', 'db_annotation', fallback=True)
    iptmnet_rescue = config.getboolean('PARAMETERS', 'iptmnet_rescue', fallback=False)
    iptmnet_window = int(config.get('PARAMETERS', 'iptmnet_window', fallback=7))
    # iPTMnet access mode: 'api' (default) or a path to a locally downloaded
    # iPTMnet dump file ptm.txt (offline annotation when the server is down)
    iptmnet_source = config.get('PARAMETERS', 'iptmnet_source', fallback='api').strip()
    # dbPTM annotation (optional, independent of iPTMnet, before statistics)
    dbptm_annotation = config.getboolean('PARAMETERS', 'dbptm_annotation', fallback=False)
    dbptm_window = int(config.get('PARAMETERS', 'dbptm_window',
                                  fallback=config.get('PARAMETERS', 'iptmnet_window', fallback=7)))
    # SIGNOR annotation: effect of PTMs on the protein (optional, after statistics)
    signor_annotation = config.getboolean('PARAMETERS', 'signor_annotation', fallback=False)
    signor_organism = int(config.get('PARAMETERS', 'signor_organism', fallback=9606))
    signor_network = config.getboolean('PARAMETERS', 'signor_network', fallback=True)
    signor_max_workers = int(config.get('PARAMETERS', 'signor_max_workers', fallback=6))
    signor_position_tolerance = config.getint(
        'PARAMETERS', 'signor_position_tolerance', fallback=0)
    if signor_position_tolerance < 0:
        raise ValueError("signor_position_tolerance must be a non-negative integer.")
    # --- HTML report ---
    html_report = config.getboolean('PARAMETERS', 'html_report', fallback=True) and not args.no_report
    report_plotlyjs = config.get('PARAMETERS', 'report_plotlyjs', fallback='inline').strip().lower()
    report_top_proteins = int(config.get('PARAMETERS', 'report_top_proteins', fallback=10))
    report_alpha = float(config.get('PARAMETERS', 'report_alpha', fallback=0.05))
    report_logfc = float(config.get('PARAMETERS', 'report_logfc', fallback=1.0))
    min_hits_for_fdr_calc = int(config.get('PARAMETERS', 'min_hits_for_fdr_calc', fallback=20))
    default_hyperscore_threshold = int(config.get('PARAMETERS', 'default_hyperscore_threshold', fallback=20))
    default_expect_threshold = float(config.get('PARAMETERS', 'default_expect_threshold', fallback=0.05))
    msfragger_decoy_regex = config.get('PARAMETERS', 'msfragger_decoy_regex', fallback=r'DECOY_')
    max_ref_psms_per_protein_file = int(config.get('PARAMETERS', 'max_ref_psms_per_protein_file', fallback=25))

    # --- statistics module parameters ([STATISTICS] section) ---
    method = normalize_calculation_method(
        config.get('STATISTICS', 'calculating_method', fallback='site_robust'))
    if search_engine == 'sage' and type_experiment.strip().lower() not in (
            'phospho enrichment', 'whole proteome'):
        logger.warning(f"search_engine='sage' does not support "
                       f"type_experiment='{type_experiment}'; using 'phospho enrichment'.")
        type_experiment = 'phospho enrichment'
        sage_open_search = False
    min_sites_mod = int(config.get('STATISTICS', 'min_sites_mod', fallback=100))
    min_ref = int(config.get('STATISTICS', 'min_ref', fallback=100))
    min_obs_per_site = float(config.get('STATISTICS', 'min_obs_per_site', fallback=3))
    min_sites_for_common = int(config.get('STATISTICS', 'min_sites_for_common', fallback=20))
    min_sites_eb = int(config.get('STATISTICS', 'min_sites_eb', fallback=30))
    min_protein_reference_peptides = int(config.get(
        'STATISTICS', 'min_protein_reference_peptides', fallback=1))
    if min_protein_reference_peptides < 1:
        raise ValueError("STATISTICS.min_protein_reference_peptides must be >= 1")

    # --- observed-data differential-expression calls ---
    diff_alpha = float(config.get('STATISTICS', 'diff_alpha', fallback=0.05))
    diff_fc_gate = config.get(
        'STATISTICS', 'diff_fc_gate', fallback='mad').strip().lower()
    diff_mad_multiplier = float(config.get(
        'STATISTICS', 'diff_mad_multiplier', fallback=3.0))
    diff_logfc_thresh = float(config.get(
        'STATISTICS', 'diff_logfc_thresh', fallback=1.0))
    if diff_fc_gate not in ('mad', 'fixed'):
        raise ValueError("STATISTICS.diff_fc_gate must be 'mad' or 'fixed'")

    # --- permutation validation (optional) ---
    run_permutation = config.getboolean('STATISTICS', 'run_permutation', fallback=False)
    n_perm = int(config.get('STATISTICS', 'n_perm', fallback=1000))
    perm_alpha = float(config.get('STATISTICS', 'perm_alpha', fallback=0.05))
    perm_logfc_thresh = float(config.get('STATISTICS', 'perm_logfc_thresh', fallback=1.0))
    perm_fc_gate = config.get('STATISTICS', 'perm_fc_gate', fallback='mad').strip().lower()
    perm_mad_multiplier = float(config.get('STATISTICS', 'perm_mad_multiplier', fallback=3.0))
    perm_exact_threshold = int(config.get('STATISTICS', 'perm_exact_threshold', fallback=5000))
    perm_seed = int(config.get('STATISTICS', 'perm_seed', fallback=42))
    perm_calib_perms = int(config.get('STATISTICS', 'perm_calib_perms', fallback=20))
    run_spikein = config.getboolean('STATISTICS', 'run_spikein', fallback=False)
    spike_effects = tuple(float(s) for s in re.split(
        r'\s*,\s*', config.get('STATISTICS', 'spike_effects',
                                fallback='0.5,0.75,1,1.5,2')) if s)
    spike_fraction = float(config.get('STATISTICS', 'spike_fraction', fallback=0.05))
    spike_reps = int(config.get('STATISTICS', 'spike_reps', fallback=3))
    spike_fc_thresh_frac = float(config.get('STATISTICS', 'spike_fc_thresh_frac', fallback=0.5))

    # --- modification filters and aliases ---
    exclude_modifications = [s for s in re.split(
        r'\s*,\s*', config.get('PARAMETERS', 'exclude_modifications', fallback='')) if s]
    modification_aliases = config.get('PARAMETERS', 'modification_aliases', fallback='')

    # --- TMT normalization ---
    norm_min_fraction_valid = float(config.get('PARAMETERS', 'norm_min_fraction_valid', fallback=0.5))
    norm_target = config.get('PARAMETERS', 'norm_target', fallback='auto')

    sage_fdr_method = config.get('PARAMETERS', 'sage_fdr_method', fallback='pooled_phospho')
    sage_decoy_regex = config.get('PARAMETERS', 'sage_decoy_regex', fallback=r'DECOY|rev_')
    sage_mod_name = config.get('PARAMETERS', 'sage_mod_name', fallback='Phospho')
    sage_map_all_proteins = config.getboolean('PARAMETERS', 'sage_map_all_proteins', fallback=False)
    # RT column of results.sage.tsv used for the DeepLC calibration in the
    # open-search branch (rt = observed, minutes; converted to seconds).
    sage_rt_column = config.get('PARAMETERS', 'sage_rt_column', fallback='rt')
    # Posterior-error column of results.sage.tsv (used as the expect-analog
    # for reference-PSM ranking and the score fallback in the open-search
    # branch). Some exports carry a log-transformed PEP (negative values).
    sage_pep_column = config.get('PARAMETERS', 'sage_pep_column', fallback='posterior_error')
    norm_intensity_prefix = SAGE_INTENSITY_PREFIX if search_engine == 'sage' else 'intensity_'

    stats_kwargs = dict(
        min_group_for_stats=min_group_for_stats,
        min_samples_per_group=min_samples_per_group,
        min_batches=min_batches,
        method=method,
        type_experiment=type_experiment,
        min_protein_reference_peptides=min_protein_reference_peptides,
        min_sites_eb=min_sites_eb,
        diff_alpha=diff_alpha,
        diff_fc_gate=diff_fc_gate,
        diff_mad_multiplier=diff_mad_multiplier,
        diff_logfc_thresh=diff_logfc_thresh,
        run_permutation=run_permutation,
        n_perm=n_perm,
        perm_alpha=perm_alpha,
        perm_logfc_thresh=perm_logfc_thresh,
        perm_fc_gate=perm_fc_gate,
        perm_mad_multiplier=perm_mad_multiplier,
        perm_exact_threshold=perm_exact_threshold,
        perm_seed=perm_seed,
        perm_calib_perms=perm_calib_perms,
        run_spikein=run_spikein,
        spike_effects=spike_effects,
        spike_fraction=spike_fraction,
        spike_reps=spike_reps,
        spike_fc_thresh_frac=spike_fc_thresh_frac,
        norm_min_fraction_valid=norm_min_fraction_valid,
        norm_target=norm_target,
        return_protein_reference=True,
        return_unadjusted_comparison=True,
    )

    logger.info('PREPROCESSING: ' + ', '.join([
        f'search_engine={search_engine}', f'type_tmt={type_tmt}',
        f'mass_tolerance={mass_tolerance}', f'fdr_threshold={fdr_threshold}',
        f'min_hits_for_fdr_calc={min_hits_for_fdr_calc}',
        f'default_hyperscore_threshold={default_hyperscore_threshold}',
        f'default_expect_threshold={default_expect_threshold}']))
    logger.info('STATISTICS: ' + ', '.join([
        f'calculating_method={method}', f'type_experiment={type_experiment}',
        f'min_group_for_stats={min_group_for_stats}',
        f'min_samples_per_group={min_samples_per_group}',
        f'min_batches={min_batches}', f'min_sites_mod={min_sites_mod}',
        f'min_ref={min_ref}', f'min_obs_per_site={min_obs_per_site}',
        f'min_sites_for_common={min_sites_for_common}',
        f'min_sites_eb={min_sites_eb}',
        f'min_protein_reference_peptides={min_protein_reference_peptides}',
        f'exclude_modifications={exclude_modifications}',
        f'modification_aliases={modification_aliases!r}']))
    logger.info('DIFFERENTIAL CALLS: ' + ', '.join([
        f'diff_alpha={diff_alpha}', f'diff_fc_gate={diff_fc_gate}',
        f'diff_mad_multiplier={diff_mad_multiplier}',
        f'diff_logfc_thresh={diff_logfc_thresh}']))
    logger.info('VALIDATION: ' + ', '.join([
        f'run_permutation={run_permutation}', f'n_perm={n_perm}',
        f'perm_alpha={perm_alpha}', f'perm_fc_gate={perm_fc_gate}',
        f'perm_logfc_thresh={perm_logfc_thresh}',
        f'perm_mad_multiplier={perm_mad_multiplier}',
        f'run_spikein={run_spikein}', f'spike_effects={spike_effects}',
        f'spike_fraction={spike_fraction}', f'spike_reps={spike_reps}']))
    logger.info(f'NORMALIZATION: norm_target={norm_target}, '
                f'norm_min_fraction_valid={norm_min_fraction_valid}, '
                'GIS alignment and channel centering enabled')
    logger.info(f'ANNOTATION: iPTMnet={db_annotation}, '
                f'iptmnet_rescue={iptmnet_rescue}, dbPTM={dbptm_annotation}, '
                f'SIGNOR={signor_annotation}, signor_network={signor_network}')

    # Marker of a successfully completed statistical calculation
    # (per-mod CSV files carry suffixes and cannot serve as a single cache file)
    stats_done_marker = os.path.join(output_dir, '.stats_complete')
    run_stats = args.recalc_results or not os.path.exists(stats_done_marker)

    # A grouping-file edit must also invalidate the cached statistics even
    # without --recalc_results: the TMT_group* sample annotation (and thus
    # the set of contrasts) is baked into normalization_df.pickle.
    if not run_stats:
        norm_meta_probe = os.path.join(output_dir,
                                       "normalization_df.pickle.meta.json")
        if os.path.isfile(norm_meta_probe):
            try:
                with open(norm_meta_probe, "r", encoding="utf-8") as fh:
                    _norm_meta = json.load(fh)
                if _norm_meta.get("grouping") != _grouping_signature(group_df_link):
                    logger.info("Grouping file changed since the last run — "
                                "forcing recalculation of statistics.")
                    run_stats = True
            except Exception:
                pass

    # Result tables gained mod_AA/peptide positions and the protein-reference
    # audit in schema 2. Recompute once from the existing intermediate caches;
    # a new schema marker prevents repeated recalculation, including for
    # experiments that legitimately have no reference PSMs.
    if not run_stats:
        try:
            with open(stats_done_marker, 'r', encoding='utf-8') as fh:
                stats_meta = json.load(fh)
            if stats_meta.get('output_schema') != STATS_OUTPUT_SCHEMA:
                run_stats = True
        except (OSError, ValueError, TypeError, AttributeError):
            run_stats = True
        if run_stats:
            logger.info("The cached statistics use an older output schema — "
                        "recalculating once to add residue/position annotations "
                        "and protein-reference exports.")

    if not run_stats:
        logger.info(f"Found statistics completion marker at {stats_done_marker}. "
                    "Skipping recalculation (use --recalc_results to force).")

    if run_stats:
        logger.info("Starting full recalculation of results...")

        annotated_pickle_path = os.path.join(output_dir, 'annotated_df.pickle')
        if search_engine == 'sage' and not sage_open_search:
            logger.info("search_engine='sage': using Sage/enriched-PTM preprocessing; AA_stat, pepXML and mzML steps are skipped.")
            annot_df = safe_execute(logger, "Sage preprocessing", prepare_sage_phospho,
                                    sage_dir=sage_dir, grouping_file=group_df_link, fasta_file=fasta_file,
                                    fdr_threshold=fdr_threshold, results_filename=SAGE_RESULTS_FILENAME,
                                    tmt_filename=SAGE_TMT_FILENAME, intensity_prefix=SAGE_INTENSITY_PREFIX,
                                    fdr_method=sage_fdr_method, score_column=SAGE_SCORE_COLUMN,
                                    decoy_regex=sage_decoy_regex,
                                    mod_name=sage_mod_name,
                                    map_all_proteins=sage_map_all_proteins,
                                    min_hits_for_fdr_calc=min_hits_for_fdr_calc)
            if annot_df is None or annot_df.empty:
                logger.error('Sage preprocessing produced no annotated PSMs. Exiting.')
                sys.exit(1)
            annot_df.to_pickle(annotated_pickle_path)
            logger.info(f'The dataframe with Sage annotation is saved in {annotated_pickle_path}')
        else:
            # Step 1: unimod_df
            unimod_csv_path = os.path.join(output_dir, 'unimod.csv')
            unimod_df = safe_execute(logger, "Processing AA_stat results", create_unimod_dataframe, interpretation_file, xml_file)
            if unimod_df is not None:
                unimod_df.to_csv(unimod_csv_path, index=False)
                logger.info(f"Unimod shift annotation saved in {unimod_csv_path}")
            else:
                sys.exit(1)

            # Step 2: catalogue and UniMod patterns are independent caches.
            # --recalc_results must not rebuild an existing catalogue merely
            # because the smaller unimod_search.csv cache is absent.
            cataloque_csv_path = os.path.join(output_dir, 'cataloque.csv')
            unimod_search_csv_path = os.path.join(output_dir, 'unimod_search.csv')
            cataloque_exists = os.path.isfile(cataloque_csv_path)
            unimod_search_exists = os.path.isfile(unimod_search_csv_path)
            if cataloque_exists:
                logger.info(f"Reusing existing catalogue: {cataloque_csv_path}")
            else:
                cataloque, unimod_search = safe_execute(
                    logger, "Generate a table with peptide identifications based on AA_stat results",
                    cataloque_create, unimod_df, name_of_modification, type_of_modification,
                    data_dir, localization_score_threshold)
                if cataloque is None or unimod_search is None:
                    sys.exit(1)
                cataloque.to_csv(cataloque_csv_path, index=False)
                logger.info(f"The catalog is saved in {cataloque_csv_path}.")
                if not unimod_search_exists:
                    unimod_search.to_csv(unimod_search_csv_path, index=False)
                    unimod_search_exists = True
                del cataloque, unimod_search

            if not unimod_search_exists:
                unimod_search = safe_execute(
                    logger, "Restore UniMod search patterns without rebuilding catalogue",
                    unimod_search_create, unimod_df, name_of_modification,
                    type_of_modification)
                if unimod_search is None:
                    sys.exit(1)
                unimod_search.to_csv(unimod_search_csv_path, index=False)
                logger.info(f"UniMod search patterns saved in {unimod_search_csv_path}; "
                            "the existing catalogue was not rebuilt.")
                del unimod_search
            del unimod_df

            # Upgrade older catalogues only when a missing mod_AA value can
            # actually be derived. Compatible caches are not rewritten.
            cataloque = pd.read_csv(cataloque_csv_path, low_memory=False)
            needs_mod_aa_upgrade = 'mod_AA' not in cataloque.columns
            if not needs_mod_aa_upgrade and 'Modification' in cataloque.columns:
                extracted_aa = (cataloque['Modification'].astype('string')
                                .str.split('@', n=1).str[1])
                needs_mod_aa_upgrade = bool((cataloque['mod_AA'].isna()
                                             & extracted_aa.notna()).any())
            if needs_mod_aa_upgrade:
                cataloque = add_modification_amino_acid(cataloque)
                cataloque.to_csv(cataloque_csv_path, index=False)
                logger.info("Added missing mod_AA values to the cached catalogue.")
            del cataloque

            # Step 3: all_psms_df
            all_psms_pickle_path = os.path.join(output_dir, 'pepxml_psms.pickle')
            unique_mass_psms_pickle_path = os.path.join(output_dir, 'unique_mass_psms.pickle')
            if os.path.exists(all_psms_pickle_path):
                logger.info(f"PSMs files already exist in {all_psms_pickle_path}")
            else:
                cataloque = pd.read_csv(cataloque_csv_path)
                unimod_search = pd.read_csv(unimod_search_csv_path)
                if sage_open_search:
                    psm_res = safe_execute(
                        logger, "processing Sage result files",
                        process_sage_files, cataloque, sage_dir,
                        mass_tolerance, fdr_threshold, nproc,
                        min_hits_for_fdr_calc, default_hyperscore_threshold,
                        default_expect_threshold,
                        decoy_regex=sage_decoy_regex,
                        results_filename=SAGE_RESULTS_FILENAME,
                        score_column=SAGE_SCORE_COLUMN,
                        rt_column=sage_rt_column,
                        pep_column=sage_pep_column)
                else:
                    psm_res = safe_execute(
                        logger, "processing pepXML files",
                        process_pepxml_files, cataloque, pepxml_dir,
                        mass_tolerance, fdr_threshold, nproc,
                        min_hits_for_fdr_calc, default_hyperscore_threshold, default_expect_threshold,
                        decoy_regex=msfragger_decoy_regex,
                        temp_dir=os.path.join(output_dir, 'temp_pepxml_candidates'))
                if psm_res is None:
                    sys.exit(1)
                all_psms_df, cataloque, results_unique_mods = psm_res
                all_psms_df = safe_execute(logger, "FASTA concat", fasta_concat, all_psms_df, fasta_file)
                cataloque = safe_execute(logger, "FASTA concat", fasta_concat, cataloque, fasta_file)
                if all_psms_df is not None:
                    all_psms_df.to_pickle(all_psms_pickle_path)
                    logger.info(f"Final save to file: {all_psms_pickle_path}")
                    logger.info(f"Found {len(all_psms_df)} PSMs from pepXML files.")
                else:
                    sys.exit(1)
                if cataloque is not None:
                    cataloque.to_csv(cataloque_csv_path, index=False)
                else:
                    logger.error('Was not updated cataloque.')
                if results_unique_mods is not None:
                    results_unique_mods.to_pickle(unique_mass_psms_pickle_path)
                    del results_unique_mods
                else:
                    logger.error('Was not created unique_mass_df.')

            psms_zero_path = os.path.join(output_dir, 'psms_zero.pickle')
            psm_filtered_path = os.path.join(output_dir, 'psm_filtered.pickle')
            unimod_search = pd.read_csv(unimod_search_csv_path)
            if os.path.exists(psm_filtered_path) and os.path.exists(psms_zero_path):
                logger.info(f"PSMs filtered files already exist in {psm_filtered_path}")
            else:
                all_psms_df = pd.read_pickle(all_psms_pickle_path)
                cataloque = pd.read_csv(cataloque_csv_path)
                merge_res = safe_execute(
                    logger, "merge cataloque and pepxml dfs",
                    spectra_merge, cataloque, all_psms_df, unimod_search,
                    max_ref_psms_per_protein_file=max_ref_psms_per_protein_file
                )
                del cataloque
                del all_psms_df
                _release_memory()   # return the freed heap pages to the OS
                if merge_res is None:
                    sys.exit(1)
                psm_filtered, psms_zero = merge_res
                if psm_filtered is not None:
                    psm_filtered.to_pickle(psm_filtered_path)
                    logger.info(f"Found {len(psm_filtered)} filtered PSMs from pepXML files.")
                    del psm_filtered
                else:
                    sys.exit(1)
                if psms_zero is not None:
                    psms_zero.to_pickle(psms_zero_path)
                    del psms_zero

            # Step 4: filtered_df
            filtered_psms_pickle_path = os.path.join(output_dir, 'filtered_psms.pickle')
            if os.path.exists(filtered_psms_pickle_path):
                logger.info(f"Loading existing filtered PSMs from {filtered_psms_pickle_path}")
            else:
                all_psms_df = pd.read_pickle(psm_filtered_path)
                all_psms_df['mod_name'] = all_psms_df['mod_name'].apply(
                    lambda x: 'Glu' if isinstance(x, str) and '-Glu-' in x else x)
                all_psms_df["position_mod2"] = all_psms_df.apply(
                    lambda row: map_mod_position(row["peptide_x"], row["position_mod"], row["peptide_y"]),
                    axis=1
                )
                all_psms_df['for_prediction'] = all_psms_df.apply(
                    lambda row: str(row['position_mod2']) + '|' + row['mod_name'],
                    axis=1
                )
                filtered_df = safe_execute(logger, "prediction RT", prediction_rt, all_psms_df)
                if filtered_df is None:
                    # RT calibration impossible (e.g. too few calibration
                    # PSMs): keep ALL PSMs without RT-outlier filtering
                    # instead of losing the whole peptide set.
                    logger.warning("RT prediction unavailable — keeping all PSMs "
                                   "without RT-outlier filtering.")
                    filtered_df = all_psms_df
                filtered_df.to_pickle(filtered_psms_pickle_path)
                logger.info(f"Predicted RT saved in {filtered_psms_pickle_path}")
                del filtered_df
                del all_psms_df


            # Step 5: filtered_df_with_intens
            intens_pickle_path = os.path.join(output_dir, 'filtered_pms_intens.pickle')
            intens_zero_path = os.path.join(output_dir, 'pms_zero_intens.pickle')
            if os.path.exists(intens_pickle_path):
                logger.info(f"Intensities data already exist in {intens_pickle_path}")
            elif sage_open_search:
                # Sage quantifies the TMT reporters itself: join the tmt_*
                # columns of tmt.tsv by (file_name, scan) instead of the
                # mzML extraction. The pickles keep the MSFragger names so
                # the annotation step below stays cache-compatible.
                filtered_df = pd.read_pickle(filtered_psms_pickle_path)
                psms_zero = pd.read_pickle(psms_zero_path)
                filtered_df = safe_execute(logger, "TMT reporter intensities from tmt.tsv",
                                           merge_sage_tmt, filtered_df, sage_dir,
                                           tmt_filename=SAGE_TMT_FILENAME,
                                           intensity_prefix=SAGE_INTENSITY_PREFIX)
                if filtered_df is None: sys.exit(1)
                filtered_df.to_pickle(intens_pickle_path)
                del filtered_df
                psms_zero = safe_execute(logger, "TMT reporter intensities from tmt.tsv (reference PSMs)",
                                         merge_sage_tmt, psms_zero, sage_dir,
                                         tmt_filename=SAGE_TMT_FILENAME,
                                         intensity_prefix=SAGE_INTENSITY_PREFIX)
                if psms_zero is None: sys.exit(1)
                psms_zero.to_pickle(intens_zero_path)
                logger.info(f"The dataframe with intensities is saved in {intens_pickle_path}")
                del psms_zero
                _release_memory()
            else:
                filtered_df = pd.read_pickle(filtered_psms_pickle_path)
                psms_zero = pd.read_pickle(psms_zero_path)
                # concat already copies; no need for .copy() on the slices
                cataloque = pd.concat([filtered_df[['file_name','index spectrum']],
                                       psms_zero[['file_name','index spectrum']]], ignore_index = True
                                     ).drop_duplicates()
                del psms_zero
                results_df = safe_execute(logger, "intensities from mzML", intensity, mzml_dir, cataloque, output_dir, nproc)
                del cataloque
                if results_df is not None:
                    filtered_df = filtered_df.merge(results_df, how = 'left',on=['file_name','index spectrum'])
                    filtered_df.to_pickle(intens_pickle_path)
                    del filtered_df
                    psms_zero = pd.read_pickle(psms_zero_path)
                    psms_zero = psms_zero.merge(results_df, how = 'left', on=['file_name','index spectrum'])
                    psms_zero.to_pickle(intens_zero_path)
                    logger.info(f"The dataframe with intensities is saved in {intens_pickle_path}")
                    del psms_zero
                    del results_df      # was kept alive through the next stage
                    _release_memory()
                else:
                    sys.exit(1)

            # Step 6: shared PSM annotation schema for both search engines
            annotated_pickle_path = os.path.join(output_dir, 'annotated_df.pickle')
            if os.path.exists(annotated_pickle_path):
                logger.info(f"Loading existing annotated data from {annotated_pickle_path}")
            else:
                annot_df = safe_execute(
                    logger, "annotation of reporter intensities",
                    _assemble_annotated_psms, intens_pickle_path, intens_zero_path,
                    sage_open_search, type_tmt, output_dir, nproc)
                if annot_df is None:
                    sys.exit(1)
                annot_df.to_pickle(annotated_pickle_path)
                logger.info(f"The dataframe with annotation is saved in {annotated_pickle_path}")

        # Step 7: Statistics
        norm_df_path = os.path.join(output_dir, "normalization_df.pickle")
        norm_meta_path = norm_df_path + ".meta.json"

        def _run_normalization():
            """(Re)build the cached normalized table from annotated_df.pickle."""
            if not os.path.exists(annotated_pickle_path):
                logger.error(f"Cannot (re)build the normalized table: "
                             f"{annotated_pickle_path} not found. Re-run the "
                             f"annotation step (remove .stats_complete and use "
                             f"--recalc_results with the upstream files present).")
                sys.exit(1)
            logger.info("Start normalization.")
            annot_df = pd.read_pickle(annotated_pickle_path)
            # Modifications excluded from the analysis (from config, plain
            # substring match, no regex). The rows are NOT dropped here:
            # they are FLAGGED so their sites can still be annotated against
            # the PTM databases; an exact database match (in_iPTM/in_dbPTM)
            # reinstates them, the rest is removed right before the
            # statistics (see the excluded-modifications block below).
            if 'Modification' in annot_df.columns and exclude_modifications:
                annot_df['excluded'] = False
                for ex_mod in exclude_modifications:
                    annot_df['excluded'] = (
                        annot_df['excluded']
                        | annot_df['Modification'].str.contains(
                            ex_mod, regex=False, na=False))
                logger.info(f"Excluded modifications {exclude_modifications}: "
                            f"{int(annot_df['excluded'].sum())} PSM row(s) "
                            f"flagged (kept for the DB annotation; dropped "
                            f"before the statistics unless DB-confirmed).")
            annot_df.reset_index(drop=True, inplace=True)

            # Sample annotation must run BEFORE normalization: it creates the
            # 'batch' column that tmt_normalization uses for within-plex channel
            # centering and cross-batch alignment (without it each file would be
            # treated as its own plex).
            if search_engine == 'sage' and not sage_open_search:
                # Sage preprocessing is already sample-annotated; keep TMT_group*/mix_channels.
                if 'batch' not in annot_df.columns:
                    logger.error("Sage preprocessing did not produce a 'batch' column. Exiting.")
                    sys.exit(1)
                annot_df['batch'] = annot_df['batch'].astype(int)
            elif sage_open_search:
                # Sage open search: the grouping file matches the FULL Sage
                # filenames (incl. .mzML) and provides the batch column, so
                # the Sage variant of sample annotation is used (the
                # MSFragger one parses the batch out of the file name).
                annot_df = safe_execute(logger, "annotation of samples", samples_annotation_sage,
                                        annot_df, group_df_link)
                if annot_df is None or annot_df.empty: sys.exit(1)
            else:
                annot_df = safe_execute(logger, "annotation of samples", samples_annotation,
                                        annot_df, group_df_link)
                if annot_df is None: sys.exit(1)

            norm_df = safe_execute(logger, "normalization", tmt_normalization, annot_df,
                                   intensity_prefix=norm_intensity_prefix,
                                   min_fraction_valid=norm_min_fraction_valid,
                                   normalize_target=norm_target,
                                   type_experiment=type_experiment)
            if norm_df is None: sys.exit(1)
            norm_df.to_pickle(norm_df_path)
            with open(norm_meta_path, "w", encoding="utf-8") as fh:
                json.dump({"grouping": _grouping_signature(group_df_link)}, fh)
            del annot_df
            del norm_df

        # The cached normalized table embeds the TMT_group* annotation of the
        # grouping file. Reuse it only when the grouping file is unchanged AND
        # recalculation was not forced — otherwise a grouping-file edit (e.g.
        # a third experimental group added) would silently produce the old,
        # incomplete set of contrasts.
        if not _norm_cache_reusable(norm_df_path, norm_meta_path, group_df_link,
                                    force_recalc=args.recalc_results):
            if os.path.exists(norm_df_path):
                logger.info("Grouping file changed or recalculation forced — "
                            "re-running sample annotation and normalization.")
            _run_normalization()

        is_phospho_experiment = type_experiment.strip().lower() == 'phospho enrichment'

        # FASTA sequences are loaded once for residue-aware glycan typing.
        @lru_cache(maxsize=1)
        def _fasta_dict():
            try:
                return load_fasta_dict(fasta_file) if fasta_file else {}
            except Exception as e:
                logger.warning(f"Could not load the FASTA for glycan "
                               f"residue typing: {e}")
                return {}

        def _prepare_stats_df(df):
            """Bring the loaded normalized table to the type-level vocabulary.

            Applies the config modification_aliases, splits 'Mod@AA' labels
            into the type-level 'Modification' plus the 'mod_AA' column and —
            for the whole-proteome branch — reassigns every modification
            TYPE to its normalized PTM class via normalize_mod ('Phospho' ->
            'Phosphorylation', 'Methyl'/'di-Methylation' -> 'Methylation',
            'SNO' -> 'S-Nitrosylation', ...). The type reassignment is NOT
            tied to db_annotation: it is a fixed part of the modification
            vocabulary and happens on EVERY run. Only SITE positions are
            db_annotation/iptmnet_rescue-dependent (see the iPTMnet block).
            """
            # modification aliases from the config: comma-separated
            # "regex_pattern=replacement" pairs
            if 'Modification' in df.columns and modification_aliases:
                for alias in re.split(r'\s*,\s*', modification_aliases):
                    if '=' in alias:
                        pattern, repl = alias.split('=', 1)
                        df['Modification'] = df['Modification'].str.replace(
                            pattern.strip(), repl.strip(), regex=True)

            # Type-level modification vocabulary: from here on ALL computations
            # and intermediate steps (funnel, DB annotation, per-mod grouping,
            # statistics) operate on the modification TYPE only, without the
            # amino-acid binding. The labelled amino acid is kept in the
            # separate 'mod_AA' column and reappears in the result tables
            # ('Methyl@K' -> 'Methyl' + 'K'). Split only once — a label may
            # carry several residues ('Hex@T@N' -> 'Hex' + 'T@N').
            if 'Modification' in df.columns:
                df = add_modification_amino_acid(df, split_modification=True)

            # Glycan-composition labels without a residue suffix ('Hex',
            # 'HexNAc', ...) cannot be linkage-typed from the label alone —
            # they would survive normalization as pseudo-types and fragment
            # the per-modification statistics. Take the residue from the
            # FASTA at the site position (N -> N-Glycosylation, S/T ->
            # O-Glycosylation) BEFORE the class mapping below.
            if not is_phospho_experiment and 'Modification' in df.columns:
                df = fill_glycan_residues_from_fasta(df, _fasta_dict())

            # Reassign the modification types to normalized PTM classes —
            # ALWAYS (independent of db_annotation). 'reference' and
            # already-normalized labels pass through unchanged. The mapping
            # is residue-aware via the 'mod_AA' column, so glycan composition
            # labels are linkage-typed as well ('Hex'@N -> N-Glycosylation,
            # 'HexNAc'@S -> O-Glycosylation, 'Hex'@T@N -> N-Glycosylation).
            if not is_phospho_experiment and 'Modification' in df.columns:
                _before = df['Modification']
                _mapped = normalize_mod_types(
                    _before, df['mod_AA'] if 'mod_AA' in df.columns else None)
                df['Modification'] = _mapped.astype('string')
                # Report the mapping per unique OLD type. Do NOT zip two
                # independent unique() lists here: several labels may collapse
                # into one class ('Acetyl'+'Acetylhypusine' -> 'Acetylation',
                # 'Methyl'+'di-Methylation' -> 'Methylation'); the mapped
                # unique list is then shorter and every reported pair after
                # the collapse point would be misaligned by one position.
                _changed = {}
                for _old, _new in zip(_before, _mapped):
                    if pd.notna(_old) and pd.notna(_new) and _old != _new:
                        _changed.setdefault(str(_old), set()).add(str(_new))
                _changed = {k: (sorted(v) if len(v) > 1 else next(iter(v)))
                            for k, v in _changed.items()}
                if _changed:
                    logger.info(f"Modification types reassigned to normalized PTM "
                                f"classes (db_annotation-independent): {_changed}")
            return df

        def _n_modified_rows(df):
            """Rows carrying a real modification (not the 'reference' label)."""
            if 'Modification' not in df.columns:
                return 0
            return int((df['Modification'].notna()
                        & (df['Modification'] != 'reference')).sum())

        logger.info("Start calculating statistics.")
        if os.path.exists(norm_df_path):
            stats_df = _prepare_stats_df(pd.read_pickle(norm_df_path))
        else:
            logger.error(f"Normalized data not found at {norm_df_path}.")
            sys.exit(1)

        # A cached normalized table may predate the excluded-modification
        # flagging: older versions DROPPED the excluded PSM rows before
        # normalization, so the DB-match reinstatement cannot find them.
        # Rebuild the cache once to restore them as flagged rows.
        if (exclude_modifications and 'Modification' in stats_df.columns
                and 'excluded' not in stats_df.columns):
            logger.info("The cached normalized table predates the "
                        "exclude_modifications flagging — rebuilding it once "
                        "so excluded sites are DB-annotated and, on an exact "
                        "database match, reinstated.")
            _run_normalization()
            stats_df = _prepare_stats_df(pd.read_pickle(norm_df_path))

        # Guard against an empty/poisoned normalization cache: with zero
        # modified PSMs the statistics step would run vacuously and STILL
        # write the .stats_complete marker, poisoning every subsequent run.
        # Regenerate the cache once from annotated_df.pickle; if it comes
        # back empty again, stop loudly WITHOUT writing the marker.
        if not is_phospho_experiment and _n_modified_rows(stats_df) == 0:
            logger.warning(f"The normalized table at {norm_df_path} contains no "
                           "modified PSMs — the cache is stale or was produced from "
                           "a broken intermediate state. Re-running sample "
                           "annotation and normalization from annotated_df.pickle.")
            _run_normalization()
            stats_df = _prepare_stats_df(pd.read_pickle(norm_df_path))
            if _n_modified_rows(stats_df) == 0:
                _ref_n = (int((stats_df['Modification'] == 'reference').sum())
                          if 'Modification' in stats_df.columns else 'n/a')
                _mod_vals = (sorted(stats_df['Modification'].dropna().unique())[:10]
                             if 'Modification' in stats_df.columns else 'n/a')
                logger.error(
                    f"Still no modified PSMs after regenerating the normalized "
                    f"table (rows={len(stats_df)}, reference rows={_ref_n}, "
                    f"Modification values sample={_mod_vals}). Check the grouping "
                    f"file (file_name/batch must match the TMT channel table) and "
                    f"annotated_df.pickle. The .stats_complete marker was NOT "
                    f"written — fix the inputs and re-run.")
                sys.exit(1)
            logger.info(f"Regenerated normalized table: {_n_modified_rows(stats_df)} "
                        f"modified PSM rows recovered.")

        # Merge isotope-error mass-bin variants into the base modification:
        # AA_stat reports e.g. +80.9697 (= phospho +79.9667 + one 13C) as a
        # separate bin whose catalogue peptides carry the SHIFTED bracket
        # mass. Position identity — (Modification, protein, position) in
        # both the aggregate statistics and the DB annotations — is immune
        # to this, but the peptide-level median
        # statistics modes would otherwise fragment one site into several
        # peptide rows; after the rewrite the isotope-variant PSMs also
        # aggregate into the same site there. Runs on the type-level
        # vocabulary, after _prepare_stats_df, so both variants carry the
        # same Modification.
        stats_df = unify_isotope_error_peptides(stats_df)

        # --- identification catalogue: the master site set ----------------
        # cataloque.csv holds ALL identified modified peptides (AA_stat +
        # pepXML confirmation); the quantified table (stats_df) is a filtered
        # subset of it (RT/mzML/exclude-modification/normalization funnel).
        # Database annotation and the identification summaries must therefore
        # be based on the catalogue, not on the quantified subset.
        catalogue_sites = pd.DataFrame()
        if not is_phospho_experiment and (search_engine != 'sage' or sage_open_search):
            catalogue_sites = load_catalogue_sites(
                os.path.join(output_dir, 'cataloque.csv'),
                exclude_modifications=exclude_modifications,
                modification_aliases=modification_aliases,
                fasta_file=fasta_file)

        # Funnel check: every catalogue modification must reach the
        # statistical analysis. Modifications absent from stats_df lost all
        # their PSMs in the quantification funnel (RT outliers, missing mzML
        # intensities, exclude_modifications) — log them explicitly instead
        # of silently skipping.
        if (not catalogue_sites.empty
                and {'Modification', 'modified_peptide_x'} <= set(stats_df.columns)):
            cat_mods = set(catalogue_sites['Modification'].dropna().unique())
            stat_mods = set(stats_df.loc[stats_df['Modification'] != 'reference',
                                         'Modification'].dropna().unique())
            n_cat_pep = catalogue_sites['modified_peptide_x'].nunique()
            n_stat_pep = stats_df.loc[stats_df['Modification'] != 'reference',
                                      'modified_peptide_x'].nunique()
            logger.info(f"Identification funnel: catalogue={n_cat_pep} unique "
                        f"modified peptides ({len(cat_mods)} modification types) -> "
                        f"quantified table={n_stat_pep} unique modified peptides "
                        f"({len(stat_mods)} modification types).")
            missing_mods = sorted(cat_mods - stat_mods)
            if missing_mods:
                logger.warning(f"Modifications from the catalogue without "
                               f"quantified PSMs (not testable, DB-annotated "
                               f"only): {missing_mods}")

        # Input for the database annotations (iPTMnet/dbPTM/SIGNOR): ALL
        # identified sites — the full catalogue plus the quantified table.
        # The union with stats_df also covers rescued positions, so the
        # merge into stats_df still matches after iptmnet_rescue (rebuilt
        # after the rescue, see below). Reference rows are excluded: the
        # annotation functions themselves annotate NON-reference
        # modifications only, and reference keys (position 0) would make the
        # cache-coverage check fail on every rerun (the cached annotation
        # never contains them), forcing a full re-fetch each time.
        # Position identity for the annotators is (id_prot,
        # position_in_protein, Modification), matching the catalogue; the
        # peptide is only a representative observation, and mod_AA feeds
        # residue-aware normalization.
        _db_input_keys = ['id_prot', 'position_in_protein',
                          'modified_peptide_x', 'observed_peptides',
                          'Modification', 'mod_AA']
        # Filled after iPTMnet rescue.  dbPTM must annotate the CURRENT site
        # coordinates, not both the catalogue's original position and its
        # rescued replacement (which previously inflated dbptm_positions.csv).
        iptmnet_position_map = {}

        def build_db_annotation_input():
            required_keys = set(_db_input_keys) - {'observed_peptides'}
            if (is_phospho_experiment
                    or not required_keys <= set(stats_df.columns)):
                return stats_df
            # 'excluded' (sites flagged by exclude_modifications) is carried
            # into the DB annotations when present, so the annotation tables
            # mark the excluded sites instead of silently omitting them.
            with_excl = ('excluded' in catalogue_sites.columns
                         or 'excluded' in stats_df.columns)
            keys = _db_input_keys + (['excluded'] if with_excl else [])
            quant_sites = (stats_df
                           .loc[stats_df['Modification'] != 'reference']
                           .reindex(columns=keys))
            cat_sites = catalogue_sites.reindex(columns=keys)
            if iptmnet_position_map and not cat_sites.empty:
                # Apply the same original -> rescued coordinate replacement to
                # catalogue-only sites before the union with stats_df.  The
                # cache loader will also prune stale original-coordinate rows.
                cat_keys = _site_key_series(cat_sites)
                cat_sites['position_in_protein'] = [
                    iptmnet_position_map.get(k, p)
                    for k, p in zip(cat_keys, cat_sites['position_in_protein'])]
            # Keep every residue interpretation of a modification type.  The
            # same raw label can normalize to several PTM classes depending on
            # mod_AA (for example Hex@N -> N-Glycosylation and Hex@S ->
            # O-Glycosylation).  Deduplicating only by (protein, position,
            # Modification) discarded all but the first interpretation BEFORE
            # aggregate_site_labels could match every class against the DBs.
            # Peptide strings are observational detail and need not make extra
            # rows: id + position + type + residue identifies one label.
            out = pd.concat([cat_sites, quant_sites], ignore_index=True)
            if with_excl:
                out['excluded'] = out['excluded'].fillna(False).astype(bool)
            return out.drop_duplicates(subset=['id_prot', 'position_in_protein',
                                               'Modification', 'mod_AA'])

        if is_phospho_experiment:
            # Phospho-enrichment preparations — hoisted ahead of the
            # database annotations so they can consume this table too:
            #  - sage tables use the sage column names (protein/peptide/
            #    scannr); the DB annotators (iPTMnet/dbPTM/SIGNOR) expect
            #    the canonical ones (id_prot/modified_peptide_x/spectrum_y).
            #    Aliases are added WITHOUT dropping the originals —
            #    statistics() prefers the canonical name when both exist,
            #    so the statistical branch is unaffected.
            #  - reference-based filtering is not applicable: enrichment
            #    data have no reference peptides.
            for _dst, _src in {'id_prot': 'protein',
                               'modified_peptide_x': 'peptide',
                               'spectrum_y': 'scannr'}.items():
                # Alias is (re)built when the canonical column is absent OR
                # present but entirely empty (a stale/placeholder column
                # would otherwise silently disable the DB annotations).
                _needs_alias = (_dst not in stats_df.columns
                                or stats_df[_dst].isna().all())
                if _needs_alias and _src in stats_df.columns:
                    stats_df[_dst] = stats_df[_src]
                elif _needs_alias:
                    logger.warning(f"Enrichment table has neither '{_dst}' nor "
                                   f"'{_src}'; database annotation may be skipped.")
            if 'Modification' not in stats_df.columns:
                stats_df['Modification'] = sage_mod_name if search_engine == 'sage' else 'Phospho'
            if 'peptide_clean' not in stats_df.columns and 'peptide' in stats_df.columns:
                stats_df['peptide_clean'] = stats_df['peptide'].astype(str).str.replace(r'[^A-Z]', '', regex=True)
            if 'isotope_error' not in stats_df.columns:
                stats_df['isotope_error'] = 0
            # The site residue is not encoded in the enrichment modification
            # label ('Phospho', not 'Phospho@S'): recover it from the FASTA
            # at position_in_protein so the mod_AA annotation column (and
            # the residue-aware DB matching downstream) is informative.
            if ('mod_AA' not in stats_df.columns
                    or stats_df['mod_AA'].isna().all()):
                _fd = _fasta_dict()
                if _fd and {'id_prot', 'position_in_protein'} <= set(stats_df.columns):
                    _seqs = stats_df['id_prot'].astype(str).map(_fd)
                    _poss = pd.to_numeric(stats_df['position_in_protein'],
                                          errors='coerce')
                    stats_df['mod_AA'] = pd.Series(
                        [(s[int(p) - 1] if isinstance(s, str) and np.isfinite(p)
                          and 1 <= int(p) <= len(s) else pd.NA)
                         for s, p in zip(_seqs, _poss)],
                        index=stats_df.index, dtype='string')
                    logger.info("Site residues recovered from the FASTA into "
                                "'mod_AA' for the enrichment table.")

            # Same isotope-error unification as above, repeated after the
            # enrichment aliases were (re)built — a no-op when the peptide
            # strings carry exact masses (Sage) or no brackets at all.
            stats_df = unify_isotope_error_peptides(stats_df)

        db_annotation_input = build_db_annotation_input()

        # One shared isoform/canonical alignment map for iPTMnet, dbPTM and
        # SIGNOR. It remains valid after position rescue because complete
        # forward/inverse maps are cached for every aligned isoform.
        canonical_mapper = None
        if db_annotation or dbptm_annotation or signor_annotation:
            canonical_mapper = CanonicalCoordinateMapper(_fasta_dict())
            if {'id_prot', 'position_in_protein'} <= set(db_annotation_input.columns):
                canonical_mapper.prepare(db_annotation_input['id_prot'].dropna().unique())

        # --- shared UniProt accession-mapping cache -----------------------
        # Obsolete/secondary UniProt accessions (unknown to iPTMnet/dbPTM/
        # SIGNOR) are resolved ONCE through the UniProt ID-mapping API by
        # whichever database annotation meets them first and are stored in
        # output_dir/uniprot_idmap.csv; all later annotations then query
        # their databases with the current accession directly and relabel
        # the results back to the original ids.
        idmap_path = os.path.join(output_dir, 'uniprot_idmap.csv')
        if args.recalc_results and os.path.isfile(idmap_path):
            os.remove(idmap_path)  # force re-resolution of obsolete accessions

        # --- site annotation via iPTMnet (runs BEFORE statistics) ---
        # db_annotation=True: ALL identified unique sites (the full catalogue
        # plus the quantified table — db_annotation_input) are annotated
        # against iPTMnet and the FASTA; the result is cached in
        # output_dir/iptmnet_positions.csv. The cache is INCREMENTAL (same
        # loader as dbPTM): rows absent from the current input are pruned,
        # newly appearing sites are annotated and appended; use
        # --recalc_results for a full re-fetch (e.g. after an iPTMnet
        # release update).
        # When the annotation is available, rescued_ptm_type refines the
        # modification TYPE of every matched site — ALWAYS (type reassignment
        # is not tied to db_annotation; normalize_mod in _prepare_stats_df
        # already mapped the labels of unmatched sites). Only SITE positions
        # are gated: iptmnet_rescue=True replaces position_in_protein with
        # the rescued position; False — positions stay original and the
        # annotation columns (in_iPTM, perhapse_*) are informational only.
        # For phospho-enrichment data the annotation runs as well, but is
        # INFORMATIONAL only (no type refinement, no position rescue — see
        # the is_phospho_experiment branch below).
        if db_annotation:
            annotation_path = os.path.join(output_dir, 'iptmnet_positions.csv')
            cres = _load_or_compute_annotation_incremental(
                annotation_path, annotate_sites_with_iptmnet,
                (db_annotation_input,),
                dict(fasta_file=fasta_file, window=iptmnet_window,
                     max_workers=nproc, output_dir=output_dir,
                     iptmnet_source=iptmnet_source,
                     canonical_mapper=canonical_mapper),
                db_annotation_input, recalc=args.recalc_results,
                required_columns=COORDINATE_COLUMNS)
            if cres is None:
                logger.warning("iPTMnet annotation produced no results; using original positions.")

            if cres is not None and is_phospho_experiment:
                # Phospho enrichment: iPTMnet annotation is INFORMATIONAL
                # only (in_iPTM / perhapse_*). Position rescue and
                # modification-type refinement are NOT applied: with no
                # reference peptides the identified site itself is the
                # quantified entity, and re-typing/re-positioning it would
                # break the one-to-one link between the quantified rows and
                # the site keys used by the enrichment statistics below.
                cres = _collapse_site_key_rows(cres, context='iPTMnet: ')
                cres['position_in_protein'] = pd.to_numeric(
                    cres['position_in_protein'], errors='coerce').astype('Int64')
                stats_df['position_in_protein'] = pd.to_numeric(
                    stats_df['position_in_protein'], errors='coerce').astype('Int64')
                _iptm_cols = ['id_prot', 'position_in_protein', 'Modification',
                              'in_iPTM', 'perhapse_in_iPTM', 'perhapse_position',
                              'perhapse_ptm_type']
                for _c in ('perhapse_database_protein', 'perhapse_database_position',
                           'perhapse_database_coordinate_system'):
                    if _c in cres.columns:
                        _iptm_cols.append(_c)
                # Preserve every site class and the exact per-class evidence in
                # the final table; old caches may not contain these columns.
                for _c in ('all_ptm_classes', 'iptm_ptm_types',
                           'matched_ptm_classes'):
                    if _c in cres.columns:
                        _iptm_cols.append(_c)
                for _c in COORDINATE_COLUMNS:
                    if _c in cres.columns and _c not in stats_df.columns:
                        _iptm_cols.append(_c)
                stats_df = stats_df.merge(
                    cres[_iptm_cols], how='left',
                    on=['id_prot', 'position_in_protein', 'Modification'])
            elif cres is not None:
                cres = _collapse_site_key_rows(cres, context='iPTMnet: ')
                cres['position_in_protein'] = cres['position_in_protein'].astype('int')
                stats_df['position_in_protein'] = stats_df['position_in_protein'].astype('int')
                _iptm_cols = ['id_prot', 'position_in_protein', 'Modification',
                              'in_iPTM', 'perhapse_in_iPTM', 'perhapse_position',
                              'perhapse_ptm_type', 'rescued_position',
                              'rescued_ptm_type']
                for _c in ('perhapse_database_protein', 'perhapse_database_position',
                           'perhapse_database_coordinate_system'):
                    if _c in cres.columns:
                        _iptm_cols.append(_c)
                # Multi-class/detail columns exist only in freshly computed
                # annotations (old caches may lack them).  n_label_classes is
                # temporary; the class lists and matched classes stay in the
                # final annotation table.
                for _c in ('n_label_classes', 'all_ptm_classes',
                           'iptm_ptm_types', 'matched_ptm_classes'):
                    if _c in cres.columns:
                        _iptm_cols.append(_c)
                for _c in COORDINATE_COLUMNS:
                    if _c in cres.columns and _c not in stats_df.columns:
                        _iptm_cols.append(_c)
                stats_df = stats_df.merge(
                    cres[_iptm_cols], how='left',
                    on=['id_prot', 'position_in_protein', 'Modification'])

                stats_df = stats_df.drop_duplicates(
                    subset=['id_prot', 'position_in_protein', 'modified_peptide_x', 'Modification',
                            'spectrum_y', 'rescued_position', 'rescued_ptm_type'])

                # Type refinement from the database annotation: a matched
                # iPTMnet entry knows the PTM class at least as well as the
                # raw search label. 'reference' rows are never touched, and
                # unmatched sites keep the normalize_mod class.
                # Sites with SEVERAL pooled interpretation labels are the
                # exception: the rescued type confirms only ONE of the
                # site's labels, so rows carrying the OTHER labels keep
                # their own modification type — distinct (Modification,
                # protein, position) sites at the same residue must remain
                # distinct sites.
                _type_mask = (stats_df['rescued_ptm_type'].notna()
                              & (stats_df['Modification'] != 'reference'))
                if 'n_label_classes' in stats_df.columns:
                    _type_mask &= (stats_df['n_label_classes'].fillna(1) <= 1)
                if _type_mask.any():
                    stats_df.loc[_type_mask, 'Modification'] = \
                        stats_df.loc[_type_mask, 'rescued_ptm_type'].astype('string')

                # Position rescue — ONLY under iptmnet_rescue=True (sites are
                # reassessed exclusively via this parameter).
                if iptmnet_rescue:
                    logger.info("iptmnet_rescue=True: rescued positions replace the original ones.")
                    _pos_mask = (stats_df['rescued_position'].notna()
                                 & (stats_df['Modification'] != 'reference'))
                    if _pos_mask.any():
                        stats_df.loc[_pos_mask, 'position_in_protein'] = \
                            stats_df.loc[_pos_mask, 'rescued_position']
                    stats_df['position_in_protein'] = stats_df['position_in_protein'].astype('int')
                    iptmnet_position_map = {
                        k: int(round(float(new_pos)))
                        for k, new_pos in zip(_site_key_series(cres),
                                              cres['rescued_position'])
                        if k is not None and pd.notna(new_pos)
                    }
                else:
                    logger.info("iptmnet_rescue=False: keeping the original positions.")
                if canonical_mapper is not None:
                    # Reuse the existing alignments if rescue changed a site.
                    # Only the annotation coordinates are refreshed; original
                    # statistical identifiers remain under the configured rule.
                    stats_df = canonical_mapper.annotate_frame(stats_df)
                # rescued_* have served their purpose (nothing downstream
                # references them); the perhapse_* columns stay informational.
                for _c in ('rescued_position', 'rescued_ptm_type', 'n_label_classes'):
                    if _c in stats_df.columns:
                        del stats_df[_c]
            elif not is_phospho_experiment:
                stats_df = stats_df.drop_duplicates(
                    subset=['id_prot', 'position_in_protein', 'modified_peptide_x',
                            'Modification', 'spectrum_y'])
        elif not is_phospho_experiment:
            logger.info("db_annotation=False; using original positions "
                        "(modification types were still reassigned to PTM classes).")
            stats_df = stats_df.drop_duplicates(subset=['id_prot','position_in_protein','modified_peptide_x',
                                                        'Modification','spectrum_y'])

        if is_phospho_experiment:
            logger.info("Phospho-enrichment branch: no reference-based "
                        "filtering; database annotation (if enabled) is "
                        "informational only.")
            # TMT_group*/mix_channels are stored as Python lists by the sample
            # annotation; a plain full-frame drop_duplicates() cannot hash them
            # ("TypeError: unhashable type: 'list'").
            stats_df = drop_duplicates_list_safe(stats_df).reset_index(drop=True)

        # --- site annotation via dbPTM (optional, before statistics) ---
        # dbptm_annotation=True: ALL identified unique sites (the full
        # catalogue plus the quantified table) are additionally annotated
        # against dbPTM (per-protein info.php page requests, without
        # downloading the whole database). The columns are purely
        # informational (in_dbPTM, dbptm_ptm_types,
        # dbptm_matched_ptm_classes, dbptm_pmids, perhapse_*): original and
        # rescued positions are left unchanged.  After iPTMnet rescue the
        # catalogue coordinates are remapped too, so only current positions
        # enter this annotation (not original + rescued duplicates).
        # The result is cached in output_dir/dbptm_positions.csv and reused
        # INCREMENTALLY: sites already present in the cache are matched
        # locally, and only newly appeared sites trigger (few) dbPTM page
        # requests — the cache is never discarded wholesale because of a
        # partial coverage miss (reset fully with --recalc_results).
        # Independent of db_annotation (iPTMnet). Runs for
        # phospho-enrichment data too (informational columns only).
        if dbptm_annotation:
            # iPTMnet rescue above may have replaced stats_df positions —
            # rebuild the input so the dbPTM merge below still matches.
            db_annotation_input = build_db_annotation_input()
            dbptm_path = os.path.join(output_dir, 'dbptm_positions.csv')
            dres = _load_or_compute_annotation_incremental(
                dbptm_path, annotate_sites_with_dbptm,
                (db_annotation_input,),
                dict(fasta_file=fasta_file, window=dbptm_window,
                     max_workers=nproc, output_dir=output_dir,
                     canonical_mapper=canonical_mapper),
                db_annotation_input, recalc=args.recalc_results,
                read_kwargs={'dtype': {'dbptm_ptm_types': 'string',
                                        'dbptm_pmids': 'string'}},
                required_columns=COORDINATE_COLUMNS)
            if dres is None:
                logger.warning("dbPTM annotation produced no results.")

            if dres is not None:
                dres = _collapse_site_key_rows(dres, context='dbPTM: ')
                # Int64 (nullable) in case of NaN positions in stats_df
                dres['position_in_protein'] = pd.to_numeric(
                    dres['position_in_protein'], errors='coerce').astype('Int64')
                stats_df['position_in_protein'] = pd.to_numeric(
                    stats_df['position_in_protein'], errors='coerce').astype('Int64')
                _dbptm_cols = ['id_prot', 'position_in_protein', 'Modification',
                               'in_dbPTM', 'dbptm_ptm_types', 'dbptm_pmids',
                               'perhapse_in_dbPTM', 'perhapse_position_dbptm',
                               'perhapse_ptm_type_dbptm']
                # Fresh annotations identify exactly which site classes were
                # confirmed; old caches simply lack this optional column.
                if 'dbptm_matched_ptm_classes' in dres.columns:
                    _dbptm_cols.insert(4, 'dbptm_matched_ptm_classes')
                # When iPTMnet already supplied all_ptm_classes, do not create
                # duplicate _x/_y columns during the dbPTM merge.
                if ('all_ptm_classes' in dres.columns
                        and 'all_ptm_classes' not in stats_df.columns):
                    _dbptm_cols.insert(4, 'all_ptm_classes')
                if 'dbptm_coordinate_system' in dres.columns:
                    _dbptm_cols.append('dbptm_coordinate_system')
                for _c in COORDINATE_COLUMNS:
                    if _c in dres.columns and _c not in stats_df.columns:
                        _dbptm_cols.append(_c)
                stats_df = stats_df.merge(
                    dres[_dbptm_cols], how='left',
                    on=['id_prot', 'position_in_protein', 'Modification'])

        # --- combined cross-database site status (iPTMnet ∪ dbPTM) ---------
        # in_PTM_DB: the site is known to AT LEAST ONE database; db_support
        # records WHICH database(s) confirmed it ('iPTMnet+dbPTM' = both).
        # Informational only; works with either annotation enabled alone.
        _db_src = {'in_iPTM': 'iPTMnet', 'in_dbPTM': 'dbPTM'}
        _db_have = [c for c in _db_src if c in stats_df.columns]
        if _db_have:
            _db_flags = {c: pd.to_numeric(stats_df[c], errors='coerce')
                         .fillna(0).astype(bool) for c in _db_have}
            if len(_db_have) > 1:
                stats_df['in_PTM_DB'] = pd.concat(_db_flags, axis=1).any(axis=1)
            else:
                stats_df['in_PTM_DB'] = _db_flags[_db_have[0]]
            stats_df['db_support'] = [
                ('+'.join(_db_src[c] for c, hit in zip(_db_have, hits) if hit)
                 or None)
                for hits in zip(*(_db_flags[c] for c in _db_have))]
            logger.info(f"Cross-database site status: in_PTM_DB="
                        f"{int(stats_df['in_PTM_DB'].sum())} rows "
                        f"(sources: {', '.join(_db_src[c] for c in _db_have)})")

        # --- excluded modifications: drop or reinstate --------------------
        # _run_normalization no longer drops the exclude_modifications rows;
        # it flags them ('excluded') so their sites can be annotated against
        # the databases. Here — after the iPTMnet/dbPTM merges — the flagged
        # rows are removed UNLESS an exact database match confirms the site,
        # in which case the flag is cleared and the row stays in the
        # statistics; an exact match clears the exclusion flag.
        if 'excluded' in stats_df.columns:
            _ex = stats_df['excluded'].fillna(False).astype(bool)
            if _ex.any():
                _confirmed = pd.Series(False, index=stats_df.index)
                for _c in ('in_iPTM', 'in_dbPTM'):
                    if _c in stats_df.columns:
                        _confirmed |= pd.to_numeric(
                            stats_df[_c], errors='coerce').fillna(0).astype(bool)
                _drop = _ex & ~_confirmed
                _keep = _ex & _confirmed
                if int(_keep.sum()):
                    logger.info(f"Excluded modifications: {int(_keep.sum())} "
                                f"PSM row(s) REINSTATED by an exact database "
                                f"match (in_iPTM/in_dbPTM) — the exclude flag "
                                f"is cleared for them.")
                stats_df = stats_df.loc[~_drop].copy()
                logger.info(f"Excluded modifications {exclude_modifications}: "
                            f"{int(_drop.sum())} PSM row(s) removed before the "
                            f"statistics, {int(_keep.sum())} reinstated.")
            del stats_df['excluded']

        # 'Modification' is already type-level (the amino acid was moved to
        # 'mod_AA' above); the split below is only a safety net for labels
        # injected later (e.g. iPTMnet class names on the rescue path).
        # ALL per-mod grouping below uses EXACT matching on this series —
        # never substring or regex matching: 'Methyl' is a substring of
        # 'di-Methylation', 'Hex' of 'HexNAc', and '+'/'(' are regex
        # metacharacters, so str.contains() both over- and under-matches
        # modification types.
        mod_type = stats_df['Modification'].astype('string').str.split('@').str[0]
        mods = sorted(m for m in mod_type.dropna().unique() if m != 'reference')
        logger.info(f"Modifications to test ({len(mods)}): {mods}")

        ref_mask_all = stats_df['Modification'] == 'reference'
        num_ref_total = int(ref_mask_all.sum())
        channel_cols = [c for c in stats_df.columns if c.endswith('_norm')]
        if len(channel_cols) == 0:
            logger.error("No *_norm channel columns in the normalized data. Exiting.")
            sys.exit(1)

        def median_obs_per_site(sites_df):
            """Median number of non-NA channel observations per PSM row, per site."""
            if sites_df.empty:
                return 0.0
            obs = (sites_df.groupby(['id_prot', 'position_in_protein'])[channel_cols]
                   .apply(lambda g: g.notna().sum().sum() / max(len(g), 1)))
            return float(obs.median()) if len(obs) else 0.0

        def save_primary_checkpoint(tag, primary_df, unadj_df):
            """Atomically persist primary statistics before validation starts.

            Only the differential-result CSVs are written here; large
            expression/weight matrices and validation tables are saved by
            save_stats_results() after statistics() returns. Repeated
            checkpoints replace the previous files with all contrasts
            accumulated so far, never with partial per-row output.
            """
            if (primary_df is None or primary_df.empty) and \
                    (unadj_df is None or unadj_df.empty):
                logger.warning(
                    f"No completed primary site-contrast rows for '{tag}' yet; "
                    "the pre-permutation checkpoint is skipped.")
                return False

            pending = []
            if primary_df is not None and not primary_df.empty:
                path = os.path.join(
                    output_dir, f"final_stat_result_{method}_{tag}.csv")
                pending.append((primary_df, path))
            if unadj_df is not None and not unadj_df.empty:
                path = os.path.join(
                    output_dir,
                    f"final_stat_result_{method}_{tag}_not_protein_adjusted.csv")
                pending.append((unadj_df, path))

            temporary = []
            try:
                for frame, path in pending:
                    tmp_path = path + ".tmp"
                    temporary.append((tmp_path, path))
                    frame.to_csv(tmp_path, index=False)
                for tmp_path, path in temporary:
                    os.replace(tmp_path, path)
            finally:
                # If writing/replacement failed, do not leave misleading .tmp
                # artifacts. The last successfully replaced CSV remains valid.
                for tmp_path, _path in temporary:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)

            names = ', '.join(os.path.basename(path) for _frame, path in pending)
            logger.info(
                f"Primary statistical results for '{tag}' saved before "
                f"permutation validation ({names}). The checkpoint is updated "
                "after each completed contrast; validation does not change "
                "these primary statistics.")
            return True

        def save_comparison_checkpoint(tag, unadjusted_with_ref, adjustment_qc):
            """Persist unadjusted inference and paired QC before validation."""
            pending = []
            if unadjusted_with_ref is not None and not unadjusted_with_ref.empty:
                pending.append((unadjusted_with_ref, os.path.join(
                    output_dir, f"final_stat_result_{method}_{tag}_unadjusted.csv")))
            if adjustment_qc is not None and not adjustment_qc.empty:
                pending.append((adjustment_qc, os.path.join(
                    output_dir, f"protein_adjustment_qc_{method}_{tag}.csv")))
            if not pending:
                return False
            temporary = []
            try:
                for frame, path in pending:
                    tmp_path = path + ".tmp"
                    temporary.append((tmp_path, path))
                    frame.to_csv(tmp_path, index=False)
                for tmp_path, path in temporary:
                    os.replace(tmp_path, path)
            finally:
                for tmp_path, _path in temporary:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
            logger.info(
                f"Unadjusted-with-reference results and paired adjustment QC "
                f"for '{tag}' saved before permutation validation.")
            return True

        def save_stats_results(tag, res_tuple):
            """Save statistics outputs, including optional raw/adjusted QC.

            The 11th element (unadj_df) holds sites tested WITHOUT protein
            adjustment and is saved to a separate *_not_protein_adjusted.csv.
            The 12th element audits the exact protein-abundance values and
            reference peptides used for adjustment.

            The design matrix is intentionally NOT saved: it is fully
            determined by the grouping file and the contrast definitions, and
            only the last contrast's design would be kept anyway.
            """
            (stats_df_res, expr_all, expr_corrected, df_site,
             weights_df, design, noagg, perm_df,
             perm_pvals_df, spikein_df, unadj_df, protein_reference_df) = res_tuple[:12]
            unadjusted_with_ref_df, adjustment_qc_df, weights_unadjusted_df = (
                res_tuple[12:15] if len(res_tuple) >= 15 else
                (pd.DataFrame(), pd.DataFrame(), pd.DataFrame()))
            if protein_reference_df is not None and not protein_reference_df.empty:
                reference_path = os.path.join(
                    output_dir, f"protein_reference_{method}_{tag}.csv")
                protein_reference_df.to_csv(reference_path, index=False)
                logger.info(f"Protein-reference values and peptide counts saved "
                            f"to {os.path.basename(reference_path)} "
                            f"({len(protein_reference_df)} protein-sample rows).")
            if (stats_df_res is None or stats_df_res.empty) and \
                    (unadj_df is None or unadj_df.empty):
                logger.warning(f"No testable sites for '{tag}' - nothing to save.")
                return False
            if stats_df_res is not None and not stats_df_res.empty:
                stats_df_res.to_csv(os.path.join(output_dir, f"final_stat_result_{method}_{tag}.csv"),
                                    index=False)
            if unadj_df is not None and not unadj_df.empty:
                unadj_path = os.path.join(
                    output_dir, f"final_stat_result_{method}_{tag}_not_protein_adjusted.csv")
                unadj_df.to_csv(unadj_path, index=False)
                logger.info(f"{len(unadj_df)} site-contrast rows WITHOUT protein adjustment "
                            f"(no reference peptides) saved separately to "
                            f"{os.path.basename(unadj_path)}; do not mix them with "
                            f"protein-adjusted hits when applying MAD-FC/p-value cutoffs.")
            if unadjusted_with_ref_df is not None and not unadjusted_with_ref_df.empty:
                unadjusted_path = os.path.join(
                    output_dir, f"final_stat_result_{method}_{tag}_unadjusted.csv")
                unadjusted_with_ref_df.to_csv(unadjusted_path, index=False)
                logger.info(
                    f"Independent unadjusted inference for sites WITH a protein "
                    f"reference saved to {os.path.basename(unadjusted_path)}; "
                    "its EB/BH family is separate from adjusted and no-reference results.")
            if adjustment_qc_df is not None and not adjustment_qc_df.empty:
                qc_path = os.path.join(
                    output_dir, f"protein_adjustment_qc_{method}_{tag}.csv")
                adjustment_qc_df.to_csv(qc_path, index=False)
                n_both = int((adjustment_qc_df['significance_agreement'] ==
                              'both_significant').sum())
                logger.info(
                    f"Paired raw/adjusted QC saved to {os.path.basename(qc_path)} "
                    f"({n_both} site-contrast rows significant in both analyses). "
                    "QC classes do not alter inclusion, BH families, or hit thresholds.")
            if weights_unadjusted_df is not None and not weights_unadjusted_df.empty:
                weights_unadjusted_df.to_csv(os.path.join(
                    output_dir, f"weights_unadjusted_{method}_{tag}.csv"))
            expr_corrected.to_csv(os.path.join(output_dir, f"expr_all_corrected_{method}_{tag}.csv"))
            expr_all.to_csv(os.path.join(output_dir, f"expr_all_{method}_{tag}.csv"))
            df_site.to_csv(os.path.join(output_dir, f"final_annot_result_{method}_{tag}.csv"),
                           index=False)
            weights_df.to_csv(os.path.join(output_dir, f"weights_df_{method}_{tag}.csv"))
            if noagg is not None and not noagg.empty:
                noagg.to_csv(os.path.join(output_dir, f"expr_noagg_{method}_{tag}.csv"))
            if perm_df is not None and not perm_df.empty:
                perm_df.to_csv(os.path.join(output_dir, f"permutation_{method}_{tag}.csv"), index=False)
                for _, pr in perm_df.iterrows():
                    logger.info(f"Permutation validation [{tag}, {pr['contrast']}]: "
                                f"obs_hits={pr['obs_hits']}, null mean={pr['perm_mean']:.1f}, "
                                f"perm_pval={pr['perm_pval']:.4f}, "
                                f"empirical_fdr={pr['empirical_fdr']:.3f}, "
                                f"exact={pr['exact']} (n={pr['n_perm']})")
            if perm_pvals_df is not None and not perm_pvals_df.empty:
                perm_pvals_df.to_csv(os.path.join(
                    output_dir, f"permutation_pvalues_{method}_{tag}.csv"), index=False)
                logger.info(f"Null p-value calibration [{tag}] saved "
                            f"(permutation_pvalues_{method}_{tag}.csv, "
                            f"{len(perm_pvals_df)} rows)")
            if spikein_df is not None and not spikein_df.empty:
                spikein_df.to_csv(os.path.join(output_dir, f"spikein_{method}_{tag}.csv"),
                                  index=False)
                for (con, eff), grp in spikein_df.groupby(['contrast', 'effect_size']):
                    logger.info(f"Spike-in [{tag}, {con}]: |log2FC|={eff:g} "
                                f"(FC gate >= {grp['fc_thresh_used'].iloc[0]:g}) -> "
                                f"TPR={grp['tpr'].mean():.2f}, "
                                f"TPR_pval={grp['tpr_pval'].mean():.2f}, "
                                f"FP={grp['n_false_pos'].mean():.1f}, "
                                f"FP_pval={grp['n_false_pos_pval'].mean():.1f}")
            logger.info(f"The final statistical result of '{tag}' is saved "
                        f"(final_stat_result_{method}_{tag}.csv)")
            return True

        if is_phospho_experiment:
            tag = sage_mod_name if search_engine == 'sage' else 'phospho'
            logger.info(f"Running enrichment statistics without reference-based modification sorting (tag='{tag}').")
            res = safe_execute(logger, 'calculate statistics (phospho enrichment)', statistics,
                               stats_df.reset_index(drop=True), skip_eb=False,
                               primary_checkpoint=partial(save_primary_checkpoint, tag),
                               comparison_checkpoint=partial(save_comparison_checkpoint, tag),
                               **stats_kwargs)
            if res is None:
                sys.exit(1)
            save_stats_results(tag, res)
        else:
            # ==============================================================
            # Modification sorting:
            #   - "sufficiently represented" mods -> separate run with EB;
            #   - rare mods -> a common pool WITHOUT EB moderation
            #     (skip_eb=True): the variance prior is unreliable on a
            #     small number of sites, and pooling the variance
            #     distributions of different mods into one EB prior is
            #     incorrect, since each modification type has its own
            #     variance distribution.
            #     In the pool, sites are tested with an ordinary
            #     t-statistic (WLS), and BH is computed within the pool as
            #     a single family of hypotheses.
            # Exact string match on 'Modification' (no regex) — mod names
            # may contain special characters ('+', '(', ...).
            # ==============================================================
            common_mod = []

            for mod in mods:
                # exact match on the modification TYPE (object dtype: NaN
                # compares False), family grouping per the mod_type series
                mod_mask = (mod_type == mod)
                stats_mod = stats_df[mod_mask | ref_mask_all]
                sites_mod = stats_df[mod_mask]
                num_sites_mod = sites_mod[['id_prot', 'position_in_protein']].drop_duplicates().shape[0]
                med_obs = median_obs_per_site(sites_mod)

                enough = (num_sites_mod >= min_sites_mod
                          and num_ref_total >= min_ref
                          and med_obs >= min_obs_per_site)

                if not enough:
                    logger.warning(f"Not enough data for {mod}: sites={num_sites_mod}, "
                                   f"refs={num_ref_total}, median_obs/site={med_obs:.1f}")
                    common_mod.append(mod)
                    continue

                logger.info(f"Running stats for mod {mod}: sites={num_sites_mod}, "
                            f"refs={num_ref_total}, median_obs/site={med_obs:.1f}")
                res = safe_execute(logger, f"calculate statistics ({mod})", statistics,
                                   stats_mod.reset_index(drop=True),
                                   skip_eb=False,
                                   primary_checkpoint=partial(save_primary_checkpoint, mod),
                                   comparison_checkpoint=partial(save_comparison_checkpoint, mod),
                                   **stats_kwargs)
                if res is None:
                    logger.error(f"Statistics failed for {mod}; modification skipped.")
                    continue
                save_stats_results(mod, res)

            # --- common pool of rare modifications (no EB moderation) ---
            if common_mod:
                logger.info(f"Pooling {len(common_mod)} rare modifications "
                            f"(no EB moderation): {common_mod}")
                # common_mod holds modification TYPES: match via mod_type,
                # not the raw Modification column (entries may carry '@AA')
                pool_mask = mod_type.isin(common_mod) | ref_mask_all
                common_df = stats_df[pool_mask].reset_index(drop=True)
                n_common_sites = (common_df.loc[common_df['Modification'] != 'reference',
                                                ['Modification', 'id_prot', 'position_in_protein']]
                                  .drop_duplicates().shape[0])

                if n_common_sites >= min_sites_for_common:
                    res = safe_execute(logger, "calculate statistics (common pool)", statistics,
                                       common_df,
                                       skip_eb=True,
                                       primary_checkpoint=partial(save_primary_checkpoint, 'common'),
                                       comparison_checkpoint=partial(save_comparison_checkpoint, 'common'),
                                       **stats_kwargs)
                    if res is not None:
                        save_stats_results('common', res)
                else:
                    logger.warning(f"Common pool too small ({n_common_sites} sites < "
                                   f"min_sites_for_common={min_sites_for_common}); "
                                   "statistical testing skipped for rare modifications.")

        # statistics finished successfully — write the cache marker
        with open(stats_done_marker, 'w', encoding='utf-8') as fh:
            json.dump({'completed_at': pd.Timestamp.now().isoformat(),
                       'output_schema': STATS_OUTPUT_SCHEMA}, fh)
        logger.info("The statistical calculation is complete")

        # --- annotation of results against the databases ---
        # iPTMnet/dbPTM site annotation was already done before the
        # statistics on ALL identified sites (db_annotation_input: the full
        # catalogue + stats_df; columns in_iPTM, perhapse_*, in_dbPTM, ...
        # merged into stats_df); SIGNOR annotation is performed here (after
        # the statistics, which it does not affect) on the same full site
        # set and is likewise added to stats_df; then the final file is
        # saved. Applies to phospho-enrichment runs as well (the sage column
        # aliases were added before the iPTMnet step).
        if db_annotation or dbptm_annotation or signor_annotation:
            try:
                logger.info("Saving db annotation results.")
                if stats_df is None or 'id_prot' not in stats_df.columns:
                    logger.warning("stats_df is not available or has no id_prot column; skipping db annotation.")
                else:
                    # --- SIGNOR: PTM effects on proteins (optional) ---
                    # getData.php?id=<UniProtAC> requests per protein in the
                    # list (without downloading the whole database), typed
                    # matching by PTM class and position.
                    # Cache: signor_sites.csv + signor_edges.csv
                    # (reused while it covers the current catalogue;
                    # reset with --recalc_results).
                    if signor_annotation:
                        # positions may have been rescued by iPTMnet — make
                        # sure the input includes the current stats_df sites
                        db_annotation_input = build_db_annotation_input()
                        signor_sites_path = os.path.join(output_dir, 'signor_sites.csv')
                        signor_edges_path = os.path.join(output_dir, 'signor_edges.csv')
                        signor_cache_recalc = args.recalc_results
                        if os.path.isfile(signor_sites_path) and not signor_cache_recalc:
                            try:
                                cached_signor_mode = pd.read_csv(
                                    signor_sites_path, nrows=1)
                                cached_tolerance = (
                                    int(cached_signor_mode['signor_position_tolerance'].iloc[0])
                                    if 'signor_position_tolerance' in cached_signor_mode.columns
                                    and not cached_signor_mode.empty else 0)
                                if cached_tolerance != signor_position_tolerance:
                                    signor_cache_recalc = True
                                    logger.info(
                                        "SIGNOR position-tolerance setting changed; "
                                        "rebuilding the site annotation cache.")
                            except (OSError, ValueError, KeyError) as exc:
                                logger.info(
                                    "Could not verify the SIGNOR cache tolerance (%s); "
                                    "rebuilding it.", exc)
                                signor_cache_recalc = True
                        sres = _load_or_compute_annotation(
                            [signor_sites_path, signor_edges_path],
                            annotate_sites_with_signor,
                            (db_annotation_input,),
                            dict(organism=signor_organism,
                                 max_workers=signor_max_workers,
                                 output_dir=output_dir,
                                 canonical_mapper=canonical_mapper,
                                 position_tolerance=signor_position_tolerance),
                            db_annotation_input, recalc=signor_cache_recalc,
                            required_columns=COORDINATE_COLUMNS,
                            read_kwargs=[
                                {'dtype': {'signor_regulations': 'string',
                                           'signor_regulators': 'string',
                                           'signor_pmids': 'string'}},
                                {}
                            ],
                            cover_check_index=0)
                        if sres is None:
                            logger.warning("SIGNOR annotation produced no results.")

                        if sres is not None:
                            signor_sites_df, signor_edges_df = sres
                            signor_sites_df = _collapse_site_key_rows(
                                signor_sites_df, context='SIGNOR: ')
                            # Int64 (nullable) in case of NaN positions in stats_df
                            signor_sites_df['position_in_protein'] = pd.to_numeric(
                                signor_sites_df['position_in_protein'], errors='coerce').astype('Int64')
                            stats_df['position_in_protein'] = pd.to_numeric(
                                stats_df['position_in_protein'], errors='coerce').astype('Int64')
                            _signor_cols = ['id_prot', 'position_in_protein',
                                            'Modification', 'in_SIGNOR',
                                            'signor_evidence', 'signor_effect_on_protein',
                                            'signor_regulations', 'signor_regulators',
                                            'signor_pmids']
                            if 'signor_match_distance' in signor_sites_df.columns:
                                _signor_cols.insert(5, 'signor_match_distance')
                            if 'signor_matched_ptm_classes' in signor_sites_df.columns:
                                _signor_cols.insert(6, 'signor_matched_ptm_classes')
                            if ('all_ptm_classes' in signor_sites_df.columns
                                    and 'all_ptm_classes' not in stats_df.columns):
                                _signor_cols.insert(3, 'all_ptm_classes')
                            if 'signor_coordinate_system' in signor_sites_df.columns:
                                _signor_cols.append('signor_coordinate_system')
                            if 'signor_position_tolerance' in signor_sites_df.columns:
                                _signor_cols.append('signor_position_tolerance')
                            for _c in COORDINATE_COLUMNS:
                                if (_c in signor_sites_df.columns
                                        and _c not in stats_df.columns):
                                    _signor_cols.append(_c)
                            stats_df = stats_df.merge(
                                signor_sites_df[_signor_cols], how='left',
                                on=['id_prot', 'position_in_protein', 'Modification'])

                            # --- interpretable "PTM effect on protein" network ---
                            if signor_network:
                                network_path = os.path.join(output_dir, 'signor_network.html')
                                safe_execute(logger, "SIGNOR network", build_signor_network,
                                             signor_edges_df, signor_sites_df, network_path,
                                             output_dir=output_dir,
                                             alpha=report_alpha, logfc_thr=report_logfc,
                                             position_tolerance=signor_position_tolerance)

                    if any(c in stats_df.columns for c in ('in_iPTM', 'in_dbPTM', 'in_SIGNOR')):
                        stats_df_path1 = os.path.join(output_dir, "final_stat_result_with_dbs.csv")
                        stats_df.to_csv(stats_df_path1, index=False)
                        logger.info(f"The final result with db annotation (iPTMnet/dbPTM/SIGNOR) is saved in {stats_df_path1}")
                    else:
                        logger.warning("db annotation columns are missing in stats_df; "
                                       "final_stat_result_with_dbs.csv was not created.")

            except KeyError as e:
                logger.error(f"KeyError during db annotation: {e}")
            except ValueError as e:
                logger.error(f"ValueError during db annotation: {e}")
            except Exception:
                logger.exception("Unexpected error during db annotation.")


    # Export the report data and build a portable HTML report. No local server
    # is required: tables, plots, and threshold controls run in the browser.
    if html_report:
        safe_execute(logger, "export report data layer (parquet)",
                     export_report_data, output_dir)
        safe_execute(logger, "HTML report generation", generate_report,
                     output_dir, fasta_file=fasta_file, plotlyjs=report_plotlyjs,
                     top_proteins=report_top_proteins,
                     alpha=report_alpha, logfc_thr=report_logfc,
                     crosstalk_use_rescued=iptmnet_rescue)

    logger.info("The program is complete.")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
