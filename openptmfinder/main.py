import subprocess
import sys
import numpy as np
import pandas as pd
import argparse
import json
import logging
import os
import re
import configparser
import multiprocessing as mp

from .calc_stats import (
    statistics)

from .functions import (
    create_unimod_dataframe,
    cataloque_create,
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
    _release_memory
)
from .sage_preprocessing import prepare_sage_phospho, load_fasta_dict
from .ptm_annotation import (annotate_sites_with_iptmnet, normalize_mod_types,
                             fill_glycan_residues_from_fasta)
from .dbptm_annotation import annotate_sites_with_dbptm
from .report import export_report_data, generate_report
from .signor_annotation import annotate_sites_with_signor, build_signor_network

# --- Default settings ---
DEFAULT_LOG_FILE = 'openptmfinder.log'
DEFAULT_NPROC = 1
DEFAULT_PORT = 10030
DEFAULT_VERBOSITY = 'INFO'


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
    """Set of (id_prot, position_in_protein, modified_peptide_x) tuples,
    normalized for dtype-safe comparison of cached DB-annotation tables."""
    keys = ['id_prot', 'position_in_protein', 'modified_peptide_x']
    if df is None or df.empty or any(k not in df.columns for k in keys):
        return set()
    d = df[keys].copy()
    d['position_in_protein'] = pd.to_numeric(d['position_in_protein'],
                                             errors='coerce')
    d = d.dropna(subset=['position_in_protein'])
    return set(zip(d['id_prot'].astype(str),
                   d['position_in_protein'].round().astype('int64'),
                   d['modified_peptide_x'].astype(str)))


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
    candidates = [
        os.path.join(os.getcwd(), file),
        os.path.expanduser(f'~/.config/OpenPtmFinder/{file}'),
        f'/etc/OpenPtmFinder/{file}',
        os.path.join(os.path.dirname(__file__), file),
    ]
    for path in candidates:
        abs_path = os.path.abspath(path)
        if os.path.isfile(abs_path):
            return abs_path
    return None

def parse_command():
    default_config = find_default_file('config.ini')

    parser = argparse.ArgumentParser(description="PTM Annotation Tool Based on Open strategy search", prog='OpenPtmFinder', epilog='See more information at https://github.com/Anchovy-bio/OpenPtmFinder/')
    parser.add_argument('-c','--config', default=default_config, help='Pathway to config.ini file with parameters. If there is no file, OpenPtmFinder uses default one.')
    parser.add_argument('-o','--output_dir', help='Directory to store the results. Default value is current directory.')
    parser.add_argument('-p','--pepxml', nargs='+', help='Directory or separate files include pepxml search from MSFragger. Default value is current directory.')
    parser.add_argument('-m','--mzml', help='Directory includes mzml files. Default value is current directory.')
    parser.add_argument('-a','--AAstat_dir', help='Directory with AA_stat search results (.csv and interpretations.json). Default value is current directory.')
    parser.add_argument('-d','--protein_db', help='Directory with .fasta file with proteins. If there is no file, OpenPtmFinder uses default one.')
    parser.add_argument('-u','--unimod_db', help='Directory with .xml UNIMOD database. If there is no file, OpenPtmFinder uses default one (version from 2025).')
    parser.add_argument('-g','--grouping_file', help='Directory with annotation file of samples by TMT groups. An example can be found at https://github.com/Anchovy-bio/OpenPtmFinder/')
    parser.add_argument('-s','--sage_dir', help='Directory with Sage result folders (each containing results.sage.tsv and tmt.tsv) or a single Sage result folder. Used when search_engine=sage.')

    parser.add_argument('--run_server', action='store_true', help='Start the interactive Dash web app after processing (alias of --interactive)', default=False)
    parser.add_argument('--interactive', action='store_true', help='Start the interactive Dash web app after processing (requires dash and pyarrow)', default=False)
    parser.add_argument('--no_report', action='store_true', help='Do not generate the self-contained HTML report at the end of the run', default=False)
    parser.add_argument('--recalc_results', action='store_true', help='Recalculate results', default=False)
    parser.add_argument('-n', '--nproc', type=int,
                        help=f'Number of processes to use.')
    parser.add_argument('-pr', '--port', type=int, help=f'Port')
    parser.add_argument('-v','--verbosity', default=DEFAULT_VERBOSITY, choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'], help=f'Logging verbosity level. Choose from:DEBUG, INFO, WARNING, ERROR, CRITICAL. Default {DEFAULT_VERBOSITY}.')

    args = parser.parse_args()

    if not args.config and not find_default_file('config.ini'):
        parser.error("Default config file was not found. Please specify a path with --config.")

    return args

def get_final_paths(args, config):
    def cfg(section, key, fallback=None):
        return config.get(section, key, fallback=fallback)

    return {
        'output_dir': args.output_dir or cfg('PATHS', 'output_dir', fallback=os.getcwd()),
        'pepxml_dir': args.pepxml or (cfg('PATHS', 'pepxml_dir', fallback='') or '').split(),
        'sage_dir': args.sage_dir or cfg('PATHS', 'sage_dir', fallback=None),
        'mzml_dir': args.mzml or cfg('PATHS', 'mzml_dir', fallback=None),
        'aa_stat_dir': args.AAstat_dir or cfg('PATHS', 'aa-stat_dir', fallback=None),
        'protein_db': args.protein_db or cfg('PATHS', 'protein_db'),
        'unimod_db': args.unimod_db or cfg('PATHS', 'unimod_db', fallback=None),
        'grouping_file': args.grouping_file or cfg('PATHS', 'grouping_file'),
        'nproc': args.nproc if args.nproc is not None else cfg('PARAMETERS', 'nproc', fallback=DEFAULT_NPROC),
        'port': args.port if args.port is not None else cfg('PARAMETERS', 'port', fallback=DEFAULT_PORT),
    }

def safe_execute(logger, description, func, *args, **kwargs):
    logger.info(f"Starting: {description}...")
    try:
        result = func(*args, **kwargs)
        logger.info(f"Successfully completed: {description}")
        return result
    except Exception as e:
        logger.error(f"Error while {description}: {e}", exc_info=True)
        return None

def main():
    args = parse_command()
    config = configparser.ConfigParser()

    if args.config:
        config.read(os.path.abspath(args.config), encoding='utf-8')
    else:
        # If no config is specified and default is not found, parser.error handles it.
        # This part will be reached if a default config was found.
        config.read(find_default_file('config.ini'), encoding='utf-8')

    paths = get_final_paths(args, config)
    output_dir = os.path.abspath(paths['output_dir'])
    os.makedirs(output_dir, exist_ok=True)

    nproc = int(paths['nproc'])
    port_n = int(paths['port'])

    logger = setup_logger(os.path.join(output_dir, DEFAULT_LOG_FILE), verbosity=args.verbosity)
    logger.info("Starting OpenPtmFinder...")
    logger.info(f'Config file was found in {args.config}')
    logger.info(f"Using {nproc} process(es)")

    fasta_file = paths['protein_db']
    xml_file = paths['unimod_db']
    group_df_link = paths['grouping_file']
    data_dir = paths['aa_stat_dir']
    mzml_dir = paths['mzml_dir']
    pepxml_dir = paths['pepxml_dir']
    sage_dir = paths['sage_dir']

    logger.info(f"Paths:\n  - output_dir: {output_dir}\n  - protein_db: {fasta_file}\n  - unimod_db: {xml_file}\n  - grouping_file: {group_df_link}\n  - aa_stat_dir: {data_dir}\n  - mzml_dir: {mzml_dir}\n  - pepxml_dir: {pepxml_dir}\n  - sage_dir: {sage_dir}")

    search_engine = config.get('PARAMETERS', 'search_engine', fallback='msfragger').strip().lower()
    if search_engine not in {'msfragger', 'sage'}:
        logger.warning(f"Unknown search_engine={search_engine!r}; falling back to 'msfragger'.")
        search_engine = 'msfragger'

    # Check required input files
    required_files = {}
    if search_engine == 'msfragger':
        required_files['interpretation_file'] = os.path.join(data_dir, 'interpretations.json')
    else:
        for name, path in {'grouping_file': group_df_link, 'protein_db': fasta_file, 'sage_dir': sage_dir}.items():
            if not path or not os.path.exists(path):
                logger.error(f"Required Sage input {name} not found at {path}. Exiting.")
                sys.exit(1)
    for name, path in required_files.items():
        if not os.path.isfile(path):
            logger.error(f"Required file {name} not found at {path}. Exiting.")
            sys.exit(1)

    if search_engine == 'msfragger':
        interpretation_file = required_files['interpretation_file']
        logger.info('File interpretations.json was found.')

    type_of_modification = re.split(r'\s*,\s*', config.get('PARAMETERS', 'type_of_modifications', fallback=''))
    name_of_modification = re.split(r'\s*,\s*', config.get('PARAMETERS', 'name_of_modifications', fallback=''))
    localization_score_threshold = float(config.get('PARAMETERS', 'localization_score_threshold', fallback=0.75))
    mass_tolerance = float(config.get('PARAMETERS', 'mass_tolerance', fallback=10))
    fdr_threshold = float(config.get('PARAMETERS', 'fdr_threshold', fallback=0.01))
    type_tmt = config.get('PARAMETERS', 'type_tmt', fallback='tmt10plex')
    calculation_pval = config.getboolean('PARAMETERS', 'calculation_pval', fallback=True)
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
    # --- HTML report and interactive mode ---
    html_report = config.getboolean('PARAMETERS', 'html_report', fallback=True) and not args.no_report
    report_plotlyjs = config.get('PARAMETERS', 'report_plotlyjs', fallback='inline').strip().lower()
    report_top_proteins = int(config.get('PARAMETERS', 'report_top_proteins', fallback=10))
    report_alpha = float(config.get('PARAMETERS', 'report_alpha', fallback=0.05))
    report_logfc = float(config.get('PARAMETERS', 'report_logfc', fallback=1.0))
    interactive_cfg = config.getboolean('PARAMETERS', 'interactive', fallback=False)
    sorting_pepxml = config.get('PARAMETERS', 'sorting_pepxml', fallback='False')
    min_hits_for_fdr_calc = int(config.get('PARAMETERS', 'min_hits_for_fdr_calc', fallback=20))
    default_hyperscore_threshold = int(config.get('PARAMETERS', 'default_hyperscore_threshold', fallback=20))
    default_expect_threshold = float(config.get('PARAMETERS', 'default_expect_threshold', fallback=0.05))
    msfragger_decoy_regex = config.get('PARAMETERS', 'msfragger_decoy_regex', fallback=r'DECOY_')
    max_ref_psms_per_protein_file = int(config.get('PARAMETERS', 'max_ref_psms_per_protein_file', fallback=25))

    # --- statistics module parameters ([STATISTICS] section) ---
    method = config.get('STATISTICS', 'calculating_method', fallback='aggregate')
    type_experiment = config.get('STATISTICS', 'type_experiment', fallback='whole proteome')
    if search_engine == 'sage' and type_experiment.strip().lower() != 'phospho enrichment':
        logger.warning("search_engine='sage' is implemented for enriched PTM data without reference PSMs; "
                       "using type_experiment='phospho enrichment' for normalization and statistics.")
        type_experiment = 'phospho enrichment'
    min_sites_mod = int(config.get('STATISTICS', 'min_sites_mod', fallback=100))
    min_ref = int(config.get('STATISTICS', 'min_ref', fallback=100))
    min_obs_per_site = float(config.get('STATISTICS', 'min_obs_per_site', fallback=3))
    # 0 = criterion disabled (see the comment in the statistics block)
    min_pairs_for_stoich = float(config.get('STATISTICS', 'min_pairs_for_stoich', fallback=0))
    min_sites_for_common = int(config.get('STATISTICS', 'min_sites_for_common', fallback=20))
    min_sites_eb = int(config.get('STATISTICS', 'min_sites_eb', fallback=30))

    # --- aggregation and EB hyperparameters ---
    icc_mode = config.get('STATISTICS', 'icc_mode', fallback='estimate')
    fixed_icc = float(config.get('STATISTICS', 'fixed_icc', fallback=0.30))
    huber_c = float(config.get('STATISTICS', 'huber_c', fallback=1.345))
    huber_iters = int(config.get('STATISTICS', 'huber_iters', fallback=3))
    var_floor_pct = float(config.get('STATISTICS', 'var_floor_pct', fallback=10.0))
    tau2_mode = config.get('STATISTICS', 'tau2_mode', fallback='site')
    eb_d0_floor = float(config.get('STATISTICS', 'eb_d0_floor', fallback=2.0))
    eb_d0_ceil = float(config.get('STATISTICS', 'eb_d0_ceil', fallback=200.0))

    # --- permutation validation (optional) ---
    run_permutation = config.getboolean('STATISTICS', 'run_permutation', fallback=False)
    n_perm = int(config.get('STATISTICS', 'n_perm', fallback=1000))
    perm_alpha = float(config.get('STATISTICS', 'perm_alpha', fallback=0.05))
    perm_logfc_thresh = float(config.get('STATISTICS', 'perm_logfc_thresh', fallback=1.0))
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
    norm_use_gis_for_batch = config.getboolean('PARAMETERS', 'norm_use_gis_for_batch', fallback=True)
    norm_target = config.get('PARAMETERS', 'norm_target', fallback='auto')
    # Per-channel median centering of GIS (bridge) ratios: removes constant
    # per-channel loading/labeling offsets that the per-PSM bridge ratio
    # cannot cancel (see functions.tmt_normalization).
    norm_gis_channel_center = config.getboolean('PARAMETERS', 'norm_gis_channel_center', fallback=True)

    # --- Sage / enriched-PTM preprocessing (used when search_engine='sage') ---
    sage_results_filename = config.get('PARAMETERS', 'sage_results_filename', fallback='results.sage.tsv')
    sage_tmt_filename = config.get('PARAMETERS', 'sage_tmt_filename', fallback='tmt.tsv')
    sage_intensity_prefix = config.get('PARAMETERS', 'sage_intensity_prefix', fallback='tmt_')
    sage_fdr_method = config.get('PARAMETERS', 'sage_fdr_method', fallback='spectrum_peptide_q')
    sage_score_column = config.get('PARAMETERS', 'sage_score_column', fallback='sage_discriminant_score')
    sage_decoy_regex = config.get('PARAMETERS', 'sage_decoy_regex', fallback=r'DECOY|rev_')
    sage_mod_keep_regex = config.get('PARAMETERS', 'sage_mod_keep_regex', fallback=r'\+79\.')
    sage_mod_name = config.get('PARAMETERS', 'sage_mod_name', fallback='Phospho')
    sage_require_mod = config.getboolean('PARAMETERS', 'sage_require_mod', fallback=True)
    sage_map_all_proteins = config.getboolean('PARAMETERS', 'sage_map_all_proteins', fallback=False)
    norm_intensity_prefix = sage_intensity_prefix if search_engine == 'sage' else 'intensity_'

    stats_kwargs = dict(
        min_group_for_stats=min_group_for_stats,
        min_samples_per_group=min_samples_per_group,
        min_batches=min_batches,
        method=method,
        type_experiment=type_experiment,
        min_sites_eb=min_sites_eb,
        icc_mode=icc_mode,
        fixed_icc=fixed_icc,
        huber_c=huber_c,
        huber_iters=huber_iters,
        var_floor_pct=var_floor_pct,
        tau2_mode=tau2_mode,
        eb_d0_floor=eb_d0_floor,
        eb_d0_ceil=eb_d0_ceil,
        run_permutation=run_permutation,
        n_perm=n_perm,
        perm_alpha=perm_alpha,
        perm_logfc_thresh=perm_logfc_thresh,
        perm_exact_threshold=perm_exact_threshold,
        perm_seed=perm_seed,
        perm_calib_perms=perm_calib_perms,
        run_spikein=run_spikein,
        spike_effects=spike_effects,
        spike_fraction=spike_fraction,
        spike_reps=spike_reps,
        spike_fc_thresh_frac=spike_fc_thresh_frac,
    )

    logger.info(f'PARAMETERS:\n  - type_of_modifications: {type_of_modification}\n  - name_of_modification: {name_of_modification}\n  - localization_score_threshold: {localization_score_threshold}\n  - mass_tolerance: {mass_tolerance}\n  - fdr_threshold: {fdr_threshold}\n  - type_tmt: {type_tmt}\n  - calculation_pval: {calculation_pval}\n  - min_group_for_stats: {min_group_for_stats}\n  - sorting_pepxml: {sorting_pepxml}\n  - port: {port_n}\n  - min_hits_for_fdr_calc: {min_hits_for_fdr_calc}\n  - default_hyperscore_threshold: {default_hyperscore_threshold}\n  - default_expect_threshold: {default_expect_threshold}')
    logger.info(f'STATS PARAMETERS:\n  - calculating_method: {method}\n  - type_experiment: {type_experiment}\n  - min_batches: {min_batches}\n  - min_sites_mod: {min_sites_mod}\n  - min_ref: {min_ref}\n  - min_obs_per_site: {min_obs_per_site}\n  - min_pairs_for_stoich: {min_pairs_for_stoich}\n  - min_sites_for_common: {min_sites_for_common}\n  - min_sites_eb: {min_sites_eb}\n  - icc_mode: {icc_mode}\n  - fixed_icc: {fixed_icc}\n  - huber_c: {huber_c}\n  - huber_iters: {huber_iters}\n  - var_floor_pct: {var_floor_pct}\n  - tau2_mode: {tau2_mode}\n  - eb_d0_floor: {eb_d0_floor}\n  - eb_d0_ceil: {eb_d0_ceil}\n  - exclude_modifications: {exclude_modifications}\n  - modification_aliases: {modification_aliases!r}\n  - run_permutation: {run_permutation}\n  - n_perm: {n_perm}\n  - perm_alpha: {perm_alpha}\n  - perm_logfc_thresh: {perm_logfc_thresh}\n  - perm_exact_threshold: {perm_exact_threshold}\n  - perm_seed: {perm_seed}\n  - perm_calib_perms: {perm_calib_perms}\n  - run_spikein: {run_spikein}\n  - spike_effects: {spike_effects}\n  - spike_fraction: {spike_fraction}\n  - spike_reps: {spike_reps}\n  - spike_fc_thresh_frac: {spike_fc_thresh_frac}')
    logger.info(f'NORMALIZATION PARAMETERS:\n  - norm_target: {norm_target}\n  - norm_min_fraction_valid: {norm_min_fraction_valid}\n  - norm_use_gis_for_batch: {norm_use_gis_for_batch}')
    logger.info(f'INPUT/PREPROCESSING:\n  - search_engine: {search_engine}\n  - sage_results_filename: {sage_results_filename}\n  - sage_tmt_filename: {sage_tmt_filename}\n  - sage_intensity_prefix: {sage_intensity_prefix}\n  - sage_fdr_method: {sage_fdr_method}\n  - sage_mod_keep_regex: {sage_mod_keep_regex}\n  - sage_mod_name: {sage_mod_name}\n  - sage_require_mod: {sage_require_mod}\n  - sage_map_all_proteins: {sage_map_all_proteins}')
    logger.info(f'DB ANNOTATION:\n  - db_annotation: {db_annotation}\n  - iptmnet_rescue: {iptmnet_rescue}\n  - iptmnet_window: {iptmnet_window}\n  - iptmnet_source: {iptmnet_source}\n  - dbptm_annotation: {dbptm_annotation}\n  - dbptm_window: {dbptm_window}\n  - signor_annotation: {signor_annotation}\n  - signor_organism: {signor_organism}\n  - signor_network: {signor_network}\n  - signor_max_workers: {signor_max_workers}')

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

    if not run_stats:
        logger.info(f"Found statistics completion marker at {stats_done_marker}. "
                    "Skipping recalculation (use --recalc_results to force).")

    if run_stats:
        logger.info("Starting full recalculation of results...")

        annotated_pickle_path = os.path.join(output_dir, 'annotated_df.pickle')
        if search_engine == 'sage':
            logger.info("search_engine='sage': using Sage/enriched-PTM preprocessing; AA_stat, pepXML and mzML steps are skipped.")
            annot_df = safe_execute(logger, "Sage preprocessing", prepare_sage_phospho,
                                    sage_dir=sage_dir, grouping_file=group_df_link, fasta_file=fasta_file,
                                    fdr_threshold=fdr_threshold, results_filename=sage_results_filename,
                                    tmt_filename=sage_tmt_filename, intensity_prefix=sage_intensity_prefix,
                                    fdr_method=sage_fdr_method, score_column=sage_score_column,
                                    decoy_regex=sage_decoy_regex, mod_keep_regex=sage_mod_keep_regex,
                                    mod_name=sage_mod_name, require_mod=sage_require_mod,
                                    map_all_proteins=sage_map_all_proteins)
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

            # Step 2: catalogue
            cataloque_csv_path = os.path.join(output_dir, 'cataloque.csv')
            unimod_search_csv_path = os.path.join(output_dir, 'unimod_search.csv')
            if os.path.exists(cataloque_csv_path) and os.path.exists(unimod_search_csv_path):
                logger.info(f"Cataloque and unimod's files already exist in {cataloque_csv_path}")
            else:
                cataloque, unimod_search = safe_execute(
                    logger, "Generate a table with peptide identifications based on AA_stat results",
                    cataloque_create, unimod_df, name_of_modification, type_of_modification,
                    data_dir, localization_score_threshold)
                if cataloque is not None and unimod_search is not None:
                    cataloque.to_csv(cataloque_csv_path, index=False)
                    logger.info(f"The catalog is saved in {cataloque_csv_path}.")
                    unimod_search.to_csv(unimod_search_csv_path, index=False)
                    del unimod_df
                else:
                    sys.exit(1)

            # Step 3: all_psms_df
            all_psms_pickle_path = os.path.join(output_dir, 'pepxml_psms.pickle')
            unique_mass_psms_pickle_path = os.path.join(output_dir, 'unique_mass_psms.pickle')
            if os.path.exists(all_psms_pickle_path):
                logger.info(f"PSMs files already exist in {all_psms_pickle_path}")
            else:
                cataloque = pd.read_csv(cataloque_csv_path)
                unimod_search = pd.read_csv(unimod_search_csv_path)
                pepxml_res = safe_execute(
                    logger, "processing pepXML files",
                    process_pepxml_files, cataloque, pepxml_dir,
                    mass_tolerance, fdr_threshold, sorting_pepxml, nproc,
                    min_hits_for_fdr_calc, default_hyperscore_threshold, default_expect_threshold,
                    decoy_regex=msfragger_decoy_regex)
                if pepxml_res is None:
                    sys.exit(1)
                all_psms_df, cataloque, results_unique_mods = pepxml_res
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

            # Step 6: Annotation
            annotated_pickle_path = os.path.join(output_dir, 'annotated_df.pickle')
            if os.path.exists(annotated_pickle_path):
                logger.info(f"Loading existing annotated data from {annotated_pickle_path}")
            else:
                filtered_df_with_intens = pd.read_pickle(intens_pickle_path)
                psms_zero = pd.read_pickle(intens_zero_path)
                if filtered_df_with_intens is not None:
                    columns = ['Modification','id_prot','modified_peptide_x','position_in_protein',
                                                      'peptide_x','peptide_y','spectrum_x',
                                                      'spectrum_y','file_name','intensity','m/z','charge','sequence_y']
                    annot_df = filtered_df_with_intens[columns].copy()
                    final_df = pd.concat([psms_zero[columns],
                                          annot_df], ignore_index = True
                                        )
                    del filtered_df_with_intens
                    del psms_zero
                    del annot_df
                    _release_memory()
                    final_df = final_df[~final_df['m/z'].isna()]
                    annot_df = safe_execute(logger, "annotation of TMT labels", tags_annotation, final_df,
                                                           type_tmt, output_dir, nproc)
                    # the raw m/z/intensity table must not outlive its use:
                    # it is the largest object of this stage and would stay
                    # in RSS through all the following steps
                    del final_df
                    _release_memory()
                    if annot_df is None: sys.exit(1)
                    for c in ['m/z', 'intensity', 'Unnamed: 0']:
                        if c in annot_df.columns:
                            del annot_df[c]
                    annot_df.to_pickle(annotated_pickle_path)
                    logger.info(f"The dataframe with annotation is saved in {annotated_pickle_path}")
                else:
                    sys.exit(1)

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
            logger.info(f"Start normalisation.")
            annot_df = pd.read_pickle(annotated_pickle_path)
            # modifications excluded from the analysis (from config, plain
            # substring match, no regex)
            if 'Modification' in annot_df.columns:
                for ex_mod in exclude_modifications:
                    annot_df = annot_df[~annot_df['Modification'].str.contains(ex_mod, regex=False, na=False)]
            annot_df.reset_index(drop=True, inplace=True)

            # Sample annotation must run BEFORE normalization: it creates the
            # 'batch' column that tmt_normalization uses for within-plex channel
            # centering and cross-batch alignment (without it each file would be
            # treated as its own plex).
            if search_engine == 'sage':
                # Sage preprocessing is already sample-annotated; keep TMT_group*/mix_channels.
                if 'batch' not in annot_df.columns:
                    logger.error("Sage preprocessing did not produce a 'batch' column. Exiting.")
                    sys.exit(1)
                annot_df['batch'] = annot_df['batch'].astype(int)
            else:
                annot_df = safe_execute(logger, "annotation of samples", samples_annotation,
                                        annot_df, group_df_link)
                if annot_df is None: sys.exit(1)

            norm_df = safe_execute(logger, "normalization", tmt_normalization, annot_df,
                                   intensity_prefix=norm_intensity_prefix,
                                   min_fraction_valid=norm_min_fraction_valid,
                                   use_gis_for_batch=norm_use_gis_for_batch,
                                   normalize_target=norm_target,
                                   type_experiment=type_experiment,
                                   duplicate_spectrum=['spectrum_y'],
                                   gis_channel_center=norm_gis_channel_center)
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

        if sorting_pepxml == 'True':
            logger.error("sorting_pepxml='True' is not supported by the current "
                         "statistics pipeline (the WLS/limma model handles "
                         "per-channel missingness directly). Set sorting_pepxml=False.")
            sys.exit(1)

        is_phospho_experiment = type_experiment.strip().lower() == 'phospho enrichment'

        # FASTA sequences for the glycan linkage typing of residue-less
        # labels in _prepare_stats_df — loaded lazily and only once.
        _fasta_cache = {}

        def _fasta_dict():
            if 'dict' not in _fasta_cache:
                try:
                    _fasta_cache['dict'] = (load_fasta_dict(fasta_file)
                                            if fasta_file else {})
                except Exception as e:
                    logger.warning(f"Could not load the FASTA for glycan "
                                   f"residue typing: {e}")
                    _fasta_cache['dict'] = {}
            return _fasta_cache['dict']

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
                _mod_split = df['Modification'].astype('string').str.split('@', n=1)
                df['mod_AA'] = _mod_split.str[1]
                df['Modification'] = _mod_split.str[0]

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

        logger.info(f"Start calculate statistics.")
        if os.path.exists(norm_df_path):
            stats_df = _prepare_stats_df(pd.read_pickle(norm_df_path))
        else:
            logger.error(f"Normalized data not found at {norm_df_path}.")
            sys.exit(1)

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

        # --- identification catalogue: the master site set ----------------
        # cataloque.csv holds ALL identified modified peptides (AA_stat +
        # pepXML confirmation); the quantified table (stats_df) is a filtered
        # subset of it (RT/mzML/exclude-modification/normalization funnel).
        # Database annotation and the identification summaries must therefore
        # be based on the catalogue, not on the quantified subset.
        catalogue_sites = pd.DataFrame()
        if not is_phospho_experiment and search_engine != 'sage':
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
        _db_input_keys = ['id_prot', 'position_in_protein',
                          'modified_peptide_x', 'Modification']

        def build_db_annotation_input():
            if (is_phospho_experiment
                    or not set(_db_input_keys) <= set(stats_df.columns)):
                return stats_df
            quant_sites = stats_df.loc[
                stats_df['Modification'] != 'reference', _db_input_keys]
            return pd.concat([catalogue_sites, quant_sites],
                             ignore_index=True).drop_duplicates(
                                 subset=['id_prot', 'position_in_protein',
                                         'modified_peptide_x'])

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

        db_annotation_input = build_db_annotation_input()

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
        # output_dir/iptmnet_positions.csv and reused on reruns as long as it
        # covers the current catalogue (reset with --recalc_results).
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
            cres = None
            if os.path.isfile(annotation_path) and not args.recalc_results:
                cres_cached = pd.read_csv(annotation_path)
                if _db_cache_covers(cres_cached, db_annotation_input):
                    logger.info(f"Loading cached iPTMnet annotation from {annotation_path}")
                    cres = cres_cached
                else:
                    logger.info("Cached iPTMnet annotation does not cover the "
                                "current catalogue — re-annotating all sites.")
            if cres is None:
                cres = safe_execute(logger, "iPTMnet site annotation", annotate_sites_with_iptmnet,
                                    db_annotation_input, fasta_file=fasta_file, window=iptmnet_window,
                                    max_workers=nproc, output_dir=output_dir,
                                    iptmnet_source=iptmnet_source)
                if cres is None or cres.empty:
                    logger.warning("iPTMnet annotation produced no results; using original positions.")
                    cres = None
                else:
                    cres.to_csv(annotation_path, index=False)
                    logger.info(f"iPTMnet annotation is saved in {annotation_path}")

            if cres is not None and is_phospho_experiment:
                # Phospho enrichment: iPTMnet annotation is INFORMATIONAL
                # only (in_iPTM / perhapse_*). Position rescue and
                # modification-type refinement are NOT applied: with no
                # reference peptides the identified site itself is the
                # quantified entity, and re-typing/re-positioning it would
                # break the one-to-one link between the quantified rows and
                # the site keys used by the enrichment statistics below.
                cres['position_in_protein'] = pd.to_numeric(
                    cres['position_in_protein'], errors='coerce').astype('Int64')
                stats_df['position_in_protein'] = pd.to_numeric(
                    stats_df['position_in_protein'], errors='coerce').astype('Int64')
                stats_df = stats_df.merge(
                    cres[['id_prot', 'position_in_protein', 'modified_peptide_x',
                          'in_iPTM', 'perhapse_in_iPTM', 'perhapse_position',
                          'perhapse_ptm_type']],
                    how='left',
                    on=['id_prot', 'position_in_protein', 'modified_peptide_x'])
            elif cres is not None:
                cres['position_in_protein'] = cres['position_in_protein'].astype('int')
                stats_df['position_in_protein'] = stats_df['position_in_protein'].astype('int')
                stats_df = stats_df.merge(cres[['id_prot', 'position_in_protein', 'modified_peptide_x',
                                                'in_iPTM', 'perhapse_in_iPTM', 'perhapse_position',
                                                'perhapse_ptm_type', 'rescued_position', 'rescued_ptm_type']],
                                          how='left',
                                          on=['id_prot', 'position_in_protein', 'modified_peptide_x'])

                stats_df = stats_df.drop_duplicates(
                    subset=['id_prot', 'position_in_protein', 'modified_peptide_x', 'Modification',
                            'spectrum_y', 'rescued_position', 'rescued_ptm_type'])

                # Type refinement from the database annotation — ALWAYS:
                # a matched iPTMnet entry knows the PTM class at least as
                # well as the raw search label. 'reference' rows are never
                # touched, and unmatched sites keep the normalize_mod class.
                _type_mask = (stats_df['rescued_ptm_type'].notna()
                              & (stats_df['Modification'] != 'reference'))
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
                else:
                    logger.info("iptmnet_rescue=False: keeping the original positions.")
                # rescued_* have served their purpose (nothing downstream
                # references them); the perhapse_* columns stay informational.
                del stats_df['rescued_position'], stats_df['rescued_ptm_type']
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
        # informational (in_dbPTM, dbptm_ptm_types, dbptm_pmids, perhapse_*):
        # original and rescued positions are left unchanged.
        # The result is cached in output_dir/dbptm_positions.csv
        # (reused while it covers the current catalogue; reset with
        # --recalc_results). Independent of db_annotation (iPTMnet).
        # Runs for phospho-enrichment data too (informational columns only).
        if dbptm_annotation:
            # iPTMnet rescue above may have replaced stats_df positions —
            # rebuild the input so the dbPTM merge below still matches.
            db_annotation_input = build_db_annotation_input()
            dbptm_path = os.path.join(output_dir, 'dbptm_positions.csv')
            dres = None
            if os.path.isfile(dbptm_path) and not args.recalc_results:
                # dtype='string': the PMID column must not become a float
                dres_cached = pd.read_csv(dbptm_path,
                                          dtype={'dbptm_ptm_types': 'string',
                                                 'dbptm_pmids': 'string'})
                if _db_cache_covers(dres_cached, db_annotation_input):
                    logger.info(f"Loading cached dbPTM annotation from {dbptm_path}")
                    dres = dres_cached
                else:
                    logger.info("Cached dbPTM annotation does not cover the "
                                "current catalogue — re-annotating all sites.")
            if dres is None:
                dres = safe_execute(logger, "dbPTM site annotation", annotate_sites_with_dbptm,
                                    db_annotation_input, fasta_file=fasta_file, window=dbptm_window,
                                    max_workers=nproc, output_dir=output_dir)
                if dres is None or dres.empty:
                    logger.warning("dbPTM annotation produced no results.")
                    dres = None
                else:
                    dres.to_csv(dbptm_path, index=False)
                    logger.info(f"dbPTM annotation is saved in {dbptm_path}")

            if dres is not None:
                # Int64 (nullable) in case of NaN positions in stats_df
                dres['position_in_protein'] = pd.to_numeric(
                    dres['position_in_protein'], errors='coerce').astype('Int64')
                stats_df['position_in_protein'] = pd.to_numeric(
                    stats_df['position_in_protein'], errors='coerce').astype('Int64')
                stats_df = stats_df.merge(
                    dres[['id_prot', 'position_in_protein', 'modified_peptide_x',
                          'in_dbPTM', 'dbptm_ptm_types', 'dbptm_pmids',
                          'perhapse_in_dbPTM', 'perhapse_position_dbptm',
                          'perhapse_ptm_type_dbptm']],
                    how='left',
                    on=['id_prot', 'position_in_protein', 'modified_peptide_x'])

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

        def median_mod_ref_pairs(sub, mod):
            """
            Per site: number of channels where BOTH modified and reference rows
            are observed. Used only when min_pairs_for_stoich > 0.

            NOTE: meaningful only if reference rows share (id_prot,
            position_in_protein) keys with modified rows; if references carry
            peptide-level positions, this criterion is uninformative — keep
            min_pairs_for_stoich = 0 in that case.
            """
            pairs = []
            for _, site_df in sub.groupby(['id_prot', 'position_in_protein']):
                # type-level match, consistent with the per-mod masks below
                mod_rows = site_df[mod_type.loc[site_df.index] == mod]
                ref_rows = site_df[site_df['Modification'] == 'reference']
                if mod_rows.empty or ref_rows.empty:
                    continue
                both = int((mod_rows[channel_cols].notna().any(axis=0) &
                            ref_rows[channel_cols].notna().any(axis=0)).sum())
                pairs.append(both)
            return float(np.median(pairs)) if pairs else 0.0

        def save_stats_results(tag, res_tuple):
            """Save the 11-tuple returned by statistics(); guards None/empty.

            The 11th element (unadj_df) holds sites tested WITHOUT protein
            adjustment and is saved to a separate *_not_protein_adjusted.csv.

            The design matrix is intentionally NOT saved: it is fully
            determined by the grouping file and the contrast definitions, and
            only the last contrast's design would be kept anyway.
            """
            (stats_df_res, expr_all, expr_corrected, df_site,
             weights_df, design, noagg, perm_df,
             perm_pvals_df, spikein_df, unadj_df) = res_tuple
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
                               stats_df.reset_index(drop=True), skip_eb=False, **stats_kwargs)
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

                enough = (num_sites_mod >= min_sites_mod) and \
                         (num_ref_total >= min_ref) and \
                         (med_obs >= min_obs_per_site)

                if enough and min_pairs_for_stoich > 0:
                    med_pairs = median_mod_ref_pairs(stats_mod, mod)
                    enough = med_pairs >= min_pairs_for_stoich
                else:
                    med_pairs = np.nan

                if not enough:
                    logger.warning(f"Not enough data for {mod}: sites={num_sites_mod}, "
                                   f"refs={num_ref_total}, median_obs/site={med_obs:.1f}, "
                                   f"median_mod_ref_pairs={med_pairs}")
                    common_mod.append(mod)
                    continue

                logger.info(f"Running stats for mod {mod}: sites={num_sites_mod}, "
                            f"refs={num_ref_total}, median_obs/site={med_obs:.1f}")
                res = safe_execute(logger, f"calculate statistics ({mod})", statistics,
                                   stats_mod.reset_index(drop=True),
                                   skip_eb=False, **stats_kwargs)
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
                                       skip_eb=True, **stats_kwargs)
                    if res is not None:
                        save_stats_results('common', res)
                else:
                    logger.warning(f"Common pool too small ({n_common_sites} sites < "
                                   f"min_sites_for_common={min_sites_for_common}); "
                                   "statistical testing skipped for rare modifications.")

        # statistics finished successfully — write the cache marker
        with open(stats_done_marker, 'w') as fh:
            fh.write(pd.Timestamp.now().isoformat())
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
                        sres = None
                        if (os.path.isfile(signor_sites_path)
                                and os.path.isfile(signor_edges_path)
                                and not args.recalc_results):
                            try:
                                sres_cached = (pd.read_csv(signor_sites_path,
                                                           dtype={'signor_regulations': 'string',
                                                                  'signor_regulators': 'string',
                                                                  'signor_pmids': 'string'}),
                                               pd.read_csv(signor_edges_path))
                                if _db_cache_covers(sres_cached[0], db_annotation_input):
                                    logger.info(f"Loading cached SIGNOR annotation from {signor_sites_path}")
                                    sres = sres_cached
                                else:
                                    logger.info("Cached SIGNOR annotation does not cover "
                                                "the current catalogue — re-annotating all sites.")
                            except (OSError, pd.errors.ParserError) as e:
                                logger.warning(f"Could not read cached SIGNOR files ({e}); re-fetching.")
                                sres = None
                        if sres is None:
                            sres = safe_execute(logger, "SIGNOR site annotation",
                                                annotate_sites_with_signor, db_annotation_input,
                                                organism=signor_organism,
                                                max_workers=signor_max_workers,
                                                output_dir=output_dir)
                            if sres is None or sres[0] is None or sres[0].empty:
                                logger.warning("SIGNOR annotation produced no results.")
                                sres = None
                            else:
                                sres[0].to_csv(signor_sites_path, index=False)
                                sres[1].to_csv(signor_edges_path, index=False)
                                logger.info(f"SIGNOR annotation is saved in {signor_sites_path} "
                                            f"(edge table: {signor_edges_path})")

                        if sres is not None:
                            signor_sites_df, signor_edges_df = sres
                            # Int64 (nullable) in case of NaN positions in stats_df
                            signor_sites_df['position_in_protein'] = pd.to_numeric(
                                signor_sites_df['position_in_protein'], errors='coerce').astype('Int64')
                            stats_df['position_in_protein'] = pd.to_numeric(
                                stats_df['position_in_protein'], errors='coerce').astype('Int64')
                            stats_df = stats_df.merge(
                                signor_sites_df[['id_prot', 'position_in_protein',
                                                 'modified_peptide_x', 'in_SIGNOR',
                                                 'signor_evidence', 'signor_effect_on_protein',
                                                 'signor_regulations', 'signor_regulators',
                                                 'signor_pmids']],
                                how='left',
                                on=['id_prot', 'position_in_protein', 'modified_peptide_x'])

                            # --- interpretable "PTM effect on protein" network ---
                            if signor_network:
                                network_path = os.path.join(output_dir, 'signor_network.html')
                                safe_execute(logger, "SIGNOR network", build_signor_network,
                                             signor_edges_df, signor_sites_df, network_path,
                                             output_dir=output_dir,
                                             alpha=report_alpha, logfc_thr=report_logfc)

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


    # --- data layer (parquet), HTML report and interactive mode -----------
    # Runs both on a fresh calculation and on a rerun with a statistics
    # cache: the parquet layer (<output_dir>/report_data/) is the shared
    # data source for the report and the Dash app (with CSV/pickle
    # fallback).
    wants_interactive = args.interactive or interactive_cfg or args.run_server
    if html_report or wants_interactive:
        safe_execute(logger, "export report data layer (parquet)",
                     export_report_data, output_dir)
    if html_report:
        safe_execute(logger, "HTML report generation", generate_report,
                     output_dir, fasta_file=fasta_file, plotlyjs=report_plotlyjs,
                     top_proteins=report_top_proteins,
                     alpha=report_alpha, logfc_thr=report_logfc)

    logger.info("The program is complete.")

    if wants_interactive:
        logger.info("Launching Dash interactive server (--interactive)...")
        os.environ['OUTPUT_DIR'] = output_dir
        os.environ['port_n'] = str(port_n)
        os.environ['fasta'] = fasta_file
        subprocess.Popen([sys.executable, os.path.join(os.path.dirname(__file__), 'dash_server.py')])
    else:
        logger.info("Interactive mode was not requested (--interactive / interactive=True). Shutting down.")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
