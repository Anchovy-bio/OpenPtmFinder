"""
dbconnect.py — low-level external-API access.

- get_protein_info_from_iptmnet / fetch_protein: per-protein iPTMnet
  substrate query used by ptm_annotation.py.
- load_iptmnet_ptm_dump: offline access to a locally downloaded iPTMnet
  dump (ptm.txt) used by ptm_annotation.py when the iPTMnet API server is
  unavailable (iptmnet_source != 'api').
- map_uniprot_ids: UniProt ID-mapping REST API
  (https://www.uniprot.org/id-mapping) resolving obsolete/secondary
  accessions to current primary accessions, so that proteins whose ids
  changed since the experiment can still be annotated in iPTMnet.

The former full-dump helpers (dbPTM per-modification downloads and the
legacy SIGNOR graph code) were superseded by dbptm_annotation.py and
signor_annotation.py, which fetch per-protein pages instead of whole-database
dumps, and were removed.
"""

import logging
import os
import time
from io import StringIO

import pandas as pd
import requests

logger = logging.getLogger(__name__)

UNIPROT_IDMAPPING_API = "https://rest.uniprot.org/idmapping"

# Transient HTTP statuses worth retrying (rate limiting / server overload).
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


def _request_with_retry(method, url, session=None, retries=3, timeout=30,
                        backoff=2.0, max_delay=30.0, **kwargs):
    """HTTP request with exponential backoff on transient failures.

    Retries on 429/5xx responses (honouring the Retry-After header) and on
    connection resets / timeouts / truncated bodies; any other HTTP error
    (e.g. 404) is raised immediately. On persistent failure the LAST
    exception is raised — callers must distinguish 'request failed'
    (exception) from 'no data' (empty/None result), because treating a
    server outage as 'no data' poisons the annotation caches with fake
    all-negative results.
    """
    http = session if session is not None else requests
    for attempt in range(retries + 1):
        try:
            resp = http.request(method, url, timeout=timeout, **kwargs)
        except (requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
                requests.exceptions.ChunkedEncodingError) as e:
            if attempt >= retries:
                raise
            delay = min(backoff * (2 ** attempt), max_delay)
            logger.info(f"{type(e).__name__} for {url} — "
                        f"retry {attempt + 1}/{retries} in {delay:.0f}s")
            time.sleep(delay)
            continue
        if resp.status_code in RETRYABLE_STATUS_CODES and attempt < retries:
            delay = min(backoff * (2 ** attempt), max_delay)
            retry_after = resp.headers.get("Retry-After")
            if retry_after:
                try:  # server asks for a longer wait — honour it
                    delay = max(delay, min(float(retry_after), 120.0))
                except (TypeError, ValueError):
                    pass
            logger.info(f"HTTP {resp.status_code} from {url} — "
                        f"retry {attempt + 1}/{retries} in {delay:.0f}s")
            time.sleep(delay)
            continue
        resp.raise_for_status()
        return resp


def get_protein_info_from_iptmnet(uniprot_id, session=None, retries=4):
    """
    Fetch substrate PTM entries for one protein from the iPTMnet API.

    Args:
        uniprot_id (str): UniProt accession of the protein.
        session (requests.Session, optional): session for connection reuse.
        retries (int): retries on transient failures (429/5xx, connection
            resets) with exponential backoff.

    Returns:
        pd.DataFrame or None — None ONLY for a genuine miss (the protein is
        unknown to iPTMnet (404) or has no substrate entries (empty body)).
        A persistent server/network failure raises
        requests.exceptions.RequestException so the caller can tell an outage
        apart from a real negative.
    """
    base_url = "https://research.bioinformatics.udel.edu/iptmnet/api"
    endpoint = f"{uniprot_id}/substrate"
    url = f"{base_url}/{endpoint}"

    try:
        req = _request_with_retry("GET", url, session=session,
                                  retries=retries, timeout=30)
    except requests.exceptions.HTTPError as e:
        if e.response is not None and e.response.status_code == 404:
            return None  # accession unknown to iPTMnet — a genuine miss
        raise
    try:
        return pd.read_csv(StringIO(req.text), sep=",")
    except pd.errors.EmptyDataError:
        return None  # known protein without substrate entries


# ---------------------------------------------------------------------------
# Local iPTMnet dump (offline fallback when the iPTMnet API server is down)
# ---------------------------------------------------------------------------

# Fixed column layout of ptm.txt (release 6.2+; tab-delimited, NO header
# row — data starts at the first line; the order is documented in the
# release readme, https://research.bioinformatics.udel.edu/iptmnet/download):
#   ptm_type, source, substrate_UniProtAC, substrate_genename, organism,
#   site, enzyme_UniProtAC, enzyme_genename, note, pmid
PTM_DUMP_NAMES = ('ptm_type', 'source', 'substrate_UniProtAC',
                  'substrate_genename', 'organism', 'site',
                  'enzyme_UniProtAC', 'enzyme_genename', 'note', 'pmid')
PTM_DUMP_USECOLS = ('ptm_type', 'substrate_UniProtAC', 'site')


def load_iptmnet_ptm_dump(ptm_file, query_ids):
    """Load substrate PTM entries from a locally downloaded iPTMnet dump.

    Args:
        ptm_file (str): path to ptm.txt of an iPTMnet release (tab-delimited,
            headerless, fixed column order per the release readme; download:
            https://research.bioinformatics.udel.edu/iptmnet/download ->
            ptm.txt). A prepended header line is detected and skipped.
        query_ids (iterable of str): accessions to select, matched EXACTLY
            against the dump's substrate_UniProtAC. Isoform-suffixed dump
            rows ('O00716-1') are selected only for the isoform id
            'O00716-1', canonical rows ('O00716') only for the canonical id
            — the same matching the API applies through its sub_form column
            (a substrate query returns one row per proteoform, and the
            caller merges on the exact form), so dump mode and API mode
            annotate identically.

    Returns:
        pd.DataFrame with columns ptm_type, substrate_UniProtAC, site for
        every dump row whose substrate accession is in query_ids.
        The dump vocabulary is UPPERCASE ('PHOSPHORYLATION'); ptm_type is
        returned in the mixed-case API vocabulary ('Phosphorylation') so
        that normalize_iptmnet_type / classes_compatible behave exactly as
        in the API mode (str.title() covers all release 6.2 values).

    Raises:
        FileNotFoundError / ValueError / pd.errors.ParserError: the dump is
        missing or unreadable. The caller MUST treat this like a transport
        failure (RuntimeError path in ptm_annotation) and not cache an
        all-negative annotation.
    """
    wanted = sorted({str(q).strip() for q in query_ids})
    # The release dump has NO header row; detect one anyway (a file with a
    # prepended header line still parses) and skip it when present.
    with open(ptm_file, 'r', encoding='utf-8', errors='replace') as fh:
        first_field = fh.readline().split('\t')[0].strip().lower()
    if first_field == 'ptm_type':
        df = pd.read_csv(ptm_file, sep='\t', dtype=str, header=0,
                         usecols=PTM_DUMP_USECOLS, on_bad_lines='skip')
    else:
        df = pd.read_csv(ptm_file, sep='\t', dtype=str, header=None,
                         names=PTM_DUMP_NAMES, usecols=PTM_DUMP_USECOLS,
                         on_bad_lines='skip')
    df = df.dropna(subset=['substrate_UniProtAC', 'site'])
    df['substrate_UniProtAC'] = df['substrate_UniProtAC'].str.strip()
    # a few dump rows carry stray whitespace in the site field ('S25 ')
    df['site'] = df['site'].str.strip()
    df['ptm_type'] = df['ptm_type'].str.strip().str.lower().str.title()
    return df[df['substrate_UniProtAC'].isin(wanted)]


def fetch_protein(prot, session):
    """Fetch iPTMnet substrate entries; isoform ids ('P04637-2') are resolved
    through the canonical accession."""
    prot_nat = prot.split('-')[0] if '-' in prot else prot
    df = get_protein_info_from_iptmnet(prot_nat, session=session)
    return df


# ---------------------------------------------------------------------------
# UniProt ID mapping (obsolete/secondary accessions -> current primary ones)
# ---------------------------------------------------------------------------

def _next_page_url(response):
    """Next-page URL of a paginated UniProt response (RFC 5988 Link header)."""
    link = response.headers.get("Link", "")
    for part in link.split(","):
        if 'rel="next"' in part:
            return part.split(";")[0].strip().strip("<>")
    return None


def map_uniprot_ids(uniprot_ids, session=None, poll_interval=2.0,
                    timeout=300.0):
    """Map UniProt accessions to current primary accessions.

    Uses the UniProt ID-mapping REST API (https://www.uniprot.org/id-mapping):
    one job is submitted for all ids (from=UniProtKB_AC-ID, to=UniProtKB),
    polled until finished, and the UniProtKB results are read (with
    pagination). This resolves secondary/obsolete accessions (merged or
    demerged entries) that services like iPTMnet do not know.

    Args:
        uniprot_ids (iterable of str): accessions to map.
        session (requests.Session, optional): session for connection reuse.
            NB: do NOT pass a session whose Accept header forces a non-JSON
            format — the results endpoint honours content negotiation.
        poll_interval (float): seconds between job-status polls.
        timeout (float): max seconds to wait for the mapping job.

    Returns:
        dict: {submitted_id: current_primary_accession}. Ids UniProt could
        not map (deleted entries) are absent. Demerged accessions mapping to
        several current entries keep the first hit (a warning is logged).

    Raises:
        RuntimeError: the mapping job could not be submitted, polled or read
            (network/API failure, job timeout). Callers MUST NOT treat this
            as 'all ids unmappable' — otherwise a transient outage would be
            cached as permanent negative mappings.
    """
    ids = sorted({str(i).strip() for i in uniprot_ids if str(i).strip()})
    if not ids:
        return {}
    try:
        run = _request_with_retry(
            "POST", f"{UNIPROT_IDMAPPING_API}/run", session=session,
            retries=4, timeout=30,
            data={"from": "UniProtKB_AC-ID", "to": "UniProtKB",
                  "ids": ",".join(ids)})
        job_id = run.json()["jobId"]

        deadline = time.time() + timeout
        while True:
            # When the job finishes, the status endpoint redirects (303) to
            # the results payload; requests follows the redirect, so the
            # final JSON IS the results page (plus its Link header).
            status = _request_with_retry(
                "GET", f"{UNIPROT_IDMAPPING_API}/status/{job_id}",
                session=session, retries=4, timeout=30)
            payload = status.json()
            if "jobStatus" in payload:  # NEW/RUNNING -> keep polling
                if time.time() > deadline:
                    raise TimeoutError(
                        f"UniProt ID-mapping job {job_id} timed out")
                time.sleep(poll_interval)
                continue
            break

        results = list(payload.get("results", []))
        next_url = _next_page_url(status)
        while next_url:  # follow pagination for large jobs
            page = _request_with_retry("GET", next_url, session=session,
                                       retries=4, timeout=30)
            results.extend(page.json().get("results", []))
            next_url = _next_page_url(page)

        mapping, multi = {}, {}
        for item in results:
            to = item.get("to")
            new_id = (to.get("primaryAccession") if isinstance(to, dict)
                      else str(to)) if to else None
            if not new_id:
                continue
            old_id = item.get("from")
            if old_id in mapping and mapping[old_id] != new_id:
                multi.setdefault(old_id, {mapping[old_id]}).add(new_id)
            else:
                mapping[old_id] = new_id
        if multi:
            logger.warning(f"Demerged accessions with several current entries: "
                           f"{len(multi)} proteins (first entry kept).")
        return mapping
    except Exception as e:
        raise RuntimeError(f"UniProt ID mapping unavailable: {e}") from e


# ---------------------------------------------------------------------------
# Shared accession-mapping cache (<output_dir>/uniprot_idmap.csv)
# ---------------------------------------------------------------------------
# All database annotations (iPTMnet, dbPTM, SIGNOR) share ONE mapping cache:
# the first annotation that meets an unknown (obsolete/secondary) accession
# resolves it through UniProt ID mapping and stores the pair; later
# annotations then query their databases with the CURRENT accession directly
# and relabel the results back to the original id. Ids that could not be
# resolved are cached as identity pairs (id -> id) so they are never
# re-submitted to the API.

IDMAP_CACHE_FILENAME = "uniprot_idmap.csv"


def load_idmap(output_dir):
    """Load the shared UniProt accession mapping
    (<output_dir>/uniprot_idmap.csv) as {original_id: current_id};
    {} when absent or unreadable."""
    if not output_dir:
        return {}
    path = os.path.join(output_dir, IDMAP_CACHE_FILENAME)
    if not os.path.isfile(path):
        return {}
    try:
        df = pd.read_csv(path, dtype=str)
        return dict(zip(df['original_id'], df['current_id']))
    except Exception as e:
        logger.warning(f"Could not read the UniProt ID-mapping cache {path}: {e}")
        return {}


def _save_idmap(output_dir, mapping: dict):
    """Persist the shared accession mapping (overwrites the cache file)."""
    path = os.path.join(output_dir, IDMAP_CACHE_FILENAME)
    df = pd.DataFrame({'original_id': list(mapping),
                       'current_id': list(mapping.values())})
    df.to_csv(path, index=False)


def apply_idmap(ids, output_dir=None):
    """{original_id: query_id} — replace accessions with their mapped
    current counterparts where the shared cache has one (identity
    otherwise). Use this BEFORE querying a database."""
    cached = load_idmap(output_dir)
    if not cached:
        return {str(i): str(i) for i in ids}
    return {str(i): cached.get(str(i), str(i)) for i in ids}


def resolve_unmapped_ids(missing_ids, output_dir=None):
    """Resolve database misses to current UniProt accessions.

    Cache-aware wrapper around map_uniprot_ids: ids already present in the
    shared cache are answered from disk (positives return the stored
    accession, negatives are skipped), only never-seen ids are submitted to
    the UniProt ID-mapping API — so the API is hit at most once per id
    across ALL database annotations and reruns. New results (positives AND
    negatives, the latter as identity pairs) are appended to the cache when
    output_dir is given.

    Negatives are cached ONLY after a successfully completed mapping job:
    if the UniProt API is unreachable, map_uniprot_ids raises BEFORE any
    cache write, so a transient outage is never persisted as permanent
    'unresolvable' identity pairs (previously a single connection reset
    poisoned the cache for all submitted ids).

    Returns {original_id: current_id} for resolvable ids only.
    """
    ids = list(dict.fromkeys(str(i) for i in missing_ids))  # dedupe, keep order
    if not ids:
        return {}
    cached = load_idmap(output_dir)
    out, todo = {}, []
    for i in ids:
        if i in cached:
            if cached[i] != i:      # cached positive
                out[i] = cached[i]
            # cached identity pair = known negative -> skip silently
        else:
            todo.append(i)
    if not todo:
        return out
    # raises RuntimeError on API failure — nothing is cached in that case
    new_map = map_uniprot_ids(todo)
    resolved = {k: v for k, v in new_map.items() if v and v != k}
    out.update(resolved)
    if output_dir:
        for k in todo:  # negatives are cached as identity pairs
            cached[k] = resolved.get(k, k)
        try:
            _save_idmap(output_dir, cached)
            if resolved:
                logger.info(f"UniProt ID-mapping cache updated (+{len(resolved)} "
                            f"resolved): {os.path.join(output_dir, IDMAP_CACHE_FILENAME)}")
        except OSError as e:
            logger.warning(f"Could not write the UniProt ID-mapping cache: {e}")
    return out
