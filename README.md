# OpenPtmFinder

<p align="left">
  <a href="https://www.python.org/"><img alt="Python 3.10–3.11" src="https://img.shields.io/badge/Python-3.10--3.11-3776AB?style=for-the-badge&logo=python&logoColor=white"></a>
  <img alt="OpenPtmFinder 3.0" src="https://img.shields.io/badge/OpenPtmFinder-3.0-6C5CE7?style=for-the-badge">
  <a href="https://www.apache.org/licenses/LICENSE-2.0"><img alt="Apache 2.0" src="https://img.shields.io/badge/License-Apache--2.0-2E8B57?style=for-the-badge"></a>
</p>

OpenPtmFinder is a Python tool for open-search PTM analysis in TMT-based proteomics. It combines mass-shift interpretation, residue-level site construction, reporter-ion normalization, differential analysis, protein-abundance adjustment, database annotation, and interactive reporting in one workflow.

OpenPtmFinder uses identifications and mass-shift interpretations produced by **[MSFragger](https://github.com/Nesvilab/MSFragger), [Sage](https://github.com/lazear/sage), and [AA_stat](https://github.com/SimpleNumber/aa_stat)**; it does not replace these upstream tools.

## Main features

- Open-search interpretation using AA_stat and UniMod, with modification- and residue-aware site identifiers.
- MSFragger and Sage input branches for TMT10plex, TMT11plex, TMT16plex, and other supported reporter layouts.
- Robust precision-weighted aggregation at site or peptide level, with peptide-median and peptide-sum alternatives.
- Batch-aware differential models with optional empirical-Bayes variance moderation and Benjamini–Hochberg correction.
- Sample-specific protein-abundance adjustment for whole-proteome data, with reference and adjustment diagnostics.
- Optional batch-stratified permutation and spike-in validation.
- iPTMnet, dbPTM, and SIGNOR annotations, candidate PTM site-sharing summaries, and separate SIGNOR networks for pairwise contrasts.
- CSV results, expression and weight matrices, and a portable interactive HTML report.

## Supported workflows

The analysis branch is selected by `PARAMETERS.search_engine` and `STATISTICS.type_experiment`.

| Workflow | Main settings | Required inputs | Protein adjustment |
|---|---|---|---|
| MSFragger whole-proteome open search | `search_engine = msfragger`, `type_experiment = whole proteome` | AA_stat outputs, pepXML, mzML, protein FASTA, UniMod XML, grouping CSV | Yes, when eligible reference PSMs are available |
| Sage whole-proteome open search | `search_engine = sage`, `type_experiment = whole proteome` | AA_stat outputs, Sage results, protein FASTA, UniMod XML, grouping CSV | Yes, when eligible reference PSMs are available |
| Sage phospho enrichment | `search_engine = sage`, `type_experiment = phospho enrichment` | Sage results, protein FASTA, grouping CSV | No; enriched data lack whole-proteome reference PSMs |

For Sage, `sage_dir` may point to one result directory or a parent containing several result directories. Each result directory must contain `results.sage.tsv` and `tmt.tsv`.

## Installation

OpenPtmFinder 3.0 requires **Python 3.10 or 3.11**. A separate environment is recommended because the package includes pinned scientific and deep-learning dependencies.

```bash
conda create -n openptmfinder python=3.11 -y
conda activate openptmfinder

git clone https://github.com/Anchovy-bio/OpenPtmFinder.git
cd OpenPtmFinder
python -m pip install .
```

Verify the installation:

```bash
OpenPtmFinder --help
```

## Configuration

Ready-to-edit templates with inline parameter descriptions are stored in [openptmfinder/data/](openptmfinder/data/):

- [MSFragger whole-proteome open search](openptmfinder/data/config_whole_proteome.ini)
- [Sage phospho-enrichment analysis](openptmfinder/data/config_phospho_enriched.ini)

UniMod, iPTMnet, and the example grouping CSV are stored in the same directory. The repository provides these two analysis examples rather than a preselected `config.ini`; choose one and pass it explicitly with `--config`.

**The values shown in each template are the defaults for that analysis workflow unless a comment states otherwise.** Before running, replace every `/path/to/...` placeholder in the selected template. Empty fields are intentionally unused in that analysis branch. Numeric and Boolean values in unused sections are retained where required by the current configuration parser.

When `--config` is omitted, OpenPtmFinder searches `./config.ini`, `~/.config/OpenPtmFinder/config.ini`, `/etc/OpenPtmFinder/config.ini`, and then `openptmfinder/data/config.ini`.

## Quick start

1. Select a configuration template and fill in the input and output paths.
2. Check `search_engine`, `type_experiment`, `type_tmt`, and `calculating_method`.
3. Prepare the grouping CSV as described below.
4. Run the analysis:

```bash
OpenPtmFinder --config /path/to/config.ini
```

Input paths and the process count can also be overridden from the command line:

```bash
OpenPtmFinder \
  --config /path/to/config.ini \
  --output_dir /path/to/results \
  --nproc 8 \
  --verbosity INFO
```

After completion, open `openptmfinder_report.html` in the output directory. With `report_plotlyjs = inline`, the report works offline and does not require a local server.

## Grouping CSV

The grouping file connects raw files, TMT batches, reporter channels, and experimental groups.

| Column | Required | Description |
|---|---:|---|
| `file_name` | Yes | Raw-file identifier matching the upstream search results. |
| `batch` | Yes | TMT plex or batch identifier. |
| `TMT_group1`, `TMT_group2` | Yes | Reporter-channel lists for at least two experimental groups. |
| `TMT_group3`, etc. | No | Additional groups; every pairwise contrast is tested. |
| `mix_channels` | No | Reporter channels forming the global internal standard (GIS). |

Example:

```csv
file_name,batch,TMT_group1,TMT_group2,mix_channels
sample01.mzML,1,"['127C', '128N', '130N']","['129C', '130C', '131N']","['126', '131C']"
sample02.mzML,2,"['127C', '128N', '130N']","['129C', '130C', '131N']","['126', '131C']"
```

Use reporter labels such as `126`, `127N`, `127C`, and `131C`. Keep group-column names consistent across rows. Whenever possible, include both compared conditions within the same plex; if condition is fully confounded with batch, its effect cannot be estimated.

A larger example is provided in [openptmfinder/data/group_df.csv](openptmfinder/data/group_df.csv).

## Main outputs

Statistical filenames contain `{method}` for the selected aggregation method and `{tag}` for the modification family or common pool.

| File or pattern | Contents |
|---|---|
| `final_stat_result_{method}_{tag}.csv` | Main differential results: protein-adjusted whole-proteome analysis or unadjusted enriched-PTM analysis. |
| `final_stat_result_{method}_{tag}_not_protein_adjusted.csv` | Separate results for whole-proteome features without an eligible protein reference. |
| `final_stat_result_{method}_{tag}_unadjusted.csv` | Independent unadjusted sensitivity analysis for features with a protein reference. |
| `protein_adjustment_qc_{method}_{tag}.csv` | Reference support, site–protein coupling, weights, and raw/adjusted effect diagnostics. |
| `expr_all_{method}_{tag}.csv`, `expr_all_corrected_{method}_{tag}.csv` | Aggregated expression before and after protein adjustment, where applicable. |
| `weights_df_{method}_{tag}.csv` | Observation weights used by the weighted model. |
| `permutation_{method}_{tag}.csv`, `spikein_{method}_{tag}.csv` | Optional permutation and spike-in validation summaries. |
| `openptmfinder_report.html` | Interactive report with PTM landscapes, volcano plots, result tables, heatmaps, crosstalk summaries, and QC. |
| `signor_network_{NN}_{contrast}.html` | Separate interactive SIGNOR network for each pairwise contrast when SIGNOR annotation is enabled. |
| `openptmfinder.log` | Run settings, warnings, design diagnostics, and output locations. |

For `contrast = TMT_group2_vs_TMT_group1`, `logFC` is on the log₂ scale and is oriented as **group2 minus group1**. `is_diff = True` requires both the configured adjusted-P threshold and the selected fixed or adaptive-MAD fold-change threshold.

Adjusted, unadjusted-with-reference, and no-reference results are separate statistical families and should not be pooled for hit calling.

## Recalculation and cached results

OpenPtmFinder reuses identification, annotation, normalization, and statistical caches. To force statistical recalculation:

```bash
OpenPtmFinder --config /path/to/config.ini --recalc_results
```

When changing only `calculating_method`, for example from `site_robust` to `peptide_robust`, you can keep the same `output_dir` and run `--recalc_results`. Compatible upstream identification caches are reused, while normalization and downstream statistical results are recalculated.

For a clean analysis after changing upstream identifications or modification-selection settings, use a new `output_dir`; existing identification caches may otherwise be reused.

To rebuild HTML outputs from completed results without preprocessing, statistical refitting, or database queries:

```bash
OpenPtmFinder \
  --config /path/to/config.ini \
  --output_dir /path/to/existing_results \
  --report_only
```

`--report_only` is mutually exclusive with `--recalc_results` and `--no_report`.

## Troubleshooting

- **Missing AA_stat or Sage input:** open-search branches require `interpretations.json` and mass-bin CSV files; every Sage result directory requires `results.sage.tsv` and `tmt.tsv`.
- **No testable sites:** inspect `openptmfinder.log`, reporter labels, `file_name` values, decoy patterns, and the `min_group_for_stats`, `min_batches`, and `min_samples_per_group` thresholds.
- **No protein adjustment:** use `type_experiment = whole proteome` and check that eligible zero-shift reference PSMs with matching protein identifiers are available.
- **Offline annotation:** set `iptmnet_source` to a local `ptm.txt` dump or disable optional database annotations. Use `report_plotlyjs = inline` for offline reports.
- **Installation failure:** check that the active environment uses Python 3.10 or 3.11.

Run `OpenPtmFinder --help` for the complete command-line interface.

## Reproducibility

For reproducible analyses, preserve the OpenPtmFinder version or commit, completed configuration, grouping CSV, upstream search settings, log file, and final result tables.

## License and third-party resources

OpenPtmFinder 3.0 is distributed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0), as declared in `setup.py`.

External resources retain their own licenses and citation requirements. The bundled iPTMnet data retain the license and citation notice distributed with the data files. When using iPTMnet, dbPTM, SIGNOR, UniMod, AA_stat, MSFragger, Sage, or DeepLC, cite the corresponding resource according to its documentation.

**Repository:** [github.com/Anchovy-bio/OpenPtmFinder](https://github.com/Anchovy-bio/OpenPtmFinder)  
**Issues and questions:** [GitHub Issues](https://github.com/Anchovy-bio/OpenPtmFinder/issues)
