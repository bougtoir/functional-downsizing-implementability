# Functional downsizing — historical implementability reproduction snapshot

This repository is a **public, versioned research reproduction snapshot** for the earlier voluntary-relocation / service-downsizing analysis. It is **not the authoritative, up-to-date working directory** for subsequent journal manuscripts or the later cross-municipal accessibility and policy-safeguard experiments. Those later analyses must not be claimed reproducible from this snapshot without a separately verified release.

The source-of-truth for ongoing development is maintained separately. Do not infer that the newest working analyses, their current numerical findings, or final submitted manuscripts are present here.

## What is included

- `src/optimization/` and `src/analysis/`: original model and computational procedures.
- `src/preprocess/` and `src/download/`: preprocessing and upstream acquisition procedures.
- `src/validation/` and `tests/`: checks and regression tests.
- `config/analysis.yaml`: historical scenario configuration.
- `data/processed/`: derived research inputs used by the historical analyses.
- `data/public_inputs/`: upstream provenance and acquisition metadata.
- `outputs/`: canonical historical model outputs and figures.

**Interpretation:** Model expenditure is expressed in normalized modeling units, not verified municipal currency. Residential acceptance parameters are illustrative; no individual residential preferences are empirically estimated. Numerical certificates are conditional on the specified formulation and solver precision. The historical figures should not be read as results of the newer geographic policy-safeguard study.

## Reproducing the historical analysis

Use Python 3.10 and the pinned dependencies where applicable:

```bash
python -m pip install -r requirements.txt
python -m pytest tests/
python -m src.analysis.run_all_coalitions
python -m src.analysis.run_lexicographic
```

These commands describe the historical reproduction workflow, **not a new independently performed verification**. Network validation may require upstream raw geographic sources that are intentionally not committed. See `data/public_inputs/acquisition_ledger.json` and `src/download/public_data.py`. For files with upstream URLs and hashes, verify any newly acquired version against the recorded source; a live URL may no longer serve identical bytes.

## Dataset attribution and reuse

The underlying sources include WorldPop population data, Japan's National Land Numerical Information administrative boundary and medical institution data, and © OpenStreetMap contributors (ODbL). See [DATA_PROVENANCE_AND_REUSE.md](DATA_PROVENANCE_AND_REUSE.md) for scope and caveats.

Processed files can retain source-derived information, including healthcare-facility names and location data. The presence of a derived file here is **not a blanket permission for onward redistribution or relicensing**. Anyone redistributing or repackaging such files must check current upstream terms, attribution, and any database-specific conditions.

## Code and rights

**No project-wide LICENSE has yet been selected.** Public visibility on GitHub does not by itself grant a general open-source license. Do not apply a new software or data license without explicit author approval. Upstream licenses and attribution obligations remain applicable independently.

## Version and provenance

Use immutable Git commit hashes or explicitly named release tags when citing the historical code and results. The main branch can change for security, documentation, and repository-hygiene work without changing scientific findings. Do not treat changes to main as a scientific version update without a matching provenance audit.

## Research and privacy boundaries

No patient-level records or individual relocation preference data are intended to be included. The public facility file contains source-attributed institutional names/addresses; these are not clinical patient records. Any later release must undergo a separate data-license, privacy, and reproducibility review.
