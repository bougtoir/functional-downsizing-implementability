# Data provenance, attribution, and redistribution status

This document describes the existing public **historical** reproduction snapshot. It does not grant or imply any license to the author's original software or to third-party datasets.

| Source | Local derivative or input | Attribution / terms recorded in acquisition ledger | Redistribution decision |
| --- | --- | --- | --- |
| WorldPop, 2020 Japan approximately 1 km population | `data/processed/population_cells.csv`, `data/processed/demand.csv` | WorldPop; ledger reports CC BY 4.0 subject to provider metadata verification | **Further verification required** for the exact input/version and correct credit. |
| Japan National Land Numerical Information N03 (administrative boundaries, 2025) | `data/processed/geography.gpkg`, geographic membership fields | Ministry of Land, Infrastructure, Transport and Tourism (Japan); ledger reports CC BY 4.0 and Survey Act notice | Verify attribution, coordinate/derived geometry conditions, and additional notices. |
| Japan National Land Numerical Information P04 (medical institutions, 2020) | `data/processed/facilities.csv` | MLIT Japan; ledger reports CC BY 4.0 | Facility names and addresses come from a public institution dataset; verify source-specific permissions and attribution before re-licensing derived data. |
| © OpenStreetMap contributors (Geofabrik extract) | Original network data acquired using `src/download/public_data.py`; potentially used in validation outputs | Open Database License (ODbL) 1.0 | Underlying network extract is not committed; downstream derivative/database conditions require separate review. |

Recorded acquisition URLs, retrieval status, source hashes, and relevant versions are in `data/public_inputs/acquisition_ledger.json`. Some source-license labels are explicitly provisional in that ledger and should not be treated as a completed legal review.

## Public scope

- No raw third-party geographic downloads are intentionally tracked here.
- Derived input files **are publicly tracked**, and may contain names or coordinates copied or transformed from public source datasets.
- Model-output CSV/JSON and figure files are historical scientific artifacts, not evidence of actual patient outcomes or individual resident preferences.
- Reuse is not necessarily prohibited, but no project-wide outbound permission is asserted here.
- Any removal of already published data from Git HEAD would **not remove it from Git history**. If a specific file is found to be impermissibly disclosed, evaluate a documented history-cleanup process separately.

## Author decision still needed

1. Select an explicit license for original code, or retain all rights.
2. Decide how to license original *non-third-party* data/outputs, separately from source-encumbered derivatives.
3. Verify exact terms for each public derived data file.
4. Decide whether the current derived input files should remain in HEAD following that verification.
5. Separately vet future Gate 1.8 artifacts before any publication.

Do not add a broad MIT/CC BY/LICENSE file as a proxy for these decisions.
