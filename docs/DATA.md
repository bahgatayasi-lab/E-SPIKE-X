# Data and computational artifacts

## Public numerical evidence

[Research Data D1](https://github.com/bahgatayasi-lab/E-SPIKE-X/releases/tag/v0.19.0) contains 1,256 unchanged, manifested payload files.
The GitHub release is tied to manuscript v0.19. Files were selected by documented
directory/type rules, not by favorable model results. No scientific values were
changed in this repository publication.

| Directory in D1 | Contents |
|---|---|
| `forecasts/common_cohort/` | Saved development/calibration/test predictions and configurations |
| `forecasts/visual_diagnostics/` | Image-perturbation results |
| `forecasts/external_and_penalty/` | External-adapter and gate-penalty records |
| `forecasts/matched_information/` | Matched direct-visual-input controls |
| `forecasts/temporal/` | June/July predictions, interval calibration and metrics |
| `operation/initial/` | Original 25-day operating summaries |
| `operation/temporal/` | Continuous 61-day operating summaries |
| `manuscript_tables/` | Editable displayed table values, not manuscript prose |

`DATA_MANIFEST.json` describes D1 itself. Nested full-evidence manifests may list
additional original files that are intentionally absent from this subset.

Forecast times and target/forecast values retain the original schema. GHI and
errors are in W/m2; CSV fractions may be displayed as percentages in the paper.
Three-seed summaries average metrics, not ensemble predictions. July inherits
June's battery state. Do not reset it when interpreting the monthly summaries.

## Original sources and materials not bundled

The measurements, sky images and cloud products originate from the public SRRL
Baseline Measurement System and ASI services cited in the article. Preserve
original source conventions and provider terms when obtaining them.

Raw image ZIPs, complete original monthly instrument CSVs, trained checkpoints,
image/flow tensors and full minute-level simulation traces are not distributed in
S1 or D1. Some normalized evaluation inputs and provenance records are included;
these do not replace the full raw acquisition archive. The larger computational
archive remains with the authors and can be requested from the corresponding
author (bahgat.ayasi@aaup.edu).

The original execution workspace contains `data/csv`, daily images/ZIPs,
`revisions/v03_gpu`, `revisions/v06_external_gate`, visual-control outputs,
`revisions/v08_pv_bess`, `revisions/v11_1_temporal_confirmation`, and
`revisions/v13_temporal_pv_bess`. These internal identifiers preserve provenance;
they are not separate public manuscript versions. The frozen workflows check
exact archive identities. D1 is not a byte-for-byte substitute for the complete
original evidence ZIPs expected by those checks.

## Access and reuse

Both code and D1 can be downloaded without requesting access to the repository.
The project MIT license applies to software, not automatically to all source
observations. The original data providers' terms remain applicable. No new blanket
data license or DOI is inferred from public availability. Further deposits and
additional permissions, if needed, should be documented rather than assumed.

## Verification

Use `python tools/check_public_release.py --assets /path/to/downloads` to verify
the published archives and each original manifested payload file.
Recomputing metrics from saved predictions is distinct from retraining models or
re-solving every operational optimization. Full end-to-end reproduction needs
the omitted raw artifacts, weights, exact input layout and recorded environments.
