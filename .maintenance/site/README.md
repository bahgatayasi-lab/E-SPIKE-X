# E-SPIKE-X

Research code for multi-horizon solar irradiance forecasting from all-sky images,
irradiance history and cloud products, with fixed-controller photovoltaic-battery
evaluation.

## Scope

The framework compares numerical prediction, conventional and spiking visual
encoders, direct fusion and gated residual correction at 10, 20, 30 and 60 minutes.
It includes quantile forecasts, matched component/information controls,
frozen same-site temporal evaluation and hypothetical PV-BESS simulation.
A useful visual input is not evidence of universal spiking superiority,
calibrated confidence in the gate, or measured hardware energy savings.

## Code

| Directory | Purpose |
|---|---|
| `workflows/training/` | Exact-history data preparation, common-cohort CNN/SNN training and classical references |
| `workflows/benchmarks/` | Adapted WA-CNN/TMMF comparisons and paired gate-penalty experiment |
| `workflows/visual_controls/` | Matched visual-retained/withheld training and sensitivity analysis |
| `workflows/temporal_forecasting/` | Historical checkpoint verification and frozen June/July evaluation |
| `workflows/pv_bess/` | Fixed plant/controller engine and continuous later-period replay |
| `tools/check_repository.py` | Dependency-free source-integrity and packaging checks |

Source files are extracted from the retained execution packages. Internal module
names and identifiers are preserved to maintain checkpoint and provenance
compatibility. Local vendored copies are deliberate: run each workflow in its own
process/environment rather than combining similarly named modules.

## Getting started

```bash
git clone https://github.com/bahgatayasi-lab/E-SPIKE-X.git
cd E-SPIKE-X
python tools/check_repository.py
```

Read [Reproducing the experiments](docs/REPRODUCING.md) for dependencies, inputs,
entry points and safe output paths. The repository check uses only the Python
standard library; it does **not** train models or regenerate reported results.

## Data and model access

Raw ASI images, instrument CSVs, trained checkpoints, saved prediction tables and
minute-level operating traces are not bundled. Exact replay requires those
external artifacts and the recorded run environments. See [Data and artifacts](docs/DATA.md).
This is a source-code release, not a complete self-contained dataset or pretrained
model download.

## Research boundaries

Temporal transfer is evaluated at one site and camera; it does not establish
cross-site or all-season generalization. PV-BESS results are simulations, not
measured plant performance. Probabilistic coverage and operating benefits depend
on period and policy. Adapted external methods are not author-code replications.

## Citation, history and license

Use [CITATION.cff](CITATION.cff) to cite the software and record the exact commit
used. No journal publication or DOI is assigned by this repository.
[HISTORY.md](HISTORY.md) briefly records the project's development and preserved
source snapshot. Manuscripts and submission correspondence are intentionally
excluded from the active code tree.

The existing [MIT license](LICENSE) applies to project code; third-party data and
dependencies retain their own terms.
