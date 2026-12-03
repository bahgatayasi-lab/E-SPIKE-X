# E-SPIKE-X

Controlled neural fusion of sky images for solar forecasting and battery operation.

Research code and numerical evidence accompanying manuscript **v0.19**.
The repository is public. The versioned software and data release is **[v0.19.0](https://github.com/bahgatayasi-lab/E-SPIKE-X/releases/tag/v0.19.0)**;
this is a research-artifact release, not a claim that the article has been accepted
or published.

## Download

| Resource | Contents |
|---|---|
| [Software Supplement S1](https://github.com/bahgatayasi-lab/E-SPIKE-X/releases/download/v0.19.0/E_SPIKE_X_Software_S1_v0.19.zip) | Forecasting and PV-battery source components, protocols, tests, figure code and inputs |
| [Research Data D1](https://github.com/bahgatayasi-lab/E-SPIKE-X/releases/download/v0.19.0/E_SPIKE_X_Research_Data_D1_v0.19.zip) | Saved forecasts, calibration records, operating summaries and provenance |
| [Release inventory](releases/v0.19.0.json) | File sizes, SHA-256 checksums and correspondence to the manuscript |

S1 and D1 preserve all **121** and **1,256** originally manifested payload files,
respectively. Public packaging updates their READMEs and release metadata only.
D1 is distributed as a release asset rather than inflating the Git source tree.

## Workflows

| Directory | Purpose |
|---|---|
| `workflows/training/` | Exact-history preparation, common-cohort training and numerical references |
| `workflows/benchmarks/` | Adapted WA-CNN/TMMF comparisons and paired gate penalties |
| `workflows/visual_controls/` | Matched visual-information controls and sensitivity analysis |
| `workflows/temporal_forecasting/` | Historical checks and frozen June/July evaluation |
| `workflows/pv_bess/` | Fixed plant/controller engine and continuous operating replay |
| `figures/source/`, `figures/data/` | Reproducible figure sources and archived numeric inputs |

Scientific source files retain their original module names and provenance.
Read [Reproducing the experiments](docs/REPRODUCING.md) before executing a workflow.
Dependencies and data layouts differ between stages.

```bash
git clone https://github.com/bahgatayasi-lab/E-SPIKE-X.git
cd E-SPIKE-X
python tools/check_repository.py
python tools/check_public_release.py
```

After downloading the two release archives to a directory:

```bash
python tools/check_public_release.py --assets /path/to/downloads
```

These checks verify packaging, source hashes and syntax. They do not train models
or certify a new end-to-end reproduction of the numerical experiments.

## Data and scope

D1 makes the archived evaluation outputs available for inspection and recalculation.
Raw ASI images, complete monthly source CSVs, trained weights, image/flow tensors
and full minute-level operating traces are **not** included. Full re-execution
requires those external artifacts and the recorded environments.
See [Data and artifacts](docs/DATA.md) and [release notes](docs/PUBLIC_RELEASE.md).

The study tests 10-, 20-, 30- and 60-minute forecasts, direct-image information
controls, probabilistic calibration, later-month transfer and fixed-controller
PV-battery simulations. It does not establish universal spiking superiority,
cross-site generalization, measured hardware energy savings or field deployment.

## Citation and authors

Bahgat Ayasi; Ángel M. García-Vico; Mohammed Maree; Ahmed Ewais.
Use [CITATION.cff](CITATION.cff), cite the release, and record the exact commit.
No article DOI or archived-deposit DOI is assigned by this repository.

The [MIT license](LICENSE) applies to project software. Third-party observations
and dependencies retain their own terms; it is not a blanket license for all
research data. [HISTORY.md](HISTORY.md) records the development briefly.
Manuscripts, author photos, submission documents and correspondence are excluded
from the active research-code tree; previous Git history is preserved.
