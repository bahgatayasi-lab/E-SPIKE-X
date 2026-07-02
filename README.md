# E-SPIKE-X

**Residual-Gated Spiking Event Fusion for Ramp- and Uncertainty-Aware Multi-Horizon Solar Irradiance Forecasting**

E-SPIKE-X is a research codebase for short-term solar irradiance forecasting from co-located irradiance measurements, all-sky imager (ASI) sequences, and ASI-derived cloud-cover metadata. The method treats sky images as an event-selective residual correction source: a numeric branch first predicts the irradiance baseline, and an event-based image branch contributes sparse residual corrections mainly during cloud-driven ramp events and unstable sky regimes.

The repository contains deterministic and probabilistic experiments used for the manuscript:

> **E-SPIKE-X: Residual-Gated Spiking Event Fusion for Ramp- and Uncertainty-Aware Multi-Horizon Solar Irradiance Forecasting**

## Main idea

- **Numeric baseline:** lagged global horizontal irradiance (GHI) and ASI-derived cloud metadata.
- **Event image encoding:** DVS-style differencing of consecutive ASI frames to highlight cloud-motion and illumination transitions.
- **Spiking visual encoder:** lightweight event-based visual feature extractor using `snnTorch`.
- **Residual-gated fusion:** learned gate controls when image-conditioned residual corrections modify the numeric baseline.
- **Probabilistic extension:** quantile-regression heads estimate P10/P50/P90 forecasts and uncertainty intervals.
- **Forecast horizons:** 10, 20, 30, and 60 minutes ahead.

## Repository structure

```text
E-SPIKE-X/
├── code/
│   ├── espikex_deterministic_7months_colab_journal.py
│   ├── espikex_probabilistic_7months_colab.py
│   └── generate_asi_event_example_colab.py
├── notebooks/
│   └── espikex_deterministic_7months_colab_export.py
├── data/
│   ├── zips/        # daily ASI ZIP files, not tracked by git
│   └── csv/         # GHI and ASI metadata CSV files, not tracked by git
├── cache/
│   └── images/      # extracted ASI images, not tracked by git
├── figures/         # generated figures, not tracked by git by default
├── runs/            # experiment outputs, not tracked by git
├── docs/
│   ├── DATA_AVAILABILITY.md
│   ├── REPRODUCIBILITY.md
│   └── MODEL_CARD.md
├── requirements.txt
├── environment.yml
├── CITATION.cff
├── codemeta.json
├── LICENSE
└── README.md
```

## Data sources

The raw data are publicly available from the NREL/NLR MIDC services:

- **BMS irradiance measurements:** <https://midcdmz.nlr.gov/apps/sitehome.pl?site=BMS>
- **SRRL ASI-16 all-sky imager products:** <https://midcdmz.nlr.gov/apps/sitehome.pl?site=SRRLASI>

This repository does **not** redistribute the raw SRRL/MIDC data. The processed multi-month dataset used for model training and evaluation can be regenerated from the public sources using the preprocessing pipeline in the scripts.

The manuscript used seven non-contiguous months selected for seasonal and sky-regime diversity:

```text
2025-08, 2025-09, 2025-11, 2026-01, 2026-02, 2026-04, 2026-05
```

## Expected data layout

Place downloaded files under:

```text
E-SPIKE-X/data/zips/       # daily ASI image ZIP files
E-SPIKE-X/data/csv/        # monthly GHI and ASI cloud metadata CSV files
```

Expected CSV naming convention:

```text
GHI-08-2025.csv
GHI-09-2025.csv
GHI-11-2025.csv
GHI-01-2026.csv
GHI-02-2026.csv
GHI-04-2026.csv
GHI-05-2026.csv

ASI_meta_cloud-08-2025.csv
ASI_meta_cloud-09-2025.csv
ASI_meta_cloud-11-2025.csv
ASI_meta_cloud-01-2026.csv
ASI_meta_cloud-02-2026.csv
ASI_meta_cloud-04-2026.csv
ASI_meta_cloud-05-2026.csv
```

The ASI extraction code expects image names of the form:

```text
YYYYMMDDHHMMSS_11.jpg
```

where `11` is the default ASI camera suffix used in the experiments.

## Installation

### Option 1: local Python environment

```bash
git clone https://github.com/bahgatayasi-lab/E-SPIKE-X.git
cd E-SPIKE-X
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Option 2: conda

```bash
conda env create -f environment.yml
conda activate espikex
```

### Option 3: Google Colab

The scripts are written to support a Google Drive project layout. In Colab:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Then place the repository under:

```text
/content/drive/MyDrive/E-SPIKE-X
```

and install the additional dependency:

```bash
pip install snntorch
```

## Quick start

### 1. Prepare data only

```bash
python code/espikex_deterministic_7months_colab_journal.py \
    --project_dir . \
    --variant v2 \
    --prepare_only
```

This extracts ASI images, merges GHI and cloud metadata, builds DVS-style events, and creates the supervised multi-horizon dataset manifest.

### 2. Run deterministic experiments

```bash
python code/espikex_deterministic_7months_colab_journal.py \
    --project_dir . \
    --variant v1 \
    --mode all_journal \
    --seeds 0 1 2

python code/espikex_deterministic_7months_colab_journal.py \
    --project_dir . \
    --variant v2 \
    --mode all_journal \
    --seeds 0 1 2
```

Available deterministic modes:

```text
num_only
img_only
direct_fusion
fusion
fusion_pretrained
all
all_journal
```

### 3. Run probabilistic quantile experiments

```bash
python code/espikex_probabilistic_7months_colab.py \
    --project_dir . \
    --variant v2 \
    --mode all_prob \
    --seeds 0 1 2 \
    --batch_size 128
```

Available probabilistic modes:

```text
num_quantile
img_quantile
direct_fusion_quantile
fusion_quantile
fusion_pretrained_quantile
all_prob
```

### 4. Generate the ASI event-encoding example figure

```bash
python code/generate_asi_event_example_colab.py \
    --project_dir . \
    --theta 0.08 \
    --day 20260516
```

Outputs are saved in `figures/`.

## Main outputs

The scripts write results to `runs/`:

```text
runs/deterministic_7months/<variant>/
runs/probabilistic_7months/<variant>/
```

Typical outputs include:

- `manifest_*.json`
- `results_<variant>_<mode>_seedX.json`
- `summary_<variant>_<mode>_3seeds.json`
- `predictions_<variant>_<mode>_seedX.csv`
- `table_<variant>_overall_rmse.csv/.tex`
- month-wise and weather-regime summaries
- gate/alpha analysis files
- reliability and interval-width summaries for probabilistic runs

## Reproducibility notes

- The scripts use chronological 70/15/15 train/validation/test splitting.
- The default random seeds are `0 1 2`.
- Targets are standardized using the training subset only and reported after inverse standardization in W/m².
- Ramp-subset metrics use the 75th percentile of ramp magnitude in the test subset.
- Default horizons are `[10, 20, 30, 60]` minutes, represented internally by `[1, 2, 3, 6]` 10-minute steps.

## GitHub repository description

Use the following text in the GitHub repository **About** field:

```text
E-SPIKE-X: residual-gated spiking event fusion for ramp- and uncertainty-aware multi-horizon solar irradiance forecasting from SRRL BMS/ASI-16 data.
```

Suggested GitHub topics:

```text
solar-forecasting, solar-irradiance, all-sky-imager, photovoltaic, ramp-forecasting, spiking-neural-networks, snntorch, pytorch, probabilistic-forecasting, quantile-regression, event-based-vision, residual-learning, multimodal-learning
```

## Citation

If you use this repository, please cite the manuscript and the public SRRL/MIDC data sources. A machine-readable citation file is provided in `CITATION.cff`.

Data citation for BMS:

```text
Andreas, A.; Stoffel, T. (1981). NREL Solar Radiation Research Laboratory (SRRL): Baseline Measurement System (BMS); Golden, Colorado (Data). NREL Report No. DA-5500-56488. doi:10.5439/1052221.
```

SRRL ASI-16 data source:

```text
National Renewable Energy Laboratory. SRRL ASI-16 All-Sky Imager Data. https://midcdmz.nlr.gov/apps/sitehome.pl?site=SRRLASI
```

## License

The source code in this repository is released under the MIT License. See `LICENSE`.

The SRRL/MIDC data are not redistributed in this repository and remain subject to the terms and citation requirements of the original data provider.

## Contact

Bahgat Ayasi  
Department of Computer System Engineering, Arab American University (AAUP), Jenin, Palestine  
Department of Computer Science, University of Jaen, Spain  
Email: ba000034@red.ujaen.es
