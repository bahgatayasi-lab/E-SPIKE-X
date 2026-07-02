# Model card: E-SPIKE-X

## Model name

E-SPIKE-X: Residual-Gated Spiking Event Fusion for Ramp- and Uncertainty-Aware Multi-Horizon Solar Irradiance Forecasting.

## Intended use

Research on short-term solar irradiance forecasting, photovoltaic ramp forecasting, and uncertainty-aware forecasting using public SRRL BMS/ASI-16 data.

## Inputs

- Lagged GHI values.
- ASI-derived cloud metadata: BRBG cloud cover, CDOC total cloud cover, CDOC thick cloud cover, and CDOC thin cloud cover.
- DVS-style event maps derived from consecutive grayscale ASI frames.

## Outputs

- Deterministic multi-horizon GHI forecasts at 10, 20, 30, and 60 minutes.
- Optional probabilistic P10/P50/P90 quantile forecasts.
- Residual-gate activation statistics for interpretability.

## Architecture summary

A numeric branch learns the autoregressive irradiance baseline. A spiking visual encoder processes event-based ASI representations. A residual gate controls sparse image-conditioned corrections to the numeric baseline. The probabilistic variant replaces point heads with quantile-regression heads.

## Limitations

- The scripts assume the SRRL/MIDC CSV and ASI file naming conventions used in the manuscript.
- The experiments are site-specific to SRRL, Golden, Colorado.
- Raw data must be downloaded separately from the public MIDC services.
- The code is provided for research reproducibility and may need engineering adaptation before operational deployment.

## Ethical and environmental considerations

The code uses public environmental measurements and does not involve personal data. Computational requirements depend on the number of months and model variants; GPU execution is recommended.
