# Data availability

The raw irradiance measurements, ASI image data, and ASI-derived cloud metadata used by E-SPIKE-X are publicly accessible from the NREL/NLR Measurement and Instrumentation Data Center (MIDC) services for the Solar Radiation Research Laboratory (SRRL), Golden, Colorado, USA.

## Public sources

1. **SRRL Baseline Measurement System (BMS)**  
   Irradiance and meteorological data:  
   <https://midcdmz.nlr.gov/apps/sitehome.pl?site=BMS>

2. **SRRL ASI-16 All-Sky Imager**  
   All-sky image and cloud-cover products:  
   <https://midcdmz.nlr.gov/apps/sitehome.pl?site=SRRLASI>

## Manuscript data statement

The irradiance measurements, ASI image data, and ASI-derived cloud metadata used in this study were obtained from the publicly accessible NREL Solar Radiation Research Laboratory (SRRL) / MIDC data services for the BMS and ASI systems. The processed multi-month dataset used for model training and evaluation can be regenerated from these public sources using the preprocessing procedure described in the manuscript and implemented in this repository.

## Data citation

Please cite the BMS data source as requested by the MIDC page:

```text
Andreas, A.; Stoffel, T. (1981). NREL Solar Radiation Research Laboratory (SRRL): Baseline Measurement System (BMS); Golden, Colorado (Data). NREL Report No. DA-5500-56488. doi:10.5439/1052221.
```

For the ASI-16 products, cite:

```text
National Renewable Energy Laboratory. SRRL ASI-16 All-Sky Imager Data. Accessed 2026-06-30. https://midcdmz.nlr.gov/apps/sitehome.pl?site=SRRLASI
```

## Redistribution note

This repository does not redistribute raw or processed SRRL/MIDC data. Users should download the data directly from the original public data services and respect the data-provider citation requirements.
