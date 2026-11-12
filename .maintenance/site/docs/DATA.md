# Data and required artifacts

## Observations

Inputs originate from the SRRL Baseline Measurement System (BMS) and ASI services:
- BMS irradiance: https://midcdmz.nlr.gov/apps/sitehome.pl?site=BMS
- ASI imagery/cloud products: https://midcdmz.nlr.gov/apps/sitehome.pl?site=SRRLASI
- BMS data citation: Andreas and Stoffel, DOI 10.5439/1052221.

The recorded study uses minute GHI, camera-11 ASI images, BRBG cloud cover and CDOC
total/thick/thin cloud products. Inputs are matched backward; targets use exact
future minutes. Ten consecutive raw frames at ten-minute spacing form the
90-minute visual window. Source clocks use fixed MST (UTC-7).

Development months are August, September and November 2025 and January, February,
April and May 2026. The common cohort has 5,720 training, 613 validation, 651
calibration and 971 retrospective test issues. Frozen temporal evaluation retains
1,568 June and 1,566 July 2026 issues. The earlier test informed development;
the later months were author-attested unused before their fixed evaluation.

## External workspace

The source code expects an external project directory, not manuscript files:
```text
PROJECT/
  data/csv/                         # original development GHI/cloud CSVs
  data/zips/                       # original ASI archives
  cache/images/                    # camera-11 images
  data/confirmation_2026/
    2026-06/{csv,zips}/
    2026-07/{csv,zips}/
  revisions/v03_gpu/               # matched cohort, runs and checkpoints
  revisions/v06_external_gate/     # external/penalty runs and optical flow
  revisions/v07_visual_controls/   # information controls
  revisions/v08_pv_bess/            # original locked plan and engine snapshot
  revisions/v11_1_temporal_confirmation/reports/
```
These directory names remain because executable source and evidence identities
refer to them. They are not folders of manuscript revisions in this repository.

Exact replay additionally needs trained `best.pt`/checksum/configuration files,
historical validation/calibration predictions and the archived evidence named by
the protocol. Weights and evidence archives require a separate author-provided
transfer. Provider observations may be downloaded separately subject to their
terms; a later download is not assumed byte-identical to the frozen input.

Original GHI, images, checkpoint binaries and operational traces are not
redistributed here. Request the required artifacts from the corresponding
author and verify their recorded hashes. Never load an untrusted checkpoint.
