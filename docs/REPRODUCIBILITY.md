# Reproducibility — corrected study v0.14 / submission v0.15.1

## Critical warning
The quick-start commands previously presented in this repository run the **older seven-month scripts**, not the frozen revised experimental campaign. This correction is intentional: presenting the original scripts as an implementation of the new exact-history cohort would be scientifically incorrect. Keep the historical files for audit, but do not use them to reconstruct the final numerical tables.

## Source hierarchy
1. Final science/interpretation: coauthor-approved integrated manuscript `E_SPIKE_X_Integrated_Manuscript_v0_14.docx` and independent audit releases for v0.4, v0.9, v0.12 and v0.14.
2. Published-format content: checked Elsevier `v0.15.1` author packages; `submission/v15/` on this branch is the preceding v0.15 source.
3. Inputs, weights, numeric predictions, and exact stages: authenticated Drive research archive under `E-SPIKE-X/revisions/`.
4. Historic scripts under `code/` and `notebooks/`: earlier ASOC/Measurement development, **not final execution sources**.

## Corrected execution sequence and stored evidence
- `v03_gpu/`: common 7,955-sample image cohort; training-only feature standardization; deterministic and quantile model checkpoints, predictions and metrics.
- `v06_external_gate/`, v0.7 stage: adapted WA-CNN/TMMF, frozen-reference penalty pair, matched visual retained/withheld, sensitivity/audit outputs.
- `v08_pv_bess/`: first fixed-controller 25-day, 105-trajectory hypothetical PV-BESS campaign, completed and independently audited in v0.9.
- `v11_1_temporal_confirmation/`: 48 existing checkpoints, historic reproduction, two unseen development-wise same-site months (1,568/1,566 eligible issues), 96 checkpoint–month evaluations, four training-free reference evaluations, audited in v0.12.
- `v13_temporal_pv_bess/`: same engine/controller/scenarios, 105 *continuous* trajectories across June 1–July 31, including actual SOC carryover across month boundary; independently audited in v0.14.

## External data requirements
Use original NREL SRRL BMS 1-minute GHI, ASI-16 camera 11 images, and matching BRBG/CDOC cloud products; preserve original timestamps and file hashes. Exact photo sequences and 10/20/30/60 minute targets are mandatory; future GHI cannot be an input to the forecaster. June and July must remain evaluation-only if the reported frozen claims are to be reproduced. Missing ASI history windows must be excluded under the documented mask, not silently filled.

## Reproduction versus arithmetic checking
The final paper's prior audits independently recomputed metrics from archived prediction/replay arrays; they do not certify fresh byte-level retraining or author-code replication of external methods. PV physics checks are not independent re-solving of every MILP. Selected corrected executable source packages are available under [reproducibility](../reproducibility/README.md), alongside the legacy warning. Full machine-readable evidence, checkpoints and original datasets and an author-approved sharing plan are still required for external reproduction; the GitHub tracked tree alone is insufficient.

## Safety of repository cleanup
Do not delete legacy scripts, checkpoint evidence, historical commits or Drive ZIPs. Do not upload original ~8 GB images or trained weights indiscriminately, and never store tokens, Colab credentials, or private reviewer communications in Git. Before an eventual public release, choose what to distribute, check third-party license and source DOI, remove secrets, and verify declared input paths.
