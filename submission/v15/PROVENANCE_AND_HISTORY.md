# Author-facing provenance and historical reconciliation

## Scope of this editorial release

The scientific source of record is the coauthor-approved `E_SPIKE_X_Integrated_Manuscript_v0_14.docx`, together with its v0.12 temporal and v0.14 operational audit reports/tables. The three historical PDFs supplied for this task were also examined as text: `ASOC submisison -D-26-14575.pdf`, `Alignd_for_Measurement_Manuscript_Anonymous.pdf`, and `Measurement_Supplementary_Material_Anonymous.pdf`.

This is NOT a claim that all historical binaries were re-run, or that 14 independent raw archives were newly audited during LaTeX preparation. Some early-stage identities and functions are documented by the project history and inherited audit trail rather than separately reopened raw archives. The current computational evidence takes precedence where earlier drafts conflict. This file is for the authors and is not part of the blinded manuscript package.

## Stage-by-stage disposition

| Stage | Role in the project record | Treatment in final source |
|---|---|---|
| v0.1 | Initial recovery/revision planning and identification of methodological gaps. Exact early artifact identity is not re-certified in this release. | Historical provenance only; no independent numerical pool. |
| v0.2 (including v0.2.2) | Complete January CSV recovery, duplicate handling and explanation of missing original checkpoints. | Corrected source coverage retained in data methods; no original weights are claimed recovered. |
| v0.3 | Causal timestamp/cohort construction, standardization repair, persistent checkpoints and revised common-cohort campaign. | Main data/model protocol and common-cohort comparison. Early numerical pilot scores are not mixed with image-cohort scores. |
| v0.4 | Review of 57 runs, classical references, calibration and correction/ramp diagnostics. | Retrospective forecasting results, limitations and full supporting exports. |
| v0.5 | Validation-only visual perturbations, order sensitivity and gate interpretation. | Main visual diagnostics plus Supplementary Table S4; no causal-confidence claim. |
| v0.6 | Adapted external baselines and paired frozen-reference penalty experiment, 18 fits. | Explicitly labeled adapted methods, validation-selected rates and paired penalty results. |
| v0.7 | Independent v0.6 arithmetic audit and six retained/withheld information-control fits with expanded diagnostics. | Matched visual-information analysis; validation results not relabeled test results. |
| v0.8 / v0.8.1 | Locked PV--BESS design and original 25-day operational execution. | Exact plant/controller/scenario assumptions; full optimization and feedback equations in supplement. |
| v0.9 | Independent original operational audit. | Initial operation results, terminal-energy accounting and solver caveat retained. |
| v0.10 | First integrated manuscript and metadata-only search for unused data. | Organizational foundation; failed eligibility search does not become validation evidence. |
| v0.11 / v0.11.1 | Frozen June/July evaluation and technical repairs of paths, serialization checks and runtime setup. | 48 checkpoints, 96 evaluations, unchanged weights/calibration; repairs not scientific tuning. |
| v0.12 | Independent temporal analysis and integrated temporal findings. | Primary/replication cohorts, four predeclared pairs, transfer and uncertainty results. |
| v0.13 | Continuous June--July PV--BESS extension with the unchanged engine. | 61-day stateful replay, not 210 independently reset monthly trajectories. |
| v0.14 | Independent later operational audit and final integrated interpretation. | Governing numerical and interpretive source; all adverse/contextual results preserved. |

## Original ASOC and Measurement drafts: retained versus superseded

| Historical element | Decision |
|---|---|
| Conditional numerical-reference plus image-conditioned residual idea | Retained and stated with both numerical and visual head inputs. |
| Software-derived signed events and SNN/GRU architecture concept | Retained; not represented as a physical event sensor or measured low-power device. |
| Numerical inputs as cloud products plus GHI history | Retained, with explicit disclosure that cloud products themselves are image derived. |
| Nearest-time +/-5 minute matching | Superseded by backward-only input matching and exact future-minute targets. |
| 70/15/15 chronological ratio and earlier v1/v2 sample counts | Superseded by explicit calendar partitions and common 7,955-sample cohort. |
| Per-sample LayerNorm on numerical inputs | Superseded by training-fitted feature standardization. Internal head normalization is a different operation. |
| Earlier 6/9-frame variants | Not pooled with the corrected exact ten-raw-frame/nine-difference, 90-minute history. |
| Test-derived high-variability thresholds of 82.51/84.88 | Not reused as the current training-derived 58.9873 threshold. |
| Legacy high-variability gains of 6.25--6.68%, up to 9.02% | Not included as new common-cohort findings. |
| Historical image-only superiority/inferiority claims | Not carried into the current matrix as though the same image-only fits had been rerun. |
| Legacy figures, gate correlations and reliability curves | Not recycled. New plots use approved corrected/temporal tables only. |
| Legacy trainable-parameter tables tied to input LayerNorm and old variants | Not reused without recomputation for saved revised architectures. |
| Gate means as confidence/reliability | Replaced by effective-correction and information-control evidence with explicit limits. |
| No operational example / future calibration only | Updated with completed fixed-controller replays and frozen historical calibration. |
| ASOC graphical abstract 'images intervene only when needed' | Not reused; it overstates what gate activity establishes. No generative graphical abstract supplied. |
| Author identities, affiliations, emails, ORCIDs, CRediT, funding and interests | Restored from the supplied ASOC title page/declaration. Final journal submission forms still require author confirmation. |
| Original language-only AI disclosure denying additional experiments | Replaced by a disclosure reflecting code, planning, analysis and writing support in the recorded revision. |

## Mapping of every approved v0.14 table

| Approved v0.14 table | New location |
|---|---|
| 1: Retrospective RMSE | Main Table 2 |
| 2: Retrospective coverage before/after calibration | Supplementary Table S3 |
| 3: Zeroing/reversal sensitivity | Supplementary Table S4 |
| 4: Matched visual-information control | Supplementary Table S5 |
| 5: Original primary operation | Supplementary Table S6 |
| 6: Original operating sensitivities | Supplementary Table S7 |
| 7: June RMSE | Main Table 3 |
| 8: July RMSE | Main Table 4 |
| 9: One-hour predeclared intervals | Main Table 5 |
| 10: Later monthly operation | Main Table 7 |
| 11: Later cumulative operation | Main Table 8 |

Main Table 1 (cohort chronology), Main Table 6 (one-hour frozen coverage), Supplementary Tables S1/S2/S8 (implementation, adapter map and audit scope) reorganize facts already present in the approved text. They do not represent additional experiments. Difference columns derived from unrounded stored summaries are not recomputed by subtracting the displayed two-decimal means.

## Figure data lineage

1. Evaluation chronology: approved split/sample counts and operational windows.
2. Architecture: approved standardized residual equation and explicit dual-input head; no confidence or hardware-execution claim.
3. June horizon plot: Main Table 3, six displayed methods.
4. July horizon plot: Main Table 4, matching visual encodings.
5. One-hour contrast forest plot: Main Table 5, asymmetrical expanded intervals preserved.
6. One-hour coverage plot: approved v0.14 temporal coverage text, reorganized in Main Table 6.
7. Control schematic: original `mpc.py` and `replay.py`, read from the retained execution-code directory; distinction between forecast planning and actual minute forcing.
8. Monthly operating trade-off plots: Main Table 7, only same-MPC methods. Contextual policies remain visible in the table and discussion.

Plots use the approved displayed numerical precision. The LaTeX release does not refit models, reconstruct data distributions, fabricate representative sky photographs, add unreported error bars, or invent illustrative time-series traces.

## Bibliography changes

The original 26-reference v0.14 set is retained. Four targeted primary sources are added and cited: Murphy (1993) for forecast quality versus decision value; Neftci, Mostafa and Zenke (2019) for surrogate-gradient SNN training; Romano, Patterson and Candes (2019) for quantile-based conformal methodology (without asserting its exchangeability guarantee for this study); and Dobos (2014) for the PVWatts formulation. The source PDF's title 'Enhancing Sola Forecasting Accuracy' is retained rather than silently correcting the published title. The same PDF provides the expanded coauthor list and conference identity. No unverified 2026 reference is added merely to make the bibliography appear newer.

## What has not been re-certified in this editorial step

- No new neural inference, optimizer run, bootstrap reconstruction or PV--BESS replay.
- No fresh audit of every historic raw archive or every checkpoint binary.
- No assurance of a specific journal's word limit, anonymity policy or mandatory forms before choosing that journal.
- No local TeX compilation or visual page QA was possible in the assistant execution environment at authoring time. Build scripts and visual-review gates are supplied; this limitation must not be hidden by calling the package a verified final PDF.
