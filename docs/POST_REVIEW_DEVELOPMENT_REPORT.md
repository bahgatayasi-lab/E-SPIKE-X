# E-SPIKE-X post-rejection development report (for Dr. Ángel M. García-Vico)

**Manuscript:** Conditional residual fusion of sky images for multi-horizon solar irradiance forecasting: Visual contribution, temporal transfer and PV–battery trade-offs.  
**ASOC rejection:** ASOC-D-26-14575, 2 November 2026.  
**Research work and computational coordination:** Bahgat Ayasi; authorship contribution statements require final coauthor confirmation.

## Summary
The study has been substantially redeveloped, not merely reworded. The revision fixed source alignment and evaluation leakage risks, built an audited shared-image cohort, executed 81 neural fits in three groups, added documented external adaptations and exact information controls, carried out frozen June/July same-site temporal evaluation with 48 checkpoints, audited forecast uncertainty, and completed two fixed-controller PV–BESS simulation campaigns with 105 continuous trajectories each. A checked Elsevier LaTeX author package and replacement supplement were prepared separately.

## Review-to-evidence matrix
| Original reviewer concern | Concrete completed response |
|---|---|
| Organization and unclear method | New common-cohort definition, exact future-minute targets, backward input timestamps, training-only feature standardization, explicit residual/gate decomposition, modular complete manuscript and supplementary MPC equations. |
| No SOTA comparison | Numerical GHI-only/plus-cloud, classical and persistence benchmarks, capacity-comparable CNN controls, event/RGB/ungated/gate-penalty ablations, two explicitly *adapted* published WA-CNN and TMMF baselines. Not author-code replication or exhaustive SOTA. |
| Interpretability not supported | Gate and effective-correction measurements, zero/reversal/swap interventions, matched gate penalty pair, retained/withheld same-architecture visual information test; importantly identified gate suppression and failure of gate-as-confidence assumptions. |
| No engineering example | Hypothetical PV and BESS with frozen PV conversion, SOC and power constraints, fixed MILP MPC and a reactive benchmark; completed 25-day and 61-day chronological engineering replays. |

## Main figures of record
- 7,955 image-matched development examples; 57 + 18 + 6 = **81 recorded neural fits** (do not count repeated seed fits twice).
- 48 existing model checkpoints, **96** June/July model–month evaluations, **3,134** eligible previously unused issues; no fitted model or April calibration retuned on these months.
- Hour-ahead retained/withheld visual RMSE June: **192.58 / 202.83 W/m²**; July **194.57 / 201.55 W/m²**. Adjusted predeclared day-cluster intervals excluded zero in both months.
- Joint gated SNN's hour-ahead RMSE June/July **216.15 / 200.62 W/m²** vs numerical **201.71 / 198.25 W/m²**; hence no universal SNN superiority.
- First operational replay: **105** paths, **25** continuous days, **3,780,000** minute states. Later replay: **105** paths, **61** continuous days, **9,223,200** minute states. Fixed controller and continuous SOC; 61-day tests did not show universal SNN value.
- Eight vector figures and sixteen tables (main plus supplement), thirty cited references in final source package. The revised accepted-by-coauthors interpretation is **v0.14**, and the checked editorial package is **v0.15.1**.

## Version history
v0.1 planning; v0.2 CSV recovery; v0.3 common cohort/retraining/checkpoints; v0.4 reconstruction; v0.5 image diagnostics; v0.6 external methods and penalty experiment; v0.7 matched direct-information control; v0.8–v0.9 PV–BESS design/first audit; v0.10 integrated revision and missing-period inventory; v0.11–v0.12 frozen temporal evaluation and audit; v0.13–v0.14 61-day operational extension and audit; v0.15–v0.15.1 LaTeX, figures, source provenance and visual QA.

## Essential limits
The original April–May retrospective test informed development; June/July test transfer is temporal at the same site and only eligible imaging windows. The external published comparators are adapted. The gate coefficient is not validated confidence, there is no measured neuromorphic energy saving, no physical plant deployment, no real-time acquisition-latency qualification and no guarantee of probabilistic interval coverage under shift. More accurate forecasts may not improve PV–BESS curtailment, violations, throughput and energy simultaneously. These limitations strengthen—not undermine—the transparency of a scientifically mature manuscript.

## Supporting records
See `submission/v15/PROVENANCE_AND_HISTORY.md`, `docs/RELEASE_MANIFEST.md`, `docs/REPRODUCIBILITY.md`, frozen Drive revisions and the reviewed v0.14 manuscript. A more detailed, professionally formatted Word report is provided separately to the authors; this repository version is a readable scientific audit summary.
