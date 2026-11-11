# E-SPIKE-X — validated research and submission record

**Current scientific manuscript:** *Conditional residual fusion of sky images for multi-horizon solar irradiance forecasting: Visual contribution, temporal transfer and PV–battery trade-offs.*

**Source-of-record:** coauthor-approved integrated manuscript **v0.14**. **Publication package:** Elsevier LaTeX **v0.15.1** (the quality-checked author deliverable; see [release status](docs/RELEASE_STATUS.md)). The tracked [submission/v15](submission/v15/) folder is the original v0.15 LaTeX source, **not** the patched v0.15.1 binaries. Avoid substituting one for the other.

## Research at a glance

The revised investigation includes an audited common cohort (7,955 image-matched samples), an initial 57-fit neural campaign plus 18 adapter/penalty fits and six matched visual-information fits (81 fit records); a **frozen 48-checkpoint** evaluation on **June and July 2026**, with **3,134 eligible forecast issues** (96 model–month evaluations); and two separate hypothetical PV–battery fixed-controller campaigns of **105 continuous trajectories each**, over 25 and 61 days, respectively.

The 60-minute visual-retained versus visual-withheld matched control reduced RMSE from **202.83 to 192.58 W/m²** in June and from **201.55 to 194.57 W/m²** in July. This demonstrates a **bounded same-site temporal visual-information contribution**, not universal spiking superiority. The jointly trained gated SNN did not show general superiority; the later fixed-controller replay found operational trade-offs, not unqualified benefits. See [the post-review development report](docs/POST_REVIEW_DEVELOPMENT_REPORT.md).

## Important code provenance warning

**The scripts in [code/](code/) and [notebooks/](notebooks/) are the original pre-revision seven-month research implementation.** They have *not* been validated as reproducing the corrected 7,955-sample cohort, the new 81-fit record, June/July frozen evaluation, or the two 105-path PV–BESS results. Do **not** present their old 70/15/15 split, nearest-time matching, original variants, or their output as the final reported methods. These files are retained for provenance, not removed or silently rewritten. Their original history remains in Git.

Selected corrected **execution source packages** from v0.6, v0.7, v0.8.1, v0.11.1 and the v0.13 adapter are now preserved under [reproducibility/](reproducibility/). Full frozen evidence archives, model weights and datasets remain on Drive, so this GitHub snapshot **is not yet a complete stand-alone rerun package**. Consult [REPRODUCIBILITY](docs/REPRODUCIBILITY.md), [release manifest](docs/RELEASE_MANIFEST.md), and [legacy code notice](docs/LEGACY_CODE_NOTICE.md) before using any commands. No new “one-click reproduction” command is claimed.

## Project map

- [reproducibility/](reproducibility/) — mirrored revised execution sources, provenance, and dependency notes (no large datasets or weights).
- [submission/v15/](submission/v15/) — original modular Elsevier LaTeX source, bibliography, figures, supplementary tables, source history.
- [docs/POST_REVIEW_DEVELOPMENT_REPORT.md](docs/POST_REVIEW_DEVELOPMENT_REPORT.md) — 15-stage response to the Applied Soft Computing review concerns.
- [docs/RELEASE_STATUS.md](docs/RELEASE_STATUS.md) — authority hierarchy, what is and is not in GitHub.
- [docs/RELEASE_MANIFEST.md](docs/RELEASE_MANIFEST.md) — execution-stage provenance and validation scope.
- [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) — exact-data/evidence availability and limits.
- [code/](code/), [notebooks/](notebooks/) — **legacy** scripts, preserved unchanged as historical artifacts.

## Data access and licensing

Ground GHI and all-sky images originate from the National Renewable Energy Laboratory's SRRL/BMS and ASI services. Raw sky ZIPs (~GB), instrument CSVs, trained checkpoints and complete replay traces are **not committed** here. Separate provider terms apply to the datasets. The repository itself remains private until the authors explicitly approve a public release and perform a credential, license, consent and anonymization audit.

## Publication interpretation

This is a predictive-comparison and retrospective simulation study, not physical deployment, an independently replicated public SOTA leaderboard, evidence that SNN hardware saves energy, or proof of cross-site generalization. Historical April/May test observations informed development, while June/July were reported as unused before their frozen evaluation. Journal-specific submission requirements still apply.

## Citation and contact

The existing [CITATION.cff](CITATION.cff) is a historical repository record; confirm final title, publication status and DOI before citation metadata is updated for a journal article. See submission author disclosures for correspondence. The MIT license covers code only, not third-party data.
