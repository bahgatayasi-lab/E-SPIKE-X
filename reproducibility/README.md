# Archived revised execution sources (read before running)

This directory preserves **source-only, exact-byte copies** obtained from the authenticated project Drive research archive on 11 November 2026. The repository is private. The files were mirrored without modifying the original experimental results, datasets, model weights or checkpoints.

## Source packages
| Path | Original Drive archive / research stage | Content |
|---|---|---|
| `source_archives/v06_external_gate_execution.zip` | `revisions/v06_external_gate/execution_package.zip` | Adapted external comparisons and penalty-stage code/tests/configuration. |
| `source_archives/v07_visual_controls_execution.zip` | `revisions/v07_visual_controls/execution_package_v07.zip` | Matched visual-information/control analysis and audit support. |
| `source_archives/v08_pv_bess_execution_v081.zip` | `revisions/v08_pv_bess/execution_package_v081.zip` | Locked original PV–BESS engine and tests. |
| `source_archives/v11_1_temporal_confirmation_execution.zip` | `revisions/v11_1_temporal_confirmation/execution_package_v0111.zip` | Corrected historical checkpoint verification, temporal evaluation, tests and vendored v03/v07 source components. |
| `v13_temporal_pv_bess/` | `revisions/v13_temporal_pv_bess/execution/` | June–July adapter code, protocol, tests, frozen plant plan and identities. |

**A source package is not an evidence archive.** These files do not include model checkpoints, sky ZIPs, GHI/metadata CSVs, all per-seed predictions, minute-by-minute replay traces or all audit outputs. Full reproducibility therefore additionally requires the Drive research dataset and checkpoint/provenance inventory and the run-specific environment.

## v13 dependency chain
The v13 source adapter imports the **unchanged v0.8.1 engine**. Supply the six v0.8.1 engine modules from `source_archives/v08_pv_bess_execution_v081.zip` according to the v13 execution loader's documented vendor structure before running. `v13_temporal_pv_bess/reference/v08_locked_plan.json` is the frozen original plant/control plan. Do not modify controller or plant parameters after seeing outcomes.

## Integrity and execution safety
- Four zip archives were obtained via the authenticated Drive connector and uploaded to GitHub as identical complete binary blobs; their Git blob SHAs are in the commit history. Three v13 Python modules, protocol, test, requirements, locked plan and identity file were copied the same way.
- For external reproduction, also compare original Drive SHA-256 records and run tests in the original pinned environments; storing the source here is **not** a claim that this new mirror was re-executed in GitHub CI.
- Existing old scripts in root `code/` and `notebooks/` remain marked historical. They are not replaced with these sources, and their old quick-start numbers are superseded.
- Treat all ZIP files as untrusted inputs before executing them outside the research environment. Inspect contents first. Do not infer availability of a trained checkpoint from the presence of its code.

## Data sharing
The project’s raw sky images are large and under the original provider's terms; they are not copied here. No confidential email, API credential, or reviewer attachment is intended for source release. Recheck all content before changing repository visibility.
