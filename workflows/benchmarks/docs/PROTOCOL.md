# E-SPIKE-X v0.6 execution protocol

Status: implementation and local tests prepared; full GPU campaign NOT executed here.

## Questions
1. How competitive are the retained E-SPIKE-X variants against explicitly adapted
   independent published multimodal methods on the same audited cohort?
2. Within the frozen-numerical quantile training policy, does changing only the gate
   penalty from 0.1 to 0 alter visual contributions and validation forecasting quality?

## Inputs and frozen historical record
Read the unchanged `v03_gpu/image_cohort/image_matched.npz` and original run folders.
Dataset SHA256: `27d926defafa462bb04d35e8601e513380a4ca81a47ddca186a78be548b69581`.
7955 samples: 5720 train, 613 validation, 651 calibration, 971 retrospective test.
Nine numeric features: four cloud percentages and GHI lags at 0,10,20,30,60 minutes.
Images: ten raw 64x64 frames per common window, spaced exactly ten minutes apart.
No re-filtering by outcome, no altered split, no image re-download, no resampling test days.
Offline timestamp-based availability still assumes unverified zero publication latency.

## New runs: 18, not 57 again
| Family | Candidates | Seeds | New fits |
|---|---:|---|---:|
| WA-CNN-adapted, 2024 | two fixed learning rates | 0,1,2 | 6 |
| TMMF-adapted, 2023 | two fixed learning rates | 0,1,2 | 6 |
| Frozen-quantile SNN, lambda=0.1 | declared control | 0,1,2 | 3 |
| Frozen-quantile SNN, lambda=0 | declared intervention | 0,1,2 | 3 |
| Total | | | 18 |

The six penalty runs are newly paired. Repeating the 0.1 control avoids attributing
software/hardware or trainer differences to the penalty alone. Both conditions start
with the same full model initialization and exactly the same numerical pretrained
weights for each seed. Initial and frozen tensor hashes are checked. Both conditions
use the same loss, lr, batch size, deterministic policy, stopping rule and data order
initialization. Only gate_penalty differs (plus the descriptive family/run label).
This does not isolate pretraining from joint training, and does not promise identical
trajectory to the historical v0.3 GPU runs.

## Read-only source checks before fitting
Nine validation decompositions are exported: frozen-point, jointly trained gated
quantile, and frozen-quantile SNN controls, each at three seeds. They must reproduce
archived validation predictions (and all archived quantiles where applicable) within
0.001 W/m2. Hash/reproduction failures stop the workflow; do not bypass them.

Exports distinguish base quantiles, unsorted residual increments, gate times increments,
pre-sort totals, final sorted quantiles, and final-minus-base corrections. Sorting can
change quantile index identity: the P50 correction need not equal alpha*delta_P50.

## Common training and selection
AdamW, weight decay 1e-4, batch 128, max 80 epochs, patience 10, min_delta 1e-4;
validation scheduler factor 0.5/patience 6. Numeric input and target statistics fit
on training samples only. Point adapters use the existing weighted Smooth-L1 loss;
gate runs use the existing weighted pinball loss. Published native objectives are
not being reproduced; see SOURCE_MAPPING.md.

Fit stage reads only train/validation targets for optimization, stopping and scoring.
Cal/test are loaded as part of a common immutable artifact but not used for fitting.
Each external learning rate is selected using mean validation RMSE across four
horizons and three seeds. Ties choose the lower lr. A frozen selection.json precedes
calibration/test evaluation. All 18 fits must finish before selection is accepted.

## Evaluation
Six selected external fits + six paired gate fits are evaluated = 12 final evaluations.
The six nonselected external trials deliberately retain validation-only exports; they
are not incomplete. All 18 retain fitted checkpoints and histories.

Report per-horizon RMSE, MAE, bias, and for quantiles pinball, PICP80 and MPIW80.
Expansion-only interval calibration uses only the 651-sample calibration partition
(rank ceil((651+1)*0.8)=522). Report interval width and interval score, not coverage
alone. No distribution-free temporal coverage guarantee is asserted.

Gate success is not merely a larger alpha: examine validation error and pinball,
all quantile corrections, calibration width/coverage, and harmful corrections.
Retain null/negative findings. Compare historical test results only retrospectively;
no claim of validated operational PV benefit or independent generalization follows.

## Persistence and recovery
Save last.pt after every completed epoch and best.pt on validation improvement,
with state, optimizer, scheduler, RNGs, scalers, config/data/code hashes and checksums.
History CSV is written every completed epoch. Completion markers require the actual
stopping condition, successful reload, and verified outputs. Reruns skip valid finished
fits and resume unfinished ones from last.pt. Test outputs remain blocked until selection.

A failed read, checksum, source mismatch or environment mismatch stops execution and
writes audit/last_failure.json. Do not delete checksums or silently change environments
to resume. Preserve the folder and inspect failure records. An unfinished epoch is
not recoverable mid-batch. Payload and checksum are separate files; a Drive/FUSE or
power interruption between replacements may require recovery from a valid backup.
Local process locking guards only one runtime, not multiple independent Colab sessions.

## Remaining research gates
These adapters add external comparisons but do not establish a complete/current SOTA
benchmark. Native-objective/model-fidelity sensitivity, independent replication,
operational PV/storage simulation, latency validation, and an independent site or
locked period remain separate requirements. No new numerical result is inserted into
the manuscript before execution and verification.
