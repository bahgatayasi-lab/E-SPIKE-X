# Reproducing the experiments

## 1. Verify the source release

Run `python tools/check_repository.py` from the repository root.
This checks source hashes, Python syntax and essential workflow dependencies.
It does not validate instruments, rerun the neural models or solve the full
operating studies. `SOURCE_MANIFEST.json` records exact source origins.

The scientific Python files are preserved byte-for-byte. Packaging paths have
changed and author/report files were excluded. Therefore **do not use the new
layout to resume a locked historical output directory**: package-level manifests
may differ even when scientific code is unchanged. Keep existing results
read-only and use fresh output directories. Never loosen a failed identity check.

## 2. Prepare dependencies and inputs

Use Python 3.11+ and separate environments. Training requires PyTorch, snnTorch,
NumPy, pandas and Pillow; classical references also need scikit-learn, joblib and
threadpoolctl. External benchmarks additionally use OpenCV. For exact replication,
use the original run's recorded environment, not an arbitrary newest installation.

The temporal and operational workflow folders retain their own `requirements.txt`.
Their numeric stacks differ; there is deliberately no universal root environment.
CUDA evaluation requires both a GPU and a CUDA-enabled PyTorch build. The temporal
requirements do not install the correct GPU build on your behalf.
PV-BESS is CPU-only and needs no PyTorch or sky images.

Supply the external workspace described in [DATA.md](DATA.md).
All commands below run from this repository root with your real absolute paths.
Help commands import workflow dependencies; install them first.

## 3. Workflow entry points

| Task | Entry point |
|---|---|
| Tabular audit / preparation | `workflows/training/code/audit_and_prepare.py` |
| Exact image-history cohort | `workflows/training/code/prepare_images.py` |
| Core, ablation and probabilistic fits | `workflows/training/code/run_image_campaign.py` |
| Classical/persistence references | `workflows/training/code/run_baselines.py` |
| External comparators and penalty pair | `workflows/benchmarks/code/run_stage.py` |
| Matched visual-information controls | `workflows/visual_controls/code/visual_controls.py` |
| Frozen subsequent-month forecasts | `workflows/temporal_forecasting/code/run_confirmation.py` |
| Initial operating replay | `workflows/pv_bess/vendor/v081/code/run_pv_bess.py` |
| Continuous subsequent-month replay | `workflows/pv_bess/code/run_temporal_pv_bess.py` |

Use `python <entry-point> --help` for the retained argument contract.
For a new common-cohort campaign, run `core`, `ablations`, then `probabilistic`
with the same `--data`, fresh `--root`, all three seeds and `--epochs 80`.
The runner explicitly selects training-only feature standardization; calling the
low-level trainer with its default normalization is not the reported campaign.
The classical runner requires the output root's `audit/` directory to exist.

Before frozen evaluation, a safe starting command is:
```bash
python workflows/temporal_forecasting/code/run_confirmation.py \
  --project /path/to/PROJECT --source /path/to/PROJECT/data/confirmation_2026 \
  --out /path/to/NEW_FORECAST_OUTPUT --stage inventory --device cuda
```
Then follow the workflow's retained locked protocol and stages. Do not re-fit
weights, scaling or April interval expansions on June or July.

For the operating transfer, begin with:
```bash
python workflows/pv_bess/code/run_temporal_pv_bess.py \
  --project /path/to/PROJECT --out /path/to/NEW_OPERATIONAL_OUTPUT \
  --stage inventory
```
The adapter verifies the reviewed forecast archive, raw GHI, original plant plan
and six engine hashes. The original engine is supplied under `vendor/v081`;
it must not be replaced by an implementation with similar-looking equations.

## 4. Tests and interpretation

In the operational environment:
```bash
python workflows/pv_bess/vendor/v081/tests/test_pv_bess.py
python workflows/pv_bess/tests/test_temporal_adapter.py
```
Other workflow-specific tests are retained alongside their source.
Run suites separately to avoid collisions among intentionally local module names.

The operating comparison changes the forecaster, not plant/controller settings.
July inherits June's battery state. Report curtailment, ramp violations, energy,
throughput and terminal state together, including unfavorable cases.
Reactive BESS is a different-policy reference, not a same-controller attribution.

Training/inference and evidence replay require external data and weights.
The lightweight repository check is not a claim of fresh end-to-end numerical
reproduction, and new fitted trajectories need not be bitwise equal across
hardware. See the locked scientific protocols for their actual tolerances.

## Public evaluation artifacts

Release v0.19.0 provides Software S1 and Research Data D1; see [DATA.md](DATA.md). Validate downloads using `python tools/check_public_release.py --assets /path/to/downloads`. D1 supports inspection and recalculation from saved predictions and summaries, but is not the full raw-image, checkpoint or minute-trace archive. Do not substitute this subset for the full evidence ZIPs expected by historical identity checks.
