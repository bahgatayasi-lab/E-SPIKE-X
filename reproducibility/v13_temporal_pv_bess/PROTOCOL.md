# E-SPIKE-X v0.13: later-period PV-BESS operational replay

Declared 11 November 2026, before generating the operational comparisons below.
This extends the completed v0.8.1 engine to the already evaluated June/July
forecast exports. The forecasting results have already been examined. This is
not a claim of formal preregistration or a previously unexamined forecasting
holdout; no model, seed, controller, plant or scenario is selected again.

## Frozen components

All six Python modules from the completed v0.8.1 PV-BESS evidence are included
byte-for-byte. In particular physics.py, mpc.py and replay.py are NOT edited.
The adapter checks SHA-256 identities, the original locked plan and the original
Drive execution snapshots before using any data. The model panel is exactly the
six historical forecast families, with all three seeds:

- numerical GHI plus cloud MLP;
- direct CNN RGB;
- jointly trained gated event SNN;
- WA-CNN-adapted (historical validation choice: learning rate 0.0003);
- TMMF-adapted (historical validation choice: learning rate 0.001);
- frozen-reference SNN with zero gate penalty, using P50.

Persistence uses the identical MPC. Reactive BESS and unbuffered PV are contextual
policies, not same-controller comparisons. There are 21 trajectories per scenario
and exactly 105 trajectories, not 105 neural training jobs. No original weights,
calibration coefficients, June/July predictions or manuscript results are changed.

## Unchanged plant and control assumptions

Horizontal 1,200 kWp DC array, 1,000 kW AC inverter/connection, nonnegative GHI as
approximate POA, fixed 20 C ambient, Tcell=20+25*G/800, gamma=-0.004/C, 14% DC losses
and the original PVWatts-form inverter expression. This is a hypothetical model,
not a calibrated installed plant or an electrical production measurement.

Primary battery 500 kWh / 500 kW, SOC bounds 20%-80%, initial SOC 50%, charge and
discharge efficiency sqrt(0.90). No grid charging, simultaneous charging and
discharging, degradation, self-discharge or thermal dynamics. Primary ramp limit
10 kW/min. The same five scenarios are primary; 250 kWh; 1,000 kWh; 5 kW/min; and
20 kW/min. Capacity/power/ramp choices are not grid-code or equipment claims.

Six 10-minute MPC blocks, 60-minute horizon, replan every 10 minutes, linear
interpolation from current GHI and four forecast nodes to minute-block midpoints,
nonlinear PV conversion, then block means. The objective weights remain ramp and
shortfall 1,000; curtailment 1; throughput 0.01; terminal-energy deviation 0.25.
The first ten-minute midpoint target segment drives unchanged one-minute feedback.
No future measured irradiance enters planning; current-record availability assumes
zero latency and is NOT a validated online deployment.

All solver settings are identical, including requested relative MIP gap 1e-8,
60-second time limit and feasibility threshold 2e-6 pu. The prior absolute-gap
termination qualification is retained. We report relative and implied absolute
gaps; we do not claim every plan meets the relative gap or independently certify
optimality. Solver failure stops the campaign, with no silent method substitution.

## Chronology and boundary policy

One continuous trajectory covers 1 June 2026 00:00 to 31 July 2026 23:59 inclusive
in fixed MST (UTC-7): 61 days and 87,840 original minute measurements. SOC and
previous export are initialized ONCE, at the beginning of June. There is NO SOC
reset on 1 July, at midnight, or on resumption. July therefore tests operation
with inherited state; it is not an independent battery trial initialized at 50%.

The 1,568 June and 1,566 July saved issues define a common 3,134-issue cohort.
Forecasts apply only at exactly matching issue times, covering 31,340 minutes.
At every other ten-minute issue, all forecast-driven methods use current-GHI
persistence. We do not fill gaps with future or stale forecasts, or use smart
persistence instead of the previously locked persistence fallback. Report full,
supported and fallback windows, without resetting the battery at mask boundaries.

Original June/July raw GHI CSVs must match the v0.11 source-lock hashes. The adapter
independently reads the original GHI/time columns and requires exact agreement
with the normalized minute record in the reviewed temporal evidence. The known
257-header/253-field trailing-unused-temperature discrepancy is recognized only
when the missing suffix is exactly the documented four temperature columns.
Missing/invalid or duplicate measured minutes stop preparation. No actual GHI
interpolation or new cleaning rule is introduced. Forecast target comparison
retains the previous operational 0.001 W/m2 tolerance for float32 serialization.

## Outcomes and reporting

Co-primary endpoints: ramp-violation fraction and curtailed-energy fraction.
Report also export, cumulative and maximum excess ramp, AC storage throughput,
equivalent full cycles, losses, target shortfall, SOC and terminal energy. Report
all seeds and scenarios, without rank-driven model removal. Means summarize
seed-specific trajectories; they are not forecasts from a seed ensemble.

Report June, July and the combined 61-day period separately. A month's raw export,
energy balance and energy change use its actual starting and ending SOC. Monthly
terminal-adjusted export uses that month's own energy difference; the combined
adjustment is recomputed from the entire path. Because the credit/debit mapping
is sign-dependent, adjusted exports need not be additive across months. They are
bookkeeping quantities, NOT simulated grid charging or enforced energy neutrality.

Incoming July ramp transitions are retained. June has 43,199 valid minute
transitions; July has 44,640 including the June-to-July boundary; together 87,839.
Supported-mask summaries inherit state and are not independent experiments.

No new operational p-values, independence claims or automatically declared winner
are generated. SOC couples days, and model seeds do not represent independent
plants. The question is whether previously frozen forecasts transfer useful
operational trade-offs under this same hypothetical controller. Negative outcomes
and strong reactive baselines must be retained.

## Integrity, persistence and release gate

The reviewed temporal evidence archive is pinned by SHA-256. Its 657 source
manifest entries are verified before selection of the unchanged 18 forecasters.
Input snapshots, code/protocol identity and CPU environment are locked before the
run. Raw files and old experiment directories are read-only. Outputs go only to
revisions/v13_temporal_pv_bess/. A day is committed only after trace conservation
checks, followed by hashes and exact final state. Incomplete days may be repeated.
A lock guards against concurrent runtimes; it is not a distributed filesystem
transaction service. Resume requires the identical package/environment/inputs.

Full completion requires 105 paths x 61 days = 6,405 daily traces, 9,223,200 realized
minute states and 834,480 MPC plans. Partial integration tests cannot emit the
full-campaign evidence. The final archive preserves minute traces, solver records,
raw-normalized GHI checks, immutable predictions, protocol, original engine code,
adapter, monthly/combined reports, and independent physical audit records.

## Expected limits

Single-site later-period transfer, hypothetical horizontal PV and ideal feedback,
unverified latency and within-minute dynamics, frozen forecast coverage gaps,
no equipment lifetime model, no measured electrical PV/BESS experiment. July's
operating state is inherited, and the forecasting outcomes were reviewed before
this operational extension. Report scope as it is, rather than universal SNN,
gating, controller or cross-site superiority.
