# Fixed PV-BESS operational replay - executable specification v0.8.1

## Scope
This implements the previously agreed v0.8 scenario and comparison design. It uses
already examined historical forecasts and one site's historical irradiance. It is NOT
an independent confirmatory trial, a measured plant experiment, a calibrated battery
model, a grid-code compliance assessment or an economic/optimal-sizing study.

No neural retraining, new test-based model choice, or alteration to forecasting
outputs is performed. Parameter choices below are research assumptions, not equipment
specifications or regulatory limits. All five scenarios and all three seeds remain
in the results, irrespective of performance.

## Plant and storage
A hypothetical horizontal array has 1,200 kWp DC and a 1,000 kW inverter/POI limit.
GHI is approximated as the effective plane-of-array irradiance. Tilted transposition,
shading, angle-of-incidence corrections and measured temperature are not modelled.

For nonnegative G (W/m2):
- Tcell = 20 + (45-20)*G/800 degrees C, a fixed quasi-steady assumption;
- Pdc = max[0, 1200*(G/1000)*(1-0.004*(Tcell-25))*(1-0.14)] kW;
- Pdc0,inverter = 1000/0.96 kW; zeta = Pdc/Pdc0,inverter;
- eta = (0.96/0.9637)*(-0.0162*zeta - 0.0059/zeta + 0.9858);
- Pac = clip(eta*Pdc, 0, 1000), using its nonsingular polynomial form at zero.

The same mapping is applied to observations and forecasts. This is PVWatts-derived,
not a complete native PVWatts plant/thermal implementation.

The AC-coupled battery has 500 kWh energy and 500 kW charge/discharge power, SOC bounds
20%-80%, initial SOC 50%, and charge/discharge efficiencies sqrt(0.90). There is no grid
charging, simultaneous charging/discharging, self-discharge or degradation. SOC is
initialized ONCE for each full trajectory and carried through every night and day.

Declared scenarios:
| Scenario | Energy (kWh) | Power (kW) | Ramp limit (kW/min) |
|---|---:|---:|---:|
| primary | 500 | 500 | 10 |
| energy_small | 250 | 500 | 10 |
| energy_large | 1000 | 500 | 10 |
| ramp_tight | 500 | 500 | 5 |
| ramp_relaxed | 500 | 500 | 20 |

## Forecasters and contextual policies
Six fitted families, seeds 0/1/2 separately: numerical GHI+cloud point MLP; CNN direct
RGB; joint event SNN gate; WA-CNN-adapted at lr 0.0003; TMMF-adapted at lr 0.001; and
frozen-reference SNN without gate penalty using P50. The published-model adapters
remain labelled adapted; their numerical preprocessing/native objectives are not
claimed identical to their source articles.

Persistence uses the SAME MPC. Thus 18 fitted trajectories plus persistence give 19
same-controller trajectories per scenario. Two contextual policies are additional:
PV without storage and a reactive battery ramp limiter. They change the controller
and must not be included in a claim that only the predictor changed. Total 21 x 5 = 105.

## Data availability and continuous time
The image cohort must match SHA-256
`27d926defafa462bb04d35e8601e513380a4ca81a47ddca186a78be548b69581`.
All 18 saved test files must contain exactly the same 971 sorted issue timestamps,
with matching targets at 10/20/30/60 minutes. The v0.6 selection record must identify
the declared rates, selected using validation, not test. Raw targets are matched
against `Global CMP22 (vent/cor) [W/m^2]` within 0.001 W/m2 (float32 export tolerance).

Source clocks are fixed MST (UTC-7), not daylight-saving America/Denver time. The
replay includes every measured minute from local midnight of the first issue day to
23:59 of the last issue day. For these inputs this is 29 April-23 May 2026 inclusive:
25 calendar days / 36,000 minutes. The 971 image-supported issues occur on 20 of those
days; the additional days are NOT silently removed. No target-based intersection,
nearest-future lookup or interpolation of actual GHI is permitted.

Check all CSV record lengths. Valid actual GHI lies in [-20,2000] W/m2. Small negative
observations remain in the audit and are clipped only by the plant model. Identical
valid duplicates can be collapsed; one valid duplicate replaces invalid placeholders.
Conflicting valid duplicates or missing/invalid replay minutes STOP preparation.

At each ten-minute issue time, use an available forecast only at its exact timestamp.
Otherwise all learned methods use current-observation persistence. Report all minutes
and the common supported/fallback masks separately. There are 9,710 supported and
26,290 fallback minutes for the verified input cohort; these counts are checked, not
assumed as forecast performance. Persistence and contextual policies use the same
support-availability mask for comparable reporting, without claiming they used images.

The recorded GHI at t is a zero-latency proxy for the block [t,t+1). Sensor publication
latency and averaging conventions are unverified. This assumption is explicit and
must be revisited before any real-time deployment claim.

## Planning path and optimization
Interpolate GHI linearly through current measured GHI at t and the four forecast nodes
at 10,20,30,60 minutes. Evaluate at future minute-block midpoints (0.5,...,59.5), apply
the nonlinear PV conversion, and average within six consecutive ten-minute blocks.
This is a controller-side approximation, NOT a trained or verified one-minute forecast.
No actual future irradiance enters the optimization.

Use a six-step receding-horizon MILP, updated every ten minutes. Let g_j be endpoint
grid targets, with g_0 equal to previous realized grid power. Mean target in a block
is (g_(j-1)+g_j)/2. AC charge C_j, discharge D_j, curtailment U_j, predicted shortfall
S_j and stored energy E_j satisfy:

    mean_target - S_j = forecast_PV + D_j - C_j - U_j
    E_j = E_(j-1) + eta*C_j*dt - D_j*dt/eta

Bounds enforce energy/power limits, 0 <= grid target <= 1 MW, C_j+U_j <= forecast_PV,
S_j <= mean_target, and binary mutually exclusive C_j/D_j. Positive up/down ramp
slacks soften the endpoint ramp constraints. Sudden drops at low SOC therefore remain
explicitly feasible, rather than being dropped from the analysis.

Power is normalized by 1,000 kW and energy by 1,000 kW (so normalized energy is in
hours). With dt=1/6 h, minimize:

    1000*sum(up_slack+down_slack)
    + 1000*dt*sum(shortfall)
    + dt*sum(curtailment)
    + 0.01*dt*sum(charge+discharge)
    + 0.25*abs(terminal_energy - initial_50_percent_energy)

Weights are engineering penalties, not money. The terminal target is SOFT, not an
energy-neutral equality. HiGHS via scipy.optimize.milp must report success/status 0;
MIP relative gap tolerance is 1e-8 and the per-solve safety time limit is 60 seconds.
A nonoptimal/failed solve stops the run and saves diagnostics; there is no silent
replacement of a difficult interval with another controller.

## Realized feedback
Apply only the first ten-minute target segment. Sample its linear endpoint trajectory
at ten minute midpoints, giving exactly the endpoint-average block mean used above.
At each measured minute, a common idealized feedback layer charges from surplus PV,
discharges within actual available energy/power to cover deficits, and curtails
remaining surplus. Record unmet target if storage is insufficient. This feedback is
instantaneous at the sampled resolution; intra-minute dynamics are not modelled.
It may differ from the coarse ten-minute planned battery flows.

Reactive reference: target = clip(current_PV, previous_grid-ramp, previous_grid+ramp),
also bounded to [0,1000], followed by the same physical battery feedback. Unbuffered
reference: grid=current_PV, no battery flows. Initial grid is zero at the first local
midnight; the very first point is excluded from the ramp-transition denominator.
Every subsequent transition, including midnight transitions, is retained.

## Outputs and decision rules
Primary paired endpoints: fraction of sampled transitions exceeding the ramp limit
(tolerance 1e-5 kW), AND curtailed fraction of modeled available AC energy. Also retain
sum/max ramp excess, export, target shortfall, AC throughput, internal-energy equivalent
full cycles, battery losses, min/max/final SOC and physical residuals.

Daily and full-trajectory conservation:

    E_initial + PV_energy = E_final + grid_export + curtailed_energy + battery_losses.

Full-cycle proxy = (eta*AC_charge + AC_discharge/eta)/(2*nominal_capacity). This is not a
battery degradation model. Report final stored-energy change. AC-equivalent terminal
credit is surplus*eta; debit is deficit/eta. Adjusted export adds this signed amount
to raw export. This is bookkeeping, not simulated grid charging or physical restoration.
Supported/fallback summaries inherit the continuously evolved SOC and are not reset
experiments; terminal adjustments are reported for the complete trajectory only.

Summaries average seed-specific operational metrics, never an ensemble trajectory.
No automatic best-model selection, p-value or independent significance claim is made.
Days share an SOC trajectory; simple day resampling would not automatically provide
valid independent uncertainty. Keep negative results and tradeoffs.

## Implementation persistence
Every complete local day is stored as a compressed NumPy trace plus an atomic JSON
commit of its checksum and exact initial/final state. The next day begins from that
state, not 50% SOC. An interrupted day can be repeated; no mid-minute resume is claimed.
An uncommitted trace is quarantined rather than accepted as complete. Source, code,
configuration, software and prepared snapshots are checked on every run. Same-process
and cross-runtime lock recovery is explicit, but users must never run concurrent
writers on Drive. Final export is blocked until 105/105 commitments pass verification.

The notebook streams progress to the screen and Drive logs. The evidence file is saved
to Drive before the browser download. Synthetic tests and local integration checks
are validation of implementation, not evidence that a forecasting method is superior.

## Primary equation and solver references
1. pvlib PVWatts DC (v5 equation):
   https://pvlib-python.readthedocs.io/en/stable/reference/generated/pvlib.pvsystem.pvwatts_dc.html
2. pvlib PVWatts inverter:
   https://pvlib-python.readthedocs.io/en/stable/reference/generated/pvlib.inverter.pvwatts.html
3. SciPy MILP/HiGHS interface:
   https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html

These references establish the equations/interface, not the suitability of our
hypothetical temperatures, capacities, penalty weights or ramp limits for a real plant.
