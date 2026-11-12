# Technical repair v0.11.1: historical CSV target identity

## Scope
This is a maintenance correction to the historical verification stage of the locked
v0.11 June/July experiment. It does not change the scientific panel, months,
weights, transforms, calibration policy, scoring functions or reproduction threshold.
The scientific-plan dictionary and original LOCKED_PROTOCOL.md are byte-for-byte
unchanged. Implementation hashes necessarily change and are frozen in a NEW output
folder: `revisions/v11_1_temporal_confirmation/`.

## Diagnosed defect
The original verifier promoted both the CSV target and the stored NPZ target to
float64 and required exact equality. The original v03 writer assigns float32
`data['Y']` directly to CSV columns; its decimal rendering restores the original
value when parsed as float32, but need not equal the float64 promotion of that
value when parsed as float64. Later v06 and v07 writers explicitly promote Y to
float64 before export. They therefore require a different identity comparison.

The submitted diagnostic observed a maximum raw difference of
3.417968741814548e-05 W/m2, with matching timestamps. The repair audit reproduced
this maximum on the historical archived files.

The previously suggested universal three-decimal rounding is NOT used: a real
historical target is `69.9465`, so rounding it to three decimals changes the value.
All 81 historical validation files fail that universal rounding comparison.

## Exact source-aware rules
1. Shapes, finite values and the saved float32 dtype must be valid.
2. Issue-time nanoseconds and row order must match exactly; no sorting or realignment
   is used to conceal a mismatch.
3. For v03 only, parse CSV numbers as float64 then cast to the original float32 and
   require exact equality to the saved float32 targets. A one-float32-step change
   is rejected. This is equality at original storage precision, not an empirical
   absolute tolerance or fixed-decimal rounding.
4. For v06/v07, preserve exact float64 equality with the promoted stored targets.
5. Prediction/quantile reproduction remains bounded by **0.001 W/m2**, unchanged.
   Nonfinite archived/current predictions explicitly fail.
6. All 48 target checks now run before model loading. Each records the comparison
   policy, source hash and raw difference under `audit/historical_targets_verified.json`.

Original source hashes are still checked by the existing source-lock mechanism.
No source CSV, NPZ, checkpoint, scaler or calibration file is rewritten.

## Existing failed attempt
The corrected notebook uses a new local code path and output directory so that a
changed code hash is not misrepresented as the previous locked implementation.
The previous output directory is read-only. When its source lock exists, the repair
requires equality of scientific plan, historical support boundary, old sources and
new-month source identities, and records both locks and runtimes in
`audit/repair_provenance.json`. A runtime change is recorded, not silently described
as the same environment; the full historical 0.001 W/m2 gate remains compulsory.
If the earlier directory already contains new-month prediction exports or has an
active writer lock, automatic migration stops for review. Do not delete locks or
predictions to make that check pass.

## Execution
Open the fixed notebook and run its cells from the beginning. No extra ZIP upload
is needed. Do not paste the fix into an already locked original code directory.
Do not delete `v11_temporal_confirmation`. Dependencies are unchanged, and its
existing isolated environment can be reused. The final evidence basename remains
`E_SPIKE_X_v11_Temporal_Confirmation_Evidence.zip`, now under the corrected output
folder's `reports/` subdirectory.

## Verification boundary
The package contains new regression tests, a recheck of 81 archived validation
files (all 48 panel files included), and two fresh CPU checkpoint probes. These do
not replace the mandatory full 48-model GPU reproduction stage in the user's
runtime. No June/July prediction scores were computed during this repair.

## Reference semantics
NumPy array_equal requires equal shapes and element values; it is not a tolerance
comparison. NumPy's floating decimal formatting is dtype-sensitive and can use
short strings that uniquely represent values at their original precision.
Official references: https://numpy.org/doc/stable/reference/generated/numpy.array_equal.html
and https://numpy.org/doc/stable/reference/generated/numpy.format_float_positional.html .
The source-specific policy above is grounded in the bundled original exporter code
and verified historical files, not an assumed universal CSV precision.
