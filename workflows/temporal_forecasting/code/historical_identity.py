"""Check historical exports at the precision used by their original writer.

This fixes an I/O identity check, not the targets or scientific tolerances.
No data values are overwritten, rounded to a fixed decimal count or fitted.
"""
from __future__ import annotations
import numpy as np

VERIFICATION_SCHEMA = "historical-identity-v0.11.1"
PREDICTION_ATOL_WM2 = 0.001  # Unchanged from the original protocol.


def validate_historical_targets(csv_targets, saved_targets, source: str) -> dict:
    """Require source-specific exact identity; reject NaN, shape and dtype errors.

    v03 writes its float32 Y columns directly to pandas CSV. Decimal strings
    must round-trip to EXACTLY those float32 values (not merely be close).
    v06/v07 explicitly promote Y to float64 before export and must match that
    float64 promotion EXACTLY. The frozen cohort itself must remain float32.
    """
    if source not in ("v03", "v06", "v07"):
        raise ValueError(f"Unknown historical source: {source!r}")
    y = np.asarray(saved_targets)
    a = np.asarray(csv_targets, dtype=np.float64)
    if y.dtype != np.dtype("float32"):
        raise ValueError(f"Frozen historical Y dtype changed: {y.dtype}; expected float32")
    if y.ndim != 2 or y.shape[1] != 4 or y.shape[0] == 0 or a.shape != y.shape:
        raise ValueError(f"Historical target shapes differ: CSV={a.shape}, NPZ={y.shape}")
    if not np.isfinite(a).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite historical targets are not accepted")
    promoted = y.astype(np.float64)
    raw_difference = np.abs(a - promoted)
    if source == "v03":
        with np.errstate(over="ignore", invalid="ignore"):
            restored = a.astype(np.float32)
        equal = (restored == y) & np.isfinite(restored)
        policy = "exact_float32_roundtrip_original_v03_export"
    else:
        equal = a == promoted
        policy = "exact_float64_original_promoted_export"
    if not bool(equal.all()):
        row, col = map(int, np.argwhere(~equal)[0])
        raise ValueError(
            f"Historical targets differ under {policy}: row={row}, horizon_index={col}, "
            f"csv={a[row,col]!r}, saved={promoted[row,col]!r}, "
            f"max_raw_difference={float(raw_difference.max()):.17g} W/m2. "
            "Do not round, edit targets or relax the check."
        )
    return {
        "verification_schema": VERIFICATION_SCHEMA,
        "source": source,
        "policy": policy,
        "saved_dtype": str(y.dtype),
        "values_checked": int(a.size),
        "raw_float64_identical": bool(np.array_equal(a, promoted)),
        "raw_unequal_values": int(np.count_nonzero(a != promoted)),
        "max_raw_difference_wm2": float(raw_difference.max()),
        "mean_raw_difference_wm2": float(raw_difference.mean()),
        "exact_source_precision_identity": True,
        "fixed_decimal_rounding_used": False,
        "arbitrary_absolute_tolerance_used": False,
    }


def validate_historical_times(csv_ns, saved_ns) -> None:
    """Preserve exact issue-time order and reject duplicate/invalid timestamps."""
    a, b = np.asarray(csv_ns), np.asarray(saved_ns)
    if a.ndim != 1 or b.ndim != 1 or not a.size or a.shape != b.shape:
        raise ValueError(f"Historical sample time shapes differ: {a.shape}, {b.shape}")
    if a.dtype.kind not in "iu" or b.dtype.kind not in "iu":
        raise ValueError("Historical sample times must be integer nanoseconds")
    if (a == np.iinfo(np.int64).min).any() or (b == np.iinfo(np.int64).min).any():
        raise ValueError("Invalid historical sample times (NaT)")
    if np.unique(a).size != a.size or np.unique(b).size != b.size:
        raise ValueError("Duplicate historical sample times")
    if not np.array_equal(a, b):
        raise ValueError("Historical sample times differ")


def validate_historical_predictions(current, archived, run: str) -> float:
    """Keep the original 0.001 W/m2 reproduction threshold, including quantiles."""
    a = np.asarray(current, dtype=np.float64)
    b = np.asarray(archived, dtype=np.float64)
    if a.ndim != 2 or not a.size or a.shape != b.shape:
        raise ValueError(f"Historical prediction shapes differ ({run}): {a.shape}, {b.shape}")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f"Nonfinite historical predictions ({run})")
    difference = float(np.max(np.abs(a - b)))
    if difference > PREDICTION_ATOL_WM2:
        raise ValueError(
            f"Historical reproduction failed ({run}): {difference} W/m2. "
            "Do not loosen tolerance."
        )
    return difference
