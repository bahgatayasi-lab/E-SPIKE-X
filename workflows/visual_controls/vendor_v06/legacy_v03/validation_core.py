"""E-SPIKE-X revision utilities. New implementation; no research results bundled.

All timestamps must carry an explicit timezone. Internally they are converted to
UTC. Historical results must not be mixed with results from this revised protocol.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import math
import numpy as np
import pandas as pd

HORIZONS = (10, 20, 30, 60)


def utc_index(values, assumed_timezone: str | None = None) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(pd.to_datetime(values))
    if idx.hasnans:
        raise ValueError("Missing or invalid timestamps are not allowed.")
    if idx.tz is None:
        if assumed_timezone is None:
            raise ValueError("Naive timestamps: explicitly specify the source timezone.")
        idx = idx.tz_localize(assumed_timezone, ambiguous="raise", nonexistent="raise")
    return idx.tz_convert("UTC")


def causal_asof(issues, observations: pd.DataFrame, value_columns: Sequence[str],
                max_age="5min", latency="0s", assumed_timezone=None) -> pd.DataFrame:
    """Join only information available at issue time; keep source and availability times.

    observations: observed_at, optional available_at, and value_columns.
    Missing values remain missing. No interpolation, backfill or global median is used.
    A latency assumption is explicit when available_at is absent.
    """
    issue = utc_index(issues, assumed_timezone)
    if issue.has_duplicates:
        raise ValueError("Duplicate issue timestamps.")
    obs = observations.copy()
    for c in ["observed_at", *value_columns]:
        if c not in obs:
            raise ValueError(f"Missing column {c}")
    obs["observed_at"] = utc_index(obs["observed_at"], assumed_timezone)
    delay = pd.Timedelta(latency)
    if delay < pd.Timedelta(0):
        raise ValueError("Latency cannot be negative.")
    if "available_at" in obs:
        obs["available_at"] = utc_index(obs["available_at"], assumed_timezone)
    else:
        obs["available_at"] = obs["observed_at"] + delay
    if (obs["available_at"] < obs["observed_at"]).any():
        raise ValueError("Availability precedes observation.")
    if obs["observed_at"].duplicated().any():
        raise ValueError("Resolve duplicate observations before alignment.")
    left = pd.DataFrame({"issue_time": issue}).sort_values("issue_time")
    obs = obs.sort_values(["available_at", "observed_at"])
    out = pd.merge_asof(left, obs[["observed_at", "available_at", *value_columns]],
                        left_on="issue_time", right_on="available_at", direction="backward")
    age = out["issue_time"] - out["observed_at"]
    valid = out["available_at"].notna() & age.ge(pd.Timedelta(0)) & age.le(pd.Timedelta(max_age))
    out["age_seconds"] = age.dt.total_seconds()
    out["causal_match"] = valid
    out.loc[~valid, list(value_columns)] = np.nan
    return out.set_index("issue_time").reindex(issue).rename_axis("issue_time").reset_index()


def targets_by_time(issues, raw_ghi: pd.DataFrame, horizons=HORIZONS,
                    tolerance="0s", assumed_timezone=None) -> pd.DataFrame:
    """Build targets from physical times, not positions in filtered image rows.

    Target matching may use nearest values within a stated tolerance because these
    are labels, not inputs. The realised label time is retained. No future-GHI
    daylight selection is performed. Missing labels remain NaN.
    """
    issue = utc_index(issues, assumed_timezone)
    ghi = raw_ghi.copy()
    ghi["observed_at"] = utc_index(ghi["observed_at"], assumed_timezone)
    if ghi["observed_at"].duplicated().any():
        raise ValueError("Duplicate raw GHI timestamps.")
    ghi = ghi.sort_values("observed_at")
    idx = pd.DatetimeIndex(ghi["observed_at"])
    values = pd.to_numeric(ghi["ghi"], errors="raise").to_numpy(float)
    out = pd.DataFrame({"issue_time": issue})
    for h in horizons:
        if int(h) <= 0:
            raise ValueError("Forecast horizons must be positive.")
        desired = issue + pd.Timedelta(minutes=int(h))
        locations = idx.get_indexer(desired, method="nearest", tolerance=pd.Timedelta(tolerance))
        good = locations >= 0
        y = np.full(len(issue), np.nan)
        actual = pd.Series(pd.NaT, index=range(len(issue)), dtype="datetime64[ns, UTC]")
        y[good] = values[locations[good]]
        actual.loc[good] = idx.take(locations[good]).to_numpy()
        out[f"target_time_{h}m"] = desired
        out[f"actual_target_time_{h}m"] = actual
        out[f"y_{h}m"] = y
        out[f"target_offset_seconds_{h}m"] = (actual - pd.Series(desired)).dt.total_seconds()
    return out


def purged_splits(manifest: pd.DataFrame, train_end, validation_end, calibration_end,
                  test_end, horizons=HORIZONS) -> np.ndarray:
    """Calendar-based partitions with target-support purging at each boundary.

    Cutoffs must be timezone-aware. Rows whose label support extends into the next
    partition are marked 'purged'. Historical inputs can legally overlap the next
    partition; future labels cannot. Extend target support for interval targets.
    """
    cuts = utc_index([train_end, validation_end, calibration_end, test_end])
    if not np.all(np.diff(cuts.asi8) > 0):
        raise ValueError("Cutoffs must be strictly increasing.")
    issue = utc_index(manifest["issue_time"])
    label_cols = [f"actual_target_time_{h}m" for h in horizons]
    labels = np.column_stack([pd.DatetimeIndex(pd.to_datetime(manifest[c], utc=True)).asi8
                              for c in label_cols])
    missing = (labels == pd.NaT.value).any(axis=1)
    last = labels.max(axis=1)
    result = np.full(len(manifest), "outside", dtype=object)
    names = ("train", "validation", "calibration", "test")
    lower = np.iinfo(np.int64).min + 1
    for name, upper in zip(names, cuts.asi8):
        in_period = (issue.asi8 >= lower) & (issue.asi8 < upper)
        result[in_period] = "purged"
        valid = in_period & ~missing & (last < upper)
        result[valid] = name
        lower = upper
    result[missing] = "missing_target"
    return result


def persistence(current, n_horizons=4):
    cur = np.asarray(current, dtype=float)
    if cur.ndim != 1 or not np.isfinite(cur).all():
        raise ValueError("Current GHI must be a finite one-dimensional array.")
    return np.repeat(cur[:, None], int(n_horizons), axis=1)


def smart_persistence(current, clear_now, clear_future, min_clear=20.0):
    """Clear-sky-index persistence; fallback is ordinary persistence near sunrise.

    No cap at 1 on the clear-sky index: cloud enhancement is possible. Both the
    threshold and fallback policy must be fixed before testing.
    """
    y, c, f = np.asarray(current, float), np.asarray(clear_now, float), np.asarray(clear_future, float)
    if y.shape != c.shape or f.ndim != 2 or f.shape[0] != len(y):
        raise ValueError("Incompatible smart-persistence shapes.")
    if not all(np.isfinite(v).all() for v in (y, c, f)) or (c < 0).any() or (f < 0).any():
        raise ValueError("Clear-sky inputs must be finite and nonnegative.")
    result = persistence(y, f.shape[1])
    good = c >= min_clear
    result[good] = (y[good] / c[good])[:, None] * f[good]
    return result


def _paired_arrays(*arrays):
    arr = tuple(np.asarray(a, dtype=float) for a in arrays)
    if not arr or any(a.shape != arr[0].shape for a in arr):
        raise ValueError("Paired inputs must have identical shapes.")
    if any(not np.isfinite(a).all() for a in arr):
        raise ValueError("Missing/nonfinite data: construct and document a common mask first.")
    return arr


def point_metrics(y, prediction, reference=None):
    y, p = _paired_arrays(y, prediction)
    if y.ndim == 1:
        y, p = y[:, None], p[:, None]
    e = p - y
    out = {"n": len(y), "rmse": np.sqrt(np.mean(e*e, axis=0)),
           "mae": np.mean(np.abs(e), axis=0), "bias": np.mean(e, axis=0)}
    if reference is not None:
        r = np.asarray(reference, float)
        if r.ndim == 1: r = r[:, None]
        _paired_arrays(y, r)
        ref_rmse = np.sqrt(np.mean((r-y)**2, axis=0))
        out["forecast_skill"] = np.divide(out["rmse"], ref_rmse,
                out=np.full_like(ref_rmse, np.nan), where=ref_rmse > 0)
        out["forecast_skill"] = 1 - out["forecast_skill"]
    return out


def correction_diagnostics(y, internal_baseline, final_prediction, tolerance=1e-8):
    """Describe an internal model decomposition, NOT a causal attribution to images."""
    y, base, final = _paired_arrays(y, internal_baseline, final_prediction)
    if y.ndim == 1: y, base, final = y[:, None], base[:, None], final[:, None]
    correction = final - base
    gain = (y-base)**2 - (y-final)**2
    return {"effective_correction": correction, "squared_error_gain": gain,
            "mean_abs_correction": np.abs(correction).mean(axis=0),
            "help_fraction": (gain > tolerance).mean(axis=0),
            "harm_fraction": (gain < -tolerance).mean(axis=0),
            "neutral_fraction": (np.abs(gain) <= tolerance).mean(axis=0)}


def paired_day_bootstrap(y, prediction, reference, day_ids, repetitions=2000, seed=0):
    """Paired cluster bootstrap over whole days; negative RMSE difference is better.

    For repeated training seeds, average squared losses at each timestamp first or
    analyse each seed separately. Do not treat seed copies of a day as new days.
    The CI is descriptive and depends on the adequacy of the day-block assumption.
    """
    y, p, ref = _paired_arrays(y, prediction, reference)
    if y.ndim != 1: raise ValueError("Call separately for each horizon and training seed.")
    days = np.asarray(day_ids)
    if days.shape != y.shape: raise ValueError("Day IDs and predictions must align.")
    unique = pd.unique(days)
    if len(unique) < 2: raise ValueError("At least two independent day blocks are needed.")
    blocks = [np.flatnonzero(days == day) for day in unique]
    rng = np.random.default_rng(seed)
    draws = np.empty(repetitions)
    for k in range(repetitions):
        idx = np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))])
        draws[k] = np.sqrt(np.mean((p[idx]-y[idx])**2)) - np.sqrt(np.mean((ref[idx]-y[idx])**2))
    return {"delta_rmse": float(np.sqrt(np.mean((p-y)**2))-np.sqrt(np.mean((ref-y)**2))),
            "ci95": np.quantile(draws, [0.025, 0.975]).tolist(), "n_days": len(unique)}


@dataclass(frozen=True)
class IntervalCalibration:
    adjustment: np.ndarray
    miscoverage: float
    n: int


def fit_interval_calibration(y, lower, upper, miscoverage=0.2, expansion_only=True):
    """Split-CQR-style finite-rank calibration; no time-series guarantee is asserted."""
    y, lo, hi = _paired_arrays(y, lower, upper)
    if y.ndim == 1: y, lo, hi = y[:, None], lo[:, None], hi[:, None]
    if (lo > hi).any(): raise ValueError("Quantile crossing in calibration input.")
    if not 0 < miscoverage < 1: raise ValueError("Miscoverage must be between 0 and 1.")
    n = len(y)
    rank = math.ceil((n+1)*(1-miscoverage))
    if rank > n or n < 2:
        raise ValueError("Calibration sample too small for a finite requested interval.")
    scores = np.maximum(lo-y, y-hi)
    q = np.sort(scores, axis=0)[rank-1]
    if expansion_only: q = np.maximum(q, 0.0)
    return IntervalCalibration(q, miscoverage, n)


def apply_interval_calibration(lower, upper, calibration):
    lo, hi = _paired_arrays(lower, upper)
    if (lo > hi).any(): raise ValueError("Crossing raw bounds.")
    return lo - calibration.adjustment, hi + calibration.adjustment


def interval_metrics(y, lower, upper, miscoverage=0.2):
    y, lo, hi = _paired_arrays(y, lower, upper)
    if (lo > hi).any(): raise ValueError("Crossing interval bounds.")
    width = hi-lo
    score = width + (2/miscoverage)*np.maximum(lo-y, 0) + (2/miscoverage)*np.maximum(y-hi, 0)
    return {"coverage": np.mean((y>=lo)&(y<=hi), axis=0),
            "mean_width": np.mean(width, axis=0), "interval_score": np.mean(score, axis=0)}


def endpoint_ramp_metrics(current, y, prediction, threshold):
    """Directional endpoint ramps. Does not estimate ramp onset timing within a window."""
    cur, y, pred = _paired_arrays(current, y, prediction)
    if threshold <= 0: raise ValueError("Ramp threshold must be positive.")
    actual, estimated = y-cur, pred-cur
    result = {}
    for direction, s in [("up", 1), ("down", -1)]:
        a, b = s*actual >= threshold, s*estimated >= threshold
        tp, fp, fn = int(np.sum(a&b)), int(np.sum(~a&b)), int(np.sum(a&~b))
        precision = tp/(tp+fp) if tp+fp else 0.0
        recall = tp/(tp+fn) if tp+fn else 0.0
        result[direction] = {"tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall,
            "f1": 2*precision*recall/(precision+recall) if precision+recall else 0.0}
    return result
