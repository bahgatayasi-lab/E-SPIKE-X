# -*- coding: utf-8 -*-
"""
E-SPIKE-X probabilistic forecasting experiments for 7-month ASI + GHI dataset.

Purpose
-------
This script extends the deterministic E-SPIKE-X pipeline to probabilistic
multi-horizon solar irradiance forecasting using quantile regression.

It uses the same data layout, months, preprocessing, chronological split,
models, and residual-gated philosophy as the deterministic journal script,
but replaces point-output heads with quantile-output heads.

Default quantiles: P10, P50, P90 = [0.1, 0.5, 0.9]
Default horizons: 10, 20, 30, 60 min

Main outputs
------------
For each variant/mode/seed:
- results_<variant>_<mode>_seedX.json
- predictions_<variant>_<mode>_seedX.csv

For each variant/mode across seeds:
- summary_<variant>_<mode>_3seeds.json

For each variant after any run:
- table_<variant>_probabilistic_summary.csv/.tex
- probabilistic_monthwise_summary_<variant>.csv
- probabilistic_weather_regime_summary_<variant>.csv
- probabilistic_gate_uncertainty_<variant>.csv
- reliability_summary_<variant>.csv

Recommended first run
---------------------
!pip -q install snntorch
!python /content/drive/MyDrive/E-SPIKE-X/code/espikex_probabilistic_7months_colab.py \
    --project_dir /content/drive/MyDrive/E-SPIKE-X \
    --variant v2 \
    --mode all_prob \
    --seeds 0 1 2 \
    --skip_extract \
    --batch_size 128

If memory/runtime is unstable, run modes separately:
--mode num_quantile
--mode direct_fusion_quantile
--mode fusion_quantile
--mode fusion_pretrained_quantile
"""

import os
import re
import json
import argparse
import zipfile
import datetime as dt
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

try:
    import snntorch as snn
    from snntorch import surrogate
except Exception as e:
    raise RuntimeError("snntorch is required. In Colab run: !pip -q install snntorch") from e


# -----------------------------------------------------------------------------
# Default month list: seven-month expanded dataset
# -----------------------------------------------------------------------------
DEFAULT_MONTHS = [
    (2025, 8),
    (2025, 9),
    (2025, 11),
    (2026, 1),
    (2026, 2),
    (2026, 4),
    (2026, 5),
]


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)
    return p


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def doy_to_date(year: int, doy: int):
    return (dt.datetime(year, 1, 1) + dt.timedelta(days=int(doy) - 1)).date()


def parse_mst(v):
    """Parse NREL MST column. Handles HHMM or minutes-after-midnight style."""
    if pd.isna(v):
        return None, None
    try:
        v_i = int(float(v))
    except Exception:
        return None, None
    if v_i < 2400:
        hh = v_i // 100
        mm = v_i % 100
    else:
        hh = v_i // 60
        mm = v_i % 60
    if hh > 23 or mm > 59:
        return None, None
    return hh, mm


def infer_month_from_name(path):
    """Infer YYYY-MM from names like GHI-08-2025.csv or ASI_meta_cloud-01-2026.csv."""
    name = os.path.basename(path)
    m = re.search(r"(\d{2})[-_](\d{4})", name)
    if m:
        month = int(m.group(1))
        year = int(m.group(2))
        if 1 <= month <= 12:
            return year, month
    m = re.search(r"(\d{4})[-_](\d{2})", name)
    if m:
        year = int(m.group(1))
        month = int(m.group(2))
        if 1 <= month <= 12:
            return year, month
    return None


def in_selected_months(ts, month_set):
    return (int(ts.year), int(ts.month)) in month_set


def find_ghi_column(columns):
    cols = list(columns)
    preferred = [
        "Global CMP22 (vent/cor) [W/m^2]",
        "Global CMP22 [W/m^2]",
        "Global Horizontal [W/m^2]",
        "GHI",
    ]
    for p in preferred:
        if p in cols:
            return p
    candidates = []
    for c in cols:
        cl = c.lower()
        if "ghi" in cl:
            candidates.append(c)
        elif "global" in cl and ("w/m" in cl or "wm" in cl or "cmp" in cl):
            candidates.append(c)
    if candidates:
        return candidates[0]
    raise ValueError(f"Could not infer GHI column from columns: {cols[:20]}")


def build_datetime_from_year_doy_mst(df, file_hint=""):
    required = ["Year", "DOY", "MST"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"Missing required column '{c}' in {file_hint}. Columns={list(df.columns)[:20]}")
    dts = []
    for y, doy, mst in zip(df["Year"], df["DOY"], df["MST"]):
        if pd.isna(y) or pd.isna(doy):
            dts.append(pd.NaT)
            continue
        date = doy_to_date(int(float(y)), int(float(doy)))
        hh, mm = parse_mst(mst)
        if hh is None:
            dts.append(pd.NaT)
        else:
            dts.append(dt.datetime(date.year, date.month, date.day, hh, mm))
    return pd.to_datetime(dts)


# -----------------------------------------------------------------------------
# Data loading and caching
# -----------------------------------------------------------------------------
def extract_asi_images(zip_dir, out_root, selected_months, camera_suffix="11", force=False):
    ensure_dir(out_root)
    zip_files = sorted(glob(os.path.join(zip_dir, "*.zip")))
    if not zip_files:
        raise RuntimeError(f"No ZIP files found in {zip_dir}")

    month_set = set(selected_months)
    pat = re.compile(rf"(\d{{14}})_{re.escape(str(camera_suffix))}\.jpg$", re.IGNORECASE)

    extracted = 0
    skipped = 0
    scanned = 0

    print(f"[extract] Scanning {len(zip_files)} zip files in {zip_dir}")
    for zf in zip_files:
        scanned += 1
        try:
            with zipfile.ZipFile(zf, "r") as z:
                for n in z.namelist():
                    fname = os.path.basename(n)
                    m = pat.match(fname)
                    if not m:
                        continue
                    try:
                        ts = dt.datetime.strptime(m.group(1), "%Y%m%d%H%M%S")
                    except Exception:
                        continue
                    if not in_selected_months(ts, month_set):
                        continue
                    day = ts.strftime("%Y%m%d")
                    outdir = os.path.join(out_root, day)
                    ensure_dir(outdir)
                    outpath = os.path.join(outdir, fname)
                    if os.path.exists(outpath) and not force:
                        skipped += 1
                        continue
                    with z.open(n) as src, open(outpath, "wb") as dst:
                        dst.write(src.read())
                    extracted += 1
        except zipfile.BadZipFile:
            print(f"[warning] Bad zip skipped: {zf}")

    print(f"[extract] extracted={extracted}, skipped_existing={skipped}, zip_scanned={scanned}")


def build_df_img(out_root, selected_months, camera_suffix="11"):
    month_set = set(selected_months)
    pat = re.compile(rf"(\d{{14}})_{re.escape(str(camera_suffix))}\.jpg$", re.IGNORECASE)
    rows = []
    for daydir in sorted(os.listdir(out_root)) if os.path.exists(out_root) else []:
        dpath = os.path.join(out_root, daydir)
        if not os.path.isdir(dpath):
            continue
        for f in sorted(os.listdir(dpath)):
            m = pat.match(f)
            if not m:
                continue
            ts = dt.datetime.strptime(m.group(1), "%Y%m%d%H%M%S")
            if in_selected_months(ts, month_set):
                rows.append({"dt": ts, "path": os.path.join(dpath, f)})
    if not rows:
        raise RuntimeError(f"No extracted ASI images found in {out_root} for months={selected_months}")
    df = pd.DataFrame(rows).sort_values("dt").reset_index(drop=True)
    print(f"[images] rows={len(df)}, range={df.dt.min()} -> {df.dt.max()}")
    print("[images] per month:\n", df.groupby([df.dt.dt.year, df.dt.dt.month]).size())
    return df


def load_all_ghi(csv_dir, selected_months):
    month_set = set(selected_months)
    files = sorted(glob(os.path.join(csv_dir, "GHI*.csv")) + glob(os.path.join(csv_dir, "*GHI*.csv")))
    files = list(dict.fromkeys(files))
    if not files:
        raise RuntimeError(f"No GHI CSV files found in {csv_dir}")

    dfs = []
    for f in files:
        inferred = infer_month_from_name(f)
        if inferred is not None and inferred not in month_set:
            continue
        try:
            df = pd.read_csv(f)
        except Exception as e:
            print(f"[warning] Could not read GHI file {f}: {e}")
            continue
        df["dt"] = build_datetime_from_year_doy_mst(df, f)
        df = df.dropna(subset=["dt"])
        df = df[df["dt"].apply(lambda x: in_selected_months(x, month_set))]
        if df.empty:
            continue
        ghi_col = find_ghi_column(df.columns)
        tmp = df[["dt", ghi_col]].rename(columns={ghi_col: "GHI"})
        tmp["GHI"] = pd.to_numeric(tmp["GHI"], errors="coerce")
        tmp = tmp.dropna(subset=["GHI"])
        dfs.append(tmp)
        print(f"[GHI] loaded {os.path.basename(f)} rows={len(tmp)} col='{ghi_col}'")
    if not dfs:
        raise RuntimeError("No usable GHI rows loaded.")
    out = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["dt"]).sort_values("dt").reset_index(drop=True)
    print(f"[GHI] total rows={len(out)}, range={out.dt.min()} -> {out.dt.max()}")
    return out


def load_all_asi_meta(csv_dir, selected_months):
    month_set = set(selected_months)
    files = sorted(glob(os.path.join(csv_dir, "ASI_meta_cloud*.csv")) + glob(os.path.join(csv_dir, "*ASI*meta*cloud*.csv")))
    files = list(dict.fromkeys(files))
    if not files:
        raise RuntimeError(f"No ASI_meta_cloud CSV files found in {csv_dir}")

    wanted = {
        "BRBG Total Cloud Cover [%]": "BRBG_cloud",
        "CDOC Total Cloud Cover [%]": "CDOC_cloud",
        "CDOC Thick Cloud Cover [%]": "CDOC_thick",
        "CDOC Thin Cloud Cover [%]": "CDOC_thin",
    }
    dfs = []
    for f in files:
        inferred = infer_month_from_name(f)
        if inferred is not None and inferred not in month_set:
            continue
        try:
            df = pd.read_csv(f)
        except Exception as e:
            print(f"[warning] Could not read meta file {f}: {e}")
            continue
        df["dt"] = build_datetime_from_year_doy_mst(df, f)
        df = df.dropna(subset=["dt"])
        df = df[df["dt"].apply(lambda x: in_selected_months(x, month_set))]
        if df.empty:
            continue
        tmp = pd.DataFrame({"dt": df["dt"]})
        for src, dst in wanted.items():
            if src in df.columns:
                tmp[dst] = pd.to_numeric(df[src], errors="coerce")
            else:
                tmp[dst] = np.nan
        dfs.append(tmp)
        print(f"[META] loaded {os.path.basename(f)} rows={len(tmp)}")
    if not dfs:
        raise RuntimeError("No usable ASI meta rows loaded.")
    out = pd.concat(dfs, ignore_index=True).drop_duplicates(subset=["dt"]).sort_values("dt").reset_index(drop=True)
    missing_frac = out[["BRBG_cloud", "CDOC_cloud", "CDOC_thick", "CDOC_thin"]].isna().mean()
    if missing_frac.max() > 0:
        print("[META] missing fractions before fill:\n", missing_frac)
        for c in ["BRBG_cloud", "CDOC_cloud", "CDOC_thick", "CDOC_thin"]:
            out[c] = out[c].interpolate(limit_direction="both")
            out[c] = out[c].fillna(out[c].median())
            out[c] = out[c].fillna(0.0)
    print(f"[META] total rows={len(out)}, range={out.dt.min()} -> {out.dt.max()}")
    return out


def merge_sources(df_img, df_ghi, df_meta, tolerance_min=5, daylight_thresh=10.0):
    df = pd.merge_asof(
        df_img.sort_values("dt"),
        df_ghi.sort_values("dt"),
        on="dt",
        direction="nearest",
        tolerance=pd.Timedelta(minutes=tolerance_min),
    )
    df = pd.merge_asof(
        df.sort_values("dt"),
        df_meta.sort_values("dt"),
        on="dt",
        direction="nearest",
        tolerance=pd.Timedelta(minutes=tolerance_min),
    )
    before = len(df)
    df = df.dropna(subset=["GHI", "BRBG_cloud", "CDOC_cloud", "CDOC_thick", "CDOC_thin"]).reset_index(drop=True)
    after_match = len(df)
    df = df[df["GHI"] > daylight_thresh].reset_index(drop=True)
    after_day = len(df)
    print(f"[merge] before={before}, after_match={after_match}, after_daylight={after_day}")
    print("[merge] daylight per month:\n", df.groupby([df.dt.dt.year, df.dt.dt.month]).size())
    return df


def load_img_gray(path, img_size):
    im = Image.open(path).convert("L").resize((img_size, img_size), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


def dvs_events(prev, curr, theta):
    diff = curr - prev
    e_pos = (diff > theta).astype(np.float32)
    e_neg = (diff < -theta).astype(np.float32)
    return np.stack([e_pos, e_neg], axis=0)


def build_events(df_merge, img_size=64, theta=0.08, max_pair_gap_min=20):
    paths = df_merge["path"].tolist()
    dts = pd.to_datetime(df_merge["dt"]).tolist()
    frames = [load_img_gray(p, img_size) for p in paths]
    events = []
    pair_valid = []
    for i in range(1, len(frames)):
        gap = (dts[i] - dts[i - 1]).total_seconds() / 60.0
        if gap <= max_pair_gap_min:
            events.append(dvs_events(frames[i - 1], frames[i], theta=theta))
            pair_valid.append(True)
        else:
            events.append(np.zeros((2, img_size, img_size), dtype=np.float32))
            pair_valid.append(False)
    events = np.stack(events, axis=0)
    pair_valid = np.asarray(pair_valid, dtype=bool)
    print(f"[events] tensor={events.shape}, valid_pairs={pair_valid.sum()}/{len(pair_valid)}")
    return events, pair_valid


def make_supervised(df_merge, events, pair_valid, window, ghi_lags, h_steps, ghi_scale=1200.0, max_sample_gap_min=20):
    y_full = df_merge["GHI"].to_numpy(dtype=np.float32)
    X_cloud = df_merge[["BRBG_cloud", "CDOC_cloud", "CDOC_thick", "CDOC_thin"]].to_numpy(dtype=np.float32)
    dts = pd.to_datetime(df_merge["dt"]).tolist()

    max_step = max(h_steps)
    max_lag = max(ghi_lags)
    t_start = max(window, max_lag)
    t_end = len(df_merge) - 1 - max_step
    if t_end < t_start:
        raise RuntimeError("Not enough samples after filtering.")

    X_img_seq, X_num, Y, R, sample_dt = [], [], [], [], []
    skipped_gap = 0

    for t in range(t_start, t_end + 1):
        if not pair_valid[t - window:t].all():
            skipped_gap += 1
            continue
        ok = True
        for j in range(t - max_lag + 1, t + max_step + 1):
            if j <= 0:
                continue
            gap = (dts[j] - dts[j - 1]).total_seconds() / 60.0
            if gap > max_sample_gap_min:
                ok = False
                break
        if not ok:
            skipped_gap += 1
            continue

        seq = events[t - window:t]
        clouds = np.clip(X_cloud[t] / 100.0, 0.0, 1.0).astype(np.float32)
        lags = np.array([y_full[t - lag] / ghi_scale for lag in ghi_lags], dtype=np.float32)
        xnum = np.concatenate([clouds, lags], axis=0)
        targets = [y_full[t + s] for s in h_steps]
        ramp = abs(y_full[t] - y_full[t - 1])

        X_img_seq.append(seq)
        X_num.append(xnum)
        Y.append(targets)
        R.append(ramp)
        sample_dt.append(dts[t])

    X_img_seq = np.asarray(X_img_seq, dtype=np.float32)
    X_num = np.asarray(X_num, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    R = np.asarray(R, dtype=np.float32)
    sample_dt = pd.to_datetime(sample_dt)

    print(f"[supervised] X_img={X_img_seq.shape}, X_num={X_num.shape}, Y={Y.shape}, skipped_gap={skipped_gap}")
    if len(sample_dt):
        print("[supervised] samples per month:\n", pd.Series(1, index=sample_dt).groupby([sample_dt.year, sample_dt.month]).sum())
    return X_img_seq, X_num, Y, R, sample_dt


class MultiHorizonDataset(Dataset):
    def __init__(self, X_img_seq, X_num, Y_z, R):
        self.X_img = torch.from_numpy(X_img_seq).float()
        self.X_num = torch.from_numpy(X_num).float()
        self.Y = torch.from_numpy(Y_z).float()
        self.R = torch.from_numpy(R).float()
    def __len__(self):
        return self.Y.shape[0]
    def __getitem__(self, idx):
        return self.X_img[idx], self.X_num[idx], self.Y[idx], self.R[idx]


def chronological_split(N, train_frac=0.70, val_frac=0.15):
    n_train = int(train_frac * N)
    n_val = int(val_frac * N)
    n_test = N - n_train - n_val
    if n_train <= 0 or n_val <= 0 or n_test <= 0:
        raise RuntimeError(f"Bad split sizes: train={n_train}, val={n_val}, test={n_test}")
    train_idx = np.arange(0, n_train)
    val_idx = np.arange(n_train, n_train + n_val)
    test_idx = np.arange(n_train + n_val, N)
    return train_idx, val_idx, test_idx


# -----------------------------------------------------------------------------
# Quantile helpers
# -----------------------------------------------------------------------------
def enforce_quantile_order(yq):
    """Sort along quantile dimension to reduce quantile crossing.

    yq shape: (B, H, Q)
    """
    yq_sorted, _ = torch.sort(yq, dim=-1)
    return yq_sorted


def pinball_loss_per_sample(pred_q, y, quantiles):
    """Pinball loss per sample.

    pred_q: (B,H,Q), y: (B,H), quantiles: tensor (Q,)
    returns: (B,)
    """
    q = quantiles.view(1, 1, -1).to(pred_q.device)
    e = y.unsqueeze(-1) - pred_q
    loss = torch.maximum(q * e, (q - 1.0) * e)
    return loss.mean(dim=(1, 2))


def ramp_weights(r_batch, r_mu, r_std, ramp_k=1.5):
    z = (r_batch - r_mu) / (r_std + 1e-6)
    z = torch.clamp(z, -2.0, 4.0)
    return 1.0 + ramp_k * torch.sigmoid(z)


def de_standardize_quantiles(pred_q_z, y_mean, y_std):
    """pred_q_z shape (N,H,Q); y_mean/y_std shape (1,H)."""
    return pred_q_z * y_std[:, :, None] + y_mean[:, :, None]


def de_standardize_y(y_z, y_mean, y_std):
    return y_z * y_std + y_mean


def rmse_np(pred, true):
    return np.sqrt(np.mean((pred - true) ** 2, axis=0))


def mae_np(pred, true):
    return np.mean(np.abs(pred - true), axis=0)


def pinball_np(pred_q, true, quantiles):
    # pred_q: (N,H,Q), true: (N,H)
    q = np.asarray(quantiles, dtype=float).reshape(1, 1, -1)
    e = true[:, :, None] - pred_q
    loss = np.maximum(q * e, (q - 1.0) * e)
    return loss.mean(axis=(0, 2))  # per horizon


def coverage_np(lower, upper, true):
    return np.mean((true >= lower) & (true <= upper), axis=0)


def pinaw_np(lower, upper, true):
    width = upper - lower
    y_range = np.max(true, axis=0) - np.min(true, axis=0)
    y_range = np.maximum(y_range, 1e-6)
    return np.mean(width, axis=0) / y_range


def mpiw_np(lower, upper):
    return np.mean(upper - lower, axis=0)


def reliability_np(pred_q, true, quantiles):
    rows = []
    for qi, q in enumerate(quantiles):
        obs = np.mean(true <= pred_q[:, :, qi], axis=0)
        for h_idx, val in enumerate(obs):
            rows.append({"quantile": float(q), "horizon_index": int(h_idx), "observed_coverage": float(val)})
    return rows


# -----------------------------------------------------------------------------
# Model definitions: quantile-output versions
# -----------------------------------------------------------------------------
class SpikingBackbone(nn.Module):
    def __init__(self, d=128, beta=0.95, img_size=64):
        super().__init__()
        spike_grad = surrogate.fast_sigmoid()
        self.img_size = img_size
        self.d = d
        self.conv1 = nn.Conv2d(2, 16, 3, padding=1)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.pool2 = nn.MaxPool2d(2)
        flat = 32 * (img_size // 4) * (img_size // 4)
        self.fc = nn.Linear(flat, d)
        self.lif3 = snn.Leaky(beta=beta, spike_grad=spike_grad)

    def init_mem(self, B, H, W, device):
        mem1 = torch.zeros((B, 16, H, W), device=device)
        mem2 = torch.zeros((B, 32, H // 2, W // 2), device=device)
        mem3 = torch.zeros((B, self.d), device=device)
        return (mem1, mem2, mem3)

    def forward(self, x, mem):
        mem1, mem2, mem3 = mem
        cur1 = self.conv1(x)
        spk1, mem1 = self.lif1(cur1, mem1)
        spk1 = self.pool1(spk1)
        cur2 = self.conv2(spk1)
        spk2, mem2 = self.lif2(cur2, mem2)
        spk2 = self.pool2(spk2)
        cur3 = self.fc(spk2.flatten(1))
        spk3, mem3 = self.lif3(cur3, mem3)
        return spk3, (mem1, mem2, mem3)


class ImgTemporalEncoder(nn.Module):
    def __init__(self, d=128, gru_h=128, beta=0.95, img_size=64):
        super().__init__()
        self.backbone = SpikingBackbone(d=d, beta=beta, img_size=img_size)
        self.gru = nn.GRU(input_size=d, hidden_size=gru_h, batch_first=True)
        self.proj = nn.Linear(gru_h, d)

    def forward(self, x_img_seq, T=4):
        B, Wseq, _, H, Wd = x_img_seq.shape
        mem = self.backbone.init_mem(B, H=H, W=Wd, device=x_img_seq.device)
        feats = []
        for t in range(Wseq):
            x_t = x_img_seq[:, t]
            acc = 0.0
            for _ in range(T):
                f, mem = self.backbone(x_t, mem)
                acc = acc + f
            feats.append(acc / T)
        Fseq = torch.stack(feats, dim=1)
        out, _ = self.gru(Fseq)
        return self.proj(out[:, -1])


class QuantileNumForecaster(nn.Module):
    def __init__(self, in_dim, d=128, n_horizons=4, n_quantiles=3):
        super().__init__()
        self.n_horizons = n_horizons
        self.n_quantiles = n_quantiles
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d, d),
            nn.ReLU(),
        )
        self.head = nn.Linear(d, n_horizons * n_quantiles)

    def forward(self, x):
        feat = self.net(x)
        yq = self.head(feat).view(-1, self.n_horizons, self.n_quantiles)
        yq = enforce_quantile_order(yq)
        return yq, feat


class QuantileImgOnlyModel(nn.Module):
    def __init__(self, n_horizons=4, n_quantiles=3, d=128, gru_h=128, beta=0.95, img_size=64):
        super().__init__()
        self.n_horizons = n_horizons
        self.n_quantiles = n_quantiles
        self.img = ImgTemporalEncoder(d=d, gru_h=gru_h, beta=beta, img_size=img_size)
        self.head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 128),
            nn.ReLU(),
            nn.Linear(128, n_horizons * n_quantiles),
        )

    def forward(self, x_img_seq, T=4):
        feat = self.img(x_img_seq, T=T)
        yq = self.head(feat).view(-1, self.n_horizons, self.n_quantiles)
        return enforce_quantile_order(yq)


class QuantileDirectFusionModel(nn.Module):
    def __init__(self, num_dim, n_horizons=4, n_quantiles=3, d=128, gru_h=128, beta=0.95, img_size=64):
        super().__init__()
        self.n_horizons = n_horizons
        self.n_quantiles = n_quantiles
        self.num = QuantileNumForecaster(in_dim=num_dim, d=d, n_horizons=n_horizons, n_quantiles=n_quantiles)
        self.img = ImgTemporalEncoder(d=d, gru_h=gru_h, beta=beta, img_size=img_size)
        self.head = nn.Sequential(
            nn.LayerNorm(2 * d),
            nn.Linear(2 * d, 128),
            nn.ReLU(),
            nn.Linear(128, n_horizons * n_quantiles),
        )

    def forward(self, x_img_seq, x_num, T=4):
        yq_num, num_feat = self.num(x_num)
        img_feat = self.img(x_img_seq, T=T)
        yq = self.head(torch.cat([img_feat, num_feat], dim=1)).view(-1, self.n_horizons, self.n_quantiles)
        return enforce_quantile_order(yq), yq_num


class QuantileResidualImageCorrector(nn.Module):
    def __init__(self, d=128, n_horizons=4, n_quantiles=3, motion_aware=False,
                 alpha_init_bias=-2.0, img_size=64, beta=0.95, gru_h=128):
        super().__init__()
        self.motion_aware = motion_aware
        self.n_horizons = n_horizons
        self.n_quantiles = n_quantiles
        self.img_enc = ImgTemporalEncoder(d=d, gru_h=gru_h, beta=beta, img_size=img_size)
        self.delta_head = nn.Sequential(
            nn.LayerNorm(2 * d),
            nn.Linear(2 * d, 128),
            nn.ReLU(),
            nn.Linear(128, n_horizons * n_quantiles),
        )
        alpha_in_dim = 2 * d + (2 if motion_aware else 0)
        self.alpha_net = nn.Sequential(
            nn.Linear(alpha_in_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.alpha_bias = nn.Parameter(torch.tensor(alpha_init_bias, dtype=torch.float32))

    @staticmethod
    def event_rate(x_img_seq):
        return x_img_seq.mean(dim=(1, 2, 3, 4))

    @staticmethod
    def ramp_proxy(r_batch, r_mu, r_std):
        z = (r_batch - r_mu) / (r_std + 1e-6)
        return torch.clamp(z, -2.0, 4.0)

    def forward(self, x_img_seq, num_feat, r_batch, r_mu, r_std, T=4):
        img_feat = self.img_enc(x_img_seq, T=T)
        fused_feat = torch.cat([img_feat, num_feat], dim=1)
        delta = self.delta_head(fused_feat).view(-1, self.n_horizons, self.n_quantiles)
        alpha_in = fused_feat
        if self.motion_aware:
            er = self.event_rate(x_img_seq)
            rp = self.ramp_proxy(r_batch, r_mu, r_std)
            alpha_in = torch.cat([fused_feat, er.unsqueeze(1), rp.unsqueeze(1)], dim=1)
        alpha_logits = self.alpha_net(alpha_in).squeeze(1) + self.alpha_bias
        alpha = torch.sigmoid(alpha_logits)
        return delta, alpha, img_feat


class QuantileResidualModel(nn.Module):
    def __init__(self, num_dim, n_horizons=4, n_quantiles=3, d=128, gru_h=128, beta=0.95,
                 img_size=64, motion_aware=False, alpha_init_bias=-2.0):
        super().__init__()
        self.num = QuantileNumForecaster(in_dim=num_dim, d=d, n_horizons=n_horizons, n_quantiles=n_quantiles)
        self.res = QuantileResidualImageCorrector(
            d=d, n_horizons=n_horizons, n_quantiles=n_quantiles,
            motion_aware=motion_aware, alpha_init_bias=alpha_init_bias,
            img_size=img_size, beta=beta, gru_h=gru_h,
        )

    def forward(self, x_img_seq, x_num, r_batch, r_mu, r_std, T=4):
        yq_num, num_feat = self.num(x_num)
        delta, alpha, img_feat = self.res(x_img_seq, num_feat, r_batch, r_mu, r_std, T=T)
        yq = yq_num + alpha.view(-1, 1, 1) * delta
        yq = enforce_quantile_order(yq)
        return yq, yq_num, alpha, img_feat, num_feat


# -----------------------------------------------------------------------------
# Training/evaluation
# -----------------------------------------------------------------------------
def build_loaders_from_arrays(X_img, X_num, Y, R, train_idx, val_idx, test_idx, batch_size, device):
    y_mean = Y[train_idx].mean(axis=0, keepdims=True)
    y_std = Y[train_idx].std(axis=0, keepdims=True) + 1e-6
    Y_z = (Y - y_mean) / y_std
    r_mu = float(np.mean(R[train_idx]))
    r_std = float(np.std(R[train_idx]) + 1e-6)
    ramp_thr_test = float(np.quantile(R[test_idx], 0.75))

    train_loader = DataLoader(
        MultiHorizonDataset(X_img[train_idx], X_num[train_idx], Y_z[train_idx], R[train_idx]),
        batch_size=batch_size, shuffle=True, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        MultiHorizonDataset(X_img[val_idx], X_num[val_idx], Y_z[val_idx], R[val_idx]),
        batch_size=batch_size, shuffle=False, pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        MultiHorizonDataset(X_img[test_idx], X_num[test_idx], Y_z[test_idx], R[test_idx]),
        batch_size=batch_size, shuffle=False, pin_memory=(device.type == "cuda"),
    )
    return train_loader, val_loader, test_loader, y_mean, y_std, r_mu, r_std, ramp_thr_test


def train_numeric_quantile_branch(num_model, train_loader, val_loader, r_mu, r_std, args, device, q_tensor):
    opt = torch.optim.AdamW(num_model.parameters(), lr=args.pretrain_lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=args.sched_factor, patience=args.sched_patience)
    best_val = float("inf")
    best_state = None
    bad = 0

    for ep in range(1, args.pretrain_epochs + 1):
        num_model.train()
        for _, xnum, yb, r in train_loader:
            xnum = xnum.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            r = r.to(device, non_blocking=True)
            yq, _ = num_model(xnum)
            l = pinball_loss_per_sample(yq, yb, q_tensor)
            if args.use_ramp_weighting:
                l = l * ramp_weights(r, r_mu, r_std, args.ramp_k)
            loss = l.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        num_model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for _, xnum, yb, r in val_loader:
                xnum = xnum.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                r = r.to(device, non_blocking=True)
                yq, _ = num_model(xnum)
                l = pinball_loss_per_sample(yq, yb, q_tensor)
                if args.use_ramp_weighting:
                    l = l * ramp_weights(r, r_mu, r_std, args.ramp_k)
                val_loss += float(l.mean().item()) * xnum.size(0)
        val_loss /= len(val_loader.dataset)
        scheduler.step(val_loss)
        if ep == 1 or ep % 10 == 0:
            print(f"[pretrain-num-quantile] epoch={ep:03d} val={val_loss:.4f} lr={opt.param_groups[0]['lr']:.2e}")
        if val_loss < best_val - args.min_delta:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in num_model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= args.pretrain_patience:
                print(f"[pretrain-num-quantile] early stop epoch={ep}, best_val={best_val:.4f}")
                break
    if best_state is not None:
        num_model.load_state_dict(best_state)
    return float(best_val)


def forward_by_mode(model, mode, ximg, xnum, r, r_mu, r_std, args):
    residual_like = mode in ["fusion_quantile", "fusion_pretrained_quantile"]
    if residual_like:
        yq, yq_num, alpha, _, _ = model(ximg, xnum, r, r_mu, r_std, T=args.t_steps)
        return yq, yq_num, alpha
    if mode == "num_quantile":
        yq, _ = model(xnum)
        return yq, None, None
    if mode == "img_quantile":
        yq = model(ximg, T=args.t_steps)
        return yq, None, None
    if mode == "direct_fusion_quantile":
        yq, yq_num = model(ximg, xnum, T=args.t_steps)
        return yq, yq_num, None
    raise ValueError(mode)


def collect_quantile_outputs(model, mode, loader, y_mean, y_std, r_mu, r_std, args, device):
    model.eval()
    preds_q, preds_q_num, trues, ramps, alphas = [], [], [], [], []
    with torch.no_grad():
        for ximg, xnum, yb, r in loader:
            ximg = ximg.to(device, non_blocking=True)
            xnum = xnum.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            r = r.to(device, non_blocking=True)
            yq, yq_num, alpha = forward_by_mode(model, mode, ximg, xnum, r, r_mu, r_std, args)
            preds_q.append(yq.cpu())
            trues.append(yb.cpu())
            ramps.append(r.cpu())
            if yq_num is not None:
                preds_q_num.append(yq_num.cpu())
            if alpha is not None:
                alphas.append(alpha.cpu())

    pred_q_z = torch.cat(preds_q, dim=0).numpy()
    true_z = torch.cat(trues, dim=0).numpy()
    ramps_np = torch.cat(ramps, dim=0).numpy()
    pred_q = de_standardize_quantiles(pred_q_z, y_mean, y_std)
    true = de_standardize_y(true_z, y_mean, y_std)

    pred_q_num = None
    if preds_q_num:
        pred_q_num_z = torch.cat(preds_q_num, dim=0).numpy()
        pred_q_num = de_standardize_quantiles(pred_q_num_z, y_mean, y_std)

    alpha_np = None
    if alphas:
        alpha_np = torch.cat(alphas, dim=0).numpy()

    return pred_q, pred_q_num, true, ramps_np, alpha_np


def compute_probabilistic_metrics(pred_q, true, quantiles, ramp=None, ramp_thr=None):
    quantiles = list(quantiles)
    q50_idx = int(np.argmin(np.abs(np.asarray(quantiles) - 0.5)))
    q10_idx = int(np.argmin(np.abs(np.asarray(quantiles) - 0.1)))
    q90_idx = int(np.argmin(np.abs(np.asarray(quantiles) - 0.9)))

    p50 = pred_q[:, :, q50_idx]
    lower = pred_q[:, :, q10_idx]
    upper = pred_q[:, :, q90_idx]

    out = {
        "rmse_p50": rmse_np(p50, true).tolist(),
        "mae_p50": mae_np(p50, true).tolist(),
        "pinball": pinball_np(pred_q, true, quantiles).tolist(),
        "picp_80": coverage_np(lower, upper, true).tolist(),
        "pinaw_80": pinaw_np(lower, upper, true).tolist(),
        "mpiw_80": mpiw_np(lower, upper).tolist(),
    }

    if ramp is not None and ramp_thr is not None:
        idx = np.where(ramp >= ramp_thr)[0]
        out["ramp_thr"] = float(ramp_thr)
        out["ramp_subset_n"] = int(len(idx))
        if len(idx) > 0:
            out["rmse_p50_ramp"] = rmse_np(p50[idx], true[idx]).tolist()
            out["mae_p50_ramp"] = mae_np(p50[idx], true[idx]).tolist()
            out["pinball_ramp"] = pinball_np(pred_q[idx], true[idx], quantiles).tolist()
            out["picp_80_ramp"] = coverage_np(lower[idx], upper[idx], true[idx]).tolist()
            out["pinaw_80_ramp"] = pinaw_np(lower[idx], upper[idx], true[idx]).tolist()
            out["mpiw_80_ramp"] = mpiw_np(lower[idx], upper[idx]).tolist()
    return out


def collect_predictions_dataframe(model, mode, loader, y_mean, y_std, r_mu, r_std, args, device,
                                  sample_dt_test, X_img_test, X_num_test, R_test, quantiles):
    pred_q, pred_q_num, true, ramps_np, alpha_np = collect_quantile_outputs(
        model, mode, loader, y_mean, y_std, r_mu, r_std, args, device
    )

    dt_series = pd.to_datetime(sample_dt_test)
    df = pd.DataFrame({
        "dt": dt_series.astype(str),
        "year": dt_series.year,
        "month": dt_series.month,
        "year_month": [f"{y:04d}-{m:02d}" for y, m in zip(dt_series.year, dt_series.month)],
        "ramp": R_test.astype(float),
        "BRBG_cloud": X_num_test[:, 0].astype(float) * 100.0,
        "CDOC_cloud": X_num_test[:, 1].astype(float) * 100.0,
        "CDOC_thick": X_num_test[:, 2].astype(float) * 100.0,
        "CDOC_thin": X_num_test[:, 3].astype(float) * 100.0,
        "event_rate": X_img_test.mean(axis=(1, 2, 3, 4)).astype(float),
    })
    if alpha_np is not None:
        df["alpha"] = alpha_np.astype(float)

    q_map = {float(q): idx for idx, q in enumerate(quantiles)}
    q10_idx = q_map.get(0.1, int(np.argmin(np.abs(np.asarray(quantiles) - 0.1))))
    q50_idx = q_map.get(0.5, int(np.argmin(np.abs(np.asarray(quantiles) - 0.5))))
    q90_idx = q_map.get(0.9, int(np.argmin(np.abs(np.asarray(quantiles) - 0.9))))

    for j, h in enumerate(args.horizons_min):
        df[f"y_true_{h}m"] = true[:, j]
        for qi, q in enumerate(quantiles):
            qlabel = f"p{int(round(q * 100)):02d}"
            df[f"y_{qlabel}_{h}m"] = pred_q[:, j, qi]
            if pred_q_num is not None:
                df[f"y_num_{qlabel}_{h}m"] = pred_q_num[:, j, qi]
        df[f"y_pred_p50_{h}m"] = pred_q[:, j, q50_idx]
        df[f"error_p50_{h}m"] = pred_q[:, j, q50_idx] - true[:, j]
        df[f"abs_error_p50_{h}m"] = np.abs(pred_q[:, j, q50_idx] - true[:, j])
        df[f"interval_width_80_{h}m"] = pred_q[:, j, q90_idx] - pred_q[:, j, q10_idx]
        df[f"covered_80_{h}m"] = ((true[:, j] >= pred_q[:, j, q10_idx]) & (true[:, j] <= pred_q[:, j, q90_idx])).astype(int)

    return df


def add_weather_regime(df):
    out = df.copy()
    ramp_thr = out["ramp"].quantile(0.75)
    regime = np.where(out["ramp"] >= ramp_thr, "high_ramp",
              np.where(out["CDOC_cloud"] < 20, "clear",
              np.where(out["CDOC_cloud"] < 70, "partly_cloudy", "overcast")))
    out["weather_regime"] = regime
    out["ramp_q75_threshold_in_file"] = float(ramp_thr)
    return out


def train_one_seed(mode, seed, X_img, X_num, Y, R, sample_dt, train_idx, val_idx, test_idx,
                   args, variant_cfg, out_dir, device):
    set_seed(seed)
    q_tensor = torch.tensor(args.quantiles, dtype=torch.float32, device=device)
    train_loader, val_loader, test_loader, y_mean, y_std, r_mu, r_std, ramp_thr_test = build_loaders_from_arrays(
        X_img, X_num, Y, R, train_idx, val_idx, test_idx, args.batch_size, device
    )
    num_dim = X_num.shape[1]
    n_h = len(args.h_steps)
    n_q = len(args.quantiles)

    residual_like = mode in ["fusion_quantile", "fusion_pretrained_quantile"]

    if residual_like:
        model = QuantileResidualModel(
            num_dim=num_dim, n_horizons=n_h, n_quantiles=n_q,
            d=args.d_feat, gru_h=args.gru_h, beta=args.beta, img_size=args.img_size,
            motion_aware=variant_cfg["motion_aware"], alpha_init_bias=variant_cfg["alpha_init_bias"],
        ).to(device)
        pretrain_val = None
        if mode == "fusion_pretrained_quantile":
            print(f"[{args.variant}:{mode}:seed={seed}] Pretraining quantile numeric branch...")
            pretrain_val = train_numeric_quantile_branch(model.num, train_loader, val_loader, r_mu, r_std, args, device, q_tensor)
            if args.freeze_pretrained_num:
                for p in model.num.parameters():
                    p.requires_grad = False
                print(f"[{args.variant}:{mode}:seed={seed}] Numeric branch frozen after quantile pretraining.")
    elif mode == "num_quantile":
        model = QuantileNumForecaster(num_dim, d=args.d_feat, n_horizons=n_h, n_quantiles=n_q).to(device)
        pretrain_val = None
    elif mode == "img_quantile":
        model = QuantileImgOnlyModel(n_horizons=n_h, n_quantiles=n_q, d=args.d_feat, gru_h=args.gru_h,
                                     beta=args.beta, img_size=args.img_size).to(device)
        pretrain_val = None
    elif mode == "direct_fusion_quantile":
        model = QuantileDirectFusionModel(num_dim, n_horizons=n_h, n_quantiles=n_q, d=args.d_feat,
                                          gru_h=args.gru_h, beta=args.beta, img_size=args.img_size).to(device)
        pretrain_val = None
    else:
        raise ValueError(mode)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=args.sched_factor, patience=args.sched_patience)

    best_val = float("inf")
    best_state = None
    bad = 0

    for ep in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for ximg, xnum, yb, r in train_loader:
            ximg = ximg.to(device, non_blocking=True)
            xnum = xnum.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            r = r.to(device, non_blocking=True)

            yq, yq_num, alpha = forward_by_mode(model, mode, ximg, xnum, r, r_mu, r_std, args)
            l_pred = pinball_loss_per_sample(yq, yb, q_tensor)
            if args.use_ramp_weighting:
                w = ramp_weights(r, r_mu, r_std, args.ramp_k)
                l_pred = l_pred * w
            loss = l_pred.mean()

            if yq_num is not None and args.w_num_aux > 0 and not (mode == "fusion_pretrained_quantile" and args.freeze_pretrained_num):
                l_num = pinball_loss_per_sample(yq_num, yb, q_tensor)
                if args.use_ramp_weighting:
                    l_num = l_num * ramp_weights(r, r_mu, r_std, args.ramp_k)
                loss = loss + args.w_num_aux * l_num.mean()

            if alpha is not None:
                loss = loss + args.lambda_alpha_l1 * alpha.mean()

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += float(l_pred.mean().item()) * ximg.size(0)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for ximg, xnum, yb, r in val_loader:
                ximg = ximg.to(device, non_blocking=True)
                xnum = xnum.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                r = r.to(device, non_blocking=True)
                yq, _, _ = forward_by_mode(model, mode, ximg, xnum, r, r_mu, r_std, args)
                l = pinball_loss_per_sample(yq, yb, q_tensor)
                if args.use_ramp_weighting:
                    l = l * ramp_weights(r, r_mu, r_std, args.ramp_k)
                val_loss += float(l.mean().item()) * ximg.size(0)
        val_loss /= len(val_loader.dataset)
        scheduler.step(val_loss)

        if ep == 1 or ep % 10 == 0:
            print(f"[{args.variant}:{mode}:seed={seed}] epoch={ep:03d} train_pinball_z={running/len(train_loader.dataset):.4f} val_pinball_z={val_loss:.4f} lr={opt.param_groups[0]['lr']:.2e}")

        if val_loss < best_val - args.min_delta:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if args.early_stop and bad >= args.patience:
                print(f"[{args.variant}:{mode}:seed={seed}] early stop epoch={ep}, best_val={best_val:.4f}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    pred_q, pred_q_num, true, ramps_np, alpha_np = collect_quantile_outputs(
        model, mode, test_loader, y_mean, y_std, r_mu, r_std, args, device
    )
    test_metrics = compute_probabilistic_metrics(pred_q, true, args.quantiles, ramp=ramps_np, ramp_thr=ramp_thr_test)
    if pred_q_num is not None:
        test_metrics_num = compute_probabilistic_metrics(pred_q_num, true, args.quantiles, ramp=ramps_np, ramp_thr=ramp_thr_test)
        for k, v in test_metrics_num.items():
            test_metrics[f"num_{k}"] = v
    if alpha_np is not None:
        test_metrics["alpha_mean"] = float(alpha_np.mean())
        test_metrics["alpha_std"] = float(alpha_np.std())
        test_metrics["alpha_median"] = float(np.median(alpha_np))

    pred_df = collect_predictions_dataframe(
        model, mode, test_loader, y_mean, y_std, r_mu, r_std, args, device,
        sample_dt[test_idx], X_img[test_idx], X_num[test_idx], R[test_idx], args.quantiles
    )
    pred_df = add_weather_regime(pred_df)
    pred_path = os.path.join(out_dir, f"predictions_{args.variant}_{mode}_seed{seed}.csv")
    pred_df.to_csv(pred_path, index=False)
    print(f"[predictions] {pred_path}")

    # Reliability table for this seed.
    reliability_rows = reliability_np(pred_q, true, args.quantiles)
    for rr in reliability_rows:
        rr["variant"] = args.variant
        rr["mode"] = mode
        rr["seed"] = seed
        rr["horizon_min"] = args.horizons_min[rr.pop("horizon_index")]
    rel_path = os.path.join(out_dir, f"reliability_{args.variant}_{mode}_seed{seed}.csv")
    pd.DataFrame(reliability_rows).to_csv(rel_path, index=False)

    result = {
        "variant": args.variant,
        "mode": mode,
        "seed": seed,
        "window": variant_cfg["window"],
        "ghi_lags": variant_cfg["ghi_lags"],
        "horizons_min": args.horizons_min,
        "h_steps": args.h_steps,
        "quantiles": args.quantiles,
        "selected_months": args.months,
        "split": {"train_n": int(len(train_idx)), "val_n": int(len(val_idx)), "test_n": int(len(test_idx))},
        "best_val_pinball_z": float(best_val),
        "pretrain_num_best_val_pinball_z": pretrain_val,
        "prediction_csv": pred_path,
        "reliability_csv": rel_path,
        "test_metrics": test_metrics,
    }
    out_path = os.path.join(out_dir, f"results_{args.variant}_{mode}_seed{seed}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(f"[saved] {out_path}")
    return result


def summarize_mode(results, args, mode, out_dir):
    summary = {
        "variant": args.variant,
        "mode": mode,
        "seeds": [r["seed"] for r in results],
        "horizons_min": args.horizons_min,
        "quantiles": args.quantiles,
        "selected_months": args.months,
        "split": results[0]["split"] if results else {},
        "prediction_csvs": [r.get("prediction_csv") for r in results],
        "reliability_csvs": [r.get("reliability_csv") for r in results],
    }
    metrics = [
        "rmse_p50", "mae_p50", "pinball", "picp_80", "pinaw_80", "mpiw_80",
        "rmse_p50_ramp", "mae_p50_ramp", "pinball_ramp", "picp_80_ramp", "pinaw_80_ramp", "mpiw_80_ramp",
        "num_rmse_p50", "num_mae_p50", "num_pinball", "num_picp_80", "num_pinaw_80", "num_mpiw_80",
        "num_rmse_p50_ramp", "num_mae_p50_ramp", "num_pinball_ramp", "num_picp_80_ramp", "num_pinaw_80_ramp", "num_mpiw_80_ramp",
    ]
    for metric in metrics:
        if metric in results[0]["test_metrics"]:
            a = np.asarray([r["test_metrics"][metric] for r in results], dtype=float)
            summary[f"{metric}_mean"] = a.mean(axis=0).tolist()
            summary[f"{metric}_std"] = a.std(axis=0).tolist()
    for metric in ["alpha_mean", "alpha_std", "alpha_median"]:
        if metric in results[0]["test_metrics"]:
            a = np.asarray([r["test_metrics"][metric] for r in results], dtype=float)
            summary[f"{metric}_mean"] = float(a.mean())
            summary[f"{metric}_std"] = float(a.std())
    if "ramp_thr" in results[0]["test_metrics"]:
        summary["ramp_thr_test"] = float(results[0]["test_metrics"]["ramp_thr"])
        summary["ramp_subset_n"] = int(results[0]["test_metrics"].get("ramp_subset_n", 0))

    out_path = os.path.join(out_dir, f"summary_{args.variant}_{mode}_{len(results)}seeds.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"[summary] {out_path}")
    return summary


def metric_from_errors(err):
    err = np.asarray(err, dtype=float)
    return float(np.sqrt(np.mean(err ** 2))), float(np.mean(np.abs(err)))


def summarize_prediction_files(out_dir, args):
    import matplotlib.pyplot as plt

    pred_files = sorted(glob(os.path.join(out_dir, f"predictions_{args.variant}_*_seed*.csv")))
    if not pred_files:
        print("[analysis] No probabilistic prediction CSV files found.")
        return

    month_rows = []
    regime_rows = []
    gate_rows = []
    reliability_rows = []

    for pf in pred_files:
        name = os.path.basename(pf)
        m = re.match(rf"predictions_{re.escape(args.variant)}_(.+)_seed(\d+)\.csv", name)
        if not m:
            continue
        mode = m.group(1)
        seed = int(m.group(2))
        df = pd.read_csv(pf)
        if "weather_regime" not in df.columns:
            df = add_weather_regime(df)

        for h in args.horizons_min:
            err_col = f"error_p50_{h}m"
            width_col = f"interval_width_80_{h}m"
            cover_col = f"covered_80_{h}m"
            for ym, g in df.groupby("year_month"):
                rmse, mae = metric_from_errors(g[err_col])
                month_rows.append({
                    "variant": args.variant, "mode": mode, "seed": seed, "year_month": ym,
                    "horizon_min": h, "n": len(g), "rmse_p50": rmse, "mae_p50": mae,
                    "picp_80": float(g[cover_col].mean()),
                    "mpiw_80": float(g[width_col].mean()),
                })
            for reg, g in df.groupby("weather_regime"):
                rmse, mae = metric_from_errors(g[err_col])
                regime_rows.append({
                    "variant": args.variant, "mode": mode, "seed": seed, "weather_regime": reg,
                    "horizon_min": h, "n": len(g), "rmse_p50": rmse, "mae_p50": mae,
                    "picp_80": float(g[cover_col].mean()),
                    "mpiw_80": float(g[width_col].mean()),
                })

        if "alpha" in df.columns:
            for h in args.horizons_min:
                gate_rows.append({
                    "variant": args.variant,
                    "mode": mode,
                    "seed": seed,
                    "horizon_min": h,
                    "n": len(df),
                    "alpha_mean": float(df["alpha"].mean()),
                    "alpha_std": float(df["alpha"].std()),
                    "width_mean": float(df[f"interval_width_80_{h}m"].mean()),
                    "corr_alpha_width": float(df["alpha"].corr(df[f"interval_width_80_{h}m"])),
                    "corr_alpha_ramp": float(df["alpha"].corr(df["ramp"])),
                    "corr_width_ramp": float(df[f"interval_width_80_{h}m"].corr(df["ramp"])),
                    "corr_width_cloud": float(df[f"interval_width_80_{h}m"].corr(df["CDOC_cloud"])),
                    "corr_width_event_rate": float(df[f"interval_width_80_{h}m"].corr(df["event_rate"])),
                })

    # Reliability summaries from per-seed reliability files.
    rel_files = sorted(glob(os.path.join(out_dir, f"reliability_{args.variant}_*_seed*.csv")))
    for rf in rel_files:
        try:
            reliability_rows.append(pd.read_csv(rf))
        except Exception:
            pass
    if reliability_rows:
        rel = pd.concat(reliability_rows, ignore_index=True)
        rel_agg = rel.groupby(["variant", "mode", "horizon_min", "quantile"], as_index=False).agg(
            observed_coverage_mean=("observed_coverage", "mean"),
            observed_coverage_std=("observed_coverage", "std"),
        )
        rel_path = os.path.join(out_dir, f"reliability_summary_{args.variant}.csv")
        rel_agg.to_csv(rel_path, index=False)
        print(f"[analysis] reliability summary: {rel_path}")

    if month_rows:
        md = pd.DataFrame(month_rows)
        md.to_csv(os.path.join(out_dir, f"probabilistic_monthwise_raw_{args.variant}.csv"), index=False)
        agg = md.groupby(["variant", "mode", "year_month", "horizon_min"], as_index=False).agg(
            n=("n", "mean"), rmse_p50_mean=("rmse_p50", "mean"), rmse_p50_std=("rmse_p50", "std"),
            mae_p50_mean=("mae_p50", "mean"), mae_p50_std=("mae_p50", "std"),
            picp_80_mean=("picp_80", "mean"), picp_80_std=("picp_80", "std"),
            mpiw_80_mean=("mpiw_80", "mean"), mpiw_80_std=("mpiw_80", "std"),
        )
        p = os.path.join(out_dir, f"probabilistic_monthwise_summary_{args.variant}.csv")
        agg.to_csv(p, index=False)
        print(f"[analysis] probabilistic month-wise summary: {p}")

    if regime_rows:
        rd = pd.DataFrame(regime_rows)
        rd.to_csv(os.path.join(out_dir, f"probabilistic_weather_regime_raw_{args.variant}.csv"), index=False)
        agg = rd.groupby(["variant", "mode", "weather_regime", "horizon_min"], as_index=False).agg(
            n=("n", "mean"), rmse_p50_mean=("rmse_p50", "mean"), rmse_p50_std=("rmse_p50", "std"),
            mae_p50_mean=("mae_p50", "mean"), mae_p50_std=("mae_p50", "std"),
            picp_80_mean=("picp_80", "mean"), picp_80_std=("picp_80", "std"),
            mpiw_80_mean=("mpiw_80", "mean"), mpiw_80_std=("mpiw_80", "std"),
        )
        p = os.path.join(out_dir, f"probabilistic_weather_regime_summary_{args.variant}.csv")
        agg.to_csv(p, index=False)
        print(f"[analysis] probabilistic weather-regime summary: {p}")

    if gate_rows:
        gd = pd.DataFrame(gate_rows)
        gd_path = os.path.join(out_dir, f"probabilistic_gate_uncertainty_{args.variant}.csv")
        gd.to_csv(gd_path, index=False)
        print(f"[analysis] gate-aware uncertainty summary: {gd_path}")

    # Plot uncertainty width versus ramp for seed0 fusion-like models.
    for pf in pred_files:
        b = os.path.basename(pf)
        if "fusion" not in b or "seed0" not in b:
            continue
        df = pd.read_csv(pf)
        for h in [args.horizons_min[0], args.horizons_min[-1]]:
            width_col = f"interval_width_80_{h}m"
            if width_col not in df.columns:
                continue
            plt.figure(figsize=(6, 4))
            plt.scatter(df["ramp"], df[width_col], s=8, alpha=0.45)
            plt.xlabel("Ramp magnitude")
            plt.ylabel(f"80% interval width ({h} min)")
            plt.title(b.replace(".csv", f" width_vs_ramp_{h}m"))
            plt.tight_layout()
            plot_path = os.path.join(out_dir, b.replace(".csv", f"_width_vs_ramp_{h}m.png"))
            plt.savefig(plot_path, dpi=300)
            plt.close()
            print(f"[analysis] uncertainty plot: {plot_path}")


def maybe_make_tables(out_dir, args):
    rows = []
    all_modes = ["num_quantile", "img_quantile", "direct_fusion_quantile", "fusion_quantile", "fusion_pretrained_quantile"]
    for mode in all_modes:
        files = sorted(glob(os.path.join(out_dir, f"summary_{args.variant}_{mode}_*seeds.json")))
        if not files:
            continue
        with open(files[-1], "r") as f:
            s = json.load(f)
        rmse = np.asarray(s.get("rmse_p50_mean", []), dtype=float)
        rmse_sd = np.asarray(s.get("rmse_p50_std", []), dtype=float)
        picp = np.asarray(s.get("picp_80_mean", []), dtype=float)
        pinaw = np.asarray(s.get("pinaw_80_mean", []), dtype=float)
        pinball = np.asarray(s.get("pinball_mean", []), dtype=float)
        if len(rmse):
            for i, h in enumerate(args.horizons_min):
                rows.append({
                    "variant": args.variant,
                    "mode": mode,
                    "horizon_min": h,
                    "rmse_p50": f"{rmse[i]:.2f}±{rmse_sd[i]:.2f}",
                    "picp_80": f"{picp[i]:.3f}" if len(picp) else "",
                    "pinaw_80": f"{pinaw[i]:.3f}" if len(pinaw) else "",
                    "pinball": f"{pinball[i]:.3f}" if len(pinball) else "",
                })
    if rows:
        df = pd.DataFrame(rows)
        csv_path = os.path.join(out_dir, f"table_{args.variant}_probabilistic_summary.csv")
        tex_path = os.path.join(out_dir, f"table_{args.variant}_probabilistic_summary.tex")
        df.to_csv(csv_path, index=False)
        df.to_latex(tex_path, index=False, escape=False,
                    caption=f"Probabilistic forecasting summary for {args.variant}: P50 RMSE, 80% interval coverage, interval width, and pinball loss.",
                    label=f"tab:{args.variant}_probabilistic_summary")
        print(f"[table] {csv_path}")
        print(f"[table] {tex_path}")

    summarize_prediction_files(out_dir, args)


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def parse_months(month_args):
    if not month_args:
        return DEFAULT_MONTHS
    out = []
    for x in month_args:
        x = str(x).strip()
        if re.match(r"^\d{4}-\d{2}$", x):
            y, m = x.split("-")
            out.append((int(y), int(m)))
        elif re.match(r"^\d{6}$", x):
            out.append((int(x[:4]), int(x[4:])))
        else:
            raise ValueError(f"Bad month format: {x}; use YYYY-MM or YYYYMM")
    return out


def get_variant_cfg(variant):
    if variant == "v1":
        return {"window": 6, "ghi_lags": [0, 1, 2], "motion_aware": False, "alpha_init_bias": -2.0}
    if variant == "v2":
        return {"window": 9, "ghi_lags": [0, 1, 2, 3, 6], "motion_aware": True, "alpha_init_bias": -2.2}
    raise ValueError("variant must be v1 or v2")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_dir", type=str, default="/content/drive/MyDrive/E-SPIKE-X")
    parser.add_argument("--zip_dir", type=str, default=None)
    parser.add_argument("--csv_dir", type=str, default=None)
    parser.add_argument("--cache_dir", type=str, default=None)
    parser.add_argument("--run_dir", type=str, default=None)
    parser.add_argument("--months", nargs="*", default=None)
    parser.add_argument("--camera_suffix", type=str, default="11")
    parser.add_argument("--variant", type=str, default="v2", choices=["v1", "v2"])
    parser.add_argument("--mode", type=str, default="all_prob", choices=[
        "all_prob", "num_quantile", "img_quantile", "direct_fusion_quantile", "fusion_quantile", "fusion_pretrained_quantile"
    ])
    parser.add_argument("--include_img_quantile", action="store_true", help="When --mode all_prob, also run image-only quantile.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--prepare_only", action="store_true")
    parser.add_argument("--force_extract", action="store_true")
    parser.add_argument("--skip_extract", action="store_true")

    # Data config
    parser.add_argument("--img_size", type=int, default=64)
    parser.add_argument("--theta", type=float, default=0.08)
    parser.add_argument("--daylight_thresh", type=float, default=10.0)
    parser.add_argument("--merge_tolerance_min", type=int, default=5)
    parser.add_argument("--max_gap_min", type=int, default=20)
    parser.add_argument("--ghi_scale", type=float, default=1200.0)
    parser.add_argument("--horizons_min", nargs="+", type=int, default=[10, 20, 30, 60])
    parser.add_argument("--h_steps", nargs="+", type=int, default=[1, 2, 3, 6])
    parser.add_argument("--train_frac", type=float, default=0.70)
    parser.add_argument("--val_frac", type=float, default=0.15)

    # Quantile config
    parser.add_argument("--quantiles", nargs="+", type=float, default=[0.1, 0.5, 0.9])

    # Training config
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--t_steps", type=int, default=4)
    parser.add_argument("--early_stop", action="store_true", default=True)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min_delta", type=float, default=1e-4)
    parser.add_argument("--use_ramp_weighting", action="store_true", default=True)
    parser.add_argument("--ramp_k", type=float, default=1.5)
    parser.add_argument("--w_num_aux", type=float, default=0.2)
    parser.add_argument("--lambda_alpha_l1", type=float, default=0.10)
    parser.add_argument("--d_feat", type=int, default=128)
    parser.add_argument("--gru_h", type=int, default=128)
    parser.add_argument("--beta", type=float, default=0.95)
    parser.add_argument("--sched_factor", type=float, default=0.5)
    parser.add_argument("--sched_patience", type=int, default=6)

    # Pretrained residual-gated quantile experiment
    parser.add_argument("--pretrain_epochs", type=int, default=40)
    parser.add_argument("--pretrain_patience", type=int, default=8)
    parser.add_argument("--pretrain_lr", type=float, default=1e-3)
    parser.add_argument("--freeze_pretrained_num", action="store_true", default=True)

    args = parser.parse_args()
    args.months = parse_months(args.months)
    args.quantiles = sorted([float(q) for q in args.quantiles])
    if 0.5 not in args.quantiles:
        raise ValueError("The quantile list must include 0.5 for P50 point forecast metrics.")

    project_dir = args.project_dir
    zip_dir = args.zip_dir or os.path.join(project_dir, "data", "zips")
    csv_dir = args.csv_dir or os.path.join(project_dir, "data", "csv")
    cache_dir = args.cache_dir or os.path.join(project_dir, "cache")
    run_dir = args.run_dir or os.path.join(project_dir, "runs", "probabilistic_7months")
    img_cache = os.path.join(cache_dir, "images")
    out_dir = ensure_dir(os.path.join(run_dir, args.variant))

    print("=" * 80)
    print("E-SPIKE-X probabilistic 7-month experiment")
    print("project_dir:", project_dir)
    print("zip_dir:", zip_dir)
    print("csv_dir:", csv_dir)
    print("img_cache:", img_cache)
    print("out_dir:", out_dir)
    print("months:", args.months)
    print("variant:", args.variant, "mode:", args.mode, "seeds:", args.seeds)
    print("quantiles:", args.quantiles)
    print("=" * 80)

    if not args.skip_extract:
        extract_asi_images(zip_dir, img_cache, args.months, camera_suffix=args.camera_suffix, force=args.force_extract)
    df_img = build_df_img(img_cache, args.months, camera_suffix=args.camera_suffix)
    df_ghi = load_all_ghi(csv_dir, args.months)
    df_meta = load_all_asi_meta(csv_dir, args.months)
    df_merge = merge_sources(df_img, df_ghi, df_meta, tolerance_min=args.merge_tolerance_min, daylight_thresh=args.daylight_thresh)
    events, pair_valid = build_events(df_merge, img_size=args.img_size, theta=args.theta, max_pair_gap_min=args.max_gap_min)

    variant_cfg = get_variant_cfg(args.variant)
    X_img, X_num, Y, R, sample_dt = make_supervised(
        df_merge, events, pair_valid,
        window=variant_cfg["window"], ghi_lags=variant_cfg["ghi_lags"],
        h_steps=args.h_steps, ghi_scale=args.ghi_scale, max_sample_gap_min=args.max_gap_min,
    )
    N = len(Y)
    train_idx, val_idx, test_idx = chronological_split(N, train_frac=args.train_frac, val_frac=args.val_frac)
    print(f"[split] train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")
    print(f"[split] train range {sample_dt[train_idx[0]]} -> {sample_dt[train_idx[-1]]}")
    print(f"[split] val   range {sample_dt[val_idx[0]]} -> {sample_dt[val_idx[-1]]}")
    print(f"[split] test  range {sample_dt[test_idx[0]]} -> {sample_dt[test_idx[-1]]}")

    manifest = {
        "months": args.months,
        "df_img_rows": int(len(df_img)),
        "df_ghi_rows": int(len(df_ghi)),
        "df_meta_rows": int(len(df_meta)),
        "df_merge_rows": int(len(df_merge)),
        "supervised_samples": int(N),
        "variant_cfg": variant_cfg,
        "horizons_min": args.horizons_min,
        "h_steps": args.h_steps,
        "quantiles": args.quantiles,
        "split": {"train": int(len(train_idx)), "val": int(len(val_idx)), "test": int(len(test_idx))},
    }
    with open(os.path.join(out_dir, f"manifest_probabilistic_{args.variant}.json"), "w") as f:
        json.dump(manifest, f, indent=2, default=str)

    if args.prepare_only:
        print("[prepare_only] Data preparation completed; no training run.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    if args.mode == "all_prob":
        modes = ["num_quantile", "direct_fusion_quantile", "fusion_quantile", "fusion_pretrained_quantile"]
        if args.include_img_quantile:
            modes.insert(1, "img_quantile")
    else:
        modes = [args.mode]

    for mode in modes:
        results = []
        for seed in args.seeds:
            res = train_one_seed(mode, seed, X_img, X_num, Y, R, sample_dt, train_idx, val_idx, test_idx,
                                 args, variant_cfg, out_dir, device)
            results.append(res)
        summarize_mode(results, args, mode, out_dir)

    maybe_make_tables(out_dir, args)
    print("[done]")


if __name__ == "__main__":
    main()
