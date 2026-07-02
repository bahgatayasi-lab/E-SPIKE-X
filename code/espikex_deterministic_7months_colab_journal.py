# -*- coding: utf-8 -*-
"""
E-SPIKE-X deterministic experiments for 7-month ASI + GHI dataset.

Designed for Google Colab + Google Drive persistence.

Expected Drive structure, for example:

/content/drive/MyDrive/E-SPIKE-X/
    data/
        zips/                      # daily ASI ZIP files, e.g. 20250801.zip ...
        csv/
            GHI-08-2025.csv
            GHI-09-2025.csv
            GHI-11-2025.csv
            GHI-01-2026.csv
            GHI-02-2026.csv
            GHI-04-2026.csv
            GHI-05-2026.csv
            ASI_meta_cloud-08-2025.csv
            ASI_meta_cloud-09-2025.csv
            ASI_meta_cloud-11-2025.csv
            ASI_meta_cloud-01-2026.csv
            ASI_meta_cloud-02-2026.csv
            ASI_meta_cloud-04-2026.csv
            ASI_meta_cloud-05-2026.csv
    cache/
        images/                    # extracted ASI images are cached here
    runs/
        deterministic_7months/     # JSON results, tables, plots

Quick Colab use:

from google.colab import drive
drive.mount('/content/drive')

!pip -q install snntorch
!python /content/drive/MyDrive/E-SPIKE-X/code/espikex_deterministic_7months_colab.py \
    --project_dir /content/drive/MyDrive/E-SPIKE-X \
    --variant v1 --mode all --seeds 0 1 2

Then run v2:
!python /content/drive/MyDrive/E-SPIKE-X/code/espikex_deterministic_7months_colab.py \
    --project_dir /content/drive/MyDrive/E-SPIKE-X \
    --variant v2 --mode all --seeds 0 1 2

This script repeats deterministic experiments only:
- numeric-only
- image-only
- direct fusion
- residual-gated fusion

It is intentionally NOT adding probabilistic forecasting yet.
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

# -----------------------------
# Default month list
# -----------------------------
DEFAULT_MONTHS = [
    (2025, 8),
    (2025, 9),
    (2025, 11),
    (2026, 1),
    (2026, 2),
    (2026, 4),
    (2026, 5),
]

# -----------------------------
# Utility
# -----------------------------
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
    """Try to locate the GHI column robustly."""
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
    # fallback: any column containing global/cmp/ghi and W/m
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


# -----------------------------
# Data loading and caching
# -----------------------------
def extract_asi_images(zip_dir, out_root, selected_months, camera_suffix="11", force=False):
    """
    Extract images matching YYYYMMDDHHMMSS_<camera_suffix>.jpg from all ZIPs.
    Idempotent: skips files already extracted unless force=True.
    """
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
    # remove duplicates while preserving order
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
    # Fill missing cloud columns by interpolation then median, but keep a warning.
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
            # Keep alignment, but mark invalid so supervised windows crossing this gap are removed.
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
        # Validate event window: events[t-window:t] corresponds pairs ending up to t.
        if not pair_valid[t - window:t].all():
            skipped_gap += 1
            continue
        # Validate future horizon and recent lag does not cross large time gaps.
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


# -----------------------------
# Model definitions
# -----------------------------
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


class NumForecaster(nn.Module):
    def __init__(self, in_dim, d=128, out_dim=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d, d),
            nn.ReLU(),
        )
        self.head = nn.Linear(d, out_dim)

    def forward(self, x):
        feat = self.net(x)
        y = self.head(feat)
        return y, feat


class ResidualImageCorrector(nn.Module):
    def __init__(self, d=128, out_dim=4, motion_aware=False, alpha_init_bias=-2.0, img_size=64, beta=0.95, gru_h=128):
        super().__init__()
        self.motion_aware = motion_aware
        self.img_enc = ImgTemporalEncoder(d=d, gru_h=gru_h, beta=beta, img_size=img_size)
        self.delta_head = nn.Sequential(
            nn.LayerNorm(2 * d),
            nn.Linear(2 * d, 128),
            nn.ReLU(),
            nn.Linear(128, out_dim),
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
        delta = self.delta_head(fused_feat)
        alpha_in = fused_feat
        if self.motion_aware:
            er = self.event_rate(x_img_seq)
            rp = self.ramp_proxy(r_batch, r_mu, r_std)
            alpha_in = torch.cat([fused_feat, er.unsqueeze(1), rp.unsqueeze(1)], dim=1)
        alpha_logits = self.alpha_net(alpha_in).squeeze(1) + self.alpha_bias
        alpha = torch.sigmoid(alpha_logits)
        return delta, alpha, img_feat


class FullResidualModel(nn.Module):
    def __init__(self, num_dim, out_dim=4, d=128, gru_h=128, beta=0.95, img_size=64, motion_aware=False, alpha_init_bias=-2.0):
        super().__init__()
        self.num = NumForecaster(in_dim=num_dim, d=d, out_dim=out_dim)
        self.res = ResidualImageCorrector(d=d, out_dim=out_dim, motion_aware=motion_aware,
                                          alpha_init_bias=alpha_init_bias, img_size=img_size, beta=beta, gru_h=gru_h)
    def forward(self, x_img_seq, x_num, r_batch, r_mu, r_std, T=4):
        y_num, num_feat = self.num(x_num)
        delta, alpha, img_feat = self.res(x_img_seq, num_feat, r_batch, r_mu, r_std, T=T)
        y_hat = y_num + alpha.unsqueeze(1) * delta
        return y_hat, y_num, alpha, img_feat, num_feat


class ImgOnlyModel(nn.Module):
    def __init__(self, out_dim=4, d=128, gru_h=128, beta=0.95, img_size=64):
        super().__init__()
        self.img = ImgTemporalEncoder(d=d, gru_h=gru_h, beta=beta, img_size=img_size)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, out_dim))
    def forward(self, x_img_seq, T=4):
        return self.head(self.img(x_img_seq, T=T))


class DirectFusionModel(nn.Module):
    def __init__(self, num_dim, out_dim=4, d=128, gru_h=128, beta=0.95, img_size=64):
        super().__init__()
        self.num = NumForecaster(in_dim=num_dim, d=d, out_dim=out_dim)
        self.img = ImgTemporalEncoder(d=d, gru_h=gru_h, beta=beta, img_size=img_size)
        self.head = nn.Sequential(nn.LayerNorm(2*d), nn.Linear(2*d, 128), nn.ReLU(), nn.Linear(128, out_dim))
    def forward(self, x_img_seq, x_num, T=4):
        y_num, num_feat = self.num(x_num)
        img_feat = self.img(x_img_seq, T=T)
        y_hat = self.head(torch.cat([img_feat, num_feat], dim=1))
        return y_hat, y_num


# -----------------------------
# Training and evaluation
# -----------------------------
def base_loss(pred, y, use_huber=True, huber_beta=1.0):
    if use_huber:
        b = nn.SmoothL1Loss(beta=huber_beta, reduction="none")(pred, y)
    else:
        b = (pred - y) ** 2
    return b.mean(dim=1)


def ramp_weights(r_batch, r_mu, r_std, ramp_k=1.5):
    z = (r_batch - r_mu) / (r_std + 1e-6)
    z = torch.clamp(z, -2.0, 4.0)
    return 1.0 + ramp_k * torch.sigmoid(z)


def rmse_wm2(pred_z, true_z, y_mean, y_std):
    pred = pred_z.detach().cpu().numpy() * y_std + y_mean
    true = true_z.detach().cpu().numpy() * y_std + y_mean
    return np.sqrt(((pred - true) ** 2).mean(axis=0))


def mae_wm2(pred_z, true_z, y_mean, y_std):
    pred = pred_z.detach().cpu().numpy() * y_std + y_mean
    true = true_z.detach().cpu().numpy() * y_std + y_mean
    return np.abs(pred - true).mean(axis=0)


def build_loaders_from_arrays(X_img, X_num, Y, R, train_idx, val_idx, test_idx, batch_size, device):
    y_mean = Y[train_idx].mean(axis=0, keepdims=True)
    y_std = Y[train_idx].std(axis=0, keepdims=True) + 1e-6
    Y_z = (Y - y_mean) / y_std
    r_mu = float(np.mean(R[train_idx]))
    r_std = float(np.std(R[train_idx]) + 1e-6)
    ramp_thr_test = float(np.quantile(R[test_idx], 0.75))

    train_loader = DataLoader(MultiHorizonDataset(X_img[train_idx], X_num[train_idx], Y_z[train_idx], R[train_idx]),
                              batch_size=batch_size, shuffle=True, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(MultiHorizonDataset(X_img[val_idx], X_num[val_idx], Y_z[val_idx], R[val_idx]),
                            batch_size=batch_size, shuffle=False, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(MultiHorizonDataset(X_img[test_idx], X_num[test_idx], Y_z[test_idx], R[test_idx]),
                             batch_size=batch_size, shuffle=False, pin_memory=(device.type == "cuda"))
    return train_loader, val_loader, test_loader, y_mean, y_std, r_mu, r_std, ramp_thr_test



def evaluate_model(model, mode, loader, y_mean, y_std, r_mu, r_std, args, device, ramp_thr=None):
    """Evaluate aggregate metrics on a loader."""
    model.eval()
    preds, preds_num, trues, ramps, alphas = [], [], [], [], []
    fusion_like = mode in ["fusion", "fusion_pretrained"]
    with torch.no_grad():
        for ximg, xnum, yb, r in loader:
            ximg = ximg.to(device, non_blocking=True)
            xnum = xnum.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            r = r.to(device, non_blocking=True)

            if fusion_like:
                y_hat, y_num, alpha, _, _ = model(ximg, xnum, r, r_mu, r_std, T=args.t_steps)
                preds_num.append(y_num.cpu())
                alphas.append(alpha.cpu())
            elif mode == "num_only":
                y_hat, _ = model(xnum)
            elif mode == "img_only":
                y_hat = model(ximg, T=args.t_steps)
            elif mode == "direct_fusion":
                y_hat, y_num = model(ximg, xnum, T=args.t_steps)
                preds_num.append(y_num.cpu())
            else:
                raise ValueError(mode)
            preds.append(y_hat.cpu())
            trues.append(yb.cpu())
            ramps.append(r.cpu())

    preds = torch.cat(preds, dim=0)
    trues = torch.cat(trues, dim=0)
    ramps = torch.cat(ramps, dim=0)

    out = {
        "rmse_overall": rmse_wm2(preds, trues, y_mean, y_std).tolist(),
        "mae_overall": mae_wm2(preds, trues, y_mean, y_std).tolist(),
    }
    if preds_num:
        preds_num = torch.cat(preds_num, dim=0)
        out["rmse_num_overall"] = rmse_wm2(preds_num, trues, y_mean, y_std).tolist()
        out["mae_num_overall"] = mae_wm2(preds_num, trues, y_mean, y_std).tolist()
    if ramp_thr is not None:
        idx = torch.where(ramps >= ramp_thr)[0].numpy()
        out["ramp_thr"] = float(ramp_thr)
        out["ramp_subset_n"] = int(len(idx))
        if len(idx) > 0:
            out["rmse_ramp"] = rmse_wm2(preds[idx], trues[idx], y_mean, y_std).tolist()
            out["mae_ramp"] = mae_wm2(preds[idx], trues[idx], y_mean, y_std).tolist()
            if isinstance(preds_num, torch.Tensor):
                out["rmse_num_ramp"] = rmse_wm2(preds_num[idx], trues[idx], y_mean, y_std).tolist()
                out["mae_num_ramp"] = mae_wm2(preds_num[idx], trues[idx], y_mean, y_std).tolist()
    if alphas:
        alphas = torch.cat(alphas, dim=0)
        out["alpha_mean"] = float(alphas.mean().item())
        out["alpha_median"] = float(alphas.median().item())
        out["alpha_std"] = float(alphas.std().item())
    return out


def collect_predictions_dataframe(model, mode, loader, y_mean, y_std, r_mu, r_std, args, device,
                                  sample_dt_test, X_img_test, X_num_test, R_test):
    """Save per-sample test predictions for journal-level analyses.

    Output includes timestamp, month, cloud metadata, ramp magnitude, true GHI,
    model prediction, internal numeric prediction if available, alpha if available,
    and event-rate. These files enable month-wise, weather-regime, gate, statistical,
    and later probabilistic analyses.
    """
    model.eval()
    preds, preds_num, trues, alphas = [], [], [], []
    fusion_like = mode in ["fusion", "fusion_pretrained"]
    with torch.no_grad():
        for ximg, xnum, yb, r in loader:
            ximg = ximg.to(device, non_blocking=True)
            xnum = xnum.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            r = r.to(device, non_blocking=True)
            if fusion_like:
                y_hat, y_num, alpha, _, _ = model(ximg, xnum, r, r_mu, r_std, T=args.t_steps)
                preds_num.append(y_num.cpu())
                alphas.append(alpha.cpu())
            elif mode == "num_only":
                y_hat, _ = model(xnum)
            elif mode == "img_only":
                y_hat = model(ximg, T=args.t_steps)
            elif mode == "direct_fusion":
                y_hat, y_num = model(ximg, xnum, T=args.t_steps)
                preds_num.append(y_num.cpu())
            else:
                raise ValueError(mode)
            preds.append(y_hat.cpu())
            trues.append(yb.cpu())

    preds_z = torch.cat(preds, dim=0).numpy()
    trues_z = torch.cat(trues, dim=0).numpy()
    pred = preds_z * y_std + y_mean
    true = trues_z * y_std + y_mean

    pred_num = None
    if preds_num:
        pred_num_z = torch.cat(preds_num, dim=0).numpy()
        pred_num = pred_num_z * y_std + y_mean

    alpha_np = None
    if alphas:
        alpha_np = torch.cat(alphas, dim=0).numpy()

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

    for j, h in enumerate(args.horizons_min):
        df[f"y_true_{h}m"] = true[:, j]
        df[f"y_pred_{h}m"] = pred[:, j]
        df[f"error_{h}m"] = pred[:, j] - true[:, j]
        df[f"abs_error_{h}m"] = np.abs(pred[:, j] - true[:, j])
        if pred_num is not None:
            df[f"y_num_{h}m"] = pred_num[:, j]
            df[f"num_error_{h}m"] = pred_num[:, j] - true[:, j]
            df[f"num_abs_error_{h}m"] = np.abs(pred_num[:, j] - true[:, j])

    return df


def add_weather_regime(df):
    """Create simple, explainable weather-regime labels from cloud cover and ramp.

    The high_ramp label is assigned first because ramp behaviour is central to the paper.
    Other labels use CDOC_cloud: clear <20%, partly cloudy 20-70%, overcast >=70%.
    """
    out = df.copy()
    ramp_thr = out["ramp"].quantile(0.75)
    regime = np.where(out["ramp"] >= ramp_thr, "high_ramp",
              np.where(out["CDOC_cloud"] < 20, "clear",
              np.where(out["CDOC_cloud"] < 70, "partly_cloudy", "overcast")))
    out["weather_regime"] = regime
    out["ramp_q75_threshold_in_file"] = float(ramp_thr)
    return out


def metric_from_errors(err):
    err = np.asarray(err, dtype=float)
    return float(np.sqrt(np.mean(err ** 2))), float(np.mean(np.abs(err)))


def train_numeric_branch(num_model, train_loader, val_loader, r_mu, r_std, args, device):
    """Pretrain the numeric branch before residual training.

    This makes the residual model a fairer test of the hypothesis: the image branch
    should correct a strong numeric baseline instead of relearning it from scratch.
    """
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
            y_hat, _ = num_model(xnum)
            l_pred = base_loss(y_hat, yb, args.use_huber, args.huber_beta)
            if args.use_ramp_weighting:
                l_pred = l_pred * ramp_weights(r, r_mu, r_std, args.ramp_k)
            loss = l_pred.mean()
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
                y_hat, _ = num_model(xnum)
                l = base_loss(y_hat, yb, args.use_huber, args.huber_beta)
                if args.use_ramp_weighting:
                    l = l * ramp_weights(r, r_mu, r_std, args.ramp_k)
                val_loss += float(l.mean().item()) * xnum.size(0)
        val_loss /= len(val_loader.dataset)
        scheduler.step(val_loss)
        if ep == 1 or ep % 10 == 0:
            print(f"[pretrain-num] epoch={ep:03d} val={val_loss:.4f} lr={opt.param_groups[0]['lr']:.2e}")
        if val_loss < best_val - args.min_delta:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in num_model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= args.pretrain_patience:
                print(f"[pretrain-num] early stop epoch={ep}, best_val={best_val:.4f}")
                break
    if best_state is not None:
        num_model.load_state_dict(best_state)
    return float(best_val)


def train_one_seed(mode, seed, X_img, X_num, Y, R, sample_dt, train_idx, val_idx, test_idx, args, variant_cfg, out_dir, device):
    set_seed(seed)
    train_loader, val_loader, test_loader, y_mean, y_std, r_mu, r_std, ramp_thr_test = build_loaders_from_arrays(
        X_img, X_num, Y, R, train_idx, val_idx, test_idx, args.batch_size, device
    )
    num_dim = X_num.shape[1]
    out_dim = len(args.h_steps)
    fusion_like = mode in ["fusion", "fusion_pretrained"]

    if fusion_like:
        model = FullResidualModel(num_dim=num_dim, out_dim=out_dim, d=args.d_feat, gru_h=args.gru_h, beta=args.beta,
                                  img_size=args.img_size, motion_aware=variant_cfg["motion_aware"],
                                  alpha_init_bias=variant_cfg["alpha_init_bias"]).to(device)
        pretrain_val = None
        if mode == "fusion_pretrained":
            print(f"[{args.variant}:{mode}:seed={seed}] Pretraining numeric branch for fair residual correction...")
            pretrain_val = train_numeric_branch(model.num, train_loader, val_loader, r_mu, r_std, args, device)
            if args.freeze_pretrained_num:
                for p in model.num.parameters():
                    p.requires_grad = False
                print(f"[{args.variant}:{mode}:seed={seed}] Numeric branch frozen after pretraining.")
    elif mode == "num_only":
        model = NumForecaster(in_dim=num_dim, d=args.d_feat, out_dim=out_dim).to(device)
        pretrain_val = None
    elif mode == "img_only":
        model = ImgOnlyModel(out_dim=out_dim, d=args.d_feat, gru_h=args.gru_h, beta=args.beta, img_size=args.img_size).to(device)
        pretrain_val = None
    elif mode == "direct_fusion":
        model = DirectFusionModel(num_dim=num_dim, out_dim=out_dim, d=args.d_feat, gru_h=args.gru_h, beta=args.beta, img_size=args.img_size).to(device)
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

            if fusion_like:
                y_hat, y_num, alpha, _, _ = model(ximg, xnum, r, r_mu, r_std, T=args.t_steps)
                l_pred = base_loss(y_hat, yb, args.use_huber, args.huber_beta)
                l_num = base_loss(y_num, yb, args.use_huber, args.huber_beta)
                if args.use_ramp_weighting:
                    w = ramp_weights(r, r_mu, r_std, args.ramp_k)
                    l_pred = l_pred * w
                    l_num = l_num * w
                aux_weight = 0.0 if (mode == "fusion_pretrained" and args.freeze_pretrained_num) else args.w_num_aux
                loss = l_pred.mean() + aux_weight * l_num.mean() + args.lambda_alpha_l1 * alpha.mean()
                loss_main = l_pred.mean()
            elif mode == "num_only":
                y_hat, _ = model(xnum)
                l_pred = base_loss(y_hat, yb, args.use_huber, args.huber_beta)
                if args.use_ramp_weighting:
                    l_pred = l_pred * ramp_weights(r, r_mu, r_std, args.ramp_k)
                loss = l_pred.mean()
                loss_main = loss
            elif mode == "img_only":
                y_hat = model(ximg, T=args.t_steps)
                l_pred = base_loss(y_hat, yb, args.use_huber, args.huber_beta)
                if args.use_ramp_weighting:
                    l_pred = l_pred * ramp_weights(r, r_mu, r_std, args.ramp_k)
                loss = l_pred.mean()
                loss_main = loss
            elif mode == "direct_fusion":
                y_hat, _ = model(ximg, xnum, T=args.t_steps)
                l_pred = base_loss(y_hat, yb, args.use_huber, args.huber_beta)
                if args.use_ramp_weighting:
                    l_pred = l_pred * ramp_weights(r, r_mu, r_std, args.ramp_k)
                loss = l_pred.mean()
                loss_main = loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += float(loss_main.item()) * ximg.size(0)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for ximg, xnum, yb, r in val_loader:
                ximg = ximg.to(device, non_blocking=True)
                xnum = xnum.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                r = r.to(device, non_blocking=True)
                if fusion_like:
                    y_hat, _, _, _, _ = model(ximg, xnum, r, r_mu, r_std, T=args.t_steps)
                elif mode == "num_only":
                    y_hat, _ = model(xnum)
                elif mode == "img_only":
                    y_hat = model(ximg, T=args.t_steps)
                else:
                    y_hat, _ = model(ximg, xnum, T=args.t_steps)
                l = base_loss(y_hat, yb, args.use_huber, args.huber_beta)
                if args.use_ramp_weighting:
                    l = l * ramp_weights(r, r_mu, r_std, args.ramp_k)
                val_loss += float(l.mean().item()) * ximg.size(0)
        val_loss /= len(val_loader.dataset)
        scheduler.step(val_loss)

        if ep == 1 or ep % 10 == 0:
            print(f"[{args.variant}:{mode}:seed={seed}] epoch={ep:03d} train={running/len(train_loader.dataset):.4f} val={val_loss:.4f} lr={opt.param_groups[0]['lr']:.2e}")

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

    test_metrics = evaluate_model(model, mode, test_loader, y_mean, y_std, r_mu, r_std, args, device, ramp_thr=ramp_thr_test)
    val_metrics = evaluate_model(model, mode, val_loader, y_mean, y_std, r_mu, r_std, args, device, ramp_thr=None)

    pred_df = collect_predictions_dataframe(
        model, mode, test_loader, y_mean, y_std, r_mu, r_std, args, device,
        sample_dt[test_idx], X_img[test_idx], X_num[test_idx], R[test_idx]
    )
    pred_df = add_weather_regime(pred_df)
    pred_path = os.path.join(out_dir, f"predictions_{args.variant}_{mode}_seed{seed}.csv")
    pred_df.to_csv(pred_path, index=False)
    print(f"[predictions] {pred_path}")

    result = {
        "variant": args.variant,
        "mode": mode,
        "seed": seed,
        "window": variant_cfg["window"],
        "ghi_lags": variant_cfg["ghi_lags"],
        "horizons_min": args.horizons_min,
        "h_steps": args.h_steps,
        "selected_months": args.months,
        "split": {"train_n": int(len(train_idx)), "val_n": int(len(val_idx)), "test_n": int(len(test_idx))},
        "best_val_loss_z": float(best_val),
        "pretrain_num_best_val_loss_z": pretrain_val,
        "prediction_csv": pred_path,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    out_path = os.path.join(out_dir, f"results_{args.variant}_{mode}_seed{seed}.json")
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[saved] {out_path}")
    return result


def summarize_mode(results, args, mode, out_dir):
    def stack_metric(path_list):
        arr = []
        for r in results:
            cur = r["test_metrics"]
            for p in path_list:
                cur = cur[p]
            arr.append(cur)
        return np.asarray(arr, dtype=float)

    summary = {
        "variant": args.variant,
        "mode": mode,
        "seeds": [r["seed"] for r in results],
        "horizons_min": args.horizons_min,
        "selected_months": args.months,
        "split": results[0]["split"] if results else {},
        "prediction_csvs": [r.get("prediction_csv") for r in results],
    }
    for metric in ["rmse_overall", "mae_overall", "rmse_ramp", "mae_ramp", "rmse_num_overall", "mae_num_overall", "rmse_num_ramp", "mae_num_ramp"]:
        if metric in results[0]["test_metrics"]:
            a = stack_metric([metric])
            summary[f"{metric}_mean"] = a.mean(axis=0).tolist()
            summary[f"{metric}_std"] = a.std(axis=0).tolist()
    if "alpha_mean" in results[0]["test_metrics"]:
        a = np.asarray([r["test_metrics"]["alpha_mean"] for r in results], dtype=float)
        summary["alpha_mean_mean"] = float(a.mean())
        summary["alpha_mean_std"] = float(a.std())
    if "ramp_thr" in results[0]["test_metrics"]:
        summary["ramp_thr_test"] = float(results[0]["test_metrics"]["ramp_thr"])
        summary["ramp_subset_n"] = int(results[0]["test_metrics"].get("ramp_subset_n", 0))

    out_path = os.path.join(out_dir, f"summary_{args.variant}_{mode}_{len(results)}seeds.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[summary] {out_path}")
    return summary


def summarize_prediction_files(out_dir, args):
    """Generate journal-level analyses from per-sample prediction CSV files.

    Produces:
    1) Month-wise RMSE/MAE tables.
    2) Weather-regime RMSE/MAE tables.
    3) Gate/alpha analysis for fusion models.
    4) LaTeX-ready CSV/TEX tables.
    """
    import matplotlib.pyplot as plt

    pred_files = sorted(glob(os.path.join(out_dir, f"predictions_{args.variant}_*_seed*.csv")))
    if not pred_files:
        print("[analysis] No prediction CSV files found; skipping journal analyses.")
        return

    month_rows = []
    regime_rows = []
    gate_rows = []
    gate_group_rows = []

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
            err_col = f"error_{h}m"
            # Month-wise
            for ym, g in df.groupby("year_month"):
                rmse, mae = metric_from_errors(g[err_col])
                month_rows.append({"variant": args.variant, "mode": mode, "seed": seed, "year_month": ym,
                                   "horizon_min": h, "n": len(g), "rmse": rmse, "mae": mae})
            # Weather-regime
            for reg, g in df.groupby("weather_regime"):
                rmse, mae = metric_from_errors(g[err_col])
                regime_rows.append({"variant": args.variant, "mode": mode, "seed": seed, "weather_regime": reg,
                                    "horizon_min": h, "n": len(g), "rmse": rmse, "mae": mae})

        if "alpha" in df.columns:
            # Overall gate correlations and statistics.
            abs_err_10 = df[f"abs_error_{args.horizons_min[0]}m"] if f"abs_error_{args.horizons_min[0]}m" in df else pd.Series(np.nan, index=df.index)
            gate_rows.append({
                "variant": args.variant,
                "mode": mode,
                "seed": seed,
                "n": len(df),
                "alpha_mean": df["alpha"].mean(),
                "alpha_std": df["alpha"].std(),
                "alpha_q10": df["alpha"].quantile(0.10),
                "alpha_q50": df["alpha"].quantile(0.50),
                "alpha_q90": df["alpha"].quantile(0.90),
                "corr_alpha_ramp": df["alpha"].corr(df["ramp"]),
                "corr_alpha_cdoc_cloud": df["alpha"].corr(df["CDOC_cloud"]),
                "corr_alpha_event_rate": df["alpha"].corr(df["event_rate"]),
                "corr_alpha_abs_error_10m": df["alpha"].corr(abs_err_10),
            })
            for ym, g in df.groupby("year_month"):
                gate_group_rows.append({"variant": args.variant, "mode": mode, "seed": seed, "group_type": "month",
                                        "group": ym, "n": len(g), "alpha_mean": g["alpha"].mean(),
                                        "alpha_std": g["alpha"].std(), "ramp_mean": g["ramp"].mean(),
                                        "cloud_mean": g["CDOC_cloud"].mean()})
            for reg, g in df.groupby("weather_regime"):
                gate_group_rows.append({"variant": args.variant, "mode": mode, "seed": seed, "group_type": "weather_regime",
                                        "group": reg, "n": len(g), "alpha_mean": g["alpha"].mean(),
                                        "alpha_std": g["alpha"].std(), "ramp_mean": g["ramp"].mean(),
                                        "cloud_mean": g["CDOC_cloud"].mean()})

    if month_rows:
        md = pd.DataFrame(month_rows)
        raw_path = os.path.join(out_dir, f"monthwise_raw_{args.variant}.csv")
        md.to_csv(raw_path, index=False)
        agg = md.groupby(["variant", "mode", "year_month", "horizon_min"], as_index=False).agg(
            n=("n", "mean"), rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"), mae_mean=("mae", "mean"), mae_std=("mae", "std")
        )
        agg_path = os.path.join(out_dir, f"monthwise_summary_{args.variant}.csv")
        agg.to_csv(agg_path, index=False)
        print(f"[analysis] month-wise summary: {agg_path}")

    if regime_rows:
        rd = pd.DataFrame(regime_rows)
        raw_path = os.path.join(out_dir, f"weather_regime_raw_{args.variant}.csv")
        rd.to_csv(raw_path, index=False)
        agg = rd.groupby(["variant", "mode", "weather_regime", "horizon_min"], as_index=False).agg(
            n=("n", "mean"), rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"), mae_mean=("mae", "mean"), mae_std=("mae", "std")
        )
        agg_path = os.path.join(out_dir, f"weather_regime_summary_{args.variant}.csv")
        agg.to_csv(agg_path, index=False)
        print(f"[analysis] weather-regime summary: {agg_path}")

    if gate_rows:
        gd = pd.DataFrame(gate_rows)
        gate_path = os.path.join(out_dir, f"gate_analysis_overall_{args.variant}.csv")
        gd.to_csv(gate_path, index=False)
        print(f"[analysis] gate overall: {gate_path}")
    if gate_group_rows:
        gg = pd.DataFrame(gate_group_rows)
        raw_path = os.path.join(out_dir, f"gate_analysis_group_raw_{args.variant}.csv")
        gg.to_csv(raw_path, index=False)
        agg = gg.groupby(["variant", "mode", "group_type", "group"], as_index=False).agg(
            n=("n", "mean"), alpha_mean=("alpha_mean", "mean"), alpha_std_across_seeds=("alpha_mean", "std"),
            ramp_mean=("ramp_mean", "mean"), cloud_mean=("cloud_mean", "mean")
        )
        agg_path = os.path.join(out_dir, f"gate_analysis_group_summary_{args.variant}.csv")
        agg.to_csv(agg_path, index=False)
        print(f"[analysis] gate group summary: {agg_path}")

    # Simple alpha scatter plot for each fusion-like prediction file, seed 0 only to avoid clutter.
    for pf in pred_files:
        if "fusion" not in os.path.basename(pf) or "seed0" not in os.path.basename(pf):
            continue
        df = pd.read_csv(pf)
        if "alpha" not in df.columns:
            continue
        plt.figure(figsize=(6, 4))
        plt.scatter(df["ramp"], df["alpha"], s=8, alpha=0.45)
        plt.xlabel("Ramp magnitude")
        plt.ylabel("Gate activation alpha")
        plt.title(os.path.basename(pf).replace(".csv", ""))
        plt.tight_layout()
        plot_path = os.path.join(out_dir, os.path.basename(pf).replace(".csv", "_alpha_vs_ramp.png"))
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f"[analysis] gate plot: {plot_path}")


def maybe_make_tables(out_dir, args):
    import matplotlib.pyplot as plt

    rows = []
    all_modes_for_tables = ["num_only", "img_only", "direct_fusion", "fusion", "fusion_pretrained"]
    for mode in all_modes_for_tables:
        files = sorted(glob(os.path.join(out_dir, f"summary_{args.variant}_{mode}_*seeds.json")))
        if not files:
            continue
        with open(files[-1], "r") as f:
            s = json.load(f)
        m = np.asarray(s.get("rmse_overall_mean", []), dtype=float)
        sd = np.asarray(s.get("rmse_overall_std", []), dtype=float)
        if len(m):
            rows.append([mode] + [f"{m[i]:.2f}±{sd[i]:.2f}" for i in range(len(m))])
    if rows:
        table_path = os.path.join(out_dir, f"table_{args.variant}_overall_rmse.csv")
        df = pd.DataFrame(rows, columns=["mode"] + [f"{h}m" for h in args.horizons_min])
        df.to_csv(table_path, index=False)
        print(f"[table] {table_path}")
        tex_path = os.path.join(out_dir, f"table_{args.variant}_overall_rmse.tex")
        df.to_latex(tex_path, index=False, escape=False,
                    caption=f"Overall test RMSE for {args.variant} on the multi-month dataset.",
                    label=f"tab:{args.variant}_overall_rmse")
        print(f"[table] {tex_path}")

    # Improvement plots for fusion-like modes if baseline exists inside summary.
    for fusion_mode in ["fusion", "fusion_pretrained"]:
        fusion_files = sorted(glob(os.path.join(out_dir, f"summary_{args.variant}_{fusion_mode}_*seeds.json")))
        if not fusion_files:
            continue
        with open(fusion_files[-1], "r") as f:
            s = json.load(f)
        if "rmse_num_overall_mean" in s:
            base = np.asarray(s["rmse_num_overall_mean"], dtype=float)
            ours = np.asarray(s["rmse_overall_mean"], dtype=float)
            impr = (base - ours) / (base + 1e-9) * 100.0
            x = np.arange(len(impr))
            plt.figure(figsize=(7, 4))
            plt.bar(x, impr)
            plt.xticks(x, [f"{h}m" for h in args.horizons_min])
            plt.ylabel("% RMSE improvement vs internal numeric branch")
            plt.title(f"{args.variant}: {fusion_mode} improvement")
            plt.tight_layout()
            p = os.path.join(out_dir, f"bar_{args.variant}_{fusion_mode}_improvement_overall.png")
            plt.savefig(p, dpi=300)
            plt.close()
            print(f"[plot] {p}")
        if "rmse_num_ramp_mean" in s:
            base = np.asarray(s["rmse_num_ramp_mean"], dtype=float)
            ours = np.asarray(s["rmse_ramp_mean"], dtype=float)
            impr = (base - ours) / (base + 1e-9) * 100.0
            x = np.arange(len(impr))
            plt.figure(figsize=(7, 4))
            plt.bar(x, impr)
            plt.xticks(x, [f"{h}m" for h in args.horizons_min])
            plt.ylabel("% RMSE improvement vs internal numeric branch")
            plt.title(f"{args.variant}: {fusion_mode} ramp-subset improvement")
            plt.tight_layout()
            p = os.path.join(out_dir, f"bar_{args.variant}_{fusion_mode}_improvement_ramp.png")
            plt.savefig(p, dpi=300)
            plt.close()
            print(f"[plot] {p}")

    summarize_prediction_files(out_dir, args)

# -----------------------------
# CLI
# -----------------------------
def parse_months(month_args):
    if not month_args:
        return DEFAULT_MONTHS
    out = []
    for x in month_args:
        # accepts YYYY-MM or YYYYMM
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
    parser.add_argument("--months", nargs="*", default=None, help="Months as YYYY-MM or YYYYMM. Default: 2025-08 2025-09 2025-11 2026-01 2026-02 2026-04 2026-05")
    parser.add_argument("--camera_suffix", type=str, default="11")
    parser.add_argument("--variant", type=str, default="v1", choices=["v1", "v2"])
    parser.add_argument("--mode", type=str, default="all", choices=["all", "all_journal", "num_only", "img_only", "direct_fusion", "fusion", "fusion_pretrained"])
    parser.add_argument("--include_pretrained", action="store_true", help="When --mode all, also run fusion_pretrained.")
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

    # Training config
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--t_steps", type=int, default=4)
    parser.add_argument("--early_stop", action="store_true", default=True)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--min_delta", type=float, default=1e-4)
    parser.add_argument("--use_huber", action="store_true", default=True)
    parser.add_argument("--huber_beta", type=float, default=1.0)
    parser.add_argument("--use_ramp_weighting", action="store_true", default=True)
    parser.add_argument("--ramp_k", type=float, default=1.5)
    parser.add_argument("--w_num_aux", type=float, default=0.2)
    parser.add_argument("--lambda_alpha_l1", type=float, default=0.10)
    parser.add_argument("--d_feat", type=int, default=128)
    parser.add_argument("--gru_h", type=int, default=128)
    parser.add_argument("--beta", type=float, default=0.95)
    parser.add_argument("--sched_factor", type=float, default=0.5)
    parser.add_argument("--sched_patience", type=int, default=6)
    # Pretrained residual-gated experiment
    parser.add_argument("--pretrain_epochs", type=int, default=40)
    parser.add_argument("--pretrain_patience", type=int, default=8)
    parser.add_argument("--pretrain_lr", type=float, default=1e-3)
    parser.add_argument("--freeze_pretrained_num", action="store_true", default=True,
                        help="Freeze the pretrained numeric branch during residual correction training.")

    args = parser.parse_args()
    args.months = parse_months(args.months)

    project_dir = args.project_dir
    zip_dir = args.zip_dir or os.path.join(project_dir, "data", "zips")
    csv_dir = args.csv_dir or os.path.join(project_dir, "data", "csv")
    cache_dir = args.cache_dir or os.path.join(project_dir, "cache")
    run_dir = args.run_dir or os.path.join(project_dir, "runs", "deterministic_7months")
    img_cache = os.path.join(cache_dir, "images")
    out_dir = ensure_dir(os.path.join(run_dir, args.variant))

    print("="*80)
    print("E-SPIKE-X deterministic 7-month experiment")
    print("project_dir:", project_dir)
    print("zip_dir:", zip_dir)
    print("csv_dir:", csv_dir)
    print("img_cache:", img_cache)
    print("out_dir:", out_dir)
    print("months:", args.months)
    print("variant:", args.variant, "mode:", args.mode, "seeds:", args.seeds)
    print("="*80)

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

    # Save manifest for reproducibility.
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
        "split": {"train": int(len(train_idx)), "val": int(len(val_idx)), "test": int(len(test_idx))},
    }
    with open(os.path.join(out_dir, f"manifest_{args.variant}.json"), "w") as f:
        json.dump(manifest, f, indent=2, default=str)

    if args.prepare_only:
        print("[prepare_only] Data preparation completed; no training run.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    if args.mode == "all":
        modes = ["num_only", "img_only", "direct_fusion", "fusion"]
        if args.include_pretrained:
            modes.append("fusion_pretrained")
    elif args.mode == "all_journal":
        modes = ["num_only", "img_only", "direct_fusion", "fusion", "fusion_pretrained"]
    else:
        modes = [args.mode]
    for mode in modes:
        results = []
        for seed in args.seeds:
            res = train_one_seed(mode, seed, X_img, X_num, Y, R, sample_dt, train_idx, val_idx, test_idx, args, variant_cfg, out_dir, device)
            results.append(res)
        summarize_mode(results, args, mode, out_dir)
    maybe_make_tables(out_dir, args)
    print("[done]")


if __name__ == "__main__":
    main()
