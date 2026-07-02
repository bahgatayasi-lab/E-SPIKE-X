# -*- coding: utf-8 -*-
"""
Generate ASI image + DVS-style event representation example for E-SPIKE-X.

This script creates a compact 4-panel figure:
(a) ASI frame at t-1
(b) ASI frame at t
(c) Positive event map e+
(d) Negative event map e-

Expected Colab/Drive layout:
    /content/drive/MyDrive/E-SPIKE-X/cache/images/YYYYMMDD/*.jpg

Run in Colab:
    from google.colab import drive
    drive.mount('/content/drive')

    !python /content/drive/MyDrive/E-SPIKE-X/code/generate_asi_event_example.py \
        --project_dir /content/drive/MyDrive/E-SPIKE-X \
        --theta 0.08

Optional:
    --day 20260516
    --camera_suffix 11
"""

import os
import re
import argparse
import datetime as dt
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


def parse_ts_from_name(path, camera_suffix="11"):
    name = Path(path).name
    pat = re.compile(rf"(\d{{14}})_{re.escape(str(camera_suffix))}\.jpg$", re.IGNORECASE)
    m = pat.match(name)
    if not m:
        return None
    return dt.datetime.strptime(m.group(1), "%Y%m%d%H%M%S")


def load_gray(path, img_size=256):
    im = Image.open(path).convert("L").resize((img_size, img_size), Image.BILINEAR)
    return np.asarray(im, dtype=np.float32) / 255.0


def find_candidate_pairs(image_root, camera_suffix="11", day=None, max_gap_min=20):
    image_root = Path(image_root)
    if day:
        files = sorted((image_root / day).glob(f"*_{camera_suffix}.jpg"))
    else:
        files = sorted(image_root.glob(f"*/*_{camera_suffix}.jpg"))

    rows = []
    for p in files:
        ts = parse_ts_from_name(p, camera_suffix)
        if ts is not None:
            rows.append((ts, p))
    rows = sorted(rows, key=lambda x: x[0])

    pairs = []
    for (ts0, p0), (ts1, p1) in zip(rows[:-1], rows[1:]):
        gap = (ts1 - ts0).total_seconds() / 60.0
        if 0 < gap <= max_gap_min:
            pairs.append((ts0, p0, ts1, p1))
    return pairs


def choose_high_event_pair(pairs, img_size=128, sample_limit=800):
    """Choose pair with largest mean absolute image difference.

    This avoids needing GHI values and usually selects a visually dynamic cloud transition.
    """
    if not pairs:
        raise RuntimeError("No valid consecutive ASI image pairs found.")

    # To avoid slow full scan on huge datasets, sample uniformly if many pairs exist.
    if len(pairs) > sample_limit:
        idx = np.linspace(0, len(pairs) - 1, sample_limit).astype(int)
        scan_pairs = [pairs[i] for i in idx]
    else:
        scan_pairs = pairs

    best = None
    best_score = -1
    for item in scan_pairs:
        ts0, p0, ts1, p1 = item
        try:
            a = load_gray(p0, img_size=img_size)
            b = load_gray(p1, img_size=img_size)
        except Exception:
            continue
        score = float(np.mean(np.abs(b - a)))
        if score > best_score:
            best_score = score
            best = item
    if best is None:
        raise RuntimeError("Could not load any candidate image pair.")
    return best, best_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_dir", type=str, default="/content/drive/MyDrive/E-SPIKE-X")
    parser.add_argument("--image_root", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--camera_suffix", type=str, default="11")
    parser.add_argument("--theta", type=float, default=0.08)
    parser.add_argument("--day", type=str, default=None, help="Optional day folder, e.g., 20260516")
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--scan_size", type=int, default=128)
    parser.add_argument("--max_gap_min", type=int, default=20)
    args = parser.parse_args()

    project_dir = Path(args.project_dir)
    image_root = Path(args.image_root) if args.image_root else project_dir / "cache" / "images"
    out_dir = Path(args.out_dir) if args.out_dir else project_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = find_candidate_pairs(
        image_root=image_root,
        camera_suffix=args.camera_suffix,
        day=args.day,
        max_gap_min=args.max_gap_min,
    )
    print(f"Found {len(pairs)} candidate consecutive image pairs.")

    (ts0, p0, ts1, p1), score = choose_high_event_pair(pairs, img_size=args.scan_size)
    print(f"Selected pair:")
    print(f"  t-1: {ts0} | {p0}")
    print(f"  t  : {ts1} | {p1}")
    print(f"  mean absolute image difference: {score:.4f}")

    img0 = load_gray(p0, img_size=args.img_size)
    img1 = load_gray(p1, img_size=args.img_size)
    diff = img1 - img0
    e_pos = diff > args.theta
    e_neg = diff < -args.theta

    # Use masked arrays so non-event pixels appear white.
    pos_map = np.ma.masked_where(~e_pos, e_pos.astype(float))
    neg_map = np.ma.masked_where(~e_neg, e_neg.astype(float))

    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.8))

    axes[0].imshow(img0, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(r"ASI frame $t-1$", fontsize=12)

    axes[1].imshow(img1, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title(r"ASI frame $t$", fontsize=12)

    axes[2].imshow(pos_map, cmap="Reds", vmin=0, vmax=1)
    axes[2].set_title(r"Positive events $e^+$", fontsize=12)

    axes[3].imshow(neg_map, cmap="Blues", vmin=0, vmax=1)
    axes[3].set_title(r"Negative events $e^-$", fontsize=12)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        rf"DVS-style ASI event encoding example ($\theta={args.theta}$)",
        fontsize=14,
        y=1.03,
    )
    fig.tight_layout()

    out_png = out_dir / "fig_asi_event_encoding_example.png"
    out_pdf = out_dir / "fig_asi_event_encoding_example.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved:")
    print(out_png)
    print(out_pdf)

    # Save LaTeX snippet
    tex = r"""
\begin{figure*}[!t]
\centering
\includegraphics[width=0.95\textwidth]{figures/fig_asi_event_encoding_example.pdf}
\caption{Example of DVS-style ASI event encoding. Two consecutive grayscale ASI frames are differenced to obtain positive events $e^+=\mathbb{I}(\Delta I>\theta)$ and negative events $e^-=\mathbb{I}(\Delta I<-\theta)$. The event maps emphasize local intensity transitions caused by cloud motion and illumination changes, providing a sparse visual representation for the spiking image encoder.}
\label{fig:asi_event_encoding_example}
\end{figure*}
"""
    tex_path = out_dir / "latex_snippet_asi_event_encoding_example.tex"
    tex_path.write_text(tex, encoding="utf-8")
    print(tex_path)


if __name__ == "__main__":
    main()
