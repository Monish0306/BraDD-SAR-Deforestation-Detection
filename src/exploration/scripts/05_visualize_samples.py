"""
Phase 2 - Step 1: Visual Sample Audit
Renders VV, VH, and a false-color composite at multiple time steps around the
label date, with the ground-truth mask overlaid, for a handful of samples per
sampling_type. This is the first real look at what the SAR signal + label
actually look like together.

Run from project root: python src/exploration/scripts/05_visualize_samples.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from bisect import bisect_right

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "BraDD-S1TS"
OUT_DIR = PROJECT_ROOT / "results" / "exploration" / "visualizations"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_PER_TYPE = 3
TYPES_TO_SHOW = ["positive", "oldDeforest", "forest", "boundary"]


def truncation_index(image_dates, label_date):
    idx = bisect_right(image_dates, label_date) - 1
    return idx if idx >= 0 else len(image_dates) - 1


def db_to_display(band, vmin=-25, vmax=0):
    """Clip and rescale a dB band to 0-1 for display."""
    clipped = np.clip(band, vmin, vmax)
    return (clipped - vmin) / (vmax - vmin)


def plot_sample(fname, sampling_type, save_path):
    data = torch.load(DATA_DIR / "Samples" / fname, map_location="cpu", weights_only=False)
    img = data["image"].numpy()          # (T, 2, H, W)
    label = data["label"].numpy()         # (2, H, W)
    img_dates = data["image_dates"]
    label_date = data["label_dates"][-1]

    end_idx = truncation_index(img_dates, label_date)
    # pick 3 time points: early, mid, at-label
    idxs = sorted(set([0, end_idx // 2, end_idx]))

    fig, axes = plt.subplots(2, len(idxs) + 1, figsize=(4 * (len(idxs) + 1), 8))

    for col, t in enumerate(idxs):
        vv = db_to_display(img[t, 0])
        vh = db_to_display(img[t, 1], vmin=-30, vmax=-5)
        axes[0, col].imshow(vv, cmap="gray")
        axes[0, col].set_title(f"VV  t={img_dates[t]}")
        axes[0, col].axis("off")
        axes[1, col].imshow(vh, cmap="gray")
        axes[1, col].set_title(f"VH  t={img_dates[t]}")
        axes[1, col].axis("off")

    # last column: final label mask overlaid on the at-label VH frame
    vh_final = db_to_display(img[end_idx, 1], vmin=-30, vmax=-5)
    axes[0, -1].imshow(vh_final, cmap="gray")
    axes[0, -1].imshow(label[0], cmap="Reds", alpha=0.4)
    axes[0, -1].set_title(f"Baseline label overlay")
    axes[0, -1].axis("off")

    axes[1, -1].imshow(vh_final, cmap="gray")
    axes[1, -1].imshow(label[-1], cmap="Reds", alpha=0.4)
    axes[1, -1].set_title(f"Final label overlay ({label_date})")
    axes[1, -1].axis("off")

    fig.suptitle(f"{fname}  |  type={sampling_type}  |  T={len(img_dates)}", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main():
    meta = pd.read_csv(DATA_DIR / "meta_strict_split.csv")

    for stype in TYPES_TO_SHOW:
        subset = meta[meta["sampling_type"] == stype]
        chosen = subset.sample(n=min(N_PER_TYPE, len(subset)), random_state=42)
        type_dir = OUT_DIR / stype
        type_dir.mkdir(exist_ok=True)
        for _, row in chosen.iterrows():
            save_path = type_dir / f"{row['file'].replace('.pt', '.png')}"
            plot_sample(row["file"], stype, save_path)
            print(f"Saved {save_path}")

    print(f"\nDone. Open the PNGs in {OUT_DIR} and look for:")
    print("1. Does VH visibly darken (backscatter drop) inside the red label overlay,")
    print("   compared to outside it, in the 'positive' samples?")
    print("2. Do 'forest' samples show no clear change pattern across time?")
    print("3. Does 'oldDeforest' already show a cleared/dark area even at t=0")
    print("   (i.e. disturbance predates this time series, not something to 'detect')?")
    print("4. Any visibly misaligned or noisy-looking labels? Flag file names if so.")


if __name__ == "__main__":
    main()