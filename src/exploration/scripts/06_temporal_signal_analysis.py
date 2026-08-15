"""
Phase 2 - Step 2: Temporal Backscatter Signal Analysis
For samples with real deforestation (sampling_type == 'positive'), measures
mean VV and VH backscatter over time, separately inside vs outside the
labeled deforestation area, and quantifies which polarization shows a
stronger/clearer drop around the alert date.
Run from project root: python src/exploration/scripts/06_temporal_signal_analysis.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from bisect import bisect_right

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "BraDD-S1TS"
PLOT_DIR = PROJECT_ROOT / "results" / "exploration" / "plots"
META_DIR = PROJECT_ROOT / "results" / "exploration" / "metadata"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

N_SAMPLES = 40  # positive samples to analyze for the quantitative summary
N_PLOT_EXAMPLES = 4  # how many individual time-series plots to save


def truncation_index(image_dates, label_date):
    idx = bisect_right(image_dates, label_date) - 1
    return idx if idx >= 0 else len(image_dates) - 1


def analyze_sample(fname):
    data = torch.load(DATA_DIR / "Samples" / fname, map_location="cpu", weights_only=False)
    img = data["image"].numpy()          # (T, 2, H, W)
    label = data["label"].numpy()[-1]    # final label, (H, W)
    dates = data["image_dates"]
    end_idx = truncation_index(dates, data["label_dates"][-1])

    inside_mask = label == 1
    outside_mask = label == 0
    if inside_mask.sum() == 0 or outside_mask.sum() == 0:
        return None  # no positive pixels, or fully-positive tile (no "outside" to compare) - skip

    vv_series = img[: end_idx + 1, 0, :, :]
    vh_series = img[: end_idx + 1, 1, :, :]
    used_dates = dates[: end_idx + 1]

    vv_in = vv_series[:, inside_mask].mean(axis=1)
    vv_out = vv_series[:, outside_mask].mean(axis=1)
    vh_in = vh_series[:, inside_mask].mean(axis=1)
    vh_out = vh_series[:, outside_mask].mean(axis=1)

    # "drop" = mean of last 3 obs minus mean of first 3 obs, inside the label area
    vv_drop = vv_in[:3].mean() - vv_in[-3:].mean()
    vh_drop = vh_in[:3].mean() - vh_in[-3:].mean()
    # same for outside (should be near zero / much smaller if signal is real)
    vv_drop_out = vv_out[:3].mean() - vv_out[-3:].mean()
    vh_drop_out = vh_out[:3].mean() - vh_out[-3:].mean()

    return {
        "dates": used_dates, "vv_in": vv_in, "vv_out": vv_out,
        "vh_in": vh_in, "vh_out": vh_out,
        "vv_drop": vv_drop, "vh_drop": vh_drop,
        "vv_drop_out": vv_drop_out, "vh_drop_out": vh_drop_out,
    }


def plot_example(fname, result, save_path):
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axes[0].plot(result["dates"], result["vv_in"], label="inside label (VV)", color="crimson")
    axes[0].plot(result["dates"], result["vv_out"], label="outside label (VV)", color="steelblue")
    axes[0].set_ylabel("VV (dB)")
    axes[0].legend()
    axes[0].set_title(f"{fname}")

    axes[1].plot(result["dates"], result["vh_in"], label="inside label (VH)", color="crimson")
    axes[1].plot(result["dates"], result["vh_out"], label="outside label (VH)", color="steelblue")
    axes[1].set_ylabel("VH (dB)")
    axes[1].set_xlabel("Date")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=110)
    plt.close(fig)


def main():
    meta = pd.read_csv(DATA_DIR / "meta_strict_split.csv")
    positives = meta[meta["sampling_type"] == "positive"]
    sample = positives.sample(n=min(N_SAMPLES, len(positives)), random_state=3)

    vv_drops, vh_drops = [], []
    vv_drops_out, vh_drops_out = [], []
    plotted = 0
    skipped = 0

    for fname in sample["file"]:
        result = analyze_sample(fname)
        if result is None:
            skipped += 1
            continue
        vv_drops.append(result["vv_drop"])
        vh_drops.append(result["vh_drop"])
        vv_drops_out.append(result["vv_drop_out"])
        vh_drops_out.append(result["vh_drop_out"])

        if plotted < N_PLOT_EXAMPLES:
            plot_example(fname, result, PLOT_DIR / f"temporal_signal_{fname.replace('.pt', '.png')}")
            plotted += 1

    vv_drops = np.array(vv_drops)
    vh_drops = np.array(vh_drops)
    vv_drops_out = np.array(vv_drops_out)
    vh_drops_out = np.array(vh_drops_out)

    print("=" * 70)
    print(f"BACKSCATTER DROP ANALYSIS ({len(vv_drops)} positive samples, "
          f"{skipped} skipped - fully positive/negative tiles)")
    print("=" * 70)
    print("Drop = mean(first 3 obs) - mean(last 3 obs). Positive value = backscatter fell.")
    print()
    print(f"VV drop INSIDE deforestation area:  mean={vv_drops.mean():.3f} dB, "
          f"std={vv_drops.std():.3f}, %positive={100*(vv_drops>0).mean():.1f}%")
    print(f"VH drop INSIDE deforestation area:  mean={vh_drops.mean():.3f} dB, "
          f"std={vh_drops.std():.3f}, %positive={100*(vh_drops>0).mean():.1f}%")
    print()
    print(f"VV drop OUTSIDE (stable forest):    mean={vv_drops_out.mean():.3f} dB, "
          f"std={vv_drops_out.std():.3f}")
    print(f"VH drop OUTSIDE (stable forest):    mean={vh_drops_out.mean():.3f} dB, "
          f"std={vh_drops_out.std():.3f}")
    print()
    print(f"Signal-to-background ratio (mean inside drop / mean outside drop):")
    print(f"  VV: {vv_drops.mean() / (abs(vv_drops_out.mean()) + 1e-6):.2f}x")
    print(f"  VH: {vh_drops.mean() / (abs(vh_drops_out.mean()) + 1e-6):.2f}x")
    print()
    print("-> Whichever channel has the LARGER inside-drop AND the larger "
          "signal-to-background ratio is the more reliable change indicator "
          "in this dataset. This tells us how to weight VV vs VH in Phase 4 "
          "feature engineering, based on evidence, not just general SAR theory.")

    summary = {
        "n_analyzed": int(len(vv_drops)),
        "vv_drop_inside_mean": float(vv_drops.mean()),
        "vh_drop_inside_mean": float(vh_drops.mean()),
        "vv_drop_outside_mean": float(vv_drops_out.mean()),
        "vh_drop_outside_mean": float(vh_drops_out.mean()),
        "vv_signal_to_background": float(vv_drops.mean() / (abs(vv_drops_out.mean()) + 1e-6)),
        "vh_signal_to_background": float(vh_drops.mean() / (abs(vh_drops_out.mean()) + 1e-6)),
    }
    with open(META_DIR / "temporal_signal_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved -> {META_DIR / 'temporal_signal_summary.json'}")
    print(f"Saved {plotted} example time-series plots -> {PLOT_DIR}")


if __name__ == "__main__":
    main()