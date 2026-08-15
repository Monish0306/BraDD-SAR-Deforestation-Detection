"""
Phase 1 - Step 2: Metadata & Label Analysis (class imbalance, value ranges)
Run from project root: python src/exploration/scripts/02_metadata_analysis.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "BraDD-S1TS"
OUT_DIR = PROJECT_ROOT / "results" / "exploration"
(OUT_DIR / "metadata").mkdir(parents=True, exist_ok=True)
(OUT_DIR / "plots").mkdir(parents=True, exist_ok=True)

N_SAMPLE = 1500  # subset for speed; bump up later if you want full-dataset stats


def main():
    meta = pd.read_csv(DATA_DIR / "meta_strict_split.csv")

    # Only analyze the TRAIN split so stats reflect what the model will actually train on
    train_meta = meta[meta["close_set_strict"] == "train"]
    sample = train_meta.sample(n=min(N_SAMPLE, len(train_meta)), random_state=42)

    print("=" * 70)
    print(f"CLASS IMBALANCE ANALYSIS (label[-1], {len(sample)} train samples)")
    print("=" * 70)

    total_pixels = 0
    positive_pixels = 0
    per_sample_positive_frac = []

    vv_vals, vh_vals = [], []

    for fname in sample["file"]:
        data = torch.load(DATA_DIR / "Samples" / fname, map_location="cpu", weights_only=False)
        # label[-1] = final-date label (the "current state" mask, matches last image date)
        final_label = data["label"][-1]
        n_pos = (final_label == 1).sum().item()
        n_total = final_label.numel()
        total_pixels += n_total
        positive_pixels += n_pos
        per_sample_positive_frac.append(n_pos / n_total)

        img = data["image"]  # (T, 2, H, W)
        vv_vals.append(img[:, 0, :, :].flatten())
        vh_vals.append(img[:, 1, :, :].flatten())

    overall_ratio = positive_pixels / total_pixels
    print(f"Overall positive-pixel ratio (final label): {overall_ratio:.4%}")
    print(f"Mean per-sample positive fraction: {np.mean(per_sample_positive_frac):.4%}")
    print(f"Samples with ZERO positive pixels: "
          f"{sum(1 for f in per_sample_positive_frac if f == 0)} / {len(sample)}")
    print(f"Samples that are 100% positive: "
          f"{sum(1 for f in per_sample_positive_frac if f == 1.0)} / {len(sample)}")

    print()
    print("=" * 70)
    print("CHANGE ANALYSIS: label[0] (baseline) vs label[-1] (final)")
    print("=" * 70)
    change_fracs = []
    for fname in sample["file"].iloc[:300]:  # smaller subset, this loop re-loads files
        data = torch.load(DATA_DIR / "Samples" / fname, map_location="cpu", weights_only=False)
        base, final = data["label"][0], data["label"][-1]
        changed = (base != final).sum().item()
        change_fracs.append(changed / base.numel())
    print(f"Mean fraction of pixels that CHANGE between baseline and final label: "
          f"{np.mean(change_fracs):.4%}")
    print("-> If this is close to the positive-pixel ratio above, label[-1] is "
          "essentially a change mask already. If much smaller, baseline label[0] "
          "already contains substantial positive area (pre-existing disturbance).")

    print()
    print("=" * 70)
    print("VALUE DISTRIBUTION (VV / VH, dB) - train split sample")
    print("=" * 70)
    vv_all = torch.cat(vv_vals).numpy()
    vh_all = torch.cat(vh_vals).numpy()
    for name, arr in [("VV", vv_all), ("VH", vh_all)]:
        print(f"{name}: mean={arr.mean():.4f}, std={arr.std():.4f}, "
              f"min={arr.min():.4f}, max={arr.max():.4f}, "
              f"p1={np.percentile(arr, 1):.4f}, p99={np.percentile(arr, 99):.4f}")

    stats = torch.load(DATA_DIR / "close_stats.pt", map_location="cpu", weights_only=False)
    print(f"\nclose_stats.pt says: mean={stats['mean'].tolist()}, std={stats['std'].tolist()}")
    print("Compare these to the computed values above — if close, close_stats.pt "
          "is safe to reuse for normalization. If very different, recompute your "
          "own train-only stats instead.")

    # Save everything
    summary = {
        "n_samples_analyzed": len(sample),
        "overall_positive_pixel_ratio": overall_ratio,
        "mean_per_sample_positive_fraction": float(np.mean(per_sample_positive_frac)),
        "zero_positive_samples": sum(1 for f in per_sample_positive_frac if f == 0),
        "fully_positive_samples": sum(1 for f in per_sample_positive_frac if f == 1.0),
        "mean_baseline_to_final_change_fraction": float(np.mean(change_fracs)),
        "vv_stats": {"mean": float(vv_all.mean()), "std": float(vv_all.std()),
                     "min": float(vv_all.min()), "max": float(vv_all.max())},
        "vh_stats": {"mean": float(vh_all.mean()), "std": float(vh_all.std()),
                     "min": float(vh_all.min()), "max": float(vh_all.max())},
        "close_stats_pt": {"mean": stats["mean"].tolist(), "std": stats["std"].tolist()},
    }
    with open(OUT_DIR / "metadata" / "class_imbalance_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary -> {OUT_DIR / 'metadata' / 'class_imbalance_summary.json'}")


if __name__ == "__main__":
    main()