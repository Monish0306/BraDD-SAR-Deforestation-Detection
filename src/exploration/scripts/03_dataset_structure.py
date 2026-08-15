"""
Phase 1 - Step 3: Dataset Structure (formal consolidation)
Confirms tile shape/channel consistency, sequence-length distribution, and
acquisition cadence across a larger sample than the earlier ad-hoc checks.
Run from project root: python src/exploration/scripts/03_dataset_structure.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "BraDD-S1TS"
OUT_DIR = PROJECT_ROOT / "results" / "exploration" / "metadata"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_SAMPLE = 800


def main():
    meta = pd.read_csv(DATA_DIR / "meta_strict_split.csv")
    sample = meta.sample(n=min(N_SAMPLE, len(meta)), random_state=7)

    shapes = set()
    dtypes_img = set()
    dtypes_label = set()
    seq_lengths = []
    gaps_days = []
    nan_or_inf_found = []

    for fname in sample["file"]:
        data = torch.load(DATA_DIR / "Samples" / fname, map_location="cpu", weights_only=False)
        img = data["image"]
        label = data["label"]
        dates = data["image_dates"]

        shapes.add(tuple(img.shape[1:]))         # (C, H, W), excluding T
        dtypes_img.add(str(img.dtype))
        dtypes_label.add(str(label.dtype))
        seq_lengths.append(len(dates))

        gaps = [(dates[i + 1] - dates[i]).days for i in range(len(dates) - 1)]
        gaps_days.extend(gaps)

        if torch.isnan(img).any() or torch.isinf(img).any():
            nan_or_inf_found.append(fname)

    print("=" * 70)
    print(f"TILE SHAPE / DTYPE CONSISTENCY ({len(sample)} samples)")
    print("=" * 70)
    print(f"Unique (C, H, W) shapes: {shapes}")
    print(f"Unique image dtypes: {dtypes_img}")
    print(f"Unique label dtypes: {dtypes_label}")
    print(f"Samples with NaN/Inf in image data: {len(nan_or_inf_found)}")
    if nan_or_inf_found:
        print(f"  -> Flagged files: {nan_or_inf_found[:10]}")

    print()
    print("=" * 70)
    print("SEQUENCE LENGTH DISTRIBUTION")
    print("=" * 70)
    seq_lengths = np.array(seq_lengths)
    print(f"min={seq_lengths.min()}, max={seq_lengths.max()}, "
          f"mean={seq_lengths.mean():.1f}, median={np.median(seq_lengths):.0f}")
    print(f"5th pct: {np.percentile(seq_lengths, 5):.0f}, "
          f"95th pct: {np.percentile(seq_lengths, 95):.0f}")

    print()
    print("=" * 70)
    print("ACQUISITION CADENCE (days between consecutive images)")
    print("=" * 70)
    gaps_days = np.array(gaps_days)
    print(f"min={gaps_days.min()}, max={gaps_days.max()}, "
          f"mean={gaps_days.mean():.1f}, median={np.median(gaps_days):.0f}")
    print("-> Sentinel-1 nominal revisit is ~12 days; large max gaps indicate "
          "missing acquisitions (data gaps) the dataloader should tolerate, "
          "not assume uniform spacing.")

    summary = {
        "n_checked": len(sample),
        "unique_shapes": [list(s) for s in shapes],
        "seq_len_min": int(seq_lengths.min()),
        "seq_len_max": int(seq_lengths.max()),
        "seq_len_mean": float(seq_lengths.mean()),
        "seq_len_p5": float(np.percentile(seq_lengths, 5)),
        "seq_len_p95": float(np.percentile(seq_lengths, 95)),
        "cadence_min_days": int(gaps_days.min()),
        "cadence_max_days": int(gaps_days.max()),
        "cadence_mean_days": float(gaps_days.mean()),
        "nan_inf_file_count": len(nan_or_inf_found),
    }
    with open(OUT_DIR / "dataset_structure_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved -> {OUT_DIR / 'dataset_structure_summary.json'}")


if __name__ == "__main__":
    main()