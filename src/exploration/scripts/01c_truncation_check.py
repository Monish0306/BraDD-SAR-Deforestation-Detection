"""
Phase 1 - Step 1c: Nearest-date truncation check
Determines, for every sample, the correct index to truncate the image sequence at
(last image_date <= label_dates[-1]) so no future observation leaks into training.
Run from project root: python src/exploration/scripts/01c_truncation_check.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from bisect import bisect_right

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "BraDD-S1TS"
OUT_DIR = PROJECT_ROOT / "results" / "exploration" / "metadata"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_CHECK = 500  # bump to full 25988 later if this looks good; slow to run on everything


def truncation_index(image_dates, label_date):
    """Return index of the last image_date that is <= label_date.
    Returns None if every image_date is after label_date (shouldn't happen, but check)."""
    idx = bisect_right(image_dates, label_date) - 1
    return idx if idx >= 0 else None


def main():
    meta = pd.read_csv(DATA_DIR / "meta_strict_split.csv")
    sample = meta.sample(n=min(N_CHECK, len(meta)), random_state=42)

    trunc_lengths = []
    original_lengths = []
    steps_dropped = []
    zero_valid_before_label = 0
    exact_match_count = 0

    for fname in sample["file"]:
        data = torch.load(DATA_DIR / "Samples" / fname, map_location="cpu", weights_only=False)
        img_dates = data["image_dates"]
        label_date = data["label_dates"][-1]

        idx = truncation_index(img_dates, label_date)
        if idx is None:
            zero_valid_before_label += 1
            continue

        if img_dates[idx] == label_date:
            exact_match_count += 1

        T_original = len(img_dates)
        T_truncated = idx + 1  # inclusive
        original_lengths.append(T_original)
        trunc_lengths.append(T_truncated)
        steps_dropped.append(T_original - T_truncated)

    print("=" * 70)
    print(f"TRUNCATION CHECK ({len(sample)} samples)")
    print("=" * 70)
    print(f"Samples with NO valid image before/at label date: {zero_valid_before_label} "
          f"(should be 0 - investigate if not)")
    print(f"Samples where nearest-before match == exact label date: "
          f"{exact_match_count}/{len(trunc_lengths)}")
    print()
    print(f"Original sequence length T: min={min(original_lengths)}, "
          f"max={max(original_lengths)}, mean={np.mean(original_lengths):.1f}")
    print(f"Truncated sequence length T: min={min(trunc_lengths)}, "
          f"max={max(trunc_lengths)}, mean={np.mean(trunc_lengths):.1f}")
    print(f"Steps dropped per sample: min={min(steps_dropped)}, "
          f"max={max(steps_dropped)}, mean={np.mean(steps_dropped):.1f}")
    print()
    print("-> This truncated-length distribution is what the dataloader needs to pad to "
          "(use max, or a fixed cap with padding/masking for outliers).")

    summary = {
        "n_checked": len(sample),
        "zero_valid_before_label": zero_valid_before_label,
        "exact_match_count": exact_match_count,
        "truncated_T_min": int(min(trunc_lengths)),
        "truncated_T_max": int(max(trunc_lengths)),
        "truncated_T_mean": float(np.mean(trunc_lengths)),
    }
    with open(OUT_DIR / "truncation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved -> {OUT_DIR / 'truncation_summary.json'}")


if __name__ == "__main__":
    main()