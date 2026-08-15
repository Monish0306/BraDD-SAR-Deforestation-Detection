"""
Phase 1 - Step 1 (CORRECTED): Dataset Inventory
Run from project root: python src/exploration/scripts/01_inventory.py

Fixes vs v1:
- Leakage check now uses alert_idx (real spatial/event key), not center_idx
  (center_idx was found to be a trivial per-row unique ID - meaningless for leakage).
- Removed the incorrect assumption that label_dates[-1] == image_dates[-1].
  Sequence length (T) also varies across samples - this is now measured, not assumed.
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


def main():
    meta = pd.read_csv(DATA_DIR / "meta_strict_split.csv")

    print("=" * 70)
    print("BASIC COUNTS")
    print("=" * 70)
    print(f"Total samples: {len(meta)}")

    print()
    print("=" * 70)
    print("SPLIT COMPARISON: close_set (naive) vs close_set_strict (leak-safe)")
    print("=" * 70)
    print("\n-- close_set (naive) --")
    print(meta["close_set"].value_counts())
    print("\n-- close_set_strict (leakage-controlled) --")
    print(meta["close_set_strict"].value_counts())
    changed = (meta["close_set"] != meta["close_set_strict"]).sum()
    print(f"\nRows where the two splits disagree: {changed} "
          f"({100 * changed / len(meta):.2f}% of dataset)")

    print()
    print("=" * 70)
    print("SAMPLING TYPE DISTRIBUTION")
    print("=" * 70)
    print(meta["sampling_type"].value_counts())

    print()
    print("=" * 70)
    print("STATE (GEOGRAPHIC) DISTRIBUTION")
    print("=" * 70)
    print(meta["state"].value_counts())

    print()
    print("=" * 70)
    print("SPATIAL LEAKAGE CHECK (using alert_idx - the real event/location key)")
    print("=" * 70)
    print(f"Unique center_idx: {meta['center_idx'].nunique()} "
          f"(== total rows -> center_idx is just a row ID, NOT usable for leakage checks)")
    print(f"Unique alert_idx: {meta['alert_idx'].nunique()}")
    repeated_alerts = (meta["alert_idx"].value_counts() > 1).sum()
    print(f"alert_idx values appearing more than once: {repeated_alerts}")

    dupe_alerts = meta.groupby("alert_idx")["close_set_strict"].nunique()
    leaking_alerts = dupe_alerts[dupe_alerts > 1]
    print(f"alert_idx values spanning MORE THAN ONE split: {len(leaking_alerts)}")
    if len(leaking_alerts) > 0:
        print("!! WARNING: close_set_strict leaks across splits when grouped by alert_idx.")
    else:
        print("OK: zero alert_idx overlap across splits. close_set_strict is genuinely "
              "leakage-safe - confirmed via the correct grouping key.")

    print()
    print("=" * 70)
    print("SEQUENCE LENGTH & LABEL-DATE POSITION CHECK (30 random files)")
    print("=" * 70)
    sample_files = meta["file"].sample(n=min(30, len(meta)), random_state=42)
    seq_lengths = []
    label_is_last_frame = []
    steps_after_label = []
    shapes = set()

    for fname in sample_files:
        data = torch.load(DATA_DIR / "Samples" / fname, map_location="cpu", weights_only=False)
        img_dates = data["image_dates"]
        label_dates = data["label_dates"]
        T = len(img_dates)
        seq_lengths.append(T)
        shapes.add(data["image"].shape[1:])  # channel/H/W should still be constant

        assert label_dates[0] == img_dates[0], f"First label date mismatch in {fname}"

        if label_dates[-1] in img_dates:
            idx = img_dates.index(label_dates[-1])
            label_is_last_frame.append(idx == T - 1)
            steps_after_label.append(T - 1 - idx)
        else:
            label_is_last_frame.append(None)
            steps_after_label.append(None)

    print(f"Sequence length (T) across sample: min={min(seq_lengths)}, "
          f"max={max(seq_lengths)}, mean={np.mean(seq_lengths):.1f}")
    print(f"-> T is VARIABLE across samples. Dataloader must pad/truncate/handle this "
          f"explicitly, not assume a fixed T.")
    print(f"Channel/H/W shape (excluding T): {shapes}")

    n_exact_last = sum(1 for x in label_is_last_frame if x is True)
    n_not_last = sum(1 for x in label_is_last_frame if x is False)
    n_not_found = sum(1 for x in label_is_last_frame if x is None)
    print(f"\nlabel_dates[-1] IS the last image frame: {n_exact_last}/{len(sample_files)}")
    print(f"label_dates[-1] is NOT the last image frame (later frames exist): "
          f"{n_not_last}/{len(sample_files)}")
    print(f"label_dates[-1] not found in image_dates at all: {n_not_found}/{len(sample_files)}")
    valid_offsets = [s for s in steps_after_label if s is not None and s > 0]
    if valid_offsets:
        print(f"When label is NOT last frame, extra steps after it: "
              f"min={min(valid_offsets)}, max={max(valid_offsets)}, "
              f"mean={np.mean(valid_offsets):.1f}")
    print("\n-> IMPORTANT: if training to predict label_dates[-1], the sequence should be "
          "TRUNCATED at that date's index, not fed the full stack - otherwise the model "
          "sees future observations it shouldn't have access to (future leakage).")

    # Save summary
    summary = {
        "total_samples": len(meta),
        "unique_alert_idx": int(meta["alert_idx"].nunique()),
        "leaking_alert_idx_count": int(len(leaking_alerts)),
        "split_counts_strict": meta["close_set_strict"].value_counts().to_dict(),
        "sampling_type_counts": meta["sampling_type"].value_counts().to_dict(),
        "state_counts": meta["state"].value_counts().to_dict(),
        "seq_length_min": int(min(seq_lengths)),
        "seq_length_max": int(max(seq_lengths)),
        "seq_length_mean": float(np.mean(seq_lengths)),
        "label_is_last_frame_count": n_exact_last,
        "label_not_last_frame_count": n_not_last,
        "label_date_not_found_count": n_not_found,
    }
    with open(OUT_DIR / "inventory_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nSaved summary -> {OUT_DIR / 'inventory_summary.json'}")


if __name__ == "__main__":
    main()