"""
Phase 1 - Step 1: Dataset Inventory
Run from project root: python src/exploration/scripts/01_inventory.py
"""
import sys
from pathlib import Path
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
    print("-> These are the samples that WOULD have leaked under the naive split.")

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
    print("SPATIAL LEAKAGE CHECK: does the same center_idx appear in >1 split?")
    print("=" * 70)
    leak_check = meta.groupby("center_idx")["close_set_strict"].nunique()
    leaking_centers = leak_check[leak_check > 1]
    print(f"Unique center_idx values: {meta['center_idx'].nunique()}")
    print(f"center_idx values appearing in MORE THAN ONE split (close_set_strict): "
          f"{len(leaking_centers)}")
    if len(leaking_centers) > 0:
        print("!! WARNING: close_set_strict still has spatial leakage. "
              "Do not use it as-is — see notes below.")
    else:
        print("OK: close_set_strict has zero center_idx overlap across splits. "
              "Safe to use as the primary split.")

    print()
    print("=" * 70)
    print("SAMPLE TENSOR SHAPE CONSISTENCY (checking 20 random files)")
    print("=" * 70)
    sample_files = meta["file"].sample(n=min(20, len(meta)), random_state=42)
    shapes = set()
    n_timesteps = set()
    for fname in sample_files:
        data = torch.load(DATA_DIR / "Samples" / fname, map_location="cpu", weights_only=False)
        shapes.add(tuple(data["image"].shape))
        n_timesteps.add(len(data["image_dates"]))
        assert tuple(data["label"].shape[-2:]) == tuple(data["image"].shape[-2:]), \
            f"Spatial size mismatch in {fname}"
        assert data["label_dates"][0] == data["image_dates"][0], \
            f"First label date != first image date in {fname}"
        assert data["label_dates"][-1] == data["image_dates"][-1], \
            f"Last label date != last image date in {fname}"
    print(f"Unique image shapes seen: {shapes}")
    print(f"Unique time-step counts seen: {n_timesteps}")
    if len(shapes) == 1 and len(n_timesteps) == 1:
        print("OK: shapes are fully consistent across sampled files.")
    else:
        print("!! WARNING: inconsistent shapes/timestep counts across samples — "
              "the dataloader will need to handle variable-length sequences.")

    # Save summary
    summary = {
        "total_samples": len(meta),
        "unique_center_idx": int(meta["center_idx"].nunique()),
        "leaking_center_idx_count": int(len(leaking_centers)),
        "split_counts_strict": meta["close_set_strict"].value_counts().to_dict(),
        "sampling_type_counts": meta["sampling_type"].value_counts().to_dict(),
        "state_counts": meta["state"].value_counts().to_dict(),
    }
    import json
    with open(OUT_DIR / "inventory_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\nSaved summary -> {OUT_DIR / 'inventory_summary.json'}")


if __name__ == "__main__":
    main()