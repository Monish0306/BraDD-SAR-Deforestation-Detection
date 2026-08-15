"""
Phase 1 - Step 4: Dataset Audit (formal consolidation)
Consolidates the spatial-leakage audit and adds label-integrity checks:
label value validity, baseline-vs-final consistency, and suspicious/corrupt
samples. This is the "sign-off" script before Phase 1 is declared complete.
Run from project root: python src/exploration/scripts/04_dataset_audit.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "BraDD-S1TS"
OUT_DIR = PROJECT_ROOT / "results" / "exploration" / "audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_SAMPLE = 800


def main():
    meta = pd.read_csv(DATA_DIR / "meta_strict_split.csv")

    # ---- 1. Spatial leakage audit (formal re-confirmation) ----
    print("=" * 70)
    print("SPATIAL LEAKAGE AUDIT (alert_idx grouping)")
    print("=" * 70)
    dupe_alerts = meta.groupby("alert_idx")["close_set_strict"].nunique()
    leaking_alerts = dupe_alerts[dupe_alerts > 1]
    print(f"Total alert_idx groups: {meta['alert_idx'].nunique()}")
    print(f"Groups spanning more than one split: {len(leaking_alerts)}")
    leakage_verdict = "PASS - no leakage" if len(leaking_alerts) == 0 else "FAIL - leakage found"
    print(f"Verdict: {leakage_verdict}")

    # ---- 2. Label integrity checks ----
    print()
    print("=" * 70)
    print(f"LABEL INTEGRITY CHECKS ({N_SAMPLE} samples)")
    print("=" * 70)
    sample = meta.sample(n=min(N_SAMPLE, len(meta)), random_state=99)

    bad_label_values = []
    shrinking_disturbance = []  # cases where final label has FEWER positive pixels than baseline
    label_shape_mismatch = []
    corrupt_files = []

    for fname in sample["file"]:
        try:
            data = torch.load(DATA_DIR / "Samples" / fname, map_location="cpu", weights_only=False)
        except Exception as e:
            corrupt_files.append((fname, str(e)))
            continue

        label = data["label"]
        img = data["image"]

        unique_vals = torch.unique(label).tolist()
        if not set(unique_vals).issubset({0, 1}):
            bad_label_values.append((fname, unique_vals))

        if label.shape[-2:] != img.shape[-2:]:
            label_shape_mismatch.append(fname)

        base_pos = (label[0] == 1).sum().item()
        final_pos = (label[-1] == 1).sum().item()
        if final_pos < base_pos:
            shrinking_disturbance.append((fname, base_pos, final_pos))

    print(f"Corrupt / unreadable files: {len(corrupt_files)}")
    if corrupt_files:
        print(f"  -> {corrupt_files[:5]}")
    print(f"Labels with values outside {{0, 1}}: {len(bad_label_values)}")
    if bad_label_values:
        print(f"  -> {bad_label_values[:5]}")
    print(f"Label/image spatial shape mismatches: {len(label_shape_mismatch)}")
    print(f"Samples where final label has FEWER positive pixels than baseline: "
          f"{len(shrinking_disturbance)} / {len(sample)} "
          f"({100 * len(shrinking_disturbance) / len(sample):.1f}%)")
    print("-> Some shrinkage is expected (label noise, regrowth between baseline "
          "and re-check). A high rate would suggest label quality issues worth "
          "flagging in the final report; a low rate is normal.")

    verdict = {
        "leakage_check": leakage_verdict,
        "n_checked": len(sample),
        "corrupt_files": len(corrupt_files),
        "bad_label_values": len(bad_label_values),
        "shape_mismatches": len(label_shape_mismatch),
        "shrinking_disturbance_count": len(shrinking_disturbance),
        "shrinking_disturbance_pct": 100 * len(shrinking_disturbance) / len(sample),
    }
    with open(OUT_DIR / "dataset_audit_summary.json", "w") as f:
        json.dump(verdict, f, indent=2)
    print(f"\nSaved -> {OUT_DIR / 'dataset_audit_summary.json'}")

    print()
    print("=" * 70)
    print("PHASE 1 SIGN-OFF")
    print("=" * 70)
    all_clear = (len(leaking_alerts) == 0 and len(corrupt_files) == 0
                 and len(bad_label_values) == 0 and len(label_shape_mismatch) == 0)
    if all_clear:
        print("All structural and leakage checks PASSED. Phase 1 is complete.")
    else:
        print("One or more checks FAILED - review before proceeding to Phase 3.")


if __name__ == "__main__":
    main()