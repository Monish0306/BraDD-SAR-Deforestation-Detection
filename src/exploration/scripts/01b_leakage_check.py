"""
Phase 1 - diagnostic: check alert_idx leakage, inspect date-mismatch sample
Run from project root: python src/exploration/scripts/01b_leakage_check.py
"""
from pathlib import Path
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "BraDD-S1TS"


def main():
    meta = pd.read_csv(DATA_DIR / "meta_strict_split.csv")

    print("Total rows:", len(meta))
    print("Unique alert_idx:", meta["alert_idx"].nunique())
    print("Unique center_idx:", meta["center_idx"].nunique())

    alert_counts = meta["alert_idx"].value_counts()
    print("alert_idx values appearing more than once:", (alert_counts > 1).sum())

    dupe_alerts = meta.groupby("alert_idx")["close_set_strict"].nunique()
    leaking_alerts = dupe_alerts[dupe_alerts > 1]
    print("alert_idx values spanning MORE THAN ONE split:", len(leaking_alerts))

    if len(leaking_alerts) > 0:
        print("\nExample leaking alert_idx groups:")
        example_ids = leaking_alerts.index[:3]
        for aid in example_ids:
            print(meta[meta["alert_idx"] == aid][
                ["alert_idx", "center_idx", "date", "file", "close_set_strict"]
            ])

    print()
    print("=" * 70)
    print("INSPECTING DATE-MISMATCH FILE: 0010394_2021-07-16.pt")
    print("=" * 70)
    data = torch.load(DATA_DIR / "Samples" / "0010394_2021-07-16.pt",
                       map_location="cpu", weights_only=False)
    print("image_dates:", data["image_dates"])
    print("label_dates:", data["label_dates"])
    print("n image_dates:", len(data["image_dates"]))
    print("image shape:", tuple(data["image"].shape))
    print("label shape:", tuple(data["label"].shape))


if __name__ == "__main__":
    main()