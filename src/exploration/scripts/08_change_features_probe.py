"""
Phase 2 - Step 4: Change Features Probe
Tests whether standard SAR change-detection features (log-ratio, temporal
coefficient of variation, VH/VV ratio) actually separate labeled-change from
no-change pixels in THIS dataset - using AUC as a simple, model-free signal
strength check. This tells us which engineered features are worth carrying
into Phase 4 for real, rather than including all of them by default.

Run from project root: python src/exploration/scripts/08_change_features_probe.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from bisect import bisect_right

try:
    from sklearn.metrics import roc_auc_score
except ImportError:
    raise SystemExit("scikit-learn is required (already in requirements.txt) - "
                      "run: pip install scikit-learn")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "BraDD-S1TS"
OUT_DIR = PROJECT_ROOT / "results" / "exploration" / "metadata"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_SAMPLES = 60


def truncation_index(image_dates, label_date):
    idx = bisect_right(image_dates, label_date) - 1
    return idx if idx >= 0 else len(image_dates) - 1


def db_to_linear(db):
    return 10 ** (db / 10.0)


def main():
    meta = pd.read_csv(DATA_DIR / "meta_strict_split.csv")
    positives = meta[meta["sampling_type"] == "positive"]
    sample = positives.sample(n=min(N_SAMPLES, len(positives)), random_state=5)

    feature_values = {"log_ratio_vh": [], "log_ratio_vv": [],
                       "cov_vh": [], "cov_vv": [], "vh_vv_ratio_change": []}
    labels_all = []

    for fname in sample["file"]:
        data = torch.load(DATA_DIR / "Samples" / fname, map_location="cpu", weights_only=False)
        img = data["image"].numpy()  # (T, 2, H, W), dB
        label = data["label"].numpy()[-1].flatten()  # (H*W,)
        dates = data["image_dates"]
        end_idx = truncation_index(dates, data["label_dates"][-1])

        if end_idx < 5:
            continue  # not enough history for a stable "before" window

        # "before" = first 3 frames, "after" = last 3 frames (up to truncation)
        vv_before = img[:3, 0].mean(axis=0)
        vv_after = img[end_idx - 2:end_idx + 1, 0].mean(axis=0)
        vh_before = img[:3, 1].mean(axis=0)
        vh_after = img[end_idx - 2:end_idx + 1, 1].mean(axis=0)

        # log-ratio (dB difference IS the log-ratio, since values are already in dB)
        log_ratio_vv = (vv_before - vv_after).flatten()
        log_ratio_vh = (vh_before - vh_after).flatten()

        # temporal coefficient of variation across the full used sequence (linear domain)
        vv_linear_seq = db_to_linear(img[:end_idx + 1, 0])
        vh_linear_seq = db_to_linear(img[:end_idx + 1, 1])
        cov_vv = (vv_linear_seq.std(axis=0) / (vv_linear_seq.mean(axis=0) + 1e-8)).flatten()
        cov_vh = (vh_linear_seq.std(axis=0) / (vh_linear_seq.mean(axis=0) + 1e-8)).flatten()

        # VH/VV ratio change (before vs after, in linear domain)
        ratio_before = db_to_linear(vh_before) / (db_to_linear(vv_before) + 1e-8)
        ratio_after = db_to_linear(vh_after) / (db_to_linear(vv_after) + 1e-8)
        ratio_change = (ratio_before - ratio_after).flatten()

        feature_values["log_ratio_vv"].append(log_ratio_vv)
        feature_values["log_ratio_vh"].append(log_ratio_vh)
        feature_values["cov_vv"].append(cov_vv)
        feature_values["cov_vh"].append(cov_vh)
        feature_values["vh_vv_ratio_change"].append(ratio_change)
        labels_all.append(label)

    labels_all = np.concatenate(labels_all)

    print("=" * 70)
    print(f"CHANGE FEATURE SEPARABILITY (AUC vs label, {len(sample)} positive samples, "
          f"{len(labels_all)} pixels)")
    print("=" * 70)
    print("AUC = 0.5 -> feature has NO discriminative power for change detection.")
    print("AUC = 1.0 -> feature perfectly separates change from no-change.")
    print()

    summary = {}
    for feat_name, values_list in feature_values.items():
        values = np.concatenate(values_list)
        auc = roc_auc_score(labels_all, values)
        # also try the flipped sign, in case direction is inverted
        auc = max(auc, 1 - auc)
        print(f"{feat_name:25s} AUC = {auc:.4f}")
        summary[feat_name] = float(auc)

    print()
    print("-> Features with AUC clearly above 0.5 (e.g. >0.55-0.6) are worth "
          "implementing in Phase 4. Features near 0.5 add little/no signal on "
          "their own and can be deprioritized (though may still help combined "
          "with others inside a learned model - this is a marginal-value check, "
          "not a final verdict).")

    with open(OUT_DIR / "change_features_auc_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved -> {OUT_DIR / 'change_features_auc_summary.json'}")


if __name__ == "__main__":
    main()