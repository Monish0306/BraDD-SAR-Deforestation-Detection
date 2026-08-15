"""
Phase 2 - Step 3: Speckle Characterization
Uses stable 'forest' samples (homogeneous, low change) to measure speckle via
coefficient of variation (CV) and Equivalent Number of Looks (ENL) - the
standard SAR speckle metrics - comparing a single raw frame against
multi-temporal averages of increasing size (N=1,3,5,10 frames). This tells us
whether multi-temporal filtering is actually worth prioritizing in Phase 3,
based on evidence from this dataset.

Note: CV/ENL are properly defined in the LINEAR (intensity) domain, not dB,
since speckle is multiplicative there. We convert dB -> linear for this
analysis only; the model itself will still train on dB values.

Run from project root: python src/exploration/scripts/07_speckle_characterization.py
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

N_SAMPLES = 30
AVERAGING_WINDOWS = [1, 3, 5, 10]  # number of consecutive frames averaged
# central patch to avoid edge effects, given 48x48 tiles
PATCH = slice(12, 36)  # central 24x24 region


def db_to_linear(db):
    return 10 ** (db / 10.0)


def cv_and_enl(patch_linear):
    mean = patch_linear.mean()
    std = patch_linear.std()
    cv = std / (mean + 1e-8)
    enl = (mean ** 2) / (std ** 2 + 1e-8)
    return cv, enl


def main():
    meta = pd.read_csv(DATA_DIR / "meta_strict_split.csv")
    forest = meta[meta["sampling_type"] == "forest"]
    sample = forest.sample(n=min(N_SAMPLES, len(forest)), random_state=11)

    # results[channel][window_size] = list of CV / ENL values across samples
    results = {ch: {w: {"cv": [], "enl": []} for w in AVERAGING_WINDOWS}
               for ch in ["VV", "VH"]}

    for fname in sample["file"]:
        data = torch.load(DATA_DIR / "Samples" / fname, map_location="cpu", weights_only=False)
        img = data["image"].numpy()  # (T, 2, H, W), dB
        T = img.shape[0]

        for ch_idx, ch_name in enumerate([("VV"), ("VH")]):
            pass
        for ch_idx, ch_name in enumerate(["VV", "VH"]):
            linear = db_to_linear(img[:, ch_idx, :, :])  # (T, H, W)

            for w in AVERAGING_WINDOWS:
                if w > T:
                    continue
                # average the first w frames (temporal multi-look)
                composite = linear[:w].mean(axis=0)
                patch = composite[PATCH, PATCH]
                cv, enl = cv_and_enl(patch)
                results[ch_name][w]["cv"].append(cv)
                results[ch_name][w]["enl"].append(enl)

    print("=" * 70)
    print(f"SPECKLE CHARACTERIZATION ({len(sample)} stable-forest samples)")
    print("=" * 70)
    print("Lower CV / higher ENL = less speckle (smoother, more reliable signal).")
    print()

    summary = {}
    for ch_name in ["VV", "VH"]:
        print(f"--- {ch_name} ---")
        summary[ch_name] = {}
        for w in AVERAGING_WINDOWS:
            cvs = results[ch_name][w]["cv"]
            enls = results[ch_name][w]["enl"]
            if not cvs:
                continue
            print(f"  N={w:2d} frames averaged:  "
                  f"CV mean={np.mean(cvs):.4f}  ENL mean={np.mean(enls):.2f}")
            summary[ch_name][f"N={w}"] = {
                "cv_mean": float(np.mean(cvs)),
                "enl_mean": float(np.mean(enls)),
            }
        print()

    print("-> If ENL increases (and CV decreases) substantially from N=1 to N=3/5/10, "
          "multi-temporal averaging meaningfully reduces speckle in this dataset - "
          "prioritize it in Phase 3 over single-frame filters (Lee/Frost/NLM alone).")
    print("-> If the improvement flattens out quickly (e.g. N=3 to N=10 barely differs), "
          "a small averaging window is enough - no need for large temporal stacks.")

    with open(OUT_DIR / "speckle_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved -> {OUT_DIR / 'speckle_summary.json'}")


if __name__ == "__main__":
    main()