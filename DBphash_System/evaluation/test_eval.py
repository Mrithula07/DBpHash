# evaluation/test_eval.py

import os
import json
import cv2
import numpy as np
from sklearn.metrics import roc_curve, auc

from evaluation.build_pairs import build_pairs

from hashing.baselines import phash, whash
from hashing.iphash import iphash
from hashing.dmphash import dmphash

from similarity.distance import (
    hamming_distance,
    component_hamming_distance
)
from similarity.score import similarity_score_dmphash


DATA_ROOT = "data"
TEST_SPLIT = "data/splits/test.txt"
ATTACKS = ["gaussian", "jpeg", "median", "rotate", "scale"]

PARAM_FILE = "results/train_params.json"


def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise IOError(f"Failed to load image: {path}")
    return img


def hd_to_similarity(hd, length):
    """Convert Hamming Distance to similarity score."""
    return 1.0 - (hd / length)


def compute_confusion(scores, labels, threshold):
    preds = scores >= threshold

    tp = np.sum((preds == 1) & (labels == 1))
    fn = np.sum((preds == 0) & (labels == 1))
    fp = np.sum((preds == 1) & (labels == 0))
    tn = np.sum((preds == 0) & (labels == 0))

    return tp, fp, fn, tn


def main():
    print("=== TEST PHASE: Evaluation ===")

    # -------------------------------------------------
    # Load learned parameters
    # -------------------------------------------------
    with open(PARAM_FILE, "r") as f:
        params = json.load(f)

    w_mid = params["dmphash"]["w_mid"]
    w_high = params["dmphash"]["w_high"]
    dm_threshold = params["dmphash"]["threshold"]
    ip_threshold = params["iphash"]["threshold"]

    print("Loaded parameters:")
    print(params)

    # -------------------------------------------------
    # Build TEST pairs
    # -------------------------------------------------
    pairs = build_pairs(
        data_root=DATA_ROOT,
        split_file=TEST_SPLIT,
        attacks=ATTACKS,
        num_impostors=5
    )

    print(f"Total TEST pairs: {len(pairs)}")

    # -------------------------------------------------
    # Containers
    # -------------------------------------------------
    scores = {
        "pHash": [],
        "wHash": [],
        "ipHash": [],
        "DMpHash": []
    }
    labels = []

    # -------------------------------------------------
    # Process TEST pairs
    # -------------------------------------------------
    for p in pairs:
        img1 = load_image(p["img1"])
        img2 = load_image(p["img2"])

        label = p["label"]
        labels.append(label)

        # -------- pHash --------
        h1 = phash(img1)
        h2 = phash(img2)
        hd = hamming_distance(h1, h2)
        scores["pHash"].append(hd_to_similarity(hd, 64))

        # -------- wHash --------
        h1 = whash(img1)
        h2 = whash(img2)
        hd = hamming_distance(h1, h2)
        scores["wHash"].append(hd_to_similarity(hd, 64))

        # -------- ipHash --------
        h1 = iphash(img1)
        h2 = iphash(img2)
        hd = hamming_distance(h1, h2)
        scores["ipHash"].append(hd_to_similarity(hd, 64))

        # -------- DMpHash --------
        _, c1 = dmphash(img1)
        _, c2 = dmphash(img2)

        hd_mid, hd_high = component_hamming_distance(
            c1["mid"], c1["high"],
            c2["mid"], c2["high"]
        )

        score_dm = similarity_score_dmphash(
            hd_mid,
            hd_high,
            len(c1["mid"]),
            len(c1["high"]),
            w_mid,
            w_high
        )
        scores["DMpHash"].append(score_dm)

    labels = np.array(labels)

    # -------------------------------------------------
    # Evaluation
    # -------------------------------------------------
    print("\n=== METRICS ===")

    for method, s in scores.items():
        s = np.array(s)

        # ROC & AUC
        fpr, tpr, thresholds = roc_curve(labels, s)
        roc_auc = auc(fpr, tpr)

        # EER
        fnr = 1 - tpr
        eer_idx = np.nanargmin(np.abs(fpr - fnr))
        eer = (fpr[eer_idx] + fnr[eer_idx]) / 2

        # Select threshold
        if method == "DMpHash":
            threshold = dm_threshold
        elif method == "ipHash":
            threshold = hd_to_similarity(ip_threshold, 64)
        else:
            # Best threshold (min FPR+FNR) for reporting
            errs = fpr + fnr
            threshold = thresholds[np.argmin(errs)]

        tp, fp, fn, tn = compute_confusion(s, labels, threshold)

        tpr_val = tp / (tp + fn + 1e-9)
        fpr_val = fp / (fp + tn + 1e-9)
        fnr_val = fn / (tp + fn + 1e-9)
        tnr_val = tn / (fp + tn + 1e-9)

        print(f"\nMethod: {method}")
        print(f"  AUC: {roc_auc:.4f}")
        print(f"  EER: {eer:.4f}")
        print(f"  Threshold used: {threshold:.3f}")
        print(f"  TPR: {tpr_val:.4f}")
        print(f"  FPR: {fpr_val:.4f}")
        print(f"  FNR: {fnr_val:.4f}")
        print(f"  TNR: {tnr_val:.4f}")


if __name__ == "__main__":
    main()
