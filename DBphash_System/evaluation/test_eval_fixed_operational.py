import json
import cv2
import numpy as np

from evaluation.build_pairs import build_pairs
from hashing.baselines import ahash, dhash, phash, whash
from hashing.iphash import iphash
from hashing.dmphash import dmphash
from similarity.distance import hamming_distance, component_hamming_distance
from similarity.score import similarity_score_dmphash


DATA_ROOT = "data"
TEST_SPLIT = "data/splits/test.txt"
ATTACKS = ["gaussian", "jpeg", "median", "rotate", "scale"]
PARAM_FILE = "results/train_params.json"

# Fixed thresholds from literature (baselines)
FIXED_THRESHOLDS = {
    "aHash": 0.304,
    "dHash": 0.400,
    "pHash": 0.353,
    "wHash": 0.379,
    "ipHash": 0.400
}


def hd_to_similarity(hd, L):
    return 1.0 - hd / L


def load_image(p):
    img = cv2.imread(p)
    if img is None:
        raise IOError(p)
    return img


def main():
    with open(PARAM_FILE) as f:
        params = json.load(f)

    w_mid = params["dmphash"]["w_mid"]
    w_high = params["dmphash"]["w_high"]
    dm_thr = params["dmphash"]["threshold"]

    pairs = build_pairs(DATA_ROOT, TEST_SPLIT, ATTACKS, num_impostors=5)

    methods = ["aHash", "dHash", "pHash", "wHash", "ipHash", "DBpHash"]

    TP = {m: 0 for m in methods}
    FP = {m: 0 for m in methods}
    FN = {m: 0 for m in methods}
    TN = {m: 0 for m in methods}

    for p in pairs:
        img1 = load_image(p["img1"])
        img2 = load_image(p["img2"])
        label = p["label"]  # 1 = SAME, 0 = DIFFERENT

        # -----------------------------
        # aHash
        # -----------------------------
        s = hd_to_similarity(
            hamming_distance(ahash(img1), ahash(img2)), 64)
        pred = s >= FIXED_THRESHOLDS["aHash"]
        if pred and label: TP["aHash"] += 1
        elif pred and not label: FP["aHash"] += 1
        elif not pred and label: FN["aHash"] += 1
        else: TN["aHash"] += 1

        # -----------------------------
        # dHash
        # -----------------------------
        s = hd_to_similarity(
            hamming_distance(dhash(img1), dhash(img2)), 64)
        pred = s >= FIXED_THRESHOLDS["dHash"]
        if pred and label: TP["dHash"] += 1
        elif pred and not label: FP["dHash"] += 1
        elif not pred and label: FN["dHash"] += 1
        else: TN["dHash"] += 1

        # -----------------------------
        # pHash
        # -----------------------------
        s = hd_to_similarity(
            hamming_distance(phash(img1), phash(img2)), 64)
        pred = s >= FIXED_THRESHOLDS["pHash"]
        if pred and label: TP["pHash"] += 1
        elif pred and not label: FP["pHash"] += 1
        elif not pred and label: FN["pHash"] += 1
        else: TN["pHash"] += 1

        # -----------------------------
        # wHash
        # -----------------------------
        s = hd_to_similarity(
            hamming_distance(whash(img1), whash(img2)), 64)
        pred = s >= FIXED_THRESHOLDS["wHash"]
        if pred and label: TP["wHash"] += 1
        elif pred and not label: FP["wHash"] += 1
        elif not pred and label: FN["wHash"] += 1
        else: TN["wHash"] += 1

        # -----------------------------
        # ipHash
        # -----------------------------
        s = hd_to_similarity(
            hamming_distance(iphash(img1), iphash(img2)), 64)
        pred = s >= FIXED_THRESHOLDS["ipHash"]
        if pred and label: TP["ipHash"] += 1
        elif pred and not label: FP["ipHash"] += 1
        elif not pred and label: FN["ipHash"] += 1
        else: TN["ipHash"] += 1

        # -----------------------------
        # DBpHash (learned threshold)
        # -----------------------------
        _, c1 = dmphash(img1)
        _, c2 = dmphash(img2)

        hd_mid, hd_high = component_hamming_distance(
            c1["mid"], c1["high"], c2["mid"], c2["high"])

        s = similarity_score_dmphash(
            hd_mid, hd_high,
            len(c1["mid"]), len(c1["high"]),
            w_mid, w_high)

        pred = s >= dm_thr
        if pred and label: TP["DBpHash"] += 1
        elif pred and not label: FP["DBpHash"] += 1
        elif not pred and label: FN["DBpHash"] += 1
        else: TN["DBpHash"] += 1

    # -----------------------------
    # Print Metrics
    # -----------------------------
    print("\n=== FIXED-THRESHOLD OPERATIONAL METRICS (PCBI) ===\n")
    print("Method   |  TPR    |  FPR    |  FNR")
    print("-------------------------------------")

    for m in methods:
        tpr = TP[m] / (TP[m] + FN[m] + 1e-9)
        fpr = FP[m] / (FP[m] + TN[m] + 1e-9)
        fnr = FN[m] / (TP[m] + FN[m] + 1e-9)
        print(f"{m:8s} | {tpr:6.3f} | {fpr:6.3f} | {fnr:6.3f}")


if __name__ == "__main__":
    main()