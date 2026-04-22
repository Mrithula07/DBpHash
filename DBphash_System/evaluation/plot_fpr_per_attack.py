import os
import json
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluation.build_pairs import build_pairs
from hashing.baselines import ahash, dhash, phash, whash
from hashing.iphash import iphash
from hashing.dmphash import dmphash
from similarity.distance import hamming_distance, component_hamming_distance
from similarity.score import similarity_score_dmphash


# -----------------------------
# Config
# -----------------------------
DATA_ROOT = "data"
TEST_SPLIT = "data/splits/test.txt"
ATTACKS = ["gaussian", "jpeg", "median", "rotate", "scale"]
PARAM_FILE = "results/train_params.json"

# Fixed thresholds from literature
FIXED_THRESHOLDS = {
    "aHash": 0.304,
    "dHash": 0.400,
    "pHash": 0.353,
    "wHash": 0.379,
    "ipHash": 0.400
}

OUTPUT_DIR = r"E:\Edrive_mrithu_laptop\CLG\Sem 8\Results_Images"
OUTPUT_FILE = "fpr_per_attack.pdf"


def load_image(p):
    img = cv2.imread(p)
    if img is None:
        raise IOError(p)
    return img


def main():

    # Load DBpHash learned params
    with open(PARAM_FILE) as f:
        params = json.load(f)

    w_mid = params["dmphash"]["w_mid"]
    w_high = params["dmphash"]["w_high"]
    dm_thr = params["dmphash"]["threshold"]

    methods = ["aHash", "dHash", "pHash", "wHash", "ipHash", "DBpHash"]
    fpr = {m: [] for m in methods}

    for atk in ATTACKS:

        # Imposter pairs only
        pairs = build_pairs(DATA_ROOT, TEST_SPLIT, [atk], num_impostors=5)

        fp = {m: 0 for m in methods}
        tn = {m: 0 for m in methods}

        for p in pairs:
            if p["label"] != 0:
                continue

            img1 = load_image(p["img1"])
            img2 = load_image(p["img2"])

            # ---- aHash ----
            s = 1 - hamming_distance(ahash(img1), ahash(img2)) / 64
            if s >= FIXED_THRESHOLDS["aHash"]:
                fp["aHash"] += 1
            else:
                tn["aHash"] += 1

            # ---- dHash ----
            s = 1 - hamming_distance(dhash(img1), dhash(img2)) / 64
            if s >= FIXED_THRESHOLDS["dHash"]:
                fp["dHash"] += 1
            else:
                tn["dHash"] += 1

            # ---- pHash ----
            s = 1 - hamming_distance(phash(img1), phash(img2)) / 64
            if s >= FIXED_THRESHOLDS["pHash"]:
                fp["pHash"] += 1
            else:
                tn["pHash"] += 1

            # ---- wHash ----
            s = 1 - hamming_distance(whash(img1), whash(img2)) / 64
            if s >= FIXED_THRESHOLDS["wHash"]:
                fp["wHash"] += 1
            else:
                tn["wHash"] += 1

            # ---- ipHash ----
            s = 1 - hamming_distance(iphash(img1), iphash(img2)) / 64
            if s >= FIXED_THRESHOLDS["ipHash"]:
                fp["ipHash"] += 1
            else:
                tn["ipHash"] += 1

            # ---- DBpHash ----
            _, c1 = dmphash(img1)
            _, c2 = dmphash(img2)

            hd_mid, hd_high = component_hamming_distance(
                c1["mid"], c1["high"],
                c2["mid"], c2["high"]
            )

            s = similarity_score_dmphash(
                hd_mid, hd_high,
                len(c1["mid"]), len(c1["high"]),
                w_mid, w_high
            )

            if s >= dm_thr:
                fp["DBpHash"] += 1
            else:
                tn["DBpHash"] += 1

        for m in methods:
            fpr[m].append(fp[m] / (fp[m] + tn[m] + 1e-9))

    # -----------------------------
    # Plot
    # -----------------------------
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "legend.fontsize": 8
    })

    plt.figure(figsize=(6, 4))

    for m in fpr:
        plt.plot(ATTACKS, fpr[m], marker="o", label=m)

    plt.ylabel("False Positive Rate (FPR)")
    plt.xlabel("Attack Type")
    plt.title("FPR Across Attacks on PCBI")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plt.savefig(os.path.join(OUTPUT_DIR, OUTPUT_FILE), bbox_inches="tight")
    plt.close()

    print("FPR plot saved successfully.")


if __name__ == "__main__":
    main()