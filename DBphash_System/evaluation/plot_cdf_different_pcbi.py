import os
import json
import cv2
import numpy as np
import matplotlib

# Headless backend for batch saving
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from evaluation.build_pairs import build_pairs
from hashing.baselines import ahash, dhash, phash, whash
from hashing.iphash import iphash
from hashing.dmphash import dmphash
from similarity.distance import hamming_distance, component_hamming_distance
from similarity.score import similarity_score_dmphash

# ===========================
# CONFIGURATION
# ===========================

DATA_ROOT = "data"
TEST_SPLIT = "data/splits/test.txt"
ATTACKS = ["gaussian", "jpeg", "median", "rotate", "scale"]
PARAM_FILE = "results/train_params.json"

OUTPUT_DIR = r"E:\Edrive_mrithu_laptop\CLG\Sem 8\Results_Images"
OUTPUT_FILE = "cdf_different_pcbi.pdf"

# ===========================
# HELPER FUNCTIONS
# ===========================

def load_image(p):
    img = cv2.imread(p)
    if img is None:
        raise IOError(p)
    return img

def ecdf(x):
    x = np.sort(x)
    y = np.arange(1, len(x) + 1) / len(x)
    return x, y

# ===========================
# MAIN
# ===========================

def main():

    with open(PARAM_FILE) as f:
        params = json.load(f)

    w_mid = params["dmphash"]["w_mid"]
    w_high = params["dmphash"]["w_high"]

    pairs = build_pairs(DATA_ROOT, TEST_SPLIT, ATTACKS, num_impostors=5)

    sims = {
        "aHash": [],
        "dHash": [],
        "pHash": [],
        "wHash": [],
        "ipHash": [],
        "DBpHash": []
    }

    for p in pairs:
        if p["label"] != 0:   # Only DIFFERENT PCBI
            continue

        img1 = load_image(p["img1"])
        img2 = load_image(p["img2"])

        # ===========================
        # aHash
        # ===========================
        h1, h2 = ahash(img1), ahash(img2)
        sims["aHash"].append(1 - hamming_distance(h1, h2) / 64)

        # ===========================
        # dHash
        # ===========================
        h1, h2 = dhash(img1), dhash(img2)
        sims["dHash"].append(1 - hamming_distance(h1, h2) / 64)

        # ===========================
        # pHash
        # ===========================
        h1, h2 = phash(img1), phash(img2)
        sims["pHash"].append(1 - hamming_distance(h1, h2) / 64)

        # ===========================
        # wHash
        # ===========================
        h1, h2 = whash(img1), whash(img2)
        sims["wHash"].append(1 - hamming_distance(h1, h2) / 64)

        # ===========================
        # ipHash
        # ===========================
        h1, h2 = iphash(img1), iphash(img2)
        sims["ipHash"].append(1 - hamming_distance(h1, h2) / 64)

        # ===========================
        # DBpHash
        # ===========================
        _, c1 = dmphash(img1)
        _, c2 = dmphash(img2)

        hd_mid, hd_high = component_hamming_distance(
            c1["mid"], c1["high"],
            c2["mid"], c2["high"]
        )

        sims["DBpHash"].append(
            similarity_score_dmphash(
                hd_mid, hd_high,
                len(c1["mid"]), len(c1["high"]),
                w_mid, w_high
            )
        )

    # ===========================
    # PLOTTING
    # ===========================

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "legend.fontsize": 8
    })

    plt.figure(figsize=(6, 4))

    for m in sims:
        x, y = ecdf(np.array(sims[m]))
        plt.plot(x, y, label=m)

    plt.xlabel("Similarity")
    plt.ylabel("CDF")
    plt.title("CDF of Similarity for DIFFERENT PCBI Images")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # ===========================
    # SAVE
    # ===========================

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)

    plt.savefig(save_path, format="pdf", bbox_inches="tight")
    plt.close()

    print(f"Saved successfully at: {save_path}")

if __name__ == "__main__":
    main()
