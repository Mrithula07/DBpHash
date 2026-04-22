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

OUTPUT_DIR = r"E:\Edrive_mrithu_laptop\CLG\Sem 8\Results_Images"
OUTPUT_FILE = "rejection_vs_threshold.pdf"

THRESHOLDS = np.linspace(0.3, 0.7, 17)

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
        if p["label"] != 0:
            continue

        img1 = load_image(p["img1"])
        img2 = load_image(p["img2"])

        # aHash
        h1, h2 = ahash(img1), ahash(img2)
        sims["aHash"].append(1 - hamming_distance(h1, h2) / 64)

        # dHash
        h1, h2 = dhash(img1), dhash(img2)
        sims["dHash"].append(1 - hamming_distance(h1, h2) / 64)

        # pHash
        h1, h2 = phash(img1), phash(img2)
        sims["pHash"].append(1 - hamming_distance(h1, h2) / 64)

        # wHash
        h1, h2 = whash(img1), whash(img2)
        sims["wHash"].append(1 - hamming_distance(h1, h2) / 64)

        # ipHash
        h1, h2 = iphash(img1), iphash(img2)
        sims["ipHash"].append(1 - hamming_distance(h1, h2) / 64)

        # DBpHash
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

    # -----------------------------
    # Compute rejection rates
    # -----------------------------
    rejection = {m: [] for m in sims}

    for t in THRESHOLDS:
        for m in sims:
            s = np.array(sims[m])
            rejection[m].append(np.mean(s < t) * 100)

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

    for m in rejection:
        plt.plot(
            THRESHOLDS,
            rejection[m],
            marker="o",
            label=m
        )

    plt.xlabel("Similarity Threshold (τ)")
    plt.ylabel("Rejection Rate of DIFFERENT PCBI (%)")
    plt.title("Rejection Rate vs Similarity Threshold (PCBI)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)

    plt.savefig(save_path, format="pdf", bbox_inches="tight")
    plt.close()

    print(f"Saved successfully at: {save_path}")

if __name__ == "__main__":
    main()
