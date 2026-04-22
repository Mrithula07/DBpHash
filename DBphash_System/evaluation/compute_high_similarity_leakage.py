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

# >>> You must set thresholds properly for fair comparison
THRESHOLDS = {
    "aHash": 0.304,
    "dHash": 0.400,
    "pHash": 0.353,
    "wHash": 0.379,
    "ipHash": 0.400,
    "DBpHash": 0.63075
}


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

    stats = {
        "aHash": [],
        "dHash": [],
        "pHash": [],
        "wHash": [],
        "ipHash": [],
        "DBpHash": []
    }

    for p in pairs:
        if p["label"] != 0:  # ONLY DIFFERENT PCBI
            continue

        img1 = load_image(p["img1"])
        img2 = load_image(p["img2"])

        # aHash
        h1, h2 = ahash(img1), ahash(img2)
        sim = 1 - hamming_distance(h1, h2) / 64
        stats["aHash"].append(sim)

        # dHash
        h1, h2 = dhash(img1), dhash(img2)
        sim = 1 - hamming_distance(h1, h2) / 64
        stats["dHash"].append(sim)

        # pHash
        h1, h2 = phash(img1), phash(img2)
        sim = 1 - hamming_distance(h1, h2) / 64
        stats["pHash"].append(sim)

        # wHash
        h1, h2 = whash(img1), whash(img2)
        sim = 1 - hamming_distance(h1, h2) / 64
        stats["wHash"].append(sim)

        # ipHash
        h1, h2 = iphash(img1), iphash(img2)
        sim = 1 - hamming_distance(h1, h2) / 64
        stats["ipHash"].append(sim)

        # DBpHash
        _, c1 = dmphash(img1)
        _, c2 = dmphash(img2)

        hd_mid, hd_high = component_hamming_distance(
            c1["mid"], c1["high"],
            c2["mid"], c2["high"]
        )

        sim = similarity_score_dmphash(
            hd_mid, hd_high,
            len(c1["mid"]), len(c1["high"]),
            w_mid, w_high
        )

        stats["DBpHash"].append(sim)

    print("\n=== High-Similarity Leakage (DIFFERENT PCBI) ===\n")
    print("Method-specific thresholds:")
    for k, v in THRESHOLDS.items():
        print(f"  {k}: τ = {v}")
    print()

    for m in stats:
        sims = np.array(stats[m])
        thr = THRESHOLDS[m]
        leakage = np.mean(sims >= thr) * 100
        print(f"{m:8s} | {leakage:9.2f}%  (τ={thr})")


if __name__ == "__main__":
    main()