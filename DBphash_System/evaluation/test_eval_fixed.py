# evaluation/test_eval_fixed.py

import os, json, cv2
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

# Literature thresholds (similarity)
FIXED_THRESHOLDS = {
    "aHash": 0.304,
    "dHash": 0.400,
    "pHash": 0.353,
    "wHash": 0.379,
    "ipHash": 0.400
}


def load_image(p):
    img = cv2.imread(p)
    if img is None:
        raise IOError(p)
    return img


def hd_to_similarity(hd, L):
    return 1.0 - hd / L


def main():
    with open(PARAM_FILE) as f:
        params = json.load(f)

    w_mid = params["dmphash"]["w_mid"]
    w_high = params["dmphash"]["w_high"]
    dm_thr = params["dmphash"]["threshold"]

    pairs = build_pairs(DATA_ROOT, TEST_SPLIT, ATTACKS, num_impostors=5)

    methods = ["aHash", "dHash", "pHash", "wHash", "ipHash", "DMpHash"]

    stats = {m: [] for m in methods}

    for p in pairs:
        img1 = load_image(p["img1"])
        img2 = load_image(p["img2"])

        # a/d/p/w hash
        for name, fn in [
            ("aHash", ahash),
            ("dHash", dhash),
            ("pHash", phash),
            ("wHash", whash),
        ]:
            h1 = fn(img1)
            h2 = fn(img2)
            stats[name].append(hd_to_similarity(
                hamming_distance(h1, h2), len(h1)
            ))

        # ipHash
        h1 = iphash(img1)
        h2 = iphash(img2)
        stats["ipHash"].append(hd_to_similarity(
            hamming_distance(h1, h2), 64
        ))

        # DMpHash
        _, c1 = dmphash(img1)
        _, c2 = dmphash(img2)
        hd_mid, hd_high = component_hamming_distance(
            c1["mid"], c1["high"], c2["mid"], c2["high"]
        )
        stats["DMpHash"].append(
            similarity_score_dmphash(
                hd_mid, hd_high,
                len(c1["mid"]), len(c1["high"]),
                w_mid, w_high
            )
        )

    print("\n=== FIXED-THRESHOLD SIMILARITY ANALYSIS ===\n")

    for m in methods:
        thr = FIXED_THRESHOLDS[m] if m != "DMpHash" else dm_thr
        sims = np.array(stats[m])
        avg_sim = np.mean(sims)
        below_thr = np.mean(sims < thr)

        print(f"{m:8s} | Avg similarity={avg_sim:.3f} | "
              f"% below threshold={below_thr*100:.1f}% | Thr={thr:.3f}")


if __name__ == "__main__":
    main()
