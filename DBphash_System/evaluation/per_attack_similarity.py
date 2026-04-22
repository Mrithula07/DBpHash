import json
import cv2
import numpy as np

from evaluation.build_pairs import build_pairs
from hashing.baselines import phash
from hashing.iphash import iphash
from hashing.dmphash import dmphash
from similarity.distance import hamming_distance, component_hamming_distance
from similarity.score import similarity_score_dmphash


DATA_ROOT = "data"
TEST_SPLIT = "data/splits/test.txt"
ATTACKS = ["gaussian", "jpeg", "median", "rotate", "scale"]
PARAM_FILE = "results/train_params.json"


def load_image(p):
    img = cv2.imread(p)
    if img is None:
        raise IOError(p)
    return img


def main():
    # Load learned DMpHash weights
    with open(PARAM_FILE) as f:
        params = json.load(f)

    w_mid = params["dmphash"]["w_mid"]
    w_high = params["dmphash"]["w_high"]

    print("\n=== Per-Attack Mean Similarity (PCBI) ===\n")
    print(f"{'Attack':10s} | {'Same μ':>7s} | {'Diff μ':>7s} | {'Δ':>6s}")
    print("-" * 40)

    for attack in ATTACKS:
        pairs = build_pairs(
            DATA_ROOT,
            TEST_SPLIT,
            attacks=[attack],
            num_impostors=5
        )

        same_sims = []
        diff_sims = []

        for p in pairs:
            img1 = load_image(p["img1"])
            img2 = load_image(p["img2"])
            label = p["label"]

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

            if label == 1:
                same_sims.append(sim)
            else:
                diff_sims.append(sim)

        mu_same = np.mean(same_sims)
        mu_diff = np.mean(diff_sims)
        delta = mu_same - mu_diff

        print(f"{attack:10s} | {mu_same:7.3f} | {mu_diff:7.3f} | {delta:6.3f}")


if __name__ == "__main__":
    main()
