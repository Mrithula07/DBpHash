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

UNIFORM_THRESHOLD = 0.63  # same for ALL methods


def load_image(p):
    img = cv2.imread(p)
    if img is None:
        raise IOError(p)
    return img


def main():
    # Load learned DMpHash weights (threshold NOT used here)
    with open(PARAM_FILE) as f:
        params = json.load(f)

    w_mid = params["dmphash"]["w_mid"]
    w_high = params["dmphash"]["w_high"]

    pairs = build_pairs(DATA_ROOT, TEST_SPLIT, ATTACKS, num_impostors=5)

    total = 0
    rejected = {
        "pHash": 0,
        "ipHash": 0,
        "DMpHash": 0
    }

    for p in pairs:
        if p["label"] != 0:  # ONLY DIFFERENT PCBI
            continue

        total += 1
        img1 = load_image(p["img1"])
        img2 = load_image(p["img2"])

        # --- pHash ---
        h1, h2 = phash(img1), phash(img2)
        sim = 1 - hamming_distance(h1, h2) / 64
        if sim < UNIFORM_THRESHOLD:
            rejected["pHash"] += 1

        # --- ipHash ---
        h1, h2 = iphash(img1), iphash(img2)
        sim = 1 - hamming_distance(h1, h2) / 64
        if sim < UNIFORM_THRESHOLD:
            rejected["ipHash"] += 1

        # --- DMpHash ---
        _, c1 = dmphash(img1)
        _, c2 = dmphash(img2)
        hd_mid, hd_high = component_hamming_distance(
            c1["mid"], c1["high"], c2["mid"], c2["high"]
        )
        sim = similarity_score_dmphash(
            hd_mid, hd_high,
            len(c1["mid"]), len(c1["high"]),
            w_mid, w_high
        )
        if sim < UNIFORM_THRESHOLD:
            rejected["DMpHash"] += 1

    print("\n=== Uniform-Threshold DIFFERENT-PCBI Rejection ===\n")
    print(f"Common similarity threshold τ = {UNIFORM_THRESHOLD}\n")
    print(f"{'Method':8s} | {'Rejected %':>12s}")
    print("-" * 26)

    for m in rejected:
        rate = rejected[m] / total * 100
        print(f"{m:8s} | {rate:11.2f}%")


if __name__ == "__main__":
    main()
