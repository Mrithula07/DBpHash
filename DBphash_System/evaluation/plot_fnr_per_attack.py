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


DATA_ROOT = "data"
TEST_SPLIT = "data/splits/test.txt"
ATTACKS = ["gaussian", "jpeg", "median", "rotate", "scale"]
PARAM_FILE = "results/train_params.json"

FIXED_THRESHOLDS = {
    "aHash": 0.304,
    "dHash": 0.400,
    "pHash": 0.353,
    "wHash": 0.379,
    "ipHash": 0.400
}

OUTPUT_DIR = r"E:\Edrive_mrithu_laptop\CLG\Sem 8\Results_Images"
OUTPUT_FILE = "fnr_per_attack.pdf"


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

    methods = ["aHash", "dHash", "pHash", "wHash", "ipHash", "DBpHash"]
    fnr = {m: [] for m in methods}

    for atk in ATTACKS:

        pairs = build_pairs(DATA_ROOT, TEST_SPLIT, [atk], num_impostors=0)

        fn = {m: 0 for m in methods}
        tp = {m: 0 for m in methods}

        for p in pairs:
            img1 = load_image(p["img1"])
            img2 = load_image(p["img2"])

            # ---- Baselines ----
            for m, func in zip(
                ["aHash", "dHash", "pHash", "wHash"],
                [ahash, dhash, phash, whash]
            ):
                s = 1 - hamming_distance(func(img1), func(img2)) / 64
                if s >= FIXED_THRESHOLDS[m]:
                    tp[m] += 1
                else:
                    fn[m] += 1

            # ipHash
            s = 1 - hamming_distance(iphash(img1), iphash(img2)) / 64
            if s >= FIXED_THRESHOLDS["ipHash"]:
                tp["ipHash"] += 1
            else:
                fn["ipHash"] += 1

            # DBpHash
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
                tp["DBpHash"] += 1
            else:
                fn["DBpHash"] += 1

        for m in methods:
            fnr[m].append(fn[m] / (fn[m] + tp[m] + 1e-9))

    # Plot
    plt.figure(figsize=(6, 4))
    for m in fnr:
        plt.plot(ATTACKS, fnr[m], marker="o", label=m)

    plt.ylabel("False Negative Rate (FNR)")
    plt.xlabel("Attack Type")
    plt.title("FNR Across Attacks on PCBI")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plt.savefig(os.path.join(OUTPUT_DIR, OUTPUT_FILE), bbox_inches="tight")
    plt.close()

    print("FNR plot saved.")


if __name__ == "__main__":
    main()