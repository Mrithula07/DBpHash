import json
import cv2

from hashing.baselines import phash
from hashing.iphash import iphash
from hashing.dmphash import dmphash
from similarity.distance import hamming_distance, component_hamming_distance
from similarity.score import similarity_score_dmphash


DATA_ROOT = "data/raw"
PARAM_FILE = "results/train_params.json"

PAIRS = [
    (39, 43),
    (193, 200),
    (132, 133),
    (72, 73),
    (118, 120),
    (166, 167),
    (194, 195),
    (95, 97),
    (113, 114),
(31,94)
]

def load(idx):
    path = f"{DATA_ROOT}/image{idx:03d}.bmp"
    img = cv2.imread(path)
    if img is None:
        raise IOError(path)
    return img


def main():
    with open(PARAM_FILE) as f:
        params = json.load(f)

    w_mid = params["dmphash"]["w_mid"]
    w_high = params["dmphash"]["w_high"]
    dm_thr = params["dmphash"]["threshold"]

    PHASH_THR = 0.353
    IPHASH_THR = 0.400

    print("\n=== Pairwise PCBI Similarity Comparison ===\n")
    print("Pair | pHash(sim) | ipHash(sim) | DMpHash(sim)")
    print("-" * 50)

    for a, b in PAIRS:
        img1 = load(a)
        img2 = load(b)

        h1, h2 = phash(img1), phash(img2)
        s_p = 1 - hamming_distance(h1, h2) / 64

        h1, h2 = iphash(img1), iphash(img2)
        s_i = 1 - hamming_distance(h1, h2) / 64

        _, c1 = dmphash(img1)
        _, c2 = dmphash(img2)
        hd_mid, hd_high = component_hamming_distance(
            c1["mid"], c1["high"], c2["mid"], c2["high"]
        )
        s_d = similarity_score_dmphash(
            hd_mid, hd_high,
            len(c1["mid"]), len(c1["high"]),
            w_mid, w_high
        )

        print(
            f"{a:03d}-{b:03d} | "
            f"{s_p:.3f} ({'S' if s_p>=PHASH_THR else 'D'}) | "
            f"{s_i:.3f} ({'S' if s_i>=IPHASH_THR else 'D'}) | "
            f"{s_d:.3f} ({'S' if s_d>=dm_thr else 'D'})"
        )


if __name__ == "__main__":
    main()
