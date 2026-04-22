import json
import cv2

from hashing.baselines import phash
from hashing.iphash import iphash
from hashing.dmphash import dmphash
from similarity.distance import hamming_distance, component_hamming_distance
from similarity.score import similarity_score_dmphash


DATA_ROOT = "data"
ATTACK_ROOT = "data/attacks"
PARAM_FILE = "results/train_params.json"

PAIRS = [
    (39, 43), (40, 42), (45, 58), (109, 111),
    (112, 113), (110, 114), (145, 147),
    (185, 187), (196, 198), (193, 200),
    (132, 133), (49, 50), (72, 73), (86, 103)
]

ATTACKS = ["none", "jpeg", "gaussian", "rotate", "scale"]

PHASH_THR = 0.6
IPHASH_THR = 0.6


def load(img_id, attack):
    if attack == "none":
        path = f"{DATA_ROOT}/raw/image{img_id:03d}.bmp"
    else:
        path = f"{ATTACK_ROOT}/{attack}/image{img_id:03d}.bmp"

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

    print("\n=== Qualitative PCBI Pair Analysis ===\n")
    print("Pair | Attack   | pHash | ipHash | DMpHash")
    print("-" * 46)

    for (a, b) in PAIRS:
        for atk in ATTACKS:
            img1 = load(a, atk)
            img2 = load(b, atk)

            # pHash
            h1, h2 = phash(img1), phash(img2)
            s_p = 1 - hamming_distance(h1, h2) / 64
            r_p = "SAME" if s_p >= PHASH_THR else "DIFF"

            # ipHash
            h1, h2 = iphash(img1), iphash(img2)
            s_i = 1 - hamming_distance(h1, h2) / 64
            r_i = "SAME" if s_i >= IPHASH_THR else "DIFF"

            # DMpHash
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
            r_d = "SAME" if s_d >= dm_thr else "DIFF"

            print(
                f"{a:03d}-{b:03d} | {atk:8s} | "
                f"{r_p:4s} | {r_i:6s} | {r_d:7s}"
            )

        print("-" * 46)


if __name__ == "__main__":
    main()
