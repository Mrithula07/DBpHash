import os
import cv2
import numpy as np
from tqdm import tqdm

from evaluation.build_pairs import build_pairs

from similarity.distance import component_hamming_distance
from similarity.score import similarity_score_dmphash


# -----------------------
# Custom DMpHash (with variable size)
# -----------------------
from scipy.fftpack import dct
from hashing.preprocess import preprocess_image


def dct2(img):
    return dct(dct(img.T, norm="ortho").T, norm="ortho")


def energy_normalize(band):
    return band / (np.sqrt(np.sum(band ** 2)) + 1e-8)


def binarize_band(band):
    flat = band.flatten()
    mean_val = np.mean(flat)
    return (flat >= mean_val).astype(np.uint8)


def extract_bands_scaled(dct_coeffs, size):
    """
    Scale bands proportionally (CRITICAL FIX)
    """
    mid_start = int(0.25 * size)
    mid_end   = int(0.5 * size)

    high_start = int(0.75 * size)
    high_end   = size

    mid = dct_coeffs[mid_start:mid_end, mid_start:mid_end]
    high = dct_coeffs[high_start:high_end, high_start:high_end]

    return mid, high


def dmphash_resizable(img_bgr, size):
    img = preprocess_image(img_bgr, size=size)
    dct_coeffs = dct2(img)

    mid_band, high_band = extract_bands_scaled(dct_coeffs, size)

    mid_band = energy_normalize(mid_band)
    high_band = energy_normalize(high_band)

    mid_bits = binarize_band(mid_band)
    high_bits = binarize_band(high_band)

    return {
        "mid": mid_bits,
        "high": high_bits
    }


# -----------------------
# MAIN EXPERIMENT
# -----------------------

DATA_ROOT = "data"
TEST_SPLIT = "data/splits/test.txt"
ATTACKS = ["gaussian", "jpeg", "median", "rotate", "scale"]

SIZES = [8, 16, 32, 64, 128]


def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise IOError(f"Failed to load: {path}")
    return img


def evaluate_resolution():
    print("=== Resolution Study (Comment 9) ===")

    pairs = build_pairs(
        data_root=DATA_ROOT,
        split_file=TEST_SPLIT,
        attacks=ATTACKS,
        num_impostors=5
    )

    print(f"Total pairs: {len(pairs)}")

    results = []

    for size in SIZES:
        print(f"\n--- Size: {size}x{size} ---")

        genuine_scores = []
        imposter_scores = []

        for p in tqdm(pairs):
            img1 = load_image(p["img1"])
            img2 = load_image(p["img2"])

            label = p["label"]

            c1 = dmphash_resizable(img1, size)
            c2 = dmphash_resizable(img2, size)

            hd_mid, hd_high = component_hamming_distance(
                c1["mid"], c1["high"],
                c2["mid"], c2["high"]
            )

            sim = similarity_score_dmphash(
                hd_mid,
                hd_high,
                len(c1["mid"]),
                len(c1["high"]),
                0.5, 0.5   # equal weights for fair comparison
            )

            if label == 1:
                genuine_scores.append(sim)
            else:
                imposter_scores.append(sim)

        mu_g = np.mean(genuine_scores)
        mu_i = np.mean(imposter_scores)
        delta = mu_g - mu_i

        gamma = (mu_g + mu_i) / 2

        fpr = np.mean([1 if s >= gamma else 0 for s in imposter_scores])

        results.append((size, mu_g, mu_i, delta, fpr))

    return results


def print_results(results):
    print("\n=== FINAL TABLE ===")
    print("Size | mu_g | mu_i | Delta | FPR")

    for r in results:
        print(f"{r[0]}x{r[0]} | {r[1]:.3f} | {r[2]:.3f} | {r[3]:.3f} | {r[4]:.3f}")


if __name__ == "__main__":
    results = evaluate_resolution()
    print_results(results)