import sys
import os
import random
import cv2
import numpy as np
import json

# Fix imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from hashing.dmphash import dmphash
from similarity.distance import component_hamming_distance
from similarity.score import similarity_score_dmphash


# -----------------------
# LOAD TRAINED PARAMS
# -----------------------
with open("results/train_params.json", "r") as f:
    params = json.load(f)

w_mid = params["dmphash"]["w_mid"]
w_high = params["dmphash"]["w_high"]
gamma = params["dmphash"]["threshold"]

print("\n[DEBUG] Loaded Parameters:")
print(f"w_mid = {w_mid:.3f}, w_high = {w_high:.3f}, gamma = {gamma:.3f}")


# -----------------------
# DISTORTIONS
# -----------------------
# -----------------------
# DISTORTIONS (MATCHED WITH GENERATION)
# -----------------------

def gaussian_noise(img, sigma=0.02):
    noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
    noisy = img.astype(np.float32) / 255.0 + noise
    noisy = np.clip(noisy, 0, 1)
    return (noisy * 255).astype(np.uint8)


def jpeg_compress(img, quality=10):
    _, enc = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def median_blur(img):
    return cv2.medianBlur(img, 3)


def rotate(img, angle=30):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


def scale(img, factor=0.9):
    h, w = img.shape[:2]
    resized = cv2.resize(img, None, fx=factor, fy=factor)

    canvas = np.zeros_like(img)
    rh, rw = resized.shape[:2]

    y_offset = (h - rh) // 2
    x_offset = (w - rw) // 2

    canvas[y_offset:y_offset+rh, x_offset:x_offset+rw] = resized
    return canvas


ATTACKS = {
    "gaussian": gaussian_noise,
    "jpeg": jpeg_compress,
    "median": median_blur,
    "rotate_30": rotate,
    "scale_0.9": scale,
}


# -----------------------
# LOAD IMAGES
# -----------------------
def load_images(folder, max_images=200):
    imgs = []
    for f in os.listdir(folder):
        path = os.path.join(folder, f)
        img = cv2.imread(path)
        if img is not None:
            imgs.append(img)
        if len(imgs) >= max_images:
            break
    return imgs


# -----------------------
# EVALUATION
# -----------------------
def evaluate(images, num_impostors=5):
    TP = FP = TN = FN = 0

    comps = []

    # Precompute hashes
    for img in images:
        _, c = dmphash(img)
        comps.append(c)

    mid_len = len(comps[0]["mid"])
    high_len = len(comps[0]["high"])

    print(f"\n[DEBUG] mid_len = {mid_len}, high_len = {high_len}")

    # -------- Per-attack tracking --------
    attack_stats = {
        k: {"TP": 0, "FN": 0} for k in ATTACKS
    }

    # -------- Genuine pairs --------
    for i, img in enumerate(images):
        for name, attack in ATTACKS.items():
            img_dist = attack(img)

            _, c2 = dmphash(img_dist)

            hd_mid, hd_high = component_hamming_distance(
                comps[i]["mid"], comps[i]["high"],
                c2["mid"], c2["high"]
            )

            s = similarity_score_dmphash(
                hd_mid, hd_high, mid_len, high_len, w_mid, w_high
            )

            if s >= gamma:
                TP += 1
                attack_stats[name]["TP"] += 1
            else:
                FN += 1
                attack_stats[name]["FN"] += 1

    # -------- Impostor pairs (GLOBAL) --------
    for i in range(len(images)):
        others = random.sample(
            [j for j in range(len(images)) if j != i],
            num_impostors
        )

        for j in others:
            hd_mid, hd_high = component_hamming_distance(
                comps[i]["mid"], comps[i]["high"],
                comps[j]["mid"], comps[j]["high"]
            )

            s = similarity_score_dmphash(
                hd_mid, hd_high, mid_len, high_len, w_mid, w_high
            )

            if s >= gamma:
                FP += 1
            else:
                TN += 1

    # -------- Overall Metrics --------
    TPR = TP / (TP + FN)
    FPR = FP / (FP + TN)
    FNR = FN / (TP + FN)
    BA = 0.5 * (TPR + (1 - FPR))

    # -------- Per-attack Metrics --------
    print("\n=== PER-ATTACK METRICS ===")
    print(f"{'Attack':<12} | {'TPR':<6} | {'FPR':<6} | {'FNR':<6} | {'BA':<6}")
    print("-" * 44)

    for k in attack_stats:
        TP_a = attack_stats[k]["TP"]
        FN_a = attack_stats[k]["FN"]

        if TP_a + FN_a == 0:
            continue

        TPR_a = TP_a / (TP_a + FN_a)
        FNR_a = FN_a / (TP_a + FN_a)

        FPR_a = FPR  # global
        BA_a = 0.5 * (TPR_a + (1 - FPR_a))

        print(f"{k:<12} | {TPR_a:.3f} | {FPR_a:.3f} | {FNR_a:.3f} | {BA_a:.3f}")

    return TPR, FPR, FNR, BA


# -----------------------
# RUN
# -----------------------
images = load_images(
    r"C:\Users\Mrithulasree N\Downloads\bsds\images\train",
    max_images=200
)

print(f"\n[DEBUG] Loaded {len(images)} images")

tpr, fpr, fnr, ba = evaluate(images)

print("\n===== FINAL RESULTS =====")
print(f"TPR: {tpr:.3f}")
print(f"FPR: {fpr:.3f}")
print(f"FNR: {fnr:.3f}")
print(f"BA:  {ba:.3f}")