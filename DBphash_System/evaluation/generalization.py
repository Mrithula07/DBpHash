import sys
import os
import random
import cv2
import numpy as np
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from hashing.dmphash import dmphash
from similarity.distance import component_hamming_distance
from similarity.score import similarity_score_dmphash


# -----------------------
# LOAD PARAMS
# -----------------------
with open("results/train_params.json", "r") as f:
    params = json.load(f)

w_mid = params["dmphash"]["w_mid"]
w_high = params["dmphash"]["w_high"]
gamma = params["dmphash"]["threshold"]


# -----------------------
# PHOTOMETRIC ATTACKS
# -----------------------
def gaussian_noise(img):
    noise = np.random.normal(0, 0.02, img.shape).astype(np.float32)
    noisy = img.astype(np.float32) / 255.0 + noise
    return (np.clip(noisy, 0, 1) * 255).astype(np.uint8)


def jpeg_compress(img):
    _, enc = cv2.imencode('.jpg', img, [int(cv2.IMWRITE_JPEG_QUALITY), 10])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def median_blur(img):
    return cv2.medianBlur(img, 3)


# -----------------------
# GEOMETRIC ATTACKS
# -----------------------
def rotate(img):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), 30, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)


def scale(img):
    h, w = img.shape[:2]
    resized = cv2.resize(img, None, fx=0.9, fy=0.9)

    canvas = np.zeros_like(img)
    rh, rw = resized.shape[:2]

    y_offset = (h - rh) // 2
    x_offset = (w - rw) // 2

    canvas[y_offset:y_offset+rh, x_offset:x_offset+rw] = resized
    return canvas


# -----------------------
# ATTACK SETS
# -----------------------
PHOTOMETRIC_ATTACKS = {
    "gaussian": gaussian_noise,
    "jpeg": jpeg_compress,
    "median": median_blur,
}

ALL_ATTACKS = {
    **PHOTOMETRIC_ATTACKS,
    "rotate": rotate,
    "scale": scale,
}


# -----------------------
# LOADERS
# -----------------------
def load_pcbi_test(txt_path, folder):
    images = []
    with open(txt_path, "r") as f:
        names = [line.strip() for line in f]

    for name in names:
        img = cv2.imread(os.path.join(folder, name))
        if img is not None:
            images.append(img)

    return images


def load_images(folder, max_images=200):
    imgs = []
    for f in os.listdir(folder):
        img = cv2.imread(os.path.join(folder, f))
        if img is not None:
            imgs.append(img)
        if len(imgs) >= max_images:
            break
    return imgs


def load_dtd(root, max_images=200):
    all_imgs = []
    for sub in os.listdir(root):
        sp = os.path.join(root, sub)
        if not os.path.isdir(sp):
            continue
        files = os.listdir(sp)[:5]
        for f in files:
            img = cv2.imread(os.path.join(sp, f))
            if img is not None:
                all_imgs.append(img)

    return random.sample(all_imgs, max_images)


# -----------------------
# PHOTOMETRIC EVAL (TABLES)
# -----------------------
def evaluate_photometric(images):
    TP = FP = TN = FN = 0
    genuine_scores = []
    impostor_scores = []

    comps = [dmphash(img)[1] for img in images]

    mid_len = len(comps[0]["mid"])
    high_len = len(comps[0]["high"])

    attack_tpr = {}

    # -------- Genuine --------
    for name, attack in PHOTOMETRIC_ATTACKS.items():
        TP_a = FN_a = 0

        for i, img in enumerate(images):
            img_dist = attack(img)
            _, c2 = dmphash(img_dist)

            hd_mid, hd_high = component_hamming_distance(
                comps[i]["mid"], comps[i]["high"],
                c2["mid"], c2["high"]
            )

            s = similarity_score_dmphash(
                hd_mid, hd_high, mid_len, high_len, w_mid, w_high
            )

            genuine_scores.append(s)

            if s >= gamma:
                TP += 1
                TP_a += 1
            else:
                FN += 1
                FN_a += 1

        attack_tpr[name] = TP_a / (TP_a + FN_a)

    # -------- Impostor --------
    for i in range(len(images)):
        others = random.sample(
            [j for j in range(len(images)) if j != i], 5
        )

        for j in others:
            hd_mid, hd_high = component_hamming_distance(
                comps[i]["mid"], comps[i]["high"],
                comps[j]["mid"], comps[j]["high"]
            )

            s = similarity_score_dmphash(
                hd_mid, hd_high, mid_len, high_len, w_mid, w_high
            )

            impostor_scores.append(s)

            if s >= gamma:
                FP += 1
            else:
                TN += 1

    # -------- Metrics --------
    FPR = FP / (FP + TN)
    BA = 0.5 * ((TP / (TP + FN)) + (1 - FPR))

    mu_g = np.mean(genuine_scores)
    mu_i = np.mean(impostor_scores)
    delta = mu_g - mu_i

    return attack_tpr, FPR, BA, mu_g, mu_i, delta


# -----------------------
# FULL EVAL (WITH GEOMETRY)
# -----------------------
def evaluate_with_geometry(images):
    TP = FP = TN = FN = 0

    comps = [dmphash(img)[1] for img in images]

    mid_len = len(comps[0]["mid"])
    high_len = len(comps[0]["high"])

    # Genuine
    for i, img in enumerate(images):
        for attack in ALL_ATTACKS.values():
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
            else:
                FN += 1

    # Impostor
    for i in range(len(images)):
        others = random.sample(
            [j for j in range(len(images)) if j != i], 5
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

    TPR = TP / (TP + FN)
    FPR = FP / (FP + TN)
    BA = 0.5 * (TPR + (1 - FPR))

    return BA


# -----------------------
# LOAD DATA
# -----------------------
pcbi = load_pcbi_test(
    r"E:\Edrive_mrithu_laptop\CLG\Sem 8\DMphash_System\data\splits\test.txt",
    r"E:\Edrive_mrithu_laptop\CLG\Sem 8\DMphash_System\data\raw"
)

bsds = load_images(
    r"C:\Users\Mrithulasree N\Downloads\bsds\images\train"
)

dtd = load_dtd(
    r"C:\Users\Mrithulasree N\Downloads\dtd\dtd\images"
)

datasets = {
    "PCBI": pcbi,
    "BSDS500": bsds,
    "DTD": dtd
}


# -----------------------
# RUN
# -----------------------
results = {}
ba_all = {}

for name, imgs in datasets.items():
    results[name] = evaluate_photometric(imgs)
    ba_all[name] = evaluate_with_geometry(imgs)


# -----------------------
# PRINT TABLES
# -----------------------
print("\n=== TABLE 1: GENERALIZATION (PHOTOMETRIC) ===")
print("Dataset | Gaussian | JPEG | Median | FPR | BA")

for k, v in results.items():
    tpr, fpr, ba, _, _, _ = v
    print(f"{k:<8} | {tpr['gaussian']:.3f} | {tpr['jpeg']:.3f} | {tpr['median']:.3f} | {fpr:.3f} | {ba:.3f}")


print("\n=== TABLE 2: SEPARATION ===")
print("Dataset | mu_g | mu_i | Delta")

for k, v in results.items():
    _, _, _, mu_g, mu_i, d = v
    print(f"{k:<8} | {mu_g:.3f} | {mu_i:.3f} | {d:.3f}")


print("\n=== OVERALL BA (INCLUDING GEOMETRIC) ===")
for k, v in ba_all.items():
    print(f"{k:<8} | BA_all = {v:.3f}")