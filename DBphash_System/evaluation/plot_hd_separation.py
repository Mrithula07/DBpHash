import os
import cv2
import numpy as np
import matplotlib

# Headless backend (important for batch saving)
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from evaluation.build_pairs import build_pairs
from hashing.baselines import ahash, dhash, phash, whash
from hashing.iphash import iphash
from hashing.dmphash import dmphash   # <-- DBpHash implementation
from similarity.distance import hamming_distance, component_hamming_distance

# ===========================
# CONFIGURATION
# ===========================

DATA_ROOT = "data"
TEST_SPLIT = "data/splits/test.txt"
ATTACKS = ["gaussian", "jpeg", "median", "rotate", "scale"]

OUTPUT_DIR = r"E:\Edrive_mrithu_laptop\CLG\Sem 8\Results_Images"
OUTPUT_FILE = "hd_separation_dbphash.pdf"

# ===========================
# HELPER
# ===========================

def load_image(p):
    img = cv2.imread(p)
    if img is None:
        raise IOError(p)
    return img

# ===========================
# COMPUTE DISTANCES
# ===========================

methods = ["aHash", "dHash", "pHash", "wHash", "ipHash", "DBpHash"]
same_hd = {m: [] for m in methods}
diff_hd = {m: [] for m in methods}

pairs = build_pairs(DATA_ROOT, TEST_SPLIT, ATTACKS, num_impostors=5)

for p in pairs:
    img1 = load_image(p["img1"])
    img2 = load_image(p["img2"])
    label = p["label"]

    # Baselines
    for name, fn in [("aHash", ahash), ("dHash", dhash),
                     ("pHash", phash), ("wHash", whash)]:
        h1, h2 = fn(img1), fn(img2)
        hd = hamming_distance(h1, h2)
        (same_hd if label else diff_hd)[name].append(hd)

    # ipHash
    h1, h2 = iphash(img1), iphash(img2)
    hd = hamming_distance(h1, h2)
    (same_hd if label else diff_hd)["ipHash"].append(hd)

    # DBpHash
    _, c1 = dmphash(img1)
    _, c2 = dmphash(img2)

    hd_mid, hd_high = component_hamming_distance(
        c1["mid"], c1["high"],
        c2["mid"], c2["high"]
    )

    hd_total = hd_mid + hd_high
    (same_hd if label else diff_hd)["DBpHash"].append(hd_total)

# ===========================
# MEAN COMPUTATION
# ===========================

same_means = [np.mean(same_hd[m]) for m in methods]
diff_means = [np.mean(diff_hd[m]) for m in methods]

# ===========================
# PLOT (Journal Quality)
# ===========================

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "legend.fontsize": 9
})

x = np.arange(len(methods))
w = 0.35

plt.figure(figsize=(6, 4))

plt.bar(x - w/2, same_means, width=w, label="Original vs Attacked (Genuine)")
plt.bar(x + w/2, diff_means, width=w, label="Different PCBI Images (Imposter)")

plt.xticks(x, methods, rotation=30)
plt.ylabel("Mean Hamming Distance")
plt.title("Mean HD Separation on PCBI Dataset")
plt.legend()
plt.tight_layout()

# ===========================
# SAVE
# ===========================

os.makedirs(OUTPUT_DIR, exist_ok=True)
save_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)

plt.savefig(save_path, format="pdf", bbox_inches="tight")
plt.close()

print(f"Saved successfully at: {save_path}")
