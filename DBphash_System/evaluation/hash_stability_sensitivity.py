import os
import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluation.build_pairs import build_pairs
from hashing.dmphash import dmphash
from similarity.distance import component_hamming_distance


# ===========================
# CONFIGURATION
# ===========================

DATA_ROOT = "data"
SPLIT_FILE = "data/splits/test.txt"
ATTACKS = ["gaussian", "jpeg", "median", "rotate", "scale"]

PHOTOMETRIC = {"gaussian", "jpeg", "median"}
GEOMETRIC   = {"rotate", "scale"}

OUTPUT_DIR = "results/hash_quality"
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_FILE = "stability_sensitivity_dbphash.pdf"


# ===========================
# HELPER
# ===========================

def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise IOError(path)
    return img


def bit_flip_rate(h1, h2):
    return np.sum(h1 != h2) / len(h1)


# ===========================
# MAIN ANALYSIS
# ===========================

def main():

    pairs = build_pairs(
        data_root=DATA_ROOT,
        split_file=SPLIT_FILE,
        attacks=ATTACKS,
        num_impostors=5
    )

    photo_flips    = []
    geometric_flips = []
    imposter_flips = []

    for p in pairs:
        img1 = load_image(p["img1"])
        img2 = load_image(p["img2"])

        h1, _ = dmphash(img1)
        h2, _ = dmphash(img2)

        flip = bit_flip_rate(np.array(h1), np.array(h2))

        if p["label"] == 1:
            attack = p.get("attack", "")
            if attack in PHOTOMETRIC:
                photo_flips.append(flip)
            elif attack in GEOMETRIC:
                geometric_flips.append(flip)
            else:
                photo_flips.append(flip)
        else:
            imposter_flips.append(flip)

    photo_mean    = np.mean(photo_flips)    if photo_flips    else 0.0
    imposter_mean = np.mean(imposter_flips) if imposter_flips else 0.0

    print(f"Mean flip rate — photometric attacks : {photo_mean:.4f}  (n={len(photo_flips)})")
    print(f"Mean flip rate — imposter pairs      : {imposter_mean:.4f}  (n={len(imposter_flips)})")

    # ===========================
    # LOLLIPOP CHART (Journal Quality)
    # ===========================

    plt.rcParams.update({
        "font.family": "serif",
        "font.size":   10,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "axes.spines.top":   False,
        "axes.spines.right": False,
    })

    fig, ax = plt.subplots(figsize=(5.5, 2.4))

    labels = [
        "Photometric\nAttacks",
        "Imposter\nPairs",
    ]
    values = [photo_mean, imposter_mean]
    colors = ["#2a9d8f", "#e76f51"]

    y_pos = np.arange(len(labels))

    # Horizontal lollipop: stem + circle
    for i, (val, col) in enumerate(zip(values, colors)):
        ax.plot([0, val], [i, i], color=col, linewidth=2.0, solid_capstyle="round", zorder=2)
        ax.scatter(val, i, color=col, s=120, zorder=3)
        ax.text(val + 0.012, i, f"{val:.3f}", va="center", fontsize=9, color=col)

    # Shaded stability zone — only covers photometric (bottom) row
    ax.axvspan(0, 0.15, ymin=0.0, ymax=0.5, alpha=0.08, color="#2a9d8f")

    # Manual legend patch placed in the empty middle-right space
    from matplotlib.patches import Patch
    legend_patch = Patch(facecolor="#2a9d8f", alpha=0.25, label="Ideal stability zone")
    ax.legend(
        handles=[legend_patch],
        fontsize=8,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        loc="center",
        bbox_to_anchor=(0.62, 0.5)   # middle of chart, right half — clear empty space
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Mean Bit Flip Rate")
    ax.set_title("DBpHash: Hash Stability vs. Sensitivity", pad=10)
    ax.set_xlim(0, 0.75)
    ax.set_ylim(-0.5, 1.5)

    # Light vertical reference at 0.5
    ax.axvline(0.5, color="grey", linewidth=0.7, linestyle="--", alpha=0.5)
    ax.text(0.505, -0.45, "0.5 (random)", fontsize=7.5, color="grey", va="bottom")

    plt.tight_layout()

    save_path = os.path.join(OUTPUT_DIR, OUTPUT_FILE)
    plt.savefig(save_path, format="pdf", bbox_inches="tight", dpi=300)
    plt.close()

    print(f"\nSaved → {save_path}")


if __name__ == "__main__":
    main()