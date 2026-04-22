import os
import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import entropy

from hashing.dmphash import dmphash


# ===========================
# CONFIGURATION
# ===========================

DATA_ROOT = "data/raw"
OUTPUT_DIR = "results/hash_quality"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Shared style
PLT_RC = {
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
}


# ===========================
# HELPERS
# ===========================

def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise IOError(path)
    return img


def get_all_hashes():
    hashes = []
    for fname in os.listdir(DATA_ROOT):
        path = os.path.join(DATA_ROOT, fname)
        img = load_image(path)
        h, _ = dmphash(img)
        hashes.append(np.array(h, dtype=int))
    return np.array(hashes)


# ===========================
# 1. BIT DISTRIBUTION
# ===========================

def bit_distribution_test(hashes):
    plt.rcParams.update(PLT_RC)

    bit_means = np.mean(hashes, axis=0)
    n_bits = len(bit_means)
    x = np.arange(n_bits)

    # Color each bar by deviation from 0.5 — teal=close, orange=far
    deviations = np.abs(bit_means - 0.5)
    norm = plt.Normalize(vmin=0, vmax=0.3)
    cmap = plt.cm.RdYlGn_r  # green=uniform, red=biased

    fig, ax = plt.subplots(figsize=(7, 3.2))

    bars = ax.bar(x, bit_means, color=cmap(norm(deviations)),
                  width=1.0, linewidth=0)

    # Reference line at 0.5
    ax.axhline(0.5, color="#333333", linewidth=1.0, linestyle="--", alpha=0.6, label="Ideal (0.5)")

    # Shaded ±0.05 band around ideal
    ax.axhspan(0.45, 0.55, alpha=0.07, color="#2a9d8f", label="±0.05 tolerance band")

    # Mid-band boundary (bits 0–63 = mid, 64–127 = high)
    ax.axvline(63.5, color="grey", linewidth=0.8, linestyle=":", alpha=0.7)
    ax.text(31, 0.62, "Mid-frequency band", ha="center", fontsize=8, color="grey")
    ax.text(95, 0.62, "High-frequency band", ha="center", fontsize=8, color="grey")

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, pad=0.02, fraction=0.025)
    cbar.set_label("Bias from 0.5", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    ax.set_xlabel("Bit Position")
    ax.set_ylabel("Probability of 1")
    ax.set_title("Bit Distribution Across Dataset", pad=10)
    ax.set_xlim(-1, n_bits)
    ax.set_ylim(0, 0.7)
    ax.legend(fontsize=8, frameon=False, loc="lower right")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "bit_distribution.pdf"), dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Mean bit probability: {np.mean(bit_means):.4f}")


# ===========================
# 2. HAMMING DISTANCE DISTRIBUTION
# ===========================

def hamming_distance(a, b):
    return np.sum(a != b)


def hamming_distribution_test(hashes):
    plt.rcParams.update(PLT_RC)

    dists = []
    n = len(hashes)
    for i in range(n):
        for j in range(i + 1, n):
            dists.append(hamming_distance(hashes[i], hashes[j]))
    dists = np.array(dists)

    fig, ax = plt.subplots(figsize=(5.5, 3.2))

    counts, bin_edges, patches = ax.hist(dists, bins=30, edgecolor="white",
                                          linewidth=0.4, zorder=2)

    # Colour bars by proximity to ideal centre (64)
    bin_centres = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    ideal = 64
    max_dev = max(abs(bin_centres - ideal))
    norm = plt.Normalize(vmin=0, vmax=max_dev)
    cmap = plt.cm.RdYlGn_r
    for patch, centre in zip(patches, bin_centres):
        patch.set_facecolor(cmap(norm(abs(centre - ideal))))

    # Ideal reference
    ax.axvline(ideal, color="#333333", linewidth=1.2, linestyle="--",
               alpha=0.7, label=f"Ideal centre ({ideal})")

    # Mean line
    mean_hd = np.mean(dists)
    ax.axvline(mean_hd, color="#e76f51", linewidth=1.2, linestyle="-",
               alpha=0.85, label=f"Observed mean ({mean_hd:.1f})")

    # Shaded normal region ±1 std
    std_hd = np.std(dists)
    ax.axvspan(mean_hd - std_hd, mean_hd + std_hd, alpha=0.07,
               color="#2a9d8f", label="±1 std range")

    ax.set_xlabel("Hamming Distance")
    ax.set_ylabel("Frequency")
    ax.set_title("Pairwise Hamming Distance Distribution", pad=10)
    ax.legend(fontsize=8, frameon=False)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "hd_distribution.pdf"), dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Mean HD: {mean_hd:.4f}  |  Std: {std_hd:.4f}")


# ===========================
# 3. ENTROPY TEST
# ===========================

def entropy_test(hashes):
    plt.rcParams.update(PLT_RC)

    entropies = []
    for h in hashes:
        p = np.mean(h)
        p = np.clip(p, 1e-10, 1 - 1e-10)   # avoid log(0)
        ent = entropy([p, 1 - p], base=2)
        entropies.append(ent)

    entropies = np.array(entropies)
    mean_ent = np.mean(entropies)

    fig, ax = plt.subplots(figsize=(5.5, 3.2))

    counts, bin_edges, patches = ax.hist(entropies, bins=20, edgecolor="white",
                                          linewidth=0.4, zorder=2)

    # Colour bars: teal near 1.0 (ideal), orange near 0 (poor)
    bin_centres = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    norm = plt.Normalize(vmin=0, vmax=1)
    cmap = plt.cm.RdYlGn
    for patch, centre in zip(patches, bin_centres):
        patch.set_facecolor(cmap(norm(centre)))

    # Ideal reference
    ax.axvline(1.0, color="#333333", linewidth=1.2, linestyle="--",
               alpha=0.7, label="Ideal entropy (1.0 bit)")

    # Mean line
    ax.axvline(mean_ent, color="#e76f51", linewidth=1.2, linestyle="-",
               alpha=0.85, label=f"Observed mean ({mean_ent:.4f})")

    ax.set_xlabel("Shannon Entropy (bits)")
    ax.set_ylabel("Number of Hashes")
    ax.set_title("Per-Hash Entropy Distribution", pad=10)
    ax.set_xlim(0.8, 1.05)
    ax.legend(fontsize=8, frameon=False, loc="upper left")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "entropy_distribution.pdf"), dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Mean entropy per hash: {mean_ent:.4f}")


# ===========================
# MAIN
# ===========================

def main():
    hashes = get_all_hashes()

    bit_distribution_test(hashes)
    hamming_distribution_test(hashes)
    entropy_test(hashes)

    print("All hash quality tests completed.")


if __name__ == "__main__":
    main()