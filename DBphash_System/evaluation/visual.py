import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.fftpack import dct


# ---------- Core Functions ----------
def preprocess_image(img_bgr, size=32):
    img = cv2.resize(img_bgr, (size, size))
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img_gray.astype(np.float32) / 255.0


def dct2(img):
    return dct(dct(img.T, norm="ortho").T, norm="ortho")


def energy_normalize(band):
    energy = np.sqrt(np.sum(band ** 2)) + 1e-8
    return band / energy


def binarize_band(band):
    flat = band.flatten()
    mean_val = np.mean(flat)
    return (flat >= mean_val).astype(np.uint8), mean_val


# ---------- Visualization Function ----------
def visualize_dbphash(img_path):
    img_bgr = cv2.imread(img_path)
    img = preprocess_image(img_bgr)

    dct_coeffs = dct2(img)

    # Bands
    mid_band = dct_coeffs[8:16, 8:16]
    high_band = dct_coeffs[24:32, 24:32]

    mid_norm = energy_normalize(mid_band)
    high_norm = energy_normalize(high_band)

    mid_bits, mid_mean = binarize_band(mid_norm)
    high_bits, high_mean = binarize_band(high_norm)

    # ---------- Create Highlight Masks ----------
    dct_display = np.log(np.abs(dct_coeffs) + 1e-5)

    overlay = np.zeros((32, 32, 3))
    overlay[..., 1] = 0  # green
    overlay[..., 2] = 0  # red

    # Mid band → GREEN
    overlay[8:16, 8:16] = [0, 1, 0]

    # High band → RED
    overlay[24:32, 24:32] = [1, 0, 0]

    # ---------- Plot ----------
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    # Step 1: Input
    axes[0, 0].imshow(img, cmap='gray')
    axes[0, 0].set_title("Step 1: Input (32×32)")
    axes[0, 0].axis('off')

    # Step 2: DCT
    axes[0, 1].imshow(dct_display, cmap='gray')
    axes[0, 1].set_title("Step 2: DCT Spectrum")
    axes[0, 1].axis('off')

    # Step 3: Highlight Bands
    axes[0, 2].imshow(dct_display, cmap='gray')
    axes[0, 2].imshow(overlay, alpha=0.5)
    axes[0, 2].set_title("Step 3: Band Selection\nGreen=Mid | Red=High")
    axes[0, 2].axis('off')

    # Step 4: Mid band
    axes[1, 0].imshow(mid_norm, cmap='coolwarm')
    axes[1, 0].set_title(f"Mid Band (Normalized)\nMean={mid_mean:.3f}")
    axes[1, 0].axis('off')

    # Step 5: High band
    axes[1, 1].imshow(high_norm, cmap='coolwarm')
    axes[1, 1].set_title(f"High Band (Normalized)\nMean={high_mean:.3f}")
    axes[1, 1].axis('off')

    # Step 6: Binary hash preview
    hash_preview = np.concatenate([mid_bits, high_bits])[:64]
    axes[1, 2].imshow(hash_preview.reshape(8, 8), cmap='gray')
    axes[1, 2].set_title("Step 6: Binary Hash (Partial View)")
    axes[1, 2].axis('off')

    plt.tight_layout()
    plt.show()


# ---------- RUN ----------
visualize_dbphash("data/raw/image001.bmp")