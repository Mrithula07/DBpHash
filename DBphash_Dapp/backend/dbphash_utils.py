import cv2
import numpy as np
from scipy.fftpack import dct


# -------- Preprocess --------
def preprocess_image(img_bgr, size=32):
    img = cv2.resize(img_bgr, (size, size))
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img_gray = img_gray.astype(np.float32) / 255.0
    return img_gray


# -------- DCT --------
def dct2(img):
    return dct(dct(img.T, norm="ortho").T, norm="ortho")


def extract_band(dct_coeffs, start, end):
    return dct_coeffs[start:end, start:end]


def energy_normalize(band):
    energy = np.sqrt(np.sum(band ** 2)) + 1e-8
    return band / energy


def binarize_band(band):
    flat = band.flatten()
    mean_val = np.mean(flat)
    bits = (flat >= mean_val).astype(np.uint8)
    return bits


def compute_dbhash(img_bgr):
    img = preprocess_image(img_bgr, size=32)

    dct_coeffs = dct2(img)

    mid_band = extract_band(dct_coeffs, 8, 16)
    high_band = extract_band(dct_coeffs, 24, 32)

    mid_band = energy_normalize(mid_band)
    high_band = energy_normalize(high_band)

    mid_bits = binarize_band(mid_band)
    high_bits = binarize_band(high_band)

    hash_vector = np.concatenate([mid_bits, high_bits])

    return hash_vector, {
        "mid": mid_bits,
        "high": high_bits
    }


# -------- Convert to bytes32 for Solidity --------
def hash_to_bytes32(hash_vector):
    """
    Convert binary vector (0/1) into 32-byte hex string
    """
    bit_string = "".join(map(str, hash_vector))
    hex_string = hex(int(bit_string, 2))[2:].zfill(64)
    return "0x" + hex_string
