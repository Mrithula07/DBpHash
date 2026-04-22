# hashing/dmphash.py

import numpy as np
from scipy.fftpack import dct
from hashing.preprocess import preprocess_image


def dct2(img):
    """
    2D orthonormal DCT
    """
    return dct(dct(img.T, norm="ortho").T, norm="ortho")


def extract_band(dct_coeffs, start, end):
    """
    Extract square DCT band [start:end, start:end]
    """
    return dct_coeffs[start:end, start:end]


def energy_normalize(band):
    """
    Energy normalization for robustness to contrast scaling
    """
    energy = np.sqrt(np.sum(band ** 2)) + 1e-8
    return band / energy


def binarize_band(
    band,
    use_signed_magnitude=True
):
    """
    Convert band to binary hash.

    If use_signed_magnitude:
        - 1 bit for sign
        - 1 bit for relative magnitude (median)
    Else:
        - Mean thresholding
    """
    flat = band.flatten()

    if use_signed_magnitude:
        median_val = np.median(np.abs(flat))
        bits = []

        for v in flat:
            sign_bit = 1 if v >= 0 else 0
            mag_bit = 1 if abs(v) >= median_val else 0
            bits.extend([sign_bit, mag_bit])

        return np.array(bits, dtype=np.uint8)

    else:
        mean_val = np.mean(flat)
        bits = (flat >= mean_val).astype(np.uint8)
        return bits


def dmphash(
    img_bgr,
    use_energy_norm=True,
    use_signed_magnitude=False
):
    """
    Compute DMpHash for a given image.

    Returns:
        hash_vector : np.ndarray (uint8)
        components  : dict with mid and high band hashes
    """
    # Preprocess
    img = preprocess_image(img_bgr, size=32)

    # DCT
    dct_coeffs = dct2(img)

    # Extract bands
    mid_band = extract_band(dct_coeffs, 8, 16)
    high_band = extract_band(dct_coeffs, 24, 32)

    # Energy normalization (Improvement 1)
    if use_energy_norm:
        mid_band = energy_normalize(mid_band)
        high_band = energy_normalize(high_band)

    # Binarization
    mid_bits = binarize_band(
        mid_band,
        use_signed_magnitude=use_signed_magnitude
    )

    high_bits = binarize_band(
        high_band,
        use_signed_magnitude=use_signed_magnitude
    )

    # Concatenate
    hash_vector = np.concatenate([mid_bits, high_bits])

    return hash_vector, {
        "mid": mid_bits,
        "high": high_bits
    }
