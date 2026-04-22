# hashing/iphash.py

import numpy as np
from scipy.fftpack import dct
from hashing.preprocess import preprocess_image


def dct2(img):
    """
    2D orthonormal DCT
    """
    return dct(dct(img.T, norm="ortho").T, norm="ortho")


def iphash(img_bgr):
    """
    Improved Perceptual Hash (ipHash) for
    purely chromatic background images.

    Based on IEEE TMM paper:
    - Uses high-frequency DCT band
    - Fixed thresholding
    - 64-bit output

    Returns:
        hash_vector : np.ndarray (uint8, length 64)
    """
    # Preprocess
    img = preprocess_image(img_bgr, size=32)

    # DCT
    dct_coeffs = dct2(img)

    # Extract high-frequency band [24:32, 24:32]
    high_band = dct_coeffs[24:32, 24:32]

    # Mean-based thresholding
    mean_val = np.mean(high_band)
    bits = (high_band.flatten() >= mean_val).astype(np.uint8)

    return bits
