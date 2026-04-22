# hashing/baselines.py

import numpy as np
import cv2
from PIL import Image
import imagehash


def to_pil_grayscale(img_bgr):
    """
    Convert OpenCV BGR image to PIL grayscale image.
    """
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    return pil_img.convert("L")


def ahash(img_bgr, hash_size=8):
    """
    Average Hash (aHash)
    Output: 64-bit binary numpy array
    """
    img = to_pil_grayscale(img_bgr)
    h = imagehash.average_hash(img, hash_size=hash_size)
    return np.array(h.hash, dtype=np.uint8).flatten()


def dhash(img_bgr, hash_size=8):
    """
    Difference Hash (dHash)
    Output: 64-bit binary numpy array
    """
    img = to_pil_grayscale(img_bgr)
    h = imagehash.dhash(img, hash_size=hash_size)
    return np.array(h.hash, dtype=np.uint8).flatten()


def phash(img_bgr, hash_size=8):
    """
    Perceptual Hash (pHash)
    Canonical implementation:
    - Grayscale
    - Internal resize to 32x32
    - Low-frequency DCT
    Output: 64-bit binary numpy array
    """
    img = to_pil_grayscale(img_bgr)
    h = imagehash.phash(img, hash_size=hash_size)
    return np.array(h.hash, dtype=np.uint8).flatten()


def whash(img_bgr, hash_size=8, mode="haar"):
    """
    Wavelet Hash (wHash)
    Uses Haar wavelet by default (standard choice in literature)
    Output: 64-bit binary numpy array
    """
    img = to_pil_grayscale(img_bgr)
    h = imagehash.whash(img, hash_size=hash_size, mode=mode)
    return np.array(h.hash, dtype=np.uint8).flatten()
