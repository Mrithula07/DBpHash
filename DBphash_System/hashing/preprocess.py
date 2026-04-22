# hashing/preprocess.py

import cv2
import numpy as np


def preprocess_image(img_bgr, size=32):
    """
    Standard preprocessing for all perceptual hashes.

    Steps:
    1. Resize to size x size
    2. Convert to grayscale
    3. Normalize to [0, 1]
    
    Input:
        img_bgr : np.ndarray (BGR, uint8)
    Output:
        img_gray : np.ndarray (size x size, float32)
    """
    # Resize
    img_resized = cv2.resize(
        img_bgr,
        (size, size),
        interpolation=cv2.INTER_AREA
    )

    # Convert to grayscale
    img_gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

    # Normalize
    img_gray = img_gray.astype(np.float32) / 255.0

    return img_gray
