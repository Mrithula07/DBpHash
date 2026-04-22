# similarity/distance.py

import numpy as np


def hamming_distance(hash1, hash2):
    """
    Compute Hamming Distance between two binary hashes.

    Inputs:
        hash1, hash2 : np.ndarray of uint8 (0/1)
    Output:
        int
    """
    assert len(hash1) == len(hash2), "Hash lengths must match"
    return int(np.sum(hash1 != hash2))


def normalized_hamming_distance(hash1, hash2):
    """
    Normalized Hamming Distance in [0,1]
    """
    hd = hamming_distance(hash1, hash2)
    return hd / len(hash1)


def component_hamming_distance(mid1, high1, mid2, high2):
    """
    Component-wise Hamming Distance for DMpHash.

    Inputs:
        mid1, high1 : components of hash1
        mid2, high2 : components of hash2

    Outputs:
        hd_mid, hd_high
    """
    assert len(mid1) == len(mid2), "Mid-band lengths must match"
    assert len(high1) == len(high2), "High-band lengths must match"

    hd_mid = int(np.sum(mid1 != mid2))
    hd_high = int(np.sum(high1 != high2))

    return hd_mid, hd_high


def weighted_hamming_distance(
    hd_mid,
    hd_high,
    w_mid=0.5,
    w_high=0.5
):
    """
    Weighted Hamming Distance for DMpHash.

    Used after adaptive weight learning.

    Output:
        float
    """
    assert abs(w_mid + w_high - 1.0) < 1e-6, "Weights must sum to 1"
    return w_mid * hd_mid + w_high * hd_high


def normalized_weighted_distance(
    hd_mid,
    hd_high,
    mid_len,
    high_len,
    w_mid=0.5,
    w_high=0.5
):
    """
    Normalized weighted distance in [0,1]

    Useful for ROC / similarity score.
    """
    norm_mid = hd_mid / mid_len
    norm_high = hd_high / high_len

    return w_mid * norm_mid + w_high * norm_high
