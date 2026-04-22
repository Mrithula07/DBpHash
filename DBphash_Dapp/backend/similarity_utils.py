import numpy as np
from config import W_MID, W_HIGH, THRESHOLD


def hamming_distance(a, b):
    return np.sum(a != b)


def similarity_score(mid1, high1, mid2, high2):
    hd_mid = hamming_distance(mid1, mid2)
    hd_high = hamming_distance(high1, high2)

    mid_len = len(mid1)
    high_len = len(high1)

    nhd_mid = hd_mid / mid_len
    nhd_high = hd_high / high_len

    sim_mid = 1.0 - nhd_mid
    sim_high = 1.0 - nhd_high

    score = W_MID * sim_mid + W_HIGH * sim_high
    return max(0.0, min(1.0, score))


def is_duplicate(score):
    return score >= THRESHOLD
