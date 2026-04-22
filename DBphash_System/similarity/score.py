import numpy as np

import numpy as np

def compute_adaptive_weights(
    hd_mid_same,
    hd_high_same,
    eps=1e-8
):
    """
    Original adaptive weighting (as in paper):
    - Based ONLY on inverse variance of genuine pairs

    Inputs:
        hd_mid_same, hd_high_same : Hamming distances for genuine pairs

    Output:
        w_mid, w_high
    """

    # Convert to arrays
    mid_same = np.array(hd_mid_same, dtype=np.float32)
    high_same = np.array(hd_high_same, dtype=np.float32)

    # -------------------------
    # 1. Compute standard deviation (stability)
    # -------------------------
    std_mid = np.std(mid_same)
    std_high = np.std(high_same)

    # -------------------------
    # 2. Inverse-variance weighting
    # -------------------------
    inv_mid = 1.0 / (std_mid + eps)
    inv_high = 1.0 / (std_high + eps)

    # -------------------------
    # 3. Normalize weights
    # -------------------------
    total = inv_mid + inv_high + eps

    w_mid = inv_mid / total
    w_high = inv_high / total

    return float(w_mid), float(w_high)

def similarity_score_dmphash(
    hd_mid,
    hd_high,
    mid_len,
    high_len,
    w_mid,
    w_high
):
    """
    Compute final DMpHash similarity score in [0,1].
    """

    # Normalized distances
    nhd_mid = hd_mid / mid_len
    nhd_high = hd_high / high_len

    # Convert to similarity
    sim_mid = 1.0 - nhd_mid
    sim_high = 1.0 - nhd_high

    score = w_mid * sim_mid + w_high * sim_high

    return max(0.0, min(1.0, score))