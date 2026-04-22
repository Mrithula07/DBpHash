from similarity.score import *

hd_mid_list = [10, 12, 9, 11, 10]
hd_high_list = [20, 25, 18, 30, 22]

w_mid, w_high = compute_adaptive_weights(hd_mid_list, hd_high_list)
print("Weights:", w_mid, w_high)

score = similarity_score_dmphash(
    hd_mid=10,
    hd_high=20,
    mid_len=64,
    high_len=64,
    w_mid=w_mid,
    w_high=w_high
)

print("Similarity score:", score)
