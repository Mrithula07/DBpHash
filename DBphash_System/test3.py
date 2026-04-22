import numpy as np
from similarity.distance import *

h1 = np.array([0,1,1,0,1,0,1,0], dtype=np.uint8)
h2 = np.array([1,1,0,0,1,0,1,1], dtype=np.uint8)

print("HD:", hamming_distance(h1, h2))
print("NHD:", normalized_hamming_distance(h1, h2))
