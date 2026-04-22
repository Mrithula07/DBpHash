import cv2
from hashing.iphash import iphash

img = cv2.imread("data/raw/image001.bmp")
h = iphash(img)

print("ipHash length:", len(h))
print("Self HD:", (h != h).sum())

