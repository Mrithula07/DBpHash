import cv2
from hashing.baselines import ahash, dhash, phash, whash

img = cv2.imread("data/raw/image001.bmp")

print("aHash:", len(ahash(img)))
print("dHash:", len(dhash(img)))
print("pHash:", len(phash(img)))
print("wHash:", len(whash(img)))
