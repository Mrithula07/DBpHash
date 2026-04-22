import cv2
from hashing.dmphash import dmphash

img = cv2.imread("E:/Edrive_mrithu_laptop/CLG/Sem 8/DMphash/data/images/images/image001.bmp")

h, comp = dmphash(img)

print("Hash length:", len(h))
print("Self HD:", (h != h).sum())
