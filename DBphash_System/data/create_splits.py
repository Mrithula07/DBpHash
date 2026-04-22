import os
import random

RAW_DIR = "data/raw"
TRAIN_RATIO = 0.8
SEED = 42

def main():
    random.seed(SEED)

    images = sorted([
        f for f in os.listdir(RAW_DIR)
        if f.lower().endswith((".bmp", ".png", ".jpg", ".jpeg"))
    ])

    random.shuffle(images)

    split_idx = int(len(images) * TRAIN_RATIO)
    train_images = images[:split_idx]
    test_images = images[split_idx:]

    os.makedirs("data/splits", exist_ok=True)

    with open("data/splits/train.txt", "w") as f:
        for img in train_images:
            f.write(img + "\n")

    with open("data/splits/test.txt", "w") as f:
        for img in test_images:
            f.write(img + "\n")

    print(f"Total images: {len(images)}")
    print(f"Train images: {len(train_images)}")
    print(f"Test images : {len(test_images)}")

if __name__ == "__main__":
    main()
