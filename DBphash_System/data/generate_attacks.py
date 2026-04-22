import os
import cv2
import numpy as np

RAW_DIR = "data/raw"
ATTACK_DIR = "data/attacks"

# ---------- Attack functions ----------

def gaussian_noise(img, sigma=0.02):
    noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
    noisy = img.astype(np.float32) / 255.0 + noise
    noisy = np.clip(noisy, 0, 1)
    return (noisy * 255).astype(np.uint8)


def jpeg_compression(img, quality=10):
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, enc = cv2.imencode(".jpg", img, encode_param)
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def median_filter(img, ksize=3):
    return cv2.medianBlur(img, ksize)


def rotate_image(img, angle=30):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
    return cv2.warpAffine(
        img, M, (w, h),
        borderMode=cv2.BORDER_REFLECT
    )


def scale_image(img, scale=0.9):
    h, w = img.shape[:2]
    resized = cv2.resize(img, None, fx=scale, fy=scale)

    canvas = np.zeros_like(img)
    rh, rw = resized.shape[:2]

    y_offset = (h - rh) // 2
    x_offset = (w - rw) // 2

    canvas[y_offset:y_offset+rh, x_offset:x_offset+rw] = resized
    return canvas

# ---------- Main generation ----------

def main():
    images = [
        f for f in os.listdir(RAW_DIR)
        if f.lower().endswith((".bmp", ".png", ".jpg", ".jpeg"))
    ]

    for img_name in images:
        img_path = os.path.join(RAW_DIR, img_name)
        img = cv2.imread(img_path)

        if img is None:
            continue

        cv2.imwrite(
            os.path.join(ATTACK_DIR, "gaussian", img_name),
            gaussian_noise(img)
        )

        cv2.imwrite(
            os.path.join(ATTACK_DIR, "jpeg", img_name),
            jpeg_compression(img)
        )

        cv2.imwrite(
            os.path.join(ATTACK_DIR, "median", img_name),
            median_filter(img)
        )

        cv2.imwrite(
            os.path.join(ATTACK_DIR, "rotate", img_name),
            rotate_image(img)
        )

        cv2.imwrite(
            os.path.join(ATTACK_DIR, "scale", img_name),
            scale_image(img)
        )

    print("Attack image generation completed.")


if __name__ == "__main__":
    main()
