import os
import cv2
import matplotlib.pyplot as plt

# -----------------------
# CONFIG
# -----------------------
DATA_ROOT = "data"

images = ["image016.bmp", "image018.bmp"]

attacks = [
    ("raw", "raw"),
    ("gaussian", "gaussian"),
    ("jpeg", "jpeg"),
    ("median", "median"),
]

# -----------------------
# LOAD IMAGE
# -----------------------
def load_img(folder, name):
    if folder == "raw":
        path = os.path.join(DATA_ROOT, "raw", name)
    else:
        path = os.path.join(DATA_ROOT, "attacks", folder, name)

    img = cv2.imread(path)

    if img is None:
        raise ValueError(f"Image not found: {path}")

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# -----------------------
# SAVE IMAGE AS PDF
# -----------------------
def save_as_pdf(img, save_path):
    plt.figure(figsize=(4, 4))
    plt.imshow(img)
    plt.axis("off")
    plt.savefig(save_path, bbox_inches="tight", pad_inches=0)
    plt.close()


# -----------------------
# MAIN FUNCTION
# -----------------------
def export_distorted_images():
    base_output = os.path.join("results", "distorted_images")

    for attack_name, folder in attacks:
        attack_folder = os.path.join(base_output, attack_name)
        os.makedirs(attack_folder, exist_ok=True)

        for img_name in images:
            img = load_img(folder, img_name)

            # Change extension to .pdf
            pdf_name = img_name.replace(".bmp", ".pdf")
            save_path = os.path.join(attack_folder, pdf_name)

            save_as_pdf(img, save_path)

            print(f"✅ Saved: {save_path}")


# -----------------------
# RUN
# -----------------------
if __name__ == "__main__":
    export_distorted_images()