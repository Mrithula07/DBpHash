# evaluation/build_pairs.py

import os
import random
import cv2


def load_split(split_file):
    with open(split_file, "r") as f:
        return [line.strip() for line in f.readlines()]


def build_pairs(
    data_root,
    split_file,
    attacks,
    num_impostors=5,
    seed=42
):
    """
    Build genuine and impostor pairs for a given split.

    Returns:
        list of dicts with:
        {
            img1_path,
            img2_path,
            label,        # 1 = same, 0 = different
            attack        # attack name or 'none'
        }
    """
    random.seed(seed)

    raw_dir = os.path.join(data_root, "raw")
    attack_dir = os.path.join(data_root, "attacks")

    image_list = load_split(split_file)
    pairs = []

    # ---------- Genuine pairs ----------
    for img_name in image_list:
        img1_path = os.path.join(raw_dir, img_name)

        for attack in attacks:
            img2_path = os.path.join(
                attack_dir,
                attack,
                img_name
            )

            if not os.path.exists(img2_path):
                continue

            pairs.append({
                "img1": img1_path,
                "img2": img2_path,
                "label": 1,
                "attack": attack
            })

    # ---------- Impostor pairs ----------
    for img_name in image_list:
        img1_path = os.path.join(raw_dir, img_name)

        others = random.sample(
            [x for x in image_list if x != img_name],
            min(num_impostors, len(image_list) - 1)
        )

        for other in others:
            img2_path = os.path.join(raw_dir, other)

            pairs.append({
                "img1": img1_path,
                "img2": img2_path,
                "label": 0,
                "attack": "none"
            })

    return pairs
