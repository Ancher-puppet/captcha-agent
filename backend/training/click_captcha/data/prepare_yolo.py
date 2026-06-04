"""
将标注数据转换为 YOLO 训练格式。

支持的输入格式:
  - LabelMe JSON (每张图片对应一个 .json 文件)
  - 简单 CSV: image_path,x1,y1,x2,y2,class_name
  - 已有 YOLO txt 文件直接复制并分割

用法:
  python train/data/prepare_yolo.py --input_dir ./annotations --format labelme
  python train/data/prepare_yolo.py --input_dir ./yolo_labels --format copy --val_ratio 0.2
"""

import os
import json
import shutil
import argparse
import random
from pathlib import Path

import cv2
import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import YOLO_DATA_DIR, YOLO_DATA_YAML, PROJECT_ROOT

CLASS_NAMES = ["text"]


def convert_labelme_json(json_path: str, img_w: int, img_h: int) -> list[str]:
    """将 LabelMe JSON 转为 YOLO txt 行列表。"""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    lines = []
    for shape in data.get("shapes", []):
        label = shape["label"]
        points = shape["points"]

        if label not in CLASS_NAMES:
            continue

        class_id = CLASS_NAMES.index(label)

        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)

        x_center = ((x_min + x_max) / 2) / img_w
        y_center = ((y_min + y_max) / 2) / img_h
        width = (x_max - x_min) / img_w
        height = (y_max - y_min) / img_h

        x_center = max(0, min(1, x_center))
        y_center = max(0, min(1, y_center))
        width = max(0, min(1, width))
        height = max(0, min(1, height))

        if width > 0.001 and height > 0.001:
            lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

    return lines


def convert_csv(csv_path: str) -> dict[str, list[str]]:
    """从 CSV 读取标注，返回 {image_name: [yolo_lines]}。"""
    import csv

    annotations: dict[str, list[str]] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_name = row["image_path"].replace("\\", "/").split("/")[-1]
            label = row["class_name"]
            if label not in CLASS_NAMES:
                continue
            class_id = CLASS_NAMES.index(label)
            x1, y1, x2, y2 = float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])
            # CSV 假设是像素坐标，需要图片尺寸来归一化，这里先存像素值，
            # 实际使用时建议直接用 YOLO 标注工具
            line = f"{class_id} {x1:.6f} {y1:.6f} {x2:.6f} {y2:.6f}"
            annotations.setdefault(img_name, []).append(line)

    return annotations


def prepare_from_labelme(
    input_dir: str,
    image_dir: str | None = None,
    val_ratio: float = 0.2,
    seed: int = 42,
):
    """从 LabelMe JSON + 图片目录准备 YOLO 数据集。"""
    json_files = sorted(Path(input_dir).glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"在 {input_dir} 中未找到 JSON 文件")

    if image_dir is None:
        image_dir = input_dir

    pairs = []
    for jf in json_files:
        stem = jf.stem
        for ext in [".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".PNG"]:
            img_path = Path(image_dir) / (stem + ext)
            if img_path.exists():
                pairs.append((img_path, jf))
                break

    if not pairs:
        raise FileNotFoundError(f"未找到与 JSON 匹配的图片，image_dir={image_dir}")

    random.seed(seed)
    random.shuffle(pairs)

    n_val = max(1, int(len(pairs) * val_ratio))
    val_pairs = pairs[:n_val]
    train_pairs = pairs[n_val:]

    subsets = {"train": train_pairs, "val": val_pairs}

    for subset, pair_list in subsets.items():
        img_out = os.path.join(YOLO_DATA_DIR, "images", subset)
        lbl_out = os.path.join(YOLO_DATA_DIR, "labels", subset)
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(lbl_out, exist_ok=True)

        for img_path, json_path in pair_list:
            stem = Path(img_path).stem

            img = cv2.imread(str(img_path))
            h, w = img.shape[:2]

            lines = convert_labelme_json(str(json_path), w, h)
            if not lines:
                print(f"  警告: {json_path.name} 无有效标注，跳过")
                continue

            shutil.copy(str(img_path), os.path.join(img_out, f"{stem}{Path(img_path).suffix}"))
            with open(os.path.join(lbl_out, f"{stem}.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(lines))

    print(f"训练集: {len(train_pairs)} 张, 验证集: {len(val_pairs)} 张")
    _write_data_yaml()


def prepare_from_copy(
    input_dir: str,
    val_ratio: float = 0.2,
    seed: int = 42,
):
    """从已有的 YOLO 格式目录复制并分割。期望 input_dir 下有 images/ 和 labels/。"""
    img_dir = os.path.join(input_dir, "images")
    lbl_dir = os.path.join(input_dir, "labels")

    # 尝试找图片
    images = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp"]:
        images.extend(Path(img_dir).glob(ext))
    images = sorted(images)

    if not images:
        raise FileNotFoundError(f"在 {img_dir} 中未找到图片")

    random.seed(seed)
    random.shuffle(images)

    n_val = max(1, int(len(images) * val_ratio))
    val_images = images[:n_val]
    train_images = images[n_val:]

    subsets = {"train": train_images, "val": val_images}

    for subset, img_list in subsets.items():
        img_out = os.path.join(YOLO_DATA_DIR, "images", subset)
        lbl_out = os.path.join(YOLO_DATA_DIR, "labels", subset)
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(lbl_out, exist_ok=True)

        for img_path in img_list:
            stem = img_path.stem
            lbl_path = os.path.join(lbl_dir, f"{stem}.txt")
            shutil.copy(str(img_path), os.path.join(img_out, img_path.name))
            if os.path.exists(lbl_path):
                shutil.copy(lbl_path, os.path.join(lbl_out, f"{stem}.txt"))
            else:
                print(f"  警告: {stem} 无对应标注文件")

    print(f"训练集: {len(train_images)} 张, 验证集: {len(val_images)} 张")
    _write_data_yaml()


def prepare_single_dir(
    input_dir: str,
    val_ratio: float = 0.2,
    seed: int = 42,
):
    """从混合目录准备：图片和同名 txt 在同一目录下。"""
    images = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp"]:
        images.extend(Path(input_dir).glob(ext))
    images = sorted(images)

    if not images:
        raise FileNotFoundError(f"在 {input_dir} 中未找到图片")

    random.seed(seed)
    random.shuffle(images)

    n_val = max(1, int(len(images) * val_ratio))
    val_images = images[:n_val]
    train_images = images[n_val:]

    subsets = {"train": train_images, "val": val_images}

    for subset, img_list in subsets.items():
        img_out = os.path.join(YOLO_DATA_DIR, "images", subset)
        lbl_out = os.path.join(YOLO_DATA_DIR, "labels", subset)
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(lbl_out, exist_ok=True)

        for img_path in img_list:
            stem = img_path.stem
            lbl_path = img_path.with_suffix(".txt")
            shutil.copy(str(img_path), os.path.join(img_out, img_path.name))
            if lbl_path.exists():
                shutil.copy(str(lbl_path), os.path.join(lbl_out, f"{stem}.txt"))
            else:
                print(f"  警告: {stem} 无对应标注文件")

    print(f"训练集: {len(train_images)} 张, 验证集: {len(val_images)} 张")
    _write_data_yaml()


def _write_data_yaml():
    """生成 data.yaml"""
    content = f"path: {YOLO_DATA_DIR}\ntrain: images/train\nval: images/val\nnc: 1\nnames:\n  0: text\n"
    with open(YOLO_DATA_YAML, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"已生成: {YOLO_DATA_YAML}")


def main():
    parser = argparse.ArgumentParser(description="准备 YOLO 训练数据")
    parser.add_argument("--input_dir", required=True, help="输入目录路径")
    parser.add_argument("--image_dir", default=None, help="图片目录（与 JSON 分开时使用）")
    parser.add_argument(
        "--format", default="labelme", choices=["labelme", "copy", "single"],
        help="输入格式: labelme=LabelMe JSON, copy=已有YOLO格式, single=图片和txt同目录"
    )
    parser.add_argument("--val_ratio", type=float, default=0.2, help="验证集比例")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    args = parser.parse_args()

    if args.format == "labelme":
        prepare_from_labelme(args.input_dir, args.image_dir, args.val_ratio, args.seed)
    elif args.format == "copy":
        prepare_from_copy(args.input_dir, args.val_ratio, args.seed)
    elif args.format == "single":
        prepare_single_dir(args.input_dir, args.val_ratio, args.seed)


if __name__ == "__main__":
    main()
