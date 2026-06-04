"""
字符分类数据集 — ImageFolder 格式（每个类别一个子文件夹）。

数据目录结构:
  data/arcface/train/
    000/  0000.png, 0001.png, ...
    001/  0000.png, 0001.png, ...
    ...
  data/arcface/val/
    000/  ...

训练时施加数据增强，验证时不增强。
"""

import json
import os
import random
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def _load_image(path: str) -> np.ndarray:
    """OpenCV 读取图片，兼容中文路径。"""
    img = cv2.imread(path)
    if img is None:
        with open(path, "rb") as f:
            data = np.frombuffer(f.read(), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法加载图片: {path}")
    return img


# ================================================================
# 预处理（复刻 ver_onnx 逻辑）
# ================================================================

def cvtColor(image: np.ndarray) -> np.ndarray:
    """确保 3 通道 RGB。"""
    if len(image.shape) == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    elif len(image.shape) == 3 and image.shape[2] == 4:
        bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    else:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)


def letterbox_image(image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """等比例缩放 + 居中填充。"""
    h, w = target_size
    ih, iw = image.shape[:2]
    scale = min(w / iw, h / ih)
    nw = int(iw * scale)
    nh = int(ih * scale)
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_CUBIC)
    new_image = np.full((h, w, 3), 128, dtype=np.uint8)
    dx = (w - nw) // 2
    dy = (h - nh) // 2
    new_image[dy:dy + nh, dx:dx + nw] = resized
    return new_image


def preprocess_image(img: np.ndarray, input_size: Tuple[int, int] = (112, 112)) -> np.ndarray:
    """返回 [3, H, W] float32。"""
    img = cvtColor(img)
    img = letterbox_image(img, input_size)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    return img


# ================================================================
# 数据增强
# ================================================================

def _augment_image(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """对 BGR 图像施加随机增强。"""

    h, w = img.shape[:2]

    # 1. 旋转 (±25°)
    if rng.random() < 0.6:
        pad_size = max(4, min(h, w) // 3)
        img = cv2.copyMakeBorder(img, pad_size, pad_size, pad_size, pad_size,
                                 cv2.BORDER_CONSTANT, value=(128, 128, 128))
        angle = rng.uniform(-25, 25)
        if abs(angle) > 1:
            nh, nw = img.shape[:2]
            M = cv2.getRotationMatrix2D((nw // 2, nh // 2), angle, 1.0)
            img = cv2.warpAffine(img, M, (nw, nh),
                                 borderMode=cv2.BORDER_CONSTANT,
                                 borderValue=(128, 128, 128))

    # 2. 颜色抖动
    alpha = rng.uniform(0.7, 1.3)
    beta = rng.randint(-25, 25)
    img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    # 3. 高斯模糊
    if rng.random() < 0.25:
        k = 3
        img = cv2.GaussianBlur(img, (k, k), 0)

    # 4. 拉伸
    if rng.random() < 0.4:
        stretch_x = rng.uniform(0.8, 1.2)
        stretch_y = rng.uniform(0.8, 1.2)
        new_w = max(8, int(img.shape[1] * stretch_x))
        new_h = max(8, int(img.shape[0] * stretch_y))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    return img


# ================================================================
# 数据集类
# ================================================================

class ClassifyDataset(Dataset):
    """ImageFolder 格式的单标签字符分类数据集。"""

    def __init__(
        self,
        data_dir: str,
        labels_json: str,
        split: str = "train",
        augment: bool = False,
        cache_images: bool = True,
        seed: int = 42,
    ):
        """
        data_dir:    data/arcface 根目录（含 train/ val/ 子文件夹）
        labels_json: labels.json 路径
        split:       "train" | "val"
        """
        self.data_dir = os.path.join(data_dir, split)
        self.augment = augment
        self._rng = random.Random(seed)

        # 加载标签映射
        with open(labels_json, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.num_classes = meta["num_classes"]
        self.char_to_idx = meta["char_to_idx"]
        self.idx_to_char = {int(k): v for k, v in meta["idx_to_char"].items()}

        # 扫描所有图片
        self.samples: List[Tuple[str, int]] = []  # (full_path, class_idx)
        for class_dir_name in sorted(os.listdir(self.data_dir)):
            class_path = os.path.join(self.data_dir, class_dir_name)
            if not os.path.isdir(class_path):
                continue
            try:
                class_idx = int(class_dir_name)
            except ValueError:
                continue

            for img_name in sorted(os.listdir(class_path)):
                if img_name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                    self.samples.append((os.path.join(class_path, img_name), class_idx))

        random.Random(seed).shuffle(self.samples)

        # 预加载图像到内存（存原始 uint8 BGR）
        self._cache: Dict[str, np.ndarray] = {}
        if cache_images:
            unique_paths = set(p for p, _ in self.samples)
            print(f"[{split}] 正在缓存 {len(unique_paths):,} 张图片到内存...")
            for p in unique_paths:
                self._cache[p] = _load_image(p)
            print(f"[{split}] 缓存完成。")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, cls_idx = self.samples[idx]

        raw = self._cache.get(path)
        if raw is None:
            raw = _load_image(path)

        if self.augment:
            raw = _augment_image(raw, self._rng)

        img = preprocess_image(raw)  # [3, 112, 112] float32
        return torch.from_numpy(img), cls_idx
