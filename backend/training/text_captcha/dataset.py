"""
数据集模块 — 合成验证码生成 + PyTorch Dataset/DataLoader

本模块完全自己生成训练数据，不依赖任何外部数据集。
生成的验证码包含：
  - 随机字符（字母+数字，大小写1:1）
  - 字符级旋转/扭曲（±5°）
  - 随机噪点和干扰线（1-2条细线）
  - 颜色/亮度变化（±15%亮度，±10%对比度）
  - 字体多样性（10种字体随机选择）
  - 轻微几何变换（缩放0.95~1.05）

[任务2修改] 在原有基础上增加以下温和数据增强：
  1. 字体多样性：10种不同字体（常规、粗体、斜体），每次随机选择
  2. 颜色与光照：随机亮度±15%，随机对比度±10%，5种常见浅色背景
  3. 轻微干扰：随机细干扰线1-2条（不挡字符），轻微高斯噪点
  4. 几何变换：随机旋转±5°（原±20°），随机缩放0.95~1.05倍
"""

import random
import string
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageEnhance
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from app.models.text_captcha import config
from training.text_captcha import train_config


# ═══════════════════════════════════════════════════════════════════════════
# 合成验证码图片生成器
# ═══════════════════════════════════════════════════════════════════════════


# [任务2] 字体候选列表：10种不同字体（常规、粗体、斜体）
_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\arial.ttf",       # Arial 常规
    r"C:\Windows\Fonts\arialbd.ttf",     # Arial 粗体
    r"C:\Windows\Fonts\ariali.ttf",      # Arial 斜体
    r"C:\Windows\Fonts\cour.ttf",        # Courier New 常规
    r"C:\Windows\Fonts\courbd.ttf",      # Courier New 粗体
    r"C:\Windows\Fonts\courbi.ttf",      # Courier New 粗斜体
    r"C:\Windows\Fonts\times.ttf",       # Times New Roman 常规
    r"C:\Windows\Fonts\timesbd.ttf",     # Times New Roman 粗体
    r"C:\Windows\Fonts\timesi.ttf",      # Times New Roman 斜体
    r"C:\Windows\Fonts\consola.ttf",     # Consolas 常规
]

# [任务2] 5种常见浅色背景
_LIGHT_BACKGROUNDS = [
    (235, 235, 240),  # 浅灰蓝
    (240, 235, 230),  # 浅米色
    (230, 240, 235),  # 浅绿色
    (240, 240, 235),  # 浅黄色
    (235, 240, 240),  # 浅青色
]


def _get_random_font(size: int) -> ImageFont.FreeTypeFont:
    """
    [任务2修改] 从10种字体中随机选择一种。
    原始实现: 按顺序尝试5种字体，返回第一个可用的。
    修改后: 随机打乱候选列表，返回第一个可用的（实现随机字体选择）。
    """
    candidates = _FONT_CANDIDATES.copy()
    random.shuffle(candidates)
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


def _random_text(length: int = config.CAPTCHA_LENGTH) -> str:
    """
    生成随机验证码文本，数字:大写:小写 ≈ 1:1:1 均衡分布。

    原始实现: 从 config.CHARS(62字符) 均匀采样，导致小写字母占比过高(63%)。
    修改后: 每个字符先等概率选类型(数字/大写/小写)，再从该类型中随机选字符。
    这样保证三类字符出现概率相等，训练时不会偏向某一类。
    """
    digits = "0123456789"
    uppers = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    lowers = "abcdefghijklmnopqrstuvwxyz"
    categories = [digits, uppers, lowers]

    result = []
    for _ in range(length):
        # 等概率选一个类别
        category = random.choice(categories)
        # 从该类别中随机选一个字符
        result.append(random.choice(category))
    return "".join(result)


def _add_noise_dots(draw: ImageDraw.Draw, w: int, h: int, count: int):
    """添加随机噪点。"""
    for _ in range(count):
        x, y = random.randint(0, w - 1), random.randint(0, h - 1)
        c = random.randint(80, 200)
        draw.point((x, y), fill=(c, c, c))


def _add_noise_lines(draw: ImageDraw.Draw, w: int, h: int, count: int):
    """
    [任务2修改] 添加细干扰线（不遮挡字符）。
    原始实现: 1-4条线，宽度1-2。
    修改后: 1-2条线，宽度仅1（细线），颜色更浅。
    """
    for _ in range(count):
        x1, y1 = random.randint(0, w), random.randint(0, h)
        x2, y2 = random.randint(0, w), random.randint(0, h)
        c = random.randint(100, 200)  # [任务2] 颜色更浅，减少遮挡
        draw.line([(x1, y1), (x2, y2)], fill=(c, c, c), width=1)


def _add_gaussian_noise(image: Image.Image, intensity: float = 0.03) -> Image.Image:
    """
    [任务2新增] 给图片添加轻微高斯噪点。

    Args:
        image: PIL Image
        intensity: 噪点强度（标准差占像素范围的比例，默认3%）

    Returns:
        添加噪点后的 PIL Image
    """
    arr = np.array(image, dtype=np.float32)
    noise = np.random.normal(0, intensity * 255, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def _random_brightness_contrast(image: Image.Image) -> Image.Image:
    """
    [任务2新增] 随机调整亮度和对比度。

    亮度: ±15%（factor 0.85~1.15）
    对比度: ±10%（factor 0.9~1.1）

    Returns:
        调整后的 PIL Image
    """
    # 随机亮度 ±15%
    brightness_factor = random.uniform(0.85, 1.15)
    enhancer = ImageEnhance.Brightness(image)
    image = enhancer.enhance(brightness_factor)

    # 随机对比度 ±10%
    contrast_factor = random.uniform(0.9, 1.1)
    enhancer = ImageEnhance.Contrast(image)
    image = enhancer.enhance(contrast_factor)

    return image


def _random_scale(image: Image.Image, scale_range: tuple = (0.95, 1.05)) -> Image.Image:
    """
    [任务2新增] 随机缩放图片。

    Args:
        image: PIL Image
        scale_range: 缩放范围 (min, max)

    Returns:
        缩放后的 PIL Image（裁剪/填充回原始尺寸）
    """
    w, h = image.size
    scale = random.uniform(*scale_range)
    new_w, new_h = int(w * scale), int(h * scale)

    # 缩放
    scaled = image.resize((new_w, new_h), Image.BICUBIC)

    # 裁剪或填充回原始尺寸
    result = Image.new("RGB", (w, h), (220, 220, 220))
    if scale >= 1.0:
        # 缩大后居中裁剪
        left = (new_w - w) // 2
        top = (new_h - h) // 2
        result = scaled.crop((left, top, left + w, top + h))
    else:
        # 缩小后居中填充
        left = (w - new_w) // 2
        top = (h - new_h) // 2
        result.paste(scaled, (left, top))

    return result


def generate_captcha_image(
    text: Optional[str] = None,
    width: int = config.IMAGE_WIDTH,
    height: int = config.IMAGE_HEIGHT,
    noisy: bool = True,
) -> tuple[Image.Image, str]:
    """
    生成一张验证码图片。

    [任务2修改] 增加以下温和增强：
      - 字体多样性（10种字体随机选择）
      - 随机浅色背景（5种颜色）
      - 字符旋转±5°（原±20°）
      - 随机亮度±15%、对比度±10%
      - 轻微高斯噪点
      - 随机缩放0.95~1.05
      - 干扰线减为1-2条细线

    Args:
        text: 指定文本，为 None 时随机生成
        width: 图片宽度
        height: 图片高度
        noisy: 是否添加噪声干扰

    Returns:
        (PIL Image, 文本标签)
    """
    if text is None:
        text = _random_text()

    # [任务2] 随机浅色背景（5种常见浅色之一）
    bg_color = random.choice(_LIGHT_BACKGROUNDS)
    image = Image.new("RGB", (width, height), bg_color)
    draw = ImageDraw.Draw(image)

    # 背景噪点
    if noisy:
        n_dots = random.randint(*train_config.NOISE_DOTS_RANGE)
        _add_noise_dots(draw, width, height, n_dots // 2)

    # [任务2] 随机字体（10种之一）
    font_size = random.randint(*train_config.FONT_SIZE_RANGE)
    font = _get_random_font(font_size)
    spacing = width // (len(text) + 1)

    for i, ch in enumerate(text):
        # 字符颜色（深色）
        c = random.randint(0, 100)
        color = (c, c, c)

        # 随机位置
        x = spacing * (i + 1) - font_size // 4 + random.randint(
            -train_config.CHAR_SPACING_JITTER, train_config.CHAR_SPACING_JITTER
        )
        y = random.randint(2, max(2, height - font_size - train_config.VERTICAL_JITTER))

        # [任务2] 字符级旋转增强（±5°，原±20°）
        angle = random.randint(*train_config.ROTATION_RANGE)
        char_img = Image.new("RGBA", (font_size + 16, font_size + 24), (0, 0, 0, 0))
        char_draw = ImageDraw.Draw(char_img)
        char_draw.text((4, 4), ch, fill=color + (255,), font=font)
        char_img = char_img.rotate(angle, expand=True, resample=Image.BICUBIC)
        image.paste(char_img, (max(0, x), max(0, y)), char_img)

    # [任务2] 前景噪点和干扰线（1-2条细线，原1-4条）
    if noisy:
        n_dots = random.randint(*train_config.NOISE_DOTS_RANGE)
        _add_noise_dots(draw, width, height, n_dots // 2)
        n_lines = random.randint(*train_config.NOISE_LINES_RANGE)  # [任务2] 1-2条
        _add_noise_lines(draw, width, height, n_lines)

    # 轻微模糊
    if random.random() < 0.3:
        image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 0.8)))

    # [任务2] 随机亮度±15%、对比度±10%
    image = _random_brightness_contrast(image)

    # [任务2] 轻微高斯噪点（强度3%）
    if noisy:
        image = _add_gaussian_noise(image, intensity=0.03)

    # [任务2] 随机缩放0.95~1.05
    image = _random_scale(image, scale_range=(0.95, 1.05))

    return image, text


# ═══════════════════════════════════════════════════════════════════════════
# 预处理变换
# ═══════════════════════════════════════════════════════════════════════════


class CaptchaPreprocessor:
    """验证码图像预处理：灰度化 + 归一化 → Tensor"""

    def __init__(self, augment: bool = False):
        self.augment = augment
        pipeline = [
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),  # [0,255] → [0,1] float32
            transforms.Normalize(mean=[0.5], std=[0.5]),  # → [-1,1]
        ]

        if augment:
            # 训练时的数据增强
            pipeline.insert(1, transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.3))
            pipeline.insert(1, transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)))

        self.transform = transforms.Compose(pipeline)

    def __call__(self, image: Image.Image) -> torch.Tensor:
        return self.transform(image)


# ═══════════════════════════════════════════════════════════════════════════
# 文本编码/解码
# ═══════════════════════════════════════════════════════════════════════════


def encode_text(text: str) -> list[int]:
    """将文本编码为索引序列。"""
    return [config.CHAR_TO_IDX[ch] for ch in text]


def decode_indices(indices: list[int]) -> str:
    """
    将 CTC 解码后的索引序列转回文本。
    去除 blank 和重复字符。
    """
    chars = []
    prev = None
    for idx in indices:
        if idx == config.BLANK_IDX:
            prev = None
            continue
        if idx != prev:
            chars.append(config.IDX_TO_CHAR.get(idx, ""))
        prev = idx
    return "".join(chars)


# ═══════════════════════════════════════════════════════════════════════════
# PyTorch Dataset
# ═══════════════════════════════════════════════════════════════════════════


class CaptchaDataset(Dataset):
    """
    验证码数据集。

    在线生成：每次 __getitem__ 实时生成新样本，
    等效于无限数据集（epoch 间不重复）。

    也可以传入预先生成的数据。
    """

    def __init__(
        self,
        size: int = train_config.TRAIN_SIZE,
        augment: bool = False,
        fixed_data: Optional[list[tuple[Image.Image, str]]] = None,
    ):
        """
        Args:
            size: 数据集大小（在线生成模式）
            augment: 是否启用数据增强
            fixed_data: 预生成数据列表 [(image, text), ...]，传入后忽略 size
        """
        self.size = size
        self.augment = augment
        self.preprocessor = CaptchaPreprocessor(augment=augment)
        self.fixed_data = fixed_data

    def __len__(self) -> int:
        if self.fixed_data is not None:
            return len(self.fixed_data)
        return self.size

    def __getitem__(self, idx: int) -> dict:
        """
        Returns:
            {
                "image": Tensor [1, H, W],
                "label": Tensor of int indices,
                "label_length": int,
                "text": str (for debugging),
            }
        """
        if self.fixed_data is not None:
            image, text = self.fixed_data[idx]
        else:
            image, text = generate_captcha_image(noisy=True)

        # 预处理
        tensor = self.preprocessor(image)

        # 编码标签
        label = encode_text(text)
        label_tensor = torch.tensor(label, dtype=torch.long)

        return {
            "image": tensor,
            "label": label_tensor,
            "label_length": len(label),
            "text": text,
        }


def collate_fn(batch: list[dict]) -> dict:
    """
    自定义 collate 函数，处理变长标签序列。

    Returns:
        {
            "images": Tensor [B, 1, H, W],
            "labels": Tensor (flattened, 所有标签拼接),
            "label_lengths": Tensor [B],
            "texts": list[str],
        }
    """
    images = torch.stack([item["image"] for item in batch])
    labels = torch.cat([item["label"] for item in batch])
    label_lengths = torch.tensor([item["label_length"] for item in batch], dtype=torch.long)
    texts = [item["text"] for item in batch]

    return {
        "images": images,
        "labels": labels,
        "label_lengths": label_lengths,
        "texts": texts,
    }


# ═══════════════════════════════════════════════════════════════════════════
# DataLoader 工厂
# ═══════════════════════════════════════════════════════════════════════════


def create_dataloaders(
    train_size: int = train_config.TRAIN_SIZE,
    val_size: int = train_config.VAL_SIZE,
    batch_size: int = train_config.BATCH_SIZE,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader]:
    """
    创建训练和验证的 DataLoader。

    Args:
        train_size: 训练集大小
        val_size: 验证集大小
        batch_size: 批大小
        num_workers: 数据加载进程数（Windows 建议 0）

    Returns:
        (train_loader, val_loader)
    """
    train_dataset = CaptchaDataset(size=train_size, augment=True)
    val_dataset = CaptchaDataset(size=val_size, augment=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=False,
    )

    return train_loader, val_loader


def generate_fixed_dataset(
    size: int,
    augment: bool = False,
) -> CaptchaDataset:
    """
    生成固定数据集（所有样本预先生成并保存）。
    用于测试集或可复现的实验。
    """
    data = []
    for _ in range(size):
        image, text = generate_captcha_image(noisy=True)
        data.append((image, text))
    return CaptchaDataset(fixed_data=data, augment=augment)
