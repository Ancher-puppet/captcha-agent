"""
使用 PIL ImageDraw 渲染单字，生成 ArcFace 分类训练数据集。

用法:
  python data/generate_arcface_data.py                          # 默认参数
  python data/generate_arcface_data.py --samples_per_char 500   # 500张/字
  python data/generate_arcface_data.py --img_size 112 --num_workers 4
"""

import argparse
import json
import os
import random
import signal
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from tqdm import tqdm

# ================================================================
# 200 个最常用中文字符
# ================================================================
_RAW_CHARS = (
    # 1-50
    "的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分"
    # 51-100
    "对成会可主发年动同工也能下过子说产种面而方后多定行学法所民得经十"
    # 101-150
    "三之进着等部度家电力里如水化高自二理起小物现实加量都两体制机当使"
    # 151-200
    "点从业本去把性好应开它合还因由其些然前外天政四日那社义事平形相全"
    "表间样与关各重新线内数正心反你明看原又么利比或但质气第向道命此变"
    "条只没结解问意建月公无系军很情者最立代想已通并期程展算至候信重较"
    "战格思万音台打红基且视指风确界白容干向市信术回答位权言非更目海传"
    "马组造号太强声引近快离便整收照连按统长转把己特老相金类走活场件知"
    "处管将少先文边题见手特公内制给真少相边知给路件理管内先特题水制真"
    "边先路理管件特相先题给路内管真先相特边制公理水路管少内题特制公相"
    "边知给路件理管内先相特给爱智能"
)

CHAR_POOL = list(set(_RAW_CHARS))


# ================================================================
# 字体列表（只列出确认可用的中文字体）
# ================================================================

_FONT_CANDIDATES = [
    # Windows
    r"C:\Windows\Fonts\simsun.ttc",
    r"C:\Windows\Fonts\simfang.ttf",
    r"C:\Windows\Fonts\STKAITI.TTF",
    r"C:\Windows\Fonts\STSONG.TTF",
    r"C:\Windows\Fonts\FZSTK.TTF",
    r"C:\Windows\Fonts\NotoSansSC-VF.ttf",
    r"C:\Windows\Fonts\NotoSerifSC-VF.ttf",
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\Dengb.ttf",
    r"C:\Windows\Fonts\STXIHEI.TTF",
    r"C:\Windows\Fonts\SIMYOU.TTF",
    r"C:\Windows\Fonts\SIMLI.TTF",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simkai.ttf",
]


def _get_available_fonts() -> List[str]:
    """返回当前系统上存在的字体路径。"""
    available = []
    for p in _FONT_CANDIDATES:
        if os.path.isfile(p):
            available.append(p)
    if not available:
        print("警告: 未找到任何中文字体！中文可能渲染为方框。")
        print("  Ubuntu/Debian: sudo apt install fonts-wqy-microhei -y")
        print("  CentOS/Rocky:  sudo yum install wqy-microhei-fonts -y")
    else:
        print(f"找到 {len(available)} 个可用字体:")
        for f in available:
            print(f"  - {os.path.basename(f)}")
    return available


FONTS = _get_available_fonts()


# ================================================================
# 图像渲染 + 增强（对齐 synthesize.py 的多样性）
# ================================================================

def _load_font(font_path, font_size):
    """安全加载字体。"""
    if font_path is None or not os.path.isfile(font_path):
        return ImageFont.load_default()
    try:
        return ImageFont.truetype(font_path, font_size)
    except Exception:
        return ImageFont.load_default()


def _make_background(w: int, h: int) -> Image.Image:
    """生成多样化背景（仿 synthesize.py）。"""
    choice = random.random()
    if choice < 0.35:
        # 纯色 / 浅灰
        c = random.randint(220, 255)
        return Image.new("RGB", (w, h), (c, c, c))
    elif choice < 0.65:
        # 渐变
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        c1 = np.random.randint(200, 255, 3)
        c2 = np.random.randint(180, 240, 3)
        for y in range(h):
            t = y / h
            color = (c1 * (1 - t) + c2 * t).astype(np.uint8)
            arr[y, :] = color
        noise = np.random.randint(-8, 8, arr.shape, dtype=np.int16)
        arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)
    else:
        # 噪声背景
        arr = np.random.randint(180, 245, (h, w, 3), dtype=np.uint8)
        for sigma, alpha in [(40, 0.4), (15, 0.3)]:
            noise = np.random.randint(100, 220, (h // 4, w // 4, 3), dtype=np.uint8)
            noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_LINEAR)
            noise = cv2.GaussianBlur(noise, (0, 0), sigma)
            arr = cv2.addWeighted(arr, 0.7, noise, alpha, 0)
        return Image.fromarray(arr)


def _render_with_style(char: str, font_path: str, font_size_range: Tuple[int, int]) -> Image.Image:
    """
    渲染单个汉字，对齐 synthesize.py render_main_char 的风格:
      - 随机颜色（全 RGB 范围）
      - 智能描边（暗字白边 / 亮字黑边）
      - 随机旋转 + 独立 xy 拉伸
    返回 RGBA 图，无背景。
    """
    size = random.randint(*font_size_range)
    font = _load_font(font_path, size)

    r, g, b = random.randint(20, 235), random.randint(20, 235), random.randint(20, 235)
    color = (r, g, b)

    # 智能描边: 暗色字用白边，亮色字用黑边
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    stroke_color = (255, 255, 255, random.randint(180, 255)) if luminance < 128 else (0, 0, 0, random.randint(180, 255))
    stroke_width = random.randint(1, 2)

    pad = size // 2
    canvas = Image.new("RGBA", (size + pad * 2, size + pad * 2), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    bbox = draw.textbbox((0, 0), char, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (canvas.width - tw) // 2 - bbox[0]
    y = (canvas.height - th) // 2 - bbox[1]

    draw.text((x, y), char, fill=color, font=font,
              stroke_width=stroke_width, stroke_fill=stroke_color)

    # 旋转（expand=True → 保留完整内容）
    angle = random.uniform(-35, 35)
    canvas = canvas.rotate(angle, expand=True, resample=Image.BILINEAR)

    # 独立 xy 拉伸
    stretch_x = random.uniform(0.75, 1.25)
    stretch_y = random.uniform(0.75, 1.25)
    new_w = max(10, int(canvas.width * stretch_x))
    new_h = max(10, int(canvas.height * stretch_y))
    canvas = canvas.resize((new_w, new_h), Image.LANCZOS)

    return canvas


def apply_augmentations(img: Image.Image, bg: Image.Image, rng: random.Random) -> Image.Image:
    """对渲染好的字 + 背景合成，施加最终增强。"""

    # 将字贴到背景上（随机偏移）
    bw, bh = bg.size
    cw, ch = img.size
    max_dx = max(0, bw - cw)
    max_dy = max(0, bh - ch)
    dx = rng.randint(-max(0, max_dx // 4), max(max_dx // 4, 1)) if max_dx > 0 else 0
    dy = rng.randint(-max(0, max_dy // 4), max(max_dy // 4, 1)) if max_dy > 0 else 0
    px = (bw - cw) // 2 + dx
    py = (bh - ch) // 2 + dy

    result = bg.copy()
    result.paste(img, (px, py), img)
    result = result.convert("RGB")
    arr = np.array(result)

    # 1. 高斯模糊
    if rng.random() < 0.3:
        result = result.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.0)))
        arr = np.array(result)

    # 2. 颜色微调（亮度 + 对比度）
    alpha = rng.uniform(0.8, 1.2)
    beta = rng.randint(-15, 15)
    arr = np.clip(arr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # 3. 椒盐噪点
    if rng.random() < 0.25:
        noise = np.random.randint(-12, 12, arr.shape, dtype=np.int16)
        arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    result = Image.fromarray(arr)

    # 4. 干扰线（低概率，模拟验证码）
    if rng.random() < 0.2:
        draw = ImageDraw.Draw(result)
        for _ in range(rng.randint(1, 3)):
            x1 = rng.randint(0, bw // 4)
            y1 = rng.randint(0, bh)
            x2 = rng.randint(3 * bw // 4, bw)
            y2 = rng.randint(0, bh)
            lc = tuple(rng.randint(60, 180) for _ in range(3))
            draw.line([(x1, y1), (x2, y2)], fill=lc, width=rng.randint(1, 2))

    # 5. 干扰点
    if rng.random() < 0.2:
        draw = ImageDraw.Draw(result)
        for _ in range(rng.randint(5, 20)):
            px2 = rng.randint(0, bw - 1)
            py2 = rng.randint(0, bh - 1)
            rr = rng.randint(1, 2)
            dc = tuple(rng.randint(40, 160) for _ in range(3))
            draw.ellipse([(px2 - rr, py2 - rr), (px2 + rr, py2 + rr)], fill=dc)

    return result


def generate_sample(
    char: str,
    fonts: List[str],
    img_size: int = 112,
    canvas_size: int = 128,
    rng: Optional[random.Random] = None,
) -> Image.Image:
    """生成一张单字样本：渲染(描边+旋转+拉伸) → 贴到背景 → 增强 → 缩放。"""

    if rng is None:
        rng = random.Random()

    font_path = rng.choice(fonts) if fonts else None
    font_size_range = (int(canvas_size * 0.2), int(canvas_size * 0.7))

    # 1. 渲染文字（含描边、旋转、拉伸）
    char_img = _render_with_style(char, font_path, font_size_range)

    # 2. 生成背景
    bg = _make_background(canvas_size, canvas_size)

    # 3. 合成 + 增强
    result = apply_augmentations(char_img, bg, rng)

    # 4. 缩放到目标尺寸
    result = result.resize((img_size, img_size), Image.LANCZOS)

    return result


# ================================================================
# 批量生成
# ================================================================

def generate_for_char(args: Tuple) -> Tuple[str, int]:
    """为单个字符生成所有样本（供多线程调用）。"""
    char, char_idx, fonts, samples_per_char, img_size, canvas_size, output_dir, seed = args
    rng = random.Random(seed)

    char_dir = os.path.join(output_dir, f"{char_idx:03d}")
    os.makedirs(char_dir, exist_ok=True)

    for i in range(samples_per_char):
        img = generate_sample(char, fonts, img_size, canvas_size, rng)
        img.save(os.path.join(char_dir, f"{i:04d}.png"))

    return char, char_idx


def main():
    parser = argparse.ArgumentParser(description="生成 ArcFace 单字分类数据集")
    parser.add_argument("--chars", type=str, default="", help="指定字符集（逗号分隔，留空使用内置 200 字）")
    parser.add_argument("--samples_per_char", type=int, default=500, help="每个字符生成的样本数")
    parser.add_argument("--img_size", type=int, default=112, help="输出图像尺寸")
    parser.add_argument("--canvas_size", type=int, default=128, help="渲染画布尺寸")
    parser.add_argument("--output_dir", default="", help="输出目录（默认 data/arcface/）")
    parser.add_argument("--val_ratio", type=float, default=0.15, help="验证集比例")
    parser.add_argument("--num_workers", type=int, default=4, help="并行线程数")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")

    args = parser.parse_args()

    if args.chars:
        chars = [c.strip() for c in args.chars.split(",") if c.strip()]
    else:
        chars = sorted(CHAR_POOL)

    num_chars = len(chars)
    print(f"字符集大小: {num_chars}")
    print(f"每字样本数: {args.samples_per_char}")
    print(f"总样本数: {num_chars * args.samples_per_char:,}")

    if not FONTS:
        print("\n!!! 没有可用的中文字体，请安装字体后重试 !!!")
        print("   Windows: 确认 C:\\Windows\\Fonts 下有 simsun.ttc / msyh.ttc 等")
        print("   Linux:   sudo apt install fonts-wqy-microhei -y")
        sys.exit(1)

    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "arcface")

    train_dir = os.path.join(output_dir, "train")
    val_dir = os.path.join(output_dir, "val")
    os.makedirs(train_dir, exist_ok=True)

    char_to_idx = {c: i for i, c in enumerate(chars)}
    idx_to_char = {i: c for c, i in char_to_idx.items()}

    rng = random.Random(args.seed)
    task_args = [
        (char, char_to_idx[char], FONTS, args.samples_per_char,
         args.img_size, args.canvas_size, train_dir,
         rng.randint(0, 2**31 - 1))
        for char in chars
    ]

    print(f"\n开始生成 (workers={args.num_workers})...")
    executor = ThreadPoolExecutor(max_workers=args.num_workers)

    # 确保 Ctrl+C 能可靠中断（Windows 上 ThreadPoolExecutor 会吞信号）
    interrupted = False

    def _on_interrupt(signum, frame):
        nonlocal interrupted
        interrupted = True
        print("\n\n检测到 Ctrl+C，正在停止...")
        executor.shutdown(wait=False, cancel_futures=True)
        sys.exit(1)

    signal.signal(signal.SIGINT, _on_interrupt)

    try:
        futures = [executor.submit(generate_for_char, ta) for ta in task_args]
        for future in tqdm(as_completed(futures), total=len(futures), desc="生成字符"):
            try:
                future.result()
            except Exception as e:
                print(f"\n生成失败: {e}")
    except (KeyboardInterrupt, SystemExit):
        print("\n已停止。已生成的图片保留在磁盘上。")
        sys.exit(0)
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

    # 拆分 train/val
    print(f"\n拆分训练/验证集 (val_ratio={args.val_ratio})...")
    val_counts = {}
    for char_idx in range(num_chars):
        class_dir = f"{char_idx:03d}"
        class_path = os.path.join(train_dir, class_dir)
        if not os.path.isdir(class_path):
            continue
        imgs = sorted(os.listdir(class_path))
        rng.shuffle(imgs)
        n_val = max(1, int(len(imgs) * args.val_ratio))

        val_class_dir = os.path.join(val_dir, class_dir)
        os.makedirs(val_class_dir, exist_ok=True)
        for img_name in imgs[:n_val]:
            os.rename(os.path.join(class_path, img_name), os.path.join(val_class_dir, img_name))
        val_counts[str(char_idx)] = n_val

    # 统计
    train_counts = {}
    train_total = 0
    for char_idx in range(num_chars):
        class_dir = f"{char_idx:03d}"
        class_path = os.path.join(train_dir, class_dir)
        n = len(os.listdir(class_path)) if os.path.isdir(class_path) else 0
        train_counts[str(char_idx)] = n
        train_total += n

    val_total = sum(val_counts.values())
    print(f"训练集: {train_total:,}  验证集: {val_total:,}")

    # 保存 labels.json
    labels = {
        "num_classes": num_chars,
        "char_to_idx": char_to_idx,
        "idx_to_char": idx_to_char,
        "samples_per_char": args.samples_per_char,
        "img_size": args.img_size,
        "train_samples": train_counts,
        "val_samples_per_class": val_counts,
    }
    labels_path = os.path.join(output_dir, "labels.json")
    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(labels, f, ensure_ascii=False, indent=2)

    print(f"\n数据集已生成: {output_dir}")
    print(f"标签文件: {labels_path}")
    print(f"唯一字符数: {num_chars}")


if __name__ == "__main__":
    main()
