"""
验证码训练数据合成器 (端正提示字 & 强化防重叠 & 绝对去重版)。

本版本特性：
1. 字符绝对去重：修复了字符池自身的重复问题，确保提示区和主区域的字绝对唯一。
2. 提示字端正化：提示栏内的文字保持不旋转、不形变，确保清晰可读。
3. 强化防重叠：增加尝试次数，缩小最大字号，并扩大重叠检测的保护距离。
4. 智能描边：仅作用于主区域干扰/目标字，防光学迷彩。
5. 数量更新：提示字 (3~5个)，干扰字 (2~4个)。
"""
# python data/synthesize.py --num 1500 --output data/synthetic --seed 42 --metadata --bg_dir data/backgrounds

import argparse
import os
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageEnhance

# ============================================================
# 配置
# ============================================================

# 常用中文字符池 (原始字符串)
_RAW_CHARS = (
    "的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分对成会可主发年动同工也能下过子说产种面而方后多定行学法所民得经十三之进着等部度家电力里如水化高自二理起小物现实加量都两体制机当使点从业本去把性好应开它合还因由其些然前外天政四日那社义事平形相全表间样与关各重新线内数正心反你明看原又么利比或但质气第向道命此变条只没结解问意建月公无系军很情最何天者日各新关"
)

# 【核心修复】：使用 set() 自动剔除原始字符串中的重复汉字，再转回 list
CHAR_POOL = list(set(_RAW_CHARS))

FONT_CANDIDATES = [
    "C:/Windows/fonts/simsun.ttc",
    "C:/Windows/fonts/simfang.ttf",
    "C:/Windows/fonts/STKAITI.TTF",
    "C:/Windows/fonts/STSONG.TTF",
    "C:/Windows/fonts/FZSTK.TTF",
    "C:/Windows/fonts/NotoSansSC-VF.ttf",
    "C:/Windows/fonts/NotoSerifSC-VF.ttf",
    "C:/Windows/fonts/msyh.ttc",
    "C:/Windows/fonts/msyhbd.ttc",
    "C:/Windows/fonts/Dengb.ttf",
    "C:/Windows/fonts/STXIHEI.TTF",
    "C:/Windows/fonts/SIMYOU.TTF",
    "C:/Windows/fonts/SIMLI.TTF",
]

def _load_font(size: int) -> ImageFont.FreeTypeFont:
    path = random.choice(FONT_CANDIDATES)
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.truetype("C:/Windows/fonts/simsun.ttc", size)

# ============================================================
# 背景生成
# ============================================================

def make_noise_background(w: int, h: int) -> Image.Image:
    arr = np.random.randint(180, 240, (h, w, 3), dtype=np.uint8)
    for sigma, alpha in [(40, 0.4), (15, 0.3), (3, 0.2)]:
        noise = np.random.randint(100, 220, (h // 4, w // 4, 3), dtype=np.uint8)
        noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_LINEAR)
        noise = cv2.GaussianBlur(noise, (0, 0), sigma)
        arr = cv2.addWeighted(arr, 0.7, noise, alpha, 0)
    return Image.fromarray(arr)

def make_gradient_background(w: int, h: int) -> Image.Image:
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

def make_image_background(w: int, h: int, bg_dir: str, difficulty: str = "normal") -> Image.Image:
    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    bg_files = []
    if bg_dir and os.path.exists(bg_dir):
        bg_files = [f for f in Path(bg_dir).iterdir() if f.is_file() and f.suffix.lower() in valid_exts]

    if not bg_files:
        return make_noise_background(w, h) if random.random() < 0.5 else make_gradient_background(w, h)

    bg_path = random.choice(bg_files)
    try:
        img = Image.open(bg_path).convert("RGB")
        img_w, img_h = img.size
        scale = max(w / img_w, h / img_h)
        new_w, new_h = int(img_w * scale), int(img_h * scale)
        img = img.resize((new_w, new_h), Image.LANCZOS)

        left = random.randint(0, max(0, new_w - w))
        top = random.randint(0, max(0, new_h - h))
        img = img.crop((left, top, left + w, top + h))

        if difficulty != "easy":
            enhancer = ImageEnhance.Color(img)
            img = enhancer.enhance(random.uniform(0.4, 0.8))

            enhancer = ImageEnhance.Brightness(img)
            if random.random() < 0.5:
                img = enhancer.enhance(random.uniform(0.5, 0.7))
            else:
                img = enhancer.enhance(random.uniform(1.3, 1.6))

            if random.random() < 0.4:
                img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.2)))

        return img
    except Exception as e:
        return make_noise_background(w, h)

# ============================================================
# 文字与干扰渲染
# ============================================================

def render_main_char(
    char: str,
    font_size_range: tuple[int, int],
    rotation_range: float,
    difficulty: str = "normal",
) -> Image.Image:
    """渲染主区域文字（扭曲 + 智能描边）。"""
    size = random.randint(*font_size_range)
    font = _load_font(size)

    r, g, b = random.randint(20, 235), random.randint(20, 235), random.randint(20, 235)
    color = (r, g, b)
    luminance = 0.299 * r + 0.587 * g + 0.114 * b

    if luminance < 128:
        stroke_color = (255, 255, 255, random.randint(180, 255))
    else:
        stroke_color = (0, 0, 0, random.randint(180, 255))
    stroke_width = random.randint(1, 2)

    pad = size // 2
    canvas = Image.new("RGBA", (size + pad * 2, size + pad * 2), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    bbox = draw.textbbox((0, 0), char, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (canvas.width - tw) // 2 - bbox[0]
    y = (canvas.height - th) // 2 - bbox[1]
    
    draw.text((x, y), char, fill=color, font=font, stroke_width=stroke_width, stroke_fill=stroke_color)

    angle = random.uniform(-rotation_range, rotation_range)
    canvas = canvas.rotate(angle, expand=True, resample=Image.BILINEAR)

    stretch_x = random.uniform(0.85, 1.15)
    stretch_y = random.uniform(0.85, 1.15)
    new_w = max(10, int(canvas.width * stretch_x))
    new_h = max(10, int(canvas.height * stretch_y))
    canvas = canvas.resize((new_w, new_h), Image.LANCZOS)

    return canvas

def add_interference_lines(draw: ImageDraw.ImageDraw, w: int, h: int, count: int):
    for _ in range(count):
        x1, y1 = random.randint(0, w), random.randint(0, h)
        x2, y2 = random.randint(0, w), random.randint(0, h)
        color = tuple(random.randint(60, 180) for _ in range(3))
        width = random.randint(1, 2)
        draw.line([(x1, y1), (x2, y2)], fill=color, width=width)

def add_interference_dots(draw: ImageDraw.ImageDraw, w: int, h: int, count: int):
    for _ in range(count):
        x, y = random.randint(0, w - 1), random.randint(0, h - 1)
        r = random.randint(1, 3)
        color = tuple(random.randint(40, 160) for _ in range(3))
        draw.ellipse([(x - r, y - r), (x + r, y + r)], fill=color)

def check_overlap(box1, box2, pad=10) -> bool:
    """检查重叠，增加保护间距 pad"""
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    return not (x2_1 + pad < x1_2 or x1_1 - pad > x2_2 or y2_1 + pad < y1_2 or y1_1 - pad > y2_2)

# ============================================================
# 主合成逻辑
# ============================================================

def _synthesize_impl(
    target_chars: list[str],
    distractor_chars: list[str],
    img_w: int = 400,
    img_h: int = 450,
    bg_dir: str = "",
    difficulty: str = "normal",
) -> tuple[Image.Image, list[dict]]:
    """difficulty: "easy" | "normal" — easy 模式降低旋转、去除干扰、简化背景"""

    if difficulty == "easy":
        font_size_range = (32, 52)
        rotation_range = random.uniform(0, 8.0)
        interference_lines = random.randint(0, 1)
        interference_dots = random.randint(10, 25)
    else:
        font_size_range = (28, 48)
        rotation_range = random.uniform(25.0, 50.0)
        interference_lines = random.randint(2, 5)
        interference_dots = random.randint(30, 80)

    bg = make_image_background(img_w, img_h, bg_dir, difficulty)
    annotations = []

    # ============================================================
    # 1. 预先计算提示栏 (Hint Box)
    # ============================================================
    hint_font_size = random.randint(22, 30)
    hint_font = _load_font(hint_font_size)
    hint_color = tuple(random.randint(20, 60) for _ in range(3)) 
    hint_bg_color = tuple(random.randint(230, 255) for _ in range(3)) + (random.randint(220, 255),) 

    hint_margin = random.randint(10, 15)
    hint_spacing = random.randint(6, 15)

    draw_tmp = ImageDraw.Draw(bg)
    char_metrics = []
    for char in target_chars:
        tb = draw_tmp.textbbox((0, 0), char, font=hint_font)
        char_metrics.append((char, tb[2] - tb[0], tb[3] - tb[1], tb[0], tb[1]))

    orientation = random.choice(['horizontal', 'vertical'])

    if orientation == 'horizontal':
        hint_w = hint_margin * 2 + sum(m[1] for m in char_metrics) + hint_spacing * (len(target_chars) - 1)
        hint_h = hint_margin * 2 + max(m[2] for m in char_metrics)
        y_pos = random.choice(['top', 'bottom'])
        x_pos = random.choice(['left', 'center', 'right'])
        hy1 = 0 if y_pos == 'top' else img_h - hint_h
        if x_pos == 'left': hx1 = 0
        elif x_pos == 'center': hx1 = (img_w - hint_w) // 2
        else: hx1 = img_w - hint_w
    else:
        hint_w = hint_margin * 2 + max(m[1] for m in char_metrics)
        hint_h = hint_margin * 2 + sum(m[2] for m in char_metrics) + hint_spacing * (len(target_chars) - 1)
        x_pos = random.choice(['left', 'right'])
        y_pos = random.choice(['top', 'center', 'bottom'])
        hx1 = 0 if x_pos == 'left' else img_w - hint_w
        if y_pos == 'top': hy1 = 0
        elif y_pos == 'center': hy1 = (img_h - hint_h) // 2
        else: hy1 = img_h - hint_h

    hx2, hy2 = hx1 + hint_w, hy1 + hint_h
    hint_bbox = (hx1, hy1, hx2, hy2)

    # ============================================================
    # 2. 放置主区域字符 (强化防重叠)
    # ============================================================
    all_chars = list(target_chars) + list(distractor_chars)
    all_placed_boxes = []

    for char in all_chars:
        char_img = render_main_char(char, font_size_range, rotation_range, difficulty)
        
        placed = False
        for _attempt in range(200):
            x = random.randint(5, max(6, img_w - char_img.width - 5))
            y = random.randint(5, max(6, img_h - char_img.height - 5))
            
            alpha = np.array(char_img.split()[-1])
            ys, xs = np.where(alpha > 30)
            if len(xs) > 0:
                tight_x1, tight_y1 = x + xs.min(), y + ys.min()
                tight_x2, tight_y2 = x + xs.max(), y + ys.max()
                current_tight_box = (tight_x1, tight_y1, tight_x2, tight_y2)
            else:
                current_tight_box = (x, y, x + char_img.width, y + char_img.height)

            if check_overlap(current_tight_box, hint_bbox, pad=12):
                continue

            overlap_others = False
            for p_box in all_placed_boxes:
                if check_overlap(current_tight_box, p_box, pad=8):
                    overlap_others = True
                    break
            
            if not overlap_others:
                bg.paste(char_img, (x, y), char_img)
                all_placed_boxes.append(current_tight_box)
                annotations.append({
                    "class": "text",
                    "char": char,
                    "x1": current_tight_box[0], "y1": current_tight_box[1], "x2": current_tight_box[2], "y2": current_tight_box[3],
                })
                placed = True
                break

        if not placed:
            x = random.randint(5, max(6, img_w - char_img.width - 5))
            y = random.randint(5, max(6, img_h - char_img.height - 5))
            bg.paste(char_img, (x, y), char_img)
            fallback_box = (x, y, x + char_img.width, y + char_img.height)
            all_placed_boxes.append(fallback_box)
            annotations.append({
                "class": "text",
                "char": char,
                "x1": fallback_box[0], "y1": fallback_box[1], "x2": fallback_box[2], "y2": fallback_box[3],
            })

    # ============================================================
    # 3. 干扰元素叠加
    # ============================================================
    draw_bg = ImageDraw.Draw(bg, "RGBA")
    add_interference_lines(draw_bg, img_w, img_h, interference_lines)
    add_interference_dots(draw_bg, img_w, img_h, interference_dots)

    # ============================================================
    # 4. 绘制端正的提示栏 
    # ============================================================
    draw_top = ImageDraw.Draw(bg, "RGBA")
    draw_top.rectangle([hx1, hy1, hx2, hy2], fill=hint_bg_color)

    if orientation == 'horizontal':
        cursor_x = hx1 + hint_margin
        for char, cw, ch, l_off, t_off in char_metrics:
            cy = hy1 + (hint_h - ch) // 2 - t_off
            
            draw_top.text((cursor_x - l_off, cy), char, fill=hint_color, font=hint_font)
            
            bbox = draw_top.textbbox((cursor_x - l_off, cy), char, font=hint_font)
            annotations.append({
                "class": "text",
                "char": char,
                "x1": bbox[0]-2, "y1": bbox[1]-2, "x2": bbox[2]+2, "y2": bbox[3]+2
            })
            cursor_x += cw + hint_spacing
    else:
        cursor_y = hy1 + hint_margin
        for char, cw, ch, l_off, t_off in char_metrics:
            cx = hx1 + (hint_w - cw) // 2 - l_off

            draw_top.text((cx, cursor_y - t_off), char, fill=hint_color, font=hint_font)

            bbox = draw_top.textbbox((cx, cursor_y - t_off), char, font=hint_font)
            annotations.append({
                "class": "text",
                "char": char,
                "x1": bbox[0]-2, "y1": bbox[1]-2, "x2": bbox[2]+2, "y2": bbox[3]+2
            })
            cursor_y += ch + hint_spacing

    return bg.convert("RGB"), annotations

def synthesize_one(
    img_w: int = 400,
    img_h: int = 450,
    bg_dir: str = "",
) -> tuple[Image.Image, list[dict], list[str], list[str]]:
    num_targets = random.randint(3, 5)
    num_distractors = random.randint(2, 4)

    all_chars_needed = num_targets + num_distractors
    if all_chars_needed > len(CHAR_POOL):
        chosen = random.choices(CHAR_POOL, k=all_chars_needed) # 因为去重了，这里基本永远不会被触发
    else:
        # random.sample 保证了从严格去重的 CHAR_POOL 中取出的所有字符一定互不相同
        chosen = random.sample(CHAR_POOL, all_chars_needed)

    target_chars = chosen[:num_targets]
    distractor_chars = chosen[num_targets:]

    img, anns = _synthesize_impl(target_chars, distractor_chars, img_w, img_h, bg_dir)
    return img, anns, target_chars, distractor_chars

def save_yolo_label(annotations: list[dict], img_w: int, img_h: int, save_path: str):
    class_map = {"text": 0}
    lines = []
    for ann in annotations:
        cls_id = class_map[ann["class"]]
        x1, y1, x2, y2 = ann["x1"], ann["y1"], ann["x2"], ann["y2"]
        x_center = ((x1 + x2) / 2) / img_w
        y_center = ((y1 + y2) / 2) / img_h
        width = (x2 - x1) / img_w
        height = (y2 - y1) / img_h
        
        x_center = max(0, min(1, x_center))
        y_center = max(0, min(1, y_center))
        width = max(0.001, min(1, width))
        height = max(0.001, min(1, height))
        
        lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

def main():
    parser = argparse.ArgumentParser(description="合成验证码训练数据")
    parser.add_argument("--num", type=int, default=500, help="生成图片数量")
    parser.add_argument("--output", default="data/synthetic", help="输出目录")
    parser.add_argument("--img_w", type=int, default=400)
    parser.add_argument("--img_h", type=int, default=450)
    parser.add_argument("--bg_dir", default="", help="真实风景/背景图文件夹路径")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--metadata", action="store_true", help="导出字符标注元数据 JSON")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.output)
    img_dir = out_dir / "images"
    lbl_dir = out_dir / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    metadata = {} if args.metadata else None

    print(f"开始合成 {args.num} 张验证码...")

    for i in range(args.num):
        img, anns, target_chars, distractor_chars = synthesize_one(
            img_w=args.img_w,
            img_h=args.img_h,
            bg_dir=args.bg_dir,
        )

        stem = f"synthetic_{i:05d}"
        img.save(str(img_dir / f"{stem}.png"))
        save_yolo_label(anns, args.img_w, args.img_h, str(lbl_dir / f"{stem}.txt"))

        if args.metadata:
            metadata[stem] = {
                "target_chars": target_chars,
                "distractor_chars": distractor_chars,
                "char_boxes": [
                    {"char": a["char"], "x1": int(a["x1"]), "y1": int(a["y1"]), "x2": int(a["x2"]), "y2": int(a["y2"])}
                    for a in anns
                ],
            }

        if (i + 1) % 50 == 0:
            print(f"  已生成 {i + 1}/{args.num}")

    yaml_path = out_dir / "data.yaml"
    abs_path = out_dir.resolve()
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(
            f"path: {abs_path}\n"
            f"train: images\n"
            f"val: images\n"
            f"nc: 1\n"
            f"names:\n  0: text\n"
        )

    if args.metadata:
        import json
        meta_path = out_dir / "metadata.json"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        print(f"元数据已保存: {meta_path}")

    print(f"完成! 保存在{img_dir} ")

if __name__ == "__main__":
    main()