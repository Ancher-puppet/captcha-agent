"""
YOLO 目标检测模型训练。

使用 ultralytics YOLOv8 训练文字区域检测模型，输入验证码图片，
检测 target（待点击文字）和 char（背景文字）两个类别。

用法:
  cd backend/training/click_captcha
  python yolo/train.py
  python yolo/train.py --epochs 200 --batch 16 --device 0
  python yolo/train.py --model yolov8s.pt --epochs 300
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ultralytics import YOLO

from config import (
    YOLO_DATA_YAML, MODEL_DIR, RUNS_DIR,
    YOLO_MODEL_SIZE, YOLO_EPOCHS, YOLO_IMGSZ, YOLO_BATCH,
    YOLO_LR0, YOLO_LRF, YOLO_WARMUP_EPOCHS, YOLO_WEIGHT_DECAY,
    YOLO_PATIENCE, YOLO_MOSAIC, YOLO_MIXUP,
)

PROJECT = os.path.join(RUNS_DIR, "yolo")  # 训练过程产物（图表、日志）
NAME = "captcha_yolo"


def train_yolo(
    data_yaml: str = YOLO_DATA_YAML,
    model_size: str = YOLO_MODEL_SIZE,
    epochs: int = YOLO_EPOCHS,
    imgsz: int = YOLO_IMGSZ,
    batch: int = YOLO_BATCH,
    device: str = "0",
    lr0: float = YOLO_LR0,
    lrf: float = YOLO_LRF,
    warmup_epochs: int = YOLO_WARMUP_EPOCHS,
    weight_decay: float = YOLO_WEIGHT_DECAY,
    patience: int = YOLO_PATIENCE,
    mosaic: float = YOLO_MOSAIC,
    mixup: float = YOLO_MIXUP,
    resume: bool = False,
):
    if not os.path.exists(data_yaml):
        print(f"错误: 数据配置文件不存在: {data_yaml}")
        print("请先运行 train/data/prepare_yolo.py 准备训练数据")
        sys.exit(1)

    model = YOLO(model_size)

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=0,
        project=PROJECT,
        name=NAME,
        exist_ok=True,
        resume=resume,
        lr0=lr0,
        lrf=lrf,
        warmup_epochs=warmup_epochs,
        weight_decay=weight_decay,
        mosaic=mosaic,
        mixup=mixup,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=5.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.0,
        val=True,
        save=True,
        save_period=20,
        plots=True,
        patience=patience,
    )

    best_pt = os.path.join(PROJECT, NAME, "weights", "best.pt")
    return best_pt, results


def main():
    parser = argparse.ArgumentParser(description="训练 YOLO 验证码文字检测模型")
    parser.add_argument("--data", default=YOLO_DATA_YAML, help="data.yaml 路径")
    parser.add_argument("--model", default=YOLO_MODEL_SIZE, help="预训练模型 (yolov8n.pt / yolov8s.pt)")
    parser.add_argument("--epochs", type=int, default=YOLO_EPOCHS, help="训练轮数")
    parser.add_argument("--batch", type=int, default=YOLO_BATCH, help="批次大小 (8G: 16, 12G: 32)")
    parser.add_argument("--imgsz", type=int, default=YOLO_IMGSZ, help="输入图片尺寸")
    parser.add_argument("--device", default="0", help="CUDA 设备号")
    parser.add_argument("--lr0", type=float, default=YOLO_LR0, help="初始学习率")
    parser.add_argument("--weight_decay", type=float, default=YOLO_WEIGHT_DECAY, help="权重衰减")
    parser.add_argument("--patience", type=int, default=YOLO_PATIENCE, help="早停耐心值")
    parser.add_argument("--resume", action="store_true", help="恢复上次训练")

    args = parser.parse_args()

    print("=" * 60)
    print("YOLO 验证码文字检测 — 训练")
    print("=" * 60)
    print(f"数据配置: {args.data}")
    print(f"预训练模型: {args.model}")
    print(f"训练轮数: {args.epochs}")
    print(f"批次大小: {args.batch}")
    print(f"图片尺寸: {args.imgsz}")
    print(f"设备: cuda:{args.device}" if args.device != "cpu" else "设备: cpu")
    print("=" * 60)

    best_pt, _ = train_yolo(
        data_yaml=args.data,
        model_size=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        lr0=args.lr0,
        weight_decay=args.weight_decay,
        patience=args.patience,
        resume=args.resume,
    )

    # 移动 best.pt 和 last.pt 到 models/click_captcha/yolo/
    import shutil
    dst_dir = os.path.join(MODEL_DIR, "yolo")
    os.makedirs(dst_dir, exist_ok=True)
    dst_pt = os.path.join(dst_dir, "best.pt")
    shutil.move(best_pt, dst_pt)

    last_pt = os.path.join(PROJECT, NAME, "weights", "last.pt")
    if os.path.exists(last_pt):
        shutil.move(last_pt, os.path.join(dst_dir, "last.pt"))

    print(f"\n训练完成! 最佳权重: {dst_pt}")


if __name__ == "__main__":
    main()
