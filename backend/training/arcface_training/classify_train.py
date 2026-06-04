"""
ArcFace 字符分类训练 + ONNX 导出。

GPU 隔离策略:
  脚本启动时立即解析 --device 参数。若包含 "cuda:1"，
  通过 os.environ["CUDA_VISIBLE_DEVICES"]="1" 强制隔离，防 PyTorch 占用 GPU 0。

用法:
  python classify_train.py                                          # 默认参数
  python classify_train.py --device cuda:1 --epochs 80 --batch 256
  python classify_train.py --device cuda:0 --backbone resnet18       # 单卡训练
"""

import argparse
import os
import sys
from typing import Optional

# ══════════════════════════════════════════════════════════════════
# 【关键】在 import torch 之前，先解析 --device 并设置可见 GPU
# ══════════════════════════════════════════════════════════════════
_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--device", type=str, default="cuda:1")
_args, _remaining = _parser.parse_known_args()

if "cuda:" in _args.device:
    _gpu_id = _args.device.split(":")[-1]
    os.environ["CUDA_VISIBLE_DEVICES"] = _gpu_id
    print(f"[GPU 隔离] CUDA_VISIBLE_DEVICES = {_gpu_id} (原始参数: {_args.device})")

# 现在安全 import torch
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

# ══════════════════════════════════════════════════════════════════
# 本地模块
# ══════════════════════════════════════════════════════════════════
from config import (
    ARCFACE_DATA_DIR, ARCFACE_LABELS_JSON,
    MODEL_DIR, RUNS_DIR,
    BACKBONE, EMBEDDING_DIM, EPOCHS, BATCH_SIZE,
    LEARNING_RATE, WEIGHT_DECAY, S, M, WARMUP_EPOCHS,
)
from arcface_model import create_model
from classify_dataset import ClassifyDataset

OUTPUT_DIR = os.path.join(RUNS_DIR, "arcface")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ================================================================
# 工具函数
# ================================================================

def compute_accuracy(model, dataloader, device):
    """Top-1 分类准确率（使用 L2 归一化后的权重计算余弦相似度）。"""
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for imgs, labels in dataloader:
            imgs, labels = imgs.to(device), labels.to(device)
            emb = model.backbone(imgs)                              # [B, D] L2-normed
            W = F.normalize(model.head.weight, p=2, dim=1)          # [C, D] L2-normed
            cosine = torch.mm(emb, W.T)                             # [B, C]
            preds = cosine.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total if total > 0 else 0.0


# ================================================================
# 训练主函数
# ================================================================

def train(
    data_dir: str = ARCFACE_DATA_DIR,
    labels_json: str = ARCFACE_LABELS_JSON,
    backbone: str = BACKBONE,
    embedding_dim: int = EMBEDDING_DIM,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    lr: float = LEARNING_RATE,
    weight_decay: float = WEIGHT_DECAY,
    device: str = "cuda:1",
    s: float = S,
    m: float = M,
    warmup_epochs: int = WARMUP_EPOCHS,
):
    # CUDA_VISIBLE_DEVICES 已在脚本开头设置，这里 device 只用 "cuda" 或 "cpu"
    if device.startswith("cuda:"):
        device_str = "cuda"  # 实际 GPU 编号由 CUDA_VISIBLE_DEVICES 决定
    else:
        device_str = device

    _device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {_device} (原始参数: {device})")
    if torch.cuda.is_available():
        print(f"  实际可见 GPU 数: {torch.cuda.device_count()}")
        print(f"  GPU 名称: {torch.cuda.get_device_name(0)}")

    # --- 数据集 ---
    train_ds = ClassifyDataset(data_dir, labels_json, split="train", augment=True, cache_images=True)
    val_ds = ClassifyDataset(data_dir, labels_json, split="val", augment=False, cache_images=True)

    num_classes = train_ds.num_classes
    print(f"类别数: {num_classes}")
    print(f"训练集: {len(train_ds):,}  验证集: {len(val_ds):,}")

    num_workers = 0 if os.name == 'nt' else 4
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)

    # --- 模型 ---
    model = create_model(num_classes, backbone=backbone, embedding_dim=embedding_dim, s=s, m=m)
    model = model.to(_device)

    # ArcFace 论文推荐 SGD + momentum
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    best_path = os.path.join(OUTPUT_DIR, "best_model.pth")
    last_path = os.path.join(OUTPUT_DIR, "last_model.pth")

    try:
        for epoch in range(epochs):
            # --- Margin warmup ---
            if warmup_epochs > 0 and epoch < warmup_epochs:
                current_m = m * epoch / max(1, warmup_epochs - 1) if warmup_epochs > 1 else m
                model.head.set_margin(current_m)
            else:
                current_m = m

            # --- 训练 ---
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")
            for imgs, labels in pbar:
                imgs = imgs.to(_device)
                labels = labels.to(_device)

                optimizer.zero_grad()
                logits = model(imgs, labels)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                preds = logits.argmax(dim=1)
                train_correct += (preds == labels).sum().item()
                train_total += labels.size(0)
                pbar.set_postfix({"loss": f"{loss.item():.4f}",
                                  "acc": f"{train_correct / train_total:.3f}"})

            train_loss /= len(train_loader)
            train_acc = train_correct / train_total

            # --- 验证 ---
            val_acc = compute_accuracy(model, val_loader, _device)
            scheduler.step()

            print(f"Epoch {epoch + 1:3d} | train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                  f"val_acc={val_acc:.4f} lr={scheduler.get_last_lr()[0]:.2e} m={current_m:.3f}")

            if val_acc >= best_acc:
                best_acc = val_acc
                torch.save({
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": val_acc,
                    "backbone": backbone,
                    "embedding_dim": embedding_dim,
                    "num_classes": num_classes,
                    "char_to_idx": train_ds.char_to_idx,
                }, best_path)
                print(f"  -> 保存最佳模型 (val_acc={val_acc:.4f})")

    except KeyboardInterrupt:
        print(f"\n用户中断训练 (epoch {epoch + 1}/{epochs})")
        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_acc": val_acc,
            "backbone": backbone,
            "embedding_dim": embedding_dim,
            "num_classes": num_classes,
            "char_to_idx": train_ds.char_to_idx,
        }, last_path)
        print(f"中断时模型已保存: {last_path}")

    print(f"\n训练完成! 最佳验证准确率: {best_acc:.4f}")
    return best_path, best_acc


# ================================================================
# ONNX 导出
# ================================================================

def export_onnx(weights_path: str, output_path: Optional[str] = None,
                backbone: str = "resnet18", embedding_dim: int = 256):
    """导出 backbone 为 ONNX（只导出特征提取部分）。"""
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)

    # 从 checkpoint 自动获取 num_classes，避免硬编码不匹配
    num_classes = ckpt.get("num_classes", 256)
    backbone = ckpt.get("backbone", backbone)
    embedding_dim = ckpt.get("embedding_dim", embedding_dim)

    if output_path is None:
        output_path = os.path.join(MODEL_DIR, "arcface_backbone.onnx")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    model = create_model(num_classes, backbone=backbone, embedding_dim=embedding_dim)

    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)

    model.eval()

    dummy = torch.randn(1, 3, 112, 112)

    torch.onnx.export(
        model.backbone,
        dummy,
        output_path,
        input_names=["input"],
        output_names=["embedding"],
        opset_version=12,
        dynamic_axes={"input": {0: "batch_size"}, "embedding": {0: "batch_size"}},
        do_constant_folding=True,
    )

    print(f"ONNX backbone 已导出: {output_path}")

    # 验证
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])
        result = session.run(None, {"input": dummy.numpy()})[0]
        print(f"  输入: (1, 3, 112, 112) → 输出 embedding: {result.shape}")
    except Exception as e:
        print(f"  验证失败: {e}")

    return output_path


# ================================================================
# CLI
# ================================================================

def main():
    parser = argparse.ArgumentParser(description="ArcFace 字符分类训练 (ResNet18 + ArcFace)")
    parser.add_argument("--data_dir", default=ARCFACE_DATA_DIR, help="数据集根目录")
    parser.add_argument("--labels_json", default=ARCFACE_LABELS_JSON, help="labels.json 路径")
    parser.add_argument("--backbone", default=BACKBONE, choices=["lite", "resnet18"])
    parser.add_argument("--embedding_dim", type=int, default=EMBEDDING_DIM)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="学习率")
    parser.add_argument("--device", default="cuda:1", help="设备 (cuda:0 / cuda:1 / cpu)")
    parser.add_argument("--s", type=float, default=S, help="ArcFace scale")
    parser.add_argument("--m", type=float, default=M, help="ArcFace margin（弧度，0=softmax）")
    parser.add_argument("--warmup_epochs", type=int, default=WARMUP_EPOCHS, help="margin 预热轮数")
    parser.add_argument("--no_export", action="store_true")
    parser.add_argument("--export_only", help="仅导出已有 .pth（传入路径）")

    args = parser.parse_args()

    if args.export_only:
        export_onnx(args.export_only, backbone=args.backbone, embedding_dim=args.embedding_dim)
        return

    print("=" * 60)
    print("ArcFace 字符分类训练 (ResNet18 + ArcFace)")
    print("=" * 60)
    print(f"Backbone:    {args.backbone}")
    print(f"数据集:      {args.data_dir}")
    print(f"设备:        {args.device}")
    print(f"Epochs:      {args.epochs}")
    print(f"Batch Size:  {args.batch}")
    print(f"LR:          {args.lr}")
    print(f"ArcFace:     s={args.s}  m={args.m} ({(args.m * 180 / 3.14159):.1f}°)  warmup={args.warmup_epochs}")
    print("=" * 60)

    best_path, best_acc = train(
        data_dir=args.data_dir,
        labels_json=args.labels_json,
        backbone=args.backbone,
        embedding_dim=args.embedding_dim,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        device=args.device,
        s=args.s,
        m=args.m,
        warmup_epochs=args.warmup_epochs,
    )

    if not args.no_export and best_acc > 0.3:
        print("\n导出 ONNX backbone...")
        export_onnx(best_path, backbone=args.backbone, embedding_dim=args.embedding_dim)


if __name__ == "__main__":
    main()
