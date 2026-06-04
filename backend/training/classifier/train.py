"""
文字 vs 点击 验证码分类器训练脚本

用法:
    python train_classifier.py                          # 使用默认参数
    python train_classifier.py --epochs 50 --lr 0.0001  # 自定义超参数
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from app.agent.classifier_cnn import CaptchaClassifierCNN
from training.classifier.dataset import get_dataloaders
from training.classifier import train_config as cfg


def parse_args():
    p = argparse.ArgumentParser(description="训练验证码分类器")
    p.add_argument("--data_dir", type=str, default=str(cfg.DATA_DIR))
    p.add_argument("--save_dir", type=str, default=str(cfg.CHECKPOINT_DIR))
    p.add_argument("--log_dir", type=str, default=str(cfg.LOG_DIR))
    p.add_argument("--epochs", type=int, default=cfg.EPOCHS)
    p.add_argument("--batch_size", type=int, default=cfg.BATCH_SIZE)
    p.add_argument("--lr", type=float, default=cfg.LEARNING_RATE)
    p.add_argument("--weight_decay", type=float, default=cfg.WEIGHT_DECAY)
    p.add_argument("--lr_step_size", type=int, default=cfg.LR_STEP_SIZE)
    p.add_argument("--lr_gamma", type=float, default=cfg.LR_GAMMA)
    p.add_argument("--dropout", type=float, default=cfg.DROPOUT)
    p.add_argument("--num_workers", type=int, default=cfg.NUM_WORKERS)
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def train(args):
    # 设备
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    # 数据
    train_loader, val_loader, _ = get_dataloaders(
        args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # 模型
    model = CaptchaClassifierCNN(pretrained=True, dropout=args.dropout).to(device)

    # 损失 & 优化器 & 调度器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_step_size, gamma=args.lr_gamma)

    # 日志
    writer = SummaryWriter(args.log_dir)
    best_val_acc = 0.0

    os.makedirs(args.save_dir, exist_ok=True)
    best_path = os.path.join(args.save_dir, "best_classifier.pth")

    for epoch in range(1, args.epochs + 1):
        # ---- 训练 ----
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, preds = outputs.max(1)
            train_correct += preds.eq(labels).sum().item()
            train_total += labels.size(0)

        train_acc = 100.0 * train_correct / train_total
        train_loss /= train_total

        # ---- 验证 ----
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, preds = outputs.max(1)
                val_correct += preds.eq(labels).sum().item()
                val_total += labels.size(0)

        val_acc = 100.0 * val_correct / val_total
        val_loss /= val_total

        # 日志
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Acc/train", train_acc, epoch)
        writer.add_scalar("Acc/val", val_acc, epoch)
        writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch)

        print(
            f"Epoch {epoch:3d}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}%"
        )

        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": val_acc,
                },
                best_path,
            )
            print(f"  -> 保存最佳模型 (val_acc={val_acc:.2f}%)")

        scheduler.step()

    writer.close()
    torch.save(
        {
            "epoch": args.epochs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_acc": val_acc,
        },
        os.path.join(args.save_dir, "last_classifier.pth"),
    )
    print(f"\n训练完成! 最佳验证准确率: {best_val_acc:.2f}%")


if __name__ == "__main__":
    train(parse_args())
