"""
一键训练脚本 — CRNN 泛化版

功能：
  1. 任务1：扩展字符集（62字符：0-9 + A-Z + a-z），NUM_CLASSES=63
  2. 任务2：温和数据增强（字体多样性、亮度/对比度、干扰线、旋转、缩放）
  3. 任务3：正则化（LSTM后Dropout、BatchNorm、AdamW、早停patience=3）

用法：
  python train_4char_generalized.py                          # 默认参数训练
  python train_4char_generalized.py --epochs 30 --lr 0.001   # 自定义参数
  python train_4char_generalized.py --resume                  # 从检查点恢复

修改说明：
  ┌─────────────────────────────────────────────────────────────────┐
  │ 任务1: 扩展字符集支持小写字母                                      │
  │   - config.py: CHARS 从36字符扩展到62字符（加a-z）               │
  │   - config.py: NUM_CLASSES 从37变为63                           │
  │   - dataset.py: _random_text() 大写:小写=1:1比例                │
  │   - model.py: FC层输出自动适配63（引用config.NUM_CLASSES）        │
  ├─────────────────────────────────────────────────────────────────┤
  │ 任务2: 温和数据增强                                              │
  │   - dataset.py: _get_random_font() 10种字体随机选择              │
  │   - dataset.py: 5种浅色背景颜色                                  │
  │   - dataset.py: 随机亮度±15%，对比度±10%                         │
  │   - dataset.py: 1-2条细干扰线（原1-4条）                         │
  │   - dataset.py: 轻微高斯噪点（强度3%）                           │
  │   - dataset.py: 随机缩放0.95~1.05                               │
  │   - config.py: 旋转范围±5°（原±20°）                            │
  │   - config.py: 干扰线范围1-2（原1-4）                            │
  ├─────────────────────────────────────────────────────────────────┤
  │ 任务3: 正则化防过拟合                                            │
  │   - model.py: LSTM后加Dropout(p=0.2)                            │
  │   - config.py: 早停patience=3（原10）                            │
  │   - 已有: CNN每层BatchNorm、LSTM dropout=0.1、AdamW+weight_decay │
  └─────────────────────────────────────────────────────────────────┘
"""

import argparse
import sys
import time
from pathlib import Path

# 确保可以导入模块
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from app.models.text_captcha import config
from training.text_captcha import train_config
from app.models.text_captcha.model import CRNN, model_summary
from training.text_captcha.dataset import create_dataloaders
from training.text_captcha.train import Trainer


def main():
    parser = argparse.ArgumentParser(
        description="Train CRNN CAPTCHA recognizer (v1pro: 62 chars + augmentation + regularization)"
    )
    parser.add_argument("--epochs", type=int, default=train_config.NUM_EPOCHS,
                        help=f"训练轮数 (默认: {train_config.NUM_EPOCHS})")
    parser.add_argument("--batch_size", type=int, default=train_config.BATCH_SIZE,
                        help=f"批大小 (默认: {train_config.BATCH_SIZE})")
    parser.add_argument("--lr", type=float, default=train_config.LEARNING_RATE,
                        help=f"学习率 (默认: {train_config.LEARNING_RATE})")
    parser.add_argument("--train_size", type=int, default=train_config.TRAIN_SIZE,
                        help=f"训练集大小 (默认: {train_config.TRAIN_SIZE})")
    parser.add_argument("--val_size", type=int, default=train_config.VAL_SIZE,
                        help=f"验证集大小 (默认: {train_config.VAL_SIZE})")
    parser.add_argument("--resume", action="store_true",
                        help="从检查点恢复训练")
    parser.add_argument("--device", type=str, default=None,
                        help="设备 (cuda/cpu)")
    args = parser.parse_args()

    # 更新配置
    if args.device:
        config.DEVICE = __import__("torch").device(args.device)

    # ─── 打印训练配置 ───────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  CRNN — 4位定长验证码泛化训练")
    print("=" * 70)
    print()
    print("  修改摘要:")
    print("    [任务1] 字符集: 62字符 (0-9 + A-Z + a-z), NUM_CLASSES=63")
    print("    [任务2] 数据增强: 10种字体 + 亮度/对比度 + 干扰线 + 旋转±5° + 缩放")
    print("    [任务3] 正则化: Dropout(0.2) + BatchNorm + AdamW + 早停(patience=3)")
    print()
    print("  训练参数:")
    print(f"    设备:         {config.DEVICE}")
    print(f"    Epochs:       {args.epochs}")
    print(f"    Batch size:   {args.batch_size}")
    print(f"    学习率:       {args.lr}")
    print(f"    训练集大小:   {args.train_size}")
    print(f"    验证集大小:   {args.val_size}")
    print(f"    早停耐心:     {train_config.EARLY_STOPPING_PATIENCE} epochs")
    print(f"    Weight decay: {train_config.WEIGHT_DECAY}")
    print(f"    LSTM Dropout: {config.RNN_DROPOUT}")
    print(f"    FC Dropout:   0.2")
    print()

    # ─── 创建模型 ──────────────────────────────────────────────────
    model = CRNN()
    print(model_summary(model))

    # ─── 创建数据加载器 ────────────────────────────────────────────
    print("\n  Creating data loaders...")
    train_loader, val_loader = create_dataloaders(
        train_size=args.train_size,
        val_size=args.val_size,
        batch_size=args.batch_size,
    )
    print(f"  Train: {args.train_size} samples, {len(train_loader)} batches")
    print(f"  Val:   {args.val_size} samples, {len(val_loader)} batches")

    # ─── 创建训练器并开始训练 ──────────────────────────────────────
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=args.lr,
    )

    trainer.train(num_epochs=args.epochs, resume=args.resume)

    # ─── 训练完成，输出总结 ────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  训练完成！最终结果:")
    print("=" * 70)
    print(f"  最佳验证准确率: {trainer.best_val_accuracy:.2%}")
    print(f"  最佳验证损失:   {trainer.best_val_loss:.4f}")
    print(f"  模型保存位置:   {train_config.CHECKPOINT_DIR}")
    print(f"  训练日志:       {train_config.LOG_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
