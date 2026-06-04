"""
训练流程 — CRNN + CTC 验证码识别模型训练

包含：
  - 训练/验证循环
  - CTC Loss 计算
  - 学习率调度（Cosine / Step / Plateau）
  - 梯度裁剪
  - 早停机制
  - 模型检查点保存
  - 训练日志和曲线可视化
  - 准确率评估

用法：
  python training/text_captcha/train.py
  python training/text_captcha/train.py --epochs 100 --batch_size 32 --lr 0.001
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from app.models.text_captcha import config
from training.text_captcha import train_config
from app.models.text_captcha.model import CRNN, count_parameters, model_summary
from training.text_captcha.dataset import (
    create_dataloaders,
    generate_fixed_dataset,
    decode_indices,
    collate_fn,
)


# ═══════════════════════════════════════════════════════════════════════════
# 训练器
# ═══════════════════════════════════════════════════════════════════════════


class Trainer:
    """
    CRNN 模型训练器。

    职责：
      1. 管理训练循环（forward → loss → backward → update）
      2. 计算 CTC Loss
      3. 调度学习率
      4. 评估验证集准确率
      5. 保存/加载检查点
      6. 早停判断
      7. 记录训练日志
    """

    def __init__(
        self,
        model: CRNN,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device = config.DEVICE,
        lr: float = train_config.LEARNING_RATE,
        weight_decay: float = train_config.WEIGHT_DECAY,
        max_grad_norm: float = train_config.MAX_GRAD_NORM,
        scheduler_type: str = train_config.LR_SCHEDULER,
        checkpoint_dir: Path = train_config.CHECKPOINT_DIR,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.max_grad_norm = max_grad_norm
        self.checkpoint_dir = Path(checkpoint_dir)

        # ─── 损失函数：CTC Loss ──────────────────────────────────────
        # CTC Loss 不需要预对齐，自动学习输入序列到输出序列的映射
        # blank=0 表示 blank token 的索引
        self.criterion = nn.CTCLoss(blank=config.BLANK_IDX, zero_infinity=True)

        # ─── 优化器：AdamW ───────────────────────────────────────────
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )

        # ─── 学习率调度器 ────────────────────────────────────────────
        if scheduler_type == "cosine":
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=train_config.NUM_EPOCHS, eta_min=train_config.LR_MIN,
            )
        elif scheduler_type == "step":
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer, step_size=train_config.LR_STEP_SIZE, gamma=train_config.LR_GAMMA,
            )
        elif scheduler_type == "plateau":
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="min", patience=train_config.LR_PATIENCE,
                factor=train_config.LR_GAMMA, min_lr=train_config.LR_MIN,
            )
        else:
            self.scheduler = None

        self.scheduler_type = scheduler_type

        # ─── 训练状态 ────────────────────────────────────────────────
        self.current_epoch = 0
        self.best_val_loss = float("inf")
        self.best_val_accuracy = 0.0
        self.epochs_without_improvement = 0

        # ─── 训练日志 ────────────────────────────────────────────────
        self.history = defaultdict(list)

    # ───────────────────────────────────────────────────────────────────
    # CTC Loss 计算
    # ───────────────────────────────────────────────────────────────────

    def compute_ctc_loss(
        self,
        log_probs: torch.Tensor,
        targets: torch.Tensor,
        input_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        计算 CTC Loss。

        Args:
            log_probs: [T, B, C] 模型输出的对数概率
            targets: [sum(target_lengths)] 扁平化的目标标签
            input_lengths: [B] 每个样本的输入序列长度（模型输出的时间步数）
            target_lengths: [B] 每个样本的目标标签长度

        Returns:
            scalar CTC loss
        """
        return self.criterion(log_probs, targets, input_lengths, target_lengths)

    # ───────────────────────────────────────────────────────────────────
    # CTC 解码（贪心搜索）
    # ───────────────────────────────────────────────────────────────────

    def ctc_greedy_decode(self, log_probs: torch.Tensor) -> list[str]:
        """
        CTC 贪心解码：每个时间步取概率最大的字符，去重去 blank。

        Args:
            log_probs: [T, B, C]

        Returns:
            解码后的文本列表 [B]
        """
        # 取最大概率的索引
        max_indices = log_probs.argmax(dim=2)  # [T, B]
        max_indices = max_indices.permute(1, 0)  # [B, T]

        texts = []
        for indices in max_indices:
            decoded = decode_indices(indices.cpu().tolist())
            texts.append(decoded)

        return texts

    # ───────────────────────────────────────────────────────────────────
    # 准确率评估
    # ───────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def evaluate(self) -> dict:
        """
        在验证集上评估模型。

        Returns:
            {
                "loss": float,
                "accuracy": float,       # 完全匹配准确率
                "char_accuracy": float,  # 字符级准确率
                "sample_preds": list,    # 前10个样本的预测结果
            }
        """
        self.model.eval()

        total_loss = 0.0
        total_samples = 0
        correct_samples = 0
        total_chars = 0
        correct_chars = 0
        sample_preds = []

        for batch in self.val_loader:
            images = batch["images"].to(self.device)
            labels = batch["labels"].to(self.device)
            label_lengths = batch["label_lengths"]
            texts = batch["texts"]
            batch_size = images.size(0)

            # 前向传播
            log_probs = self.model(images)  # [T, B, C]

            # 计算 CTC Loss
            T = log_probs.size(0)
            input_lengths = torch.full((batch_size,), T, dtype=torch.long)

            loss = self.compute_ctc_loss(log_probs, labels, input_lengths, label_lengths)
            total_loss += loss.item() * batch_size

            # 解码
            decoded_texts = self.ctc_greedy_decode(log_probs)

            # 计算准确率
            for pred, gt in zip(decoded_texts, texts):
                total_samples += 1
                if pred == gt:
                    correct_samples += 1

                # 字符级准确率
                for p_ch, g_ch in zip(pred, gt):
                    total_chars += 1
                    if p_ch == g_ch:
                        correct_chars += 1

                # 收集样本
                if len(sample_preds) < 10:
                    sample_preds.append({"ground_truth": gt, "predicted": pred, "match": pred == gt})

        avg_loss = total_loss / max(total_samples, 1)
        accuracy = correct_samples / max(total_samples, 1)
        char_accuracy = correct_chars / max(total_chars, 1)

        return {
            "loss": avg_loss,
            "accuracy": accuracy,
            "char_accuracy": char_accuracy,
            "sample_preds": sample_preds,
        }

    # ───────────────────────────────────────────────────────────────────
    # 单个 epoch 训练
    # ───────────────────────────────────────────────────────────────────

    def train_one_epoch(self) -> dict:
        """
        训练一个 epoch。

        Returns:
            {"loss": float, "lr": float, "batch_count": int}
        """
        self.model.train()

        total_loss = 0.0
        batch_count = 0
        start_time = time.time()

        for batch_idx, batch in enumerate(self.train_loader):
            images = batch["images"].to(self.device)
            labels = batch["labels"].to(self.device)
            label_lengths = batch["label_lengths"]
            batch_size = images.size(0)

            # ─── 前向传播 ──────────────────────────────────────────
            log_probs = self.model(images)  # [T, B, C]

            # ─── 计算 CTC Loss ─────────────────────────────────────
            T = log_probs.size(0)
            input_lengths = torch.full((batch_size,), T, dtype=torch.long)

            loss = self.compute_ctc_loss(log_probs, labels, input_lengths, label_lengths)

            # ─── 反向传播 ──────────────────────────────────────────
            self.optimizer.zero_grad()
            loss.backward()

            # ─── 梯度裁剪 ──────────────────────────────────────────
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

            # ─── 参数更新 ──────────────────────────────────────────
            self.optimizer.step()

            total_loss += loss.item()
            batch_count += 1

            # ─── 日志打印 ──────────────────────────────────────────
            if (batch_idx + 1) % train_config.LOG_INTERVAL == 0:
                elapsed = time.time() - start_time
                avg_loss = total_loss / batch_count
                lr = self.optimizer.param_groups[0]["lr"]
                print(
                    f"  Batch [{batch_idx + 1}/{len(self.train_loader)}]  "
                    f"Loss: {avg_loss:.4f}  "
                    f"LR: {lr:.6f}  "
                    f"Time: {elapsed:.1f}s"
                )

        avg_loss = total_loss / max(batch_count, 1)
        lr = self.optimizer.param_groups[0]["lr"]

        return {"loss": avg_loss, "lr": lr, "batch_count": batch_count}

    # ───────────────────────────────────────────────────────────────────
    # 检查点保存/加载
    # ───────────────────────────────────────────────────────────────────

    def save_checkpoint(self, path: Path, is_best: bool = False):
        """保存模型检查点。"""
        checkpoint = {
            "epoch": self.current_epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "best_val_loss": self.best_val_loss,
            "best_val_accuracy": self.best_val_accuracy,
            "history": dict(self.history),
        }
        torch.save(checkpoint, path)

        if is_best:
            best_path = self.checkpoint_dir / "best_model.pth"
            torch.save(checkpoint, best_path)
            print(f"  [*] Best model saved to {best_path}")

    def load_checkpoint(self, path: Path):
        """加载模型检查点（继续训练）。"""
        if not path.exists():
            print(f"  No checkpoint found at {path}")
            return

        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if self.scheduler and checkpoint.get("scheduler_state_dict"):
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.current_epoch = checkpoint.get("epoch", 0)
        self.best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        self.best_val_accuracy = checkpoint.get("best_val_accuracy", 0.0)
        self.history = defaultdict(list, checkpoint.get("history", {}))
        print(f"  Loaded checkpoint from {path} (epoch {self.current_epoch})")

    # ───────────────────────────────────────────────────────────────────
    # 早停判断
    # ───────────────────────────────────────────────────────────────────

    def check_early_stopping(self, val_loss: float, val_accuracy: float) -> bool:
        """
        检查是否应该早停。

        Returns:
            True = 应该停止训练
        """
        improved = False

        # 以 val_loss 下降为主要指标
        if val_loss < self.best_val_loss - train_config.EARLY_STOPPING_MIN_DELTA:
            self.best_val_loss = val_loss
            improved = True

        # 同时记录最佳准确率
        if val_accuracy > self.best_val_accuracy:
            self.best_val_accuracy = val_accuracy
            improved = True

        if improved:
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1

        if self.epochs_without_improvement >= train_config.EARLY_STOPPING_PATIENCE:
            print(
                f"\n  [!] Early stopping triggered! "
                f"No improvement for {train_config.EARLY_STOPPING_PATIENCE} epochs."
            )
            return True

        return False

    # ───────────────────────────────────────────────────────────────────
    # 学习率调度
    # ───────────────────────────────────────────────────────────────────

    def step_scheduler(self, val_loss: float = None):
        """更新学习率。"""
        if self.scheduler is None:
            return

        if self.scheduler_type == "plateau":
            self.scheduler.step(val_loss)
        else:
            self.scheduler.step()

    # ───────────────────────────────────────────────────────────────────
    # 训练曲线可视化
    # ───────────────────────────────────────────────────────────────────

    def plot_training_curves(self, save_path: Path = None):
        """绘制训练曲线并保存。"""
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("  matplotlib not available, skipping plots")
            return

        if not self.history["train_loss"]:
            print("  No training history to plot")
            return

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle("CRNN Training Progress", fontsize=14, fontweight="bold")

        epochs = range(1, len(self.history["train_loss"]) + 1)

        # Loss 曲线
        ax = axes[0, 0]
        ax.plot(epochs, self.history["train_loss"], "b-", label="Train Loss", linewidth=1.5)
        if self.history["val_loss"]:
            val_epochs = range(1, len(self.history["val_loss"]) + 1)
            ax.plot(val_epochs, self.history["val_loss"], "r-", label="Val Loss", linewidth=1.5)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("CTC Loss")
        ax.set_title("Loss Curve")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 准确率曲线
        ax = axes[0, 1]
        if self.history["val_accuracy"]:
            val_epochs = range(1, len(self.history["val_accuracy"]) + 1)
            ax.plot(val_epochs, self.history["val_accuracy"], "g-", label="Exact Match", linewidth=1.5)
        if self.history["val_char_accuracy"]:
            val_epochs = range(1, len(self.history["val_char_accuracy"]) + 1)
            ax.plot(val_epochs, self.history["val_char_accuracy"], "m-", label="Char Accuracy", linewidth=1.5)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.set_title("Validation Accuracy")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1.05])

        # 学习率曲线
        ax = axes[1, 0]
        if self.history["lr"]:
            ax.plot(epochs, self.history["lr"], "k-", linewidth=1.5)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Learning Rate")
            ax.set_title("Learning Rate Schedule")
            ax.set_yscale("log")
            ax.grid(True, alpha=0.3)

        # 训练摘要
        ax = axes[1, 1]
        ax.axis("off")
        summary_text = (
            f"Training Summary\n"
            f"{'=' * 30}\n"
            f"Total Epochs:    {len(self.history['train_loss'])}\n"
            f"Best Val Loss:   {self.best_val_loss:.4f}\n"
            f"Best Val Acc:    {self.best_val_accuracy:.2%}\n"
            f"Final LR:        {self.history['lr'][-1]:.2e}\n"
            f"Parameters:      {count_parameters(self.model):,}\n"
            f"Device:          {self.device}\n"
        )
        ax.text(0.1, 0.9, summary_text, transform=ax.transAxes,
                fontsize=11, verticalalignment="top", fontfamily="monospace",
                bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

        plt.tight_layout()

        if save_path is None:
            save_path = train_config.LOG_DIR / "training_curves.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Training curves saved to {save_path}")

    # ───────────────────────────────────────────────────────────────────
    # 训练日志保存
    # ───────────────────────────────────────────────────────────────────

    def save_history(self):
        """保存训练历史到 JSON 文件。"""
        path = train_config.LOG_DIR / "training_history.json"
        with open(path, "w") as f:
            json.dump(dict(self.history), f, indent=2)
        print(f"  Training history saved to {path}")

    # ───────────────────────────────────────────────────────────────────
    # 主训练循环
    # ───────────────────────────────────────────────────────────────────

    def train(self, num_epochs: int = train_config.NUM_EPOCHS, resume: bool = False):
        """
        完整训练流程。

        Args:
            num_epochs: 总训练 epoch 数
            resume: 是否从检查点恢复训练
        """
        print("\n" + "=" * 70)
        print("  CRNN CAPTCHA Recognition — Training")
        print("=" * 70)
        print(f"  Device:       {self.device}")
        print(f"  Epochs:       {num_epochs}")
        print(f"  Batch size:   {train_config.BATCH_SIZE}")
        print(f"  Learning rate:{train_config.LEARNING_RATE}")
        print(f"  Scheduler:    {self.scheduler_type}")
        print(f"  Train batches:{len(self.train_loader)}")
        print(f"  Val batches:  {len(self.val_loader)}")
        print(f"  Parameters:   {count_parameters(self.model):,}")
        print("=" * 70 + "\n")

        # 恢复检查点
        if resume:
            ckpt_path = self.checkpoint_dir / "last_model.pth"
            if ckpt_path.exists():
                self.load_checkpoint(ckpt_path)

        total_start = time.time()

        for epoch in range(self.current_epoch + 1, num_epochs + 1):
            self.current_epoch = epoch
            epoch_start = time.time()

            print(f"\n{'=' * 70}")
            print(f"  Epoch {epoch}/{num_epochs}")
            print(f"{'=' * 70}")

            # ─── 训练 ─────────────────────────────────────────────
            train_result = self.train_one_epoch()
            train_loss = train_result["loss"]
            lr = train_result["lr"]
            epoch_time = time.time() - epoch_start

            self.history["train_loss"].append(train_loss)
            self.history["lr"].append(lr)

            print(
                f"\n  [OK] Train  Loss: {train_loss:.4f}  "
                f"LR: {lr:.6f}  "
                f"Time: {epoch_time:.1f}s"
            )

            # ─── 验证 ─────────────────────────────────────────────
            if epoch % train_config.EVAL_INTERVAL == 0:
                val_result = self.evaluate()
                val_loss = val_result["loss"]
                val_acc = val_result["accuracy"]
                char_acc = val_result["char_accuracy"]

                self.history["val_loss"].append(val_loss)
                self.history["val_accuracy"].append(val_acc)
                self.history["val_char_accuracy"].append(char_acc)

                print(
                    f"  [OK] Val    Loss: {val_loss:.4f}  "
                    f"Accuracy: {val_acc:.2%}  "
                    f"Char Acc: {char_acc:.2%}"
                )

                # 打印样本预测
                print(f"\n  Sample Predictions:")
                for sp in val_result["sample_preds"][:5]:
                    mark = "[OK]" if sp["match"] else "[X]"
                    print(
                        f"    {mark} GT: {sp['ground_truth']}  "
                        f"Pred: {sp['predicted']}"
                    )

                # ─── 保存最佳模型 ─────────────────────────────────
                if val_loss < self.best_val_loss or val_acc > self.best_val_accuracy:
                    self.save_checkpoint(
                        self.checkpoint_dir / "last_model.pth", is_best=True,
                    )

                # ─── 早停检查 ─────────────────────────────────────
                if self.check_early_stopping(val_loss, val_acc):
                    break
            else:
                self.history["val_loss"].append(self.history["val_loss"][-1] if self.history["val_loss"] else train_loss)
                self.history["val_accuracy"].append(self.history["val_accuracy"][-1] if self.history["val_accuracy"] else 0)
                self.history["val_char_accuracy"].append(self.history["val_char_accuracy"][-1] if self.history["val_char_accuracy"] else 0)

            # ─── 学习率调度 ───────────────────────────────────────
            if self.scheduler_type == "plateau":
                self.step_scheduler(val_loss)
            else:
                self.step_scheduler()

            # ─── 定期保存 ─────────────────────────────────────────
            if epoch % train_config.SAVE_INTERVAL == 0:
                self.save_checkpoint(self.checkpoint_dir / "last_model.pth")

            # ─── 保存最新检查点 ───────────────────────────────────
            self.save_checkpoint(self.checkpoint_dir / "last_model.pth")

        # ─── 训练结束 ────────────────────────────────────────────────
        total_time = time.time() - total_start

        print("\n" + "=" * 70)
        print("  Training Complete!")
        print("=" * 70)
        print(f"  Total time:        {total_time / 60:.1f} minutes")
        print(f"  Epochs completed:  {self.current_epoch}")
        print(f"  Best val loss:     {self.best_val_loss:.4f}")
        print(f"  Best val accuracy: {self.best_val_accuracy:.2%}")
        print("=" * 70 + "\n")

        # 保存日志和图表
        self.save_history()
        self.plot_training_curves()


# ═══════════════════════════════════════════════════════════════════════════
# CLI 入口
# ═══════════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(description="Train CRNN CAPTCHA recognizer")
    parser.add_argument("--epochs", type=int, default=train_config.NUM_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=train_config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=train_config.LEARNING_RATE)
    parser.add_argument("--train_size", type=int, default=train_config.TRAIN_SIZE)
    parser.add_argument("--val_size", type=int, default=train_config.VAL_SIZE)
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/cpu)")
    args = parser.parse_args()

    # 更新配置
    if args.device:
        config.DEVICE = torch.device(args.device)

    # 打印模型结构
    model = CRNN()
    print(model_summary(model))

    # 创建数据加载器
    print("\n  Creating data loaders...")
    train_loader, val_loader = create_dataloaders(
        train_size=args.train_size,
        val_size=args.val_size,
        batch_size=args.batch_size,
    )
    print(f"  Train: {args.train_size} samples, {len(train_loader)} batches")
    print(f"  Val:   {args.val_size} samples, {len(val_loader)} batches")

    # 创建训练器并开始训练
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=args.lr,
    )

    trainer.train(num_epochs=args.epochs, resume=args.resume)


if __name__ == "__main__":
    main()
