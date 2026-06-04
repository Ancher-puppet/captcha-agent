"""
模型评估脚本

用法:
    python training/classifier/evaluate.py --model outputs/models/best_classifier.pth --data_dir training/classifier/data
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve

from app.agent.classifier_cnn import CaptchaClassifierCNN
from training.classifier.dataset import get_dataloaders


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, required=True, help="模型权重路径")
    p.add_argument("--data_dir", type=str, default="training/classifier/data")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--output_dir", type=str, default="outputs/figures")
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "auto" else args.device)

    _, _, test_loader = get_dataloaders(args.data_dir, args.batch_size)

    model = CaptchaClassifierCNN(pretrained=False)
    # 使用ckpt覆盖权重，不必加载预训练权重
    ckpt = torch.load(args.model, map_location=device)
    state_dict = ckpt.get("model_state_dict", ckpt)

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, preds = outputs.max(1)

            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.tolist())
            all_probs.extend(probs.cpu().tolist())

    # 分类报告
    print("\n" + "=" * 60)
    print("Classification Report")
    print("=" * 60)
    print(classification_report(all_labels, all_preds, target_names=["click", "text"]))

    # AUC
    probs_text = [p[1] for p in all_probs]
    auc = roc_auc_score(all_labels, probs_text)
    print(f"AUC: {auc:.4f}")

    # 混淆矩阵
    os.makedirs(args.output_dir, exist_ok=True)
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["click", "text"],
                yticklabels=["click", "text"])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"Confusion Matrix (AUC={auc:.4f})")
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "confusion_matrix.png"), dpi=150)
    print(f"混淆矩阵已保存至 {args.output_dir}/confusion_matrix.png")

    # ROC 曲线
    fpr, tpr, _ = roc_curve(all_labels, probs_text)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.3)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "roc_curve.png"), dpi=150)
    print(f"ROC 曲线已保存至 {args.output_dir}/roc_curve.png")


if __name__ == "__main__":
    evaluate(parse_args())
