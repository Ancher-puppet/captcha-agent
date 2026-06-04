"""
数据集划分脚本

将 raw/ 下的 text_captcha/ 和 click_captcha/ 按比例划分为 train/val/test。

用法:
    python training/classifier/split_dataset.py --source training/classifier/data/raw --output training/classifier/data
"""
import argparse
import random
import shutil
from pathlib import Path


def split_dataset(source_dir: str, output_dir: str, train_ratio=0.7, val_ratio=0.15):
    src = Path(source_dir)
    dst = Path(output_dir)
    categories = ["text_captcha", "click_captcha"]

    for cat in categories:
        cat_dir = src / cat
        if not cat_dir.exists():
            print(f"警告: {cat_dir} 不存在，跳过")
            continue

        files = list(cat_dir.glob("*.png")) + list(cat_dir.glob("*.jpg")) + list(cat_dir.glob("*.jpeg"))
        random.shuffle(files)

        n_total = len(files)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)

        splits = {
            "train": files[:n_train],
            "val": files[n_train:n_train + n_val],
            "test": files[n_train + n_val:],
        }

        for split_name, split_files in splits.items():
            target_dir = dst / split_name / cat
            target_dir.mkdir(parents=True, exist_ok=True)
            for f in split_files:
                shutil.copy2(f, target_dir / f.name)

        print(f"[{cat}] 总计 {n_total} → train:{n_train} val:{n_val} test:{n_total - n_train - n_val}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default="training/classifier/data/raw")
    parser.add_argument("--output", type=str, default="training/classifier/data")
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    args = parser.parse_args()

    split_dataset(args.source, args.output, args.train_ratio, args.val_ratio)
    print("数据集划分完成!")
