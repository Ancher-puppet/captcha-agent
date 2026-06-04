"""
分类器训练配置 — 超参数 + 路径
"""

from pathlib import Path

# ─── 路径 ────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent                # training/classifier/
BACKEND_ROOT = PROJECT_ROOT.parent.parent           # backend/
DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINT_DIR = BACKEND_ROOT / "models" / "classifier"
LOG_DIR = BACKEND_ROOT / "outputs" / "logs"
FIGURE_DIR = BACKEND_ROOT / "outputs" / "figures"

# ─── 训练超参数 ──────────────────────────────────────────────────────────────
EPOCHS = 10
BATCH_SIZE = 32
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
DROPOUT = 0.5
NUM_WORKERS = 4

# 学习率调度
LR_STEP_SIZE = 10
LR_GAMMA = 0.1
