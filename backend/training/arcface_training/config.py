"""
ArcFace 字符分类训练 — 项目配置。
"""

import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# ─── 数据路径 ────────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
ARCFACE_DATA_DIR = os.path.join(DATA_DIR, "arcface")
ARCFACE_TRAIN_DIR = os.path.join(ARCFACE_DATA_DIR, "train")
ARCFACE_VAL_DIR = os.path.join(ARCFACE_DATA_DIR, "val")
ARCFACE_LABELS_JSON = os.path.join(ARCFACE_DATA_DIR, "labels.json")

# 模型输出到 backend/models/click_captcha/
_MODELS_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(PROJECT_ROOT)), "models", "click_captcha"
)
os.makedirs(_MODELS_ROOT, exist_ok=True)
MODEL_DIR = _MODELS_ROOT

# 训练产物
RUNS_DIR = os.path.join(PROJECT_ROOT, "runs")

for d in [RUNS_DIR, ARCFACE_DATA_DIR]:
    os.makedirs(d, exist_ok=True)

# ─── 训练超参数 ──────────────────────────────────────────────────────────────
BACKBONE = "resnet18"
EMBEDDING_DIM = 256
EPOCHS = 80
BATCH_SIZE = 32
LEARNING_RATE = 0.01
WEIGHT_DECAY = 5e-4

# ArcFace 参数
S = 30.0            # 缩放因子
M = 0.35            # angular margin (弧度)
WARMUP_EPOCHS = 5   # margin 预热轮数

# 数据生成
SAMPLES_PER_CHAR = 500
