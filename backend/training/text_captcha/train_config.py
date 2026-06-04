"""
训练配置 — 超参数 + 数据增强参数 + 训练路径

仅训练脚本使用。模型架构和推理常量见 app/models/text_captcha/config.py。
"""

from pathlib import Path

# ─── 路径配置 ────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent
BACKEND_ROOT = PROJECT_ROOT.parent.parent
CHECKPOINT_DIR = BACKEND_ROOT / "models" / "text_captcha"
LOG_DIR = PROJECT_ROOT / "logs"

CHECKPOINT_DIR.mkdir(exist_ok=True)
LOG_DIR.mkdir(exist_ok=True)

# ─── 数据集参数 ──────────────────────────────────────────────────────────────
TRAIN_SIZE = 10000
VAL_SIZE = 2000
TEST_SIZE = 1000

# ─── 数据增强参数 ────────────────────────────────────────────────────────────
NOISE_DOTS_RANGE = (20, 80)
NOISE_LINES_RANGE = (1, 2)
FONT_SIZE_RANGE = (22, 48)
ROTATION_RANGE = (-5, 5)
CHAR_SPACING_JITTER = 8
VERTICAL_JITTER = 5

# ─── 训练超参数 ──────────────────────────────────────────────────────────────
BATCH_SIZE = 64
NUM_EPOCHS = 50
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5

# 学习率调度
LR_SCHEDULER = "cosine"         # "cosine", "step", "plateau"
LR_STEP_SIZE = 10
LR_GAMMA = 0.5
LR_PATIENCE = 5
LR_MIN = 1e-6

# 早停
EARLY_STOPPING_PATIENCE = 3
EARLY_STOPPING_MIN_DELTA = 1e-4

# 梯度裁剪
MAX_GRAD_NORM = 5.0

# 日志
LOG_INTERVAL = 50
SAVE_INTERVAL = 5
EVAL_INTERVAL = 1
