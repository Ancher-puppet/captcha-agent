import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))           # backend/training/click_captcha/
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
YOLO_DATA_DIR = os.path.join(DATA_DIR, "yolo")
YOLO_DATA_YAML = os.path.join(YOLO_DATA_DIR, "data.yaml")

# 模型输出到 backend/models/click_captcha/
_MODELS_ROOT = os.path.join(os.path.dirname(os.path.dirname(PROJECT_ROOT)), "models", "click_captcha")
os.makedirs(_MODELS_ROOT, exist_ok=True)
MODEL_DIR = _MODELS_ROOT

RUNS_DIR = os.path.join(PROJECT_ROOT, "runs")

os.makedirs(RUNS_DIR, exist_ok=True)
os.makedirs(YOLO_DATA_DIR, exist_ok=True)

# ─── YOLO 训练超参数 ────────────────────────────────────────────────────────
YOLO_MODEL_SIZE = "yolov8n.pt"
YOLO_EPOCHS = 200
YOLO_IMGSZ = 640
YOLO_BATCH = 16
YOLO_LR0 = 0.001
YOLO_LRF = 0.01
YOLO_WARMUP_EPOCHS = 5
YOLO_WEIGHT_DECAY = 0.0005
YOLO_PATIENCE = 50
YOLO_MOSAIC = 0.5
YOLO_MIXUP = 0.2
