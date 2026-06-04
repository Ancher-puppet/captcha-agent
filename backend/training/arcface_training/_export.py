"""Export ArcFace backbone to ONNX."""
import sys, os
sys.stdout.reconfigure(encoding="utf-8")

# 确保同目录模块可导入
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from classify_train import export_onnx
from config import RUNS_DIR

best_model = os.path.join(RUNS_DIR, "arcface", "best_model.pth")
export_onnx(best_model)
print("DONE")
