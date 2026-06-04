# ArcFace 字符分类训练

基于 ArcFace (Additive Angular Margin Loss) 的汉字单字分类预训练，替代原有 Siamese 配对方案。

## 文件结构

```
arcface_training/
├── config.py                 # 路径配置
├── arcface_model.py          # ResNet18 + ArcFaceHead 模型定义
├── classify_dataset.py       # ImageFolder 格式分类数据集
├── classify_train.py         # 训练脚本（GPU 隔离 + ONNX 导出）
├── data/
│   └── generate_arcface_data.py   # ImageDraw 渲染单字生成数据集
└── runs/arcface/             # 训练产物（自动生成）
```

## 1. 生成训练数据

```bash
python data/generate_arcface_data.py --samples_per_char 500 --num_workers 8
```

- 500 个常用汉字 × 500 张/字 = 250,000 张图
- 自动拆分为 train/val（默认 85/15）
- 输出到 `data/arcface/`

## 2. 训练

```bash
# GPU 1 训练（默认）
python classify_train.py

# 自定义参数
python classify_train.py --device cuda:1 --epochs 80 --batch 256 --m 0.35 --lr 0.01

# GPU 0 训练
python classify_train.py --device cuda:0

# CPU 调试
python classify_train.py --device cpu --epochs 2 --batch 32
```

## 3. 导出 ONNX

训练完成后自动导出，或手动：

```bash
python classify_train.py --export_only runs/arcface/best_model.pth
```

## GPU 隔离说明

脚本在 `import torch` 之前自动解析 `--device` 参数。指定 `cuda:1` 时，
会设置 `CUDA_VISIBLE_DEVICES=1`，PyTorch 只能看到 1 张卡（原 GPU 1 变为 `cuda:0`）。
这样 GPU 0 显存不被占用。

## 推理流程

```
hint_img → backbone → emb_h (256-dim)
cand_img → backbone → emb_c (256-dim)
similarity = cosine(emb_h, emb_c)   # [-1, 1]
```
