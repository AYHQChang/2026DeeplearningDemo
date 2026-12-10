"""
ResNet50 迁移学习：冻结主干，仅训练分类模块

迁移学习三步：
1. 加载 ImageNet 预训练权重
2. 替换分类层（1000 类 -> 自己的类别数）
3. 按策略设置 requires_grad，再在数据上训练

本文件策略：冻结除 fc 外的全部主干，只训练 fc

预训练权重缓存在项目内 pretrained_weights/，不写入 C 盘。
运行：python pretrained/resnet50_freeze_backbone.py
"""

import os
from pathlib import Path

# 必须在导入 torchvision 前设置，权重会下载到项目内
SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR if (SCRIPT_DIR / "data").is_dir() else SCRIPT_DIR.parent
WEIGHTS_DIR = BASE_DIR / "pretrained_weights"
WEIGHTS_DIR.mkdir(exist_ok=True)
os.environ["TORCH_HOME"] = str(WEIGHTS_DIR)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import resnet50, ResNet50_Weights

# ==================== 配置 ====================
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs_pretrained"
OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 5
LR = 1e-3
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# ==================== 数据 ====================
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])
test_tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

train_set = datasets.ImageFolder(DATA_DIR / "train", train_tf)
test_set = datasets.ImageFolder(DATA_DIR / "test", test_tf)
train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ==================== 模型：加载预训练 + 替换分类层 ====================
model = resnet50(weights=ResNet50_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, len(train_set.classes))
model = model.to(DEVICE)

# ==================== 迁移学习策略：冻结主干，仅训练分类模块 ====================
frozen = [m for name, m in model.named_children() if name != "fc"]
for module in frozen:
    for param in module.parameters():
        param.requires_grad = False
for param in model.fc.parameters():
    param.requires_grad = True

n_params = sum(p.numel() for p in model.parameters())
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"策略: 冻结除 fc 外的全部主干，只训练 fc")
print(f"可训练参数: {n_train:,} / {n_params:,} ({100 * n_train / n_params:.2f}%)")

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(
    [p for p in model.parameters() if p.requires_grad], lr=LR
)

# ==================== 训练与测试 ====================
for epoch in range(1, EPOCHS + 1):
    model.train()
    for module in frozen:
        module.eval()  # 冻结层的 BN / Dropout 保持 eval

    train_loss, train_correct, train_total = 0.0, 0, 0
    for images, labels in train_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * images.size(0)
        train_correct += (outputs.argmax(1) == labels).sum().item()
        train_total += labels.size(0)

    model.eval()
    test_correct, test_total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            test_correct += (outputs.argmax(1) == labels).sum().item()
            test_total += labels.size(0)

    print(f"Epoch {epoch:02d} | "
          f"train loss {train_loss / train_total:.4f} "
          f"acc {100 * train_correct / train_total:.2f}% | "
          f"test acc {100 * test_correct / test_total:.2f}%")

save_path = OUTPUT_DIR / "resnet50_freeze_backbone.pth"
torch.save(model.state_dict(), save_path)
print(f"模型已保存: {save_path}")
