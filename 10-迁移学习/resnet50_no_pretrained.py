"""
ResNet50 图像分类（不加载预训练权重）

本文件演示“从零训练”的 ResNet50：
    1. 使用 torchvision.models.resnet50(weights=None) 构建网络，
       权重全部随机初始化，不读取 ImageNet 预训练参数；
    2. 把全连接层 fc 由 1000 类改为数据集类别数；
    3. 在 data/train 上训练，在 data/test 上测试；
    4. 保存最佳模型、训练历史和训练曲线。

数据目录（ImageFolder 格式）：
    data/
      train/
        apple_pie/ ...
      test/
        apple_pie/ ...

运行示例（在项目根目录）：
    python resnet50_no_pretrained.py
    python resnet50_no_pretrained.py --epochs 10 --batch_size 16 --lr 0.001
    python resnet50_no_pretrained.py --epochs 5 --lr 0.001   # 课堂快速版
    python resnet50_no_pretrained.py --mode test

说明：
    - 从零训练通常需要更多数据、更多轮次和更强的数据增强；
    - 本脚本用于和“加载预训练权重”的迁移学习脚本做对照。
"""

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import resnet50

# ==================== 配置 ====================
SCRIPT_DIR = Path(__file__).resolve().parent
BASE_DIR = SCRIPT_DIR if (SCRIPT_DIR / "data").is_dir() else SCRIPT_DIR.parent

MODEL_NAME = "resnet50"
DISPLAY_NAME = "ResNet50"
IMAGE_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

DEFAULT_EPOCHS = 10
DEFAULT_BATCH_SIZE = 16
DEFAULT_LR = 1e-3
DEFAULT_DATA_DIR = BASE_DIR / "data"
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs_scratch"


def resolve_path(path):
    """相对路径统一相对于项目根目录。"""
    path = Path(path)
    return path if path.is_absolute() else BASE_DIR / path


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==================== 数据 ====================
def check_dataset(data_dir):
    train_dir = data_dir / "train"
    test_dir = data_dir / "test"
    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(
            f"找不到数据集: {train_dir} 或 {test_dir}\n"
            f"请确认 data/train、data/test 已经按 ImageFolder 格式准备好。"
        )


def build_dataloaders(data_dir, batch_size, num_workers, device):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    test_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    train_set = datasets.ImageFolder(data_dir / "train", transform=train_tf)
    test_set = datasets.ImageFolder(data_dir / "test", transform=test_tf)
    if train_set.classes != test_set.classes:
        raise RuntimeError("训练集和测试集的类别不一致，请检查数据目录。")

    kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True

    train_loader = DataLoader(train_set, shuffle=True, **kwargs)
    test_loader = DataLoader(test_set, shuffle=False, **kwargs)
    return train_set, test_set, train_loader, test_loader


# ==================== 模型：关键在 weights=None ====================
def build_model(num_classes):
    """构建 ResNet50，不加载任何预训练权重。"""
    model = resnet50(weights=None)  # 关键：weights=None，所有参数随机初始化

    # 原 fc 输出 1000 类，改为当前数据集的类别数
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model


# ==================== 训练与测试 ====================
def train_one_epoch(model, loader, criterion, optimizer, device, grad_clip=1.0):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        # 小数据集从零训练时梯度可能较大，裁剪可提升稳定性
        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        total_correct += (outputs.argmax(dim=1) == labels).sum().item()
        total_samples += labels.size(0)

    return total_loss / total_samples, 100.0 * total_correct / total_samples


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        total_correct += (outputs.argmax(dim=1) == labels).sum().item()
        total_samples += labels.size(0)

    return total_loss / total_samples, 100.0 * total_correct / total_samples


def save_checkpoint(path, model, class_names, best_acc, best_epoch):
    checkpoint = {
        "model_name": MODEL_NAME,
        "display_name": DISPLAY_NAME,
        "pretrained": False,
        "model_state": model.state_dict(),
        "num_classes": len(class_names),
        "class_names": class_names,
        "image_size": IMAGE_SIZE,
        "mean": MEAN,
        "std": STD,
        "best_test_acc": best_acc,
        "best_epoch": best_epoch,
    }
    torch.save(checkpoint, path)


def load_checkpoint(path, device):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"找不到模型文件: {path}\n请先运行训练模式。"
        )

    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = build_model(checkpoint["num_classes"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def plot_history(history, save_path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss")
    axes[0].plot(epochs, history["test_loss"], label="Test Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], label="Train Acc")
    axes[1].plot(epochs, history["test_acc"], label="Test Acc")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle(f"{DISPLAY_NAME} - No Pretrained Weights")
    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


# ==================== 训练主流程 ====================
def run_train(data_dir, output_dir, args, device):
    check_dataset(data_dir)
    set_seed(args.seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_set, test_set, train_loader, test_loader = build_dataloaders(
        data_dir, args.batch_size, args.num_workers, device
    )
    class_names = train_set.classes

    model = build_model(len(class_names)).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)

    run_name = "resnet50_no_pretrained"
    best_path = output_dir / f"{run_name}_best.pth"
    history_path = output_dir / f"{run_name}_history.json"
    curve_path = output_dir / f"{run_name}_curves.png"

    print("=" * 78)
    print(f"模型:         {DISPLAY_NAME}")
    print(f"预训练权重:   不加载（weights=None，随机初始化）")
    print(f"设备:         {device}")
    if device.type == "cuda":
        print(f"GPU:          {torch.cuda.get_device_name(0)}")
    print(f"类别:         {class_names}")
    print(f"训练集/测试集: {len(train_set)} / {len(test_set)} 张")
    print(f"输入尺寸:     {IMAGE_SIZE} x {IMAGE_SIZE}")
    print(f"总参数量:     {total_params:,}")
    print(f"可训练参数:   {trainable_params:,}（100.00%）")
    print(f"超参数:       epochs={args.epochs}, batch_size={args.batch_size}, "
          f"lr={args.lr}, weight_decay={args.weight_decay}, "
          f"grad_clip={args.grad_clip}, optimizer=AdamW")
    print("=" * 78)

    history = {
        "model": MODEL_NAME,
        "display_name": DISPLAY_NAME,
        "pretrained": False,
        "class_names": class_names,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "train_loss": [],
        "test_loss": [],
        "train_acc": [],
        "test_acc": [],
    }

    best_acc = -1.0
    best_epoch = 0
    total_start = time.time()

    print(f"{'Epoch':>5s} | {'Train Loss':>10s} {'Train Acc':>9s} | "
          f"{'Test Loss':>9s} {'Test Acc':>8s} | {'Time':>6s}")
    print("-" * 78)

    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            grad_clip=args.grad_clip,
        )
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        elapsed = time.time() - start_time

        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)
        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)

        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch
            save_checkpoint(best_path, model, class_names, best_acc, best_epoch)
            mark = " *"
        else:
            mark = ""

        print(f"{epoch:5d} | {train_loss:10.4f} {train_acc:8.2f}% | "
              f"{test_loss:9.4f} {test_acc:7.2f}% | {elapsed:5.1f}s{mark}")

    total_time = time.time() - total_start
    print("-" * 78)
    print(f"训练完成，总耗时 {total_time:.1f}s")
    print(f"最佳测试准确率: {best_acc:.2f}%（第 {best_epoch} 轮）")
    print(f"最佳模型: {best_path}")

    history["best_test_acc"] = best_acc
    history["best_epoch"] = best_epoch
    history["total_train_time_sec"] = total_time
    history["args"] = vars(args)
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    plot_history(history, curve_path)
    print(f"训练历史: {history_path}")
    print(f"训练曲线: {curve_path}")

    print("=" * 78)
    print("加载最佳模型，在测试集上重新测试...")
    best_model, checkpoint = load_checkpoint(best_path, device)
    test_loss, test_acc = evaluate(best_model, test_loader, criterion, device)
    print(f"模型:       {checkpoint['display_name']}（无预训练权重）")
    print(f"最佳轮次:   {checkpoint['best_epoch']}")
    print(f"测试集结果: Loss={test_loss:.4f}, Acc={test_acc:.2f}%")
    print("=" * 78)


# ==================== 测试入口 ====================
def run_test(data_dir, output_dir, args, device):
    check_dataset(data_dir)
    checkpoint_path = (
        resolve_path(args.checkpoint)
        if args.checkpoint
        else output_dir / "resnet50_no_pretrained_best.pth"
    )
    model, checkpoint = load_checkpoint(checkpoint_path, device)

    _, test_set, _, test_loader = build_dataloaders(
        data_dir, args.batch_size, args.num_workers, device
    )
    if test_set.classes != checkpoint["class_names"]:
        raise RuntimeError("测试集类别与 checkpoint 中保存的类别不一致。")

    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)

    print("=" * 78)
    print(f"模型:       {checkpoint['display_name']}（无预训练权重）")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"最佳轮次:   {checkpoint['best_epoch']}")
    print(f"测试集:     Loss={test_loss:.4f}, Acc={test_acc:.2f}%")
    print("=" * 78)


def parse_args():
    parser = argparse.ArgumentParser(description="ResNet50 图像分类（不加载预训练权重）")
    parser.add_argument("--mode", choices=["train", "test"], default="train")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=1.0,
                        help="梯度裁剪阈值；0 表示不裁剪")
    parser.add_argument("--num_workers", type=int, default=0,
                        help="Windows 下建议 0；Linux 可设为 4")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data_dir", type=str, default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="test 模式下指定模型路径")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    data_dir = resolve_path(args.data_dir)
    output_dir = resolve_path(args.output_dir)

    if args.mode == "train":
        run_train(data_dir, output_dir, args, device)
    else:
        run_test(data_dir, output_dir, args, device)


if __name__ == "__main__":
    main()
