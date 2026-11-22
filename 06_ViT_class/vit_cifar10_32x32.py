# -*- coding: utf-8 -*-
"""
ViT 图像分类（32×32 版）—— CIFAR-10
由 ViT图像分类_32x32版.ipynb 转换而来，按 6 个模块组织：

    一、数据处理      Dataset + DataLoader
    二、模型设计      切块 → 线性投影 → [CLS] + 位置编码 → Transformer
    三、模型训练      Adam + 交叉熵，固定学习率
    四、模型保存      state_dict + config
    五、模型测试      准确率 / 混淆矩阵 / 预测可视化
    六、Gradio 界面   上传图片 → top-3 类别

用法：
    python vit_cifar10_32x32.py      # 训练 + 评估 + 启动网页（阻塞，Ctrl+C 退出）

与 notebook 的差异（只有 3 处，逻辑完全一致）：
    1. 去掉 %matplotlib inline 这条 notebook 魔法命令
    2. plt.show() 换成 show_fig()，可用 SHOW_FIGS = False 关闭弹窗
    3. Gradio 改成阻塞式 demo.launch()，脚本不会跑完就退出
另外脚本会自动切到所在目录，保证 ./data、权重文件等相对路径正确。
"""
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent
os.chdir(BASE)
BASE_STR = str(BASE)


# ==============================================================================
# 0. 全局配置
# ==============================================================================
# %%
import math, random, time
from PIL import Image

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SHOW_FIGS = True          # False：不弹图窗（服务器 / 批处理 / 只想看训练日志）


def show_fig():
    if SHOW_FIGS:
        plt.show()

CFG = dict(
    img_size=32, patch_size=4, in_chans=3, num_classes=10,    # 原生 32×32 → 8×8 = 64 个 token
    dim=128, depth=4, heads=4, mlp_ratio=4.0, drop=0.1,        # 模型
    batch_size=256, epochs=12, lr=1e-3,                        # 训练（轮数、batch、学习率）
)
#DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  #指定训练设备，更改显卡编号
torch.manual_seed(42); np.random.seed(42); random.seed(42)
print("device:", DEVICE, "| torch:", torch.__version__)
print(f"token 数 = ({CFG['img_size']}//{CFG['patch_size']})² = {(CFG['img_size']//CFG['patch_size'])**2}")

# ==============================================================================
# 一、数据处理
# ==============================================================================
# %%
CIFAR_MEAN, CIFAR_STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)

train_tf = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
])
test_tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
])

train_set = datasets.CIFAR10("./data", train=True,  download=True, transform=train_tf)
test_set  = datasets.CIFAR10("./data", train=False, download=True, transform=test_tf)
CLASSES = train_set.classes
CN_NAMES = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"]

train_loader = DataLoader(train_set, batch_size=CFG["batch_size"], shuffle=True,  num_workers=0, pin_memory=True, drop_last=True)
test_loader  = DataLoader(test_set,  batch_size=CFG["batch_size"], shuffle=False, num_workers=0, pin_memory=True)

print(f"训练集 {len(train_set)} 张 / {len(train_loader)} 个 batch")
print(f"测试集 {len(test_set)} 张 / {len(test_loader)} 个 batch")
xb, yb = next(iter(train_loader))
print("一个 batch:", tuple(xb.shape), tuple(yb.shape))

# %%
# 每个类别看一张
raw_test = datasets.CIFAR10("./data", train=False, download=True, transform=None)
first = {}
for im, lab in raw_test:
    first.setdefault(lab, im)
    if len(first) == 10:
        break

fig, axes = plt.subplots(1, 10, figsize=(12, 1.8))
for ax, i in zip(axes, range(10)):
    ax.imshow(first[i]); ax.set_title(CN_NAMES[i], fontsize=9); ax.axis("off")
show_fig()

# ==============================================================================
# 二、模型设计
# ==============================================================================
# %%
# 一张图 → 64 个 patch → 序列
img_np = np.array(raw_test[7][0])
n = CFG["img_size"] // CFG["patch_size"]          # 8
P = CFG["patch_size"]                             # 4
patches = img_np.reshape(n, P, n, P, 3).transpose(0, 2, 1, 3, 4).reshape(n * n, P, P, 3)
print(f"{n}×{n} = {n*n} 个 patch，每个 {P}×{P}×3 = {P*P*3} 维")

fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), gridspec_kw={"width_ratios": [1, 1, 1.4]})
axes[0].imshow(img_np)
for k in range(0, CFG["img_size"] + 1, P):
    axes[0].axhline(k - .5, color="w", lw=.8); axes[0].axvline(k - .5, color="w", lw=.8)
axes[0].set_title("① 原图 32×32 + 4×4 网格", fontsize=10); axes[0].axis("off")

canvas = np.ones((n * (P + 1), n * (P + 1), 3), dtype=np.float32)
for i in range(n):
    for j in range(n):
        canvas[i*(P+1):i*(P+1)+P, j*(P+1):j*(P+1)+P] = patches[i*n+j] / 255
axes[1].imshow(canvas, interpolation="nearest")
axes[1].set_title(f"② {n*n} 个 patch", fontsize=10); axes[1].axis("off")

seq = patches.reshape(n * n, -1, 3).mean(1) / 255
axes[2].imshow(seq[None], aspect="auto", interpolation="nearest")
axes[2].set_yticks([]); axes[2].set_xlabel("token 索引  →", fontsize=10)
axes[2].set_xticks([0, 31, 63]); axes[2].set_xticklabels(["1", "32", "64"])
axes[2].set_title("③ 展平成 64 个 token", fontsize=10)
plt.tight_layout(); show_fig()

# %%
class PatchEmbedding(nn.Module):
    """(B,3,32,32) -> (B,64,128)；不重叠卷积 = 切 4×4 块 + 线性投影"""
    def __init__(self, img_size=32, patch_size=4, in_chans=3, dim=128):
        super().__init__()
        self.num_patches = (img_size // patch_size) ** 2      # 64
        self.proj = nn.Conv2d(in_chans, dim, kernel_size=patch_size, stride=patch_size)  #x输入 (B,3,32,32)   -> (B,128,8,8)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class ViT(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_chans=3, num_classes=10,
                 dim=128, depth=4, heads=4, mlp_ratio=4.0, drop=0.1):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_chans, dim)
        n = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))          # 可学习的 [CLS]
        self.pos_embed = nn.Parameter(torch.zeros(1, n + 1, dim))      # 65 个位置编码
        self.pos_drop = nn.Dropout(drop)

        # 标准 Transformer Encoder（Pre-Norm + GELU，双向注意力，不需要 mask）
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=int(dim * mlp_ratio),
            dropout=drop, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)

        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

        nn.init.trunc_normal_(self.cls_token, std=.02)
        nn.init.trunc_normal_(self.pos_embed, std=.02)

    def forward(self, x): #x: (B,3,32,32)
        #print(x.shape)
        x = self.patch_embed(x)                                   # (B,64,128)
        #print(x.shape)
        x = torch.cat([self.cls_token.expand(x.size(0), -1, -1), x], dim=1)   # (B,65,128)
        x = self.pos_drop(x + self.pos_embed)
        x = self.encoder(x)
        return self.head(self.norm(x)[:, 0])                      # 只要 [CLS]

model = ViT(**{k: CFG[k] for k in
               ["img_size", "patch_size", "in_chans", "num_classes", "dim", "depth", "heads", "mlp_ratio", "drop"]}
           ).to(DEVICE)

print(f"参数量: {sum(p.numel() for p in model.parameters())/1e6:.2f} M")
print("token 数:", model.patch_embed.num_patches, "+1 [CLS]")
print("前向形状:", tuple(model(torch.randn(2, 3, 32, 32).to(DEVICE)).shape))

# ==============================================================================
# 三、模型训练
# ==============================================================================
# %%
def train_one_epoch(model, loader, loss_fn, optimizer):
    """跑完一轮训练：前向 → 算损失 → 反向传播 → 更新参数"""
    model.train()
    loss_sum, correct, total = 0., 0, 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)

        pred = model(x)              # 1. 前向传播，得到 10 个类别的分数
        loss = loss_fn(pred, y)      # 2. 和正确答案比，算出损失

        optimizer.zero_grad()        # 3. 清空上一轮的梯度
        loss.backward()              # 4. 反向传播，求出每个参数的梯度
        optimizer.step()             # 5. 按梯度更新参数

        loss_sum += loss.item() * y.size(0)
        correct += (pred.argmax(1) == y).sum().item()
        total += y.size(0)
    return loss_sum / total, correct / total


@torch.no_grad()
def evaluate(model, loader, loss_fn):
    """在测试集上算 loss 和准确率，顺便把预测结果留下来画混淆矩阵"""
    model.eval()
    loss_sum, correct, total = 0., 0, 0
    preds, labels = [], []
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        pred = model(x)
        loss_sum += loss_fn(pred, y).item() * y.size(0)
        p = pred.argmax(1)
        correct += (p == y).sum().item(); total += y.size(0)
        preds.append(p.cpu()); labels.append(y.cpu())
    return loss_sum / total, correct / total, torch.cat(preds), torch.cat(labels)

# %%
# ---------- 训练设置：两行就够 ----------
loss_fn   = nn.CrossEntropyLoss()                                 # 损失函数：多分类用交叉熵
optimizer = torch.optim.Adam(model.parameters(), lr=CFG["lr"])    # 优化器：Adam，学习率见 CFG

history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
best_acc, best_state = 0., None
t0 = time.time()

for ep in range(CFG["epochs"]):
    tr_loss, tr_acc = train_one_epoch(model, train_loader, loss_fn, optimizer)
    te_loss, te_acc, _, _ = evaluate(model, test_loader, loss_fn)
    history["train_loss"].append(tr_loss); history["train_acc"].append(tr_acc)
    history["test_loss"].append(te_loss);   history["test_acc"].append(te_acc)
    if te_acc > best_acc:
        best_acc = te_acc
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(f"epoch {ep+1:2d}/{CFG['epochs']} | train {tr_loss:.4f} {tr_acc:.2%} "
          f"| test {te_loss:.4f} {te_acc:.2%} | {time.time()-t0:4.0f}s")

model.load_state_dict(best_state)
print(f"\n最佳测试准确率: {best_acc:.2%}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
ep = range(1, len(history["train_loss"]) + 1)
axes[0].plot(ep, history["train_loss"], "o-", label="train"); axes[0].plot(ep, history["test_loss"], "s-", label="test")
axes[0].set_title("loss"); axes[0].legend(); axes[0].grid(alpha=.3)
axes[1].plot(ep, np.array(history["train_acc"]) * 100, "o-", label="train")
axes[1].plot(ep, np.array(history["test_acc"]) * 100, "s-", label="test")
axes[1].set_title("accuracy (%)"); axes[1].legend(); axes[1].grid(alpha=.3)
plt.tight_layout(); show_fig()

# ==============================================================================
# 四、模型保存
# ==============================================================================
# %%
CKPT = "vit_cifar10_32x32.pth"
torch.save({"model": model.state_dict(),
            "config": {k: CFG[k] for k in ["img_size", "patch_size", "in_chans", "num_classes",
                                           "dim", "depth", "heads", "mlp_ratio", "drop"]},
            "classes": CLASSES}, CKPT)
print("saved:", CKPT, f"({Path(CKPT).stat().st_size/1e6:.1f} MB)")

# 验证：重新加载并推理
ckpt = torch.load(CKPT, map_location=DEVICE, weights_only=False)
model_loaded = ViT(**ckpt["config"]).to(DEVICE)
model_loaded.load_state_dict(ckpt["model"])
model_loaded.eval()
with torch.no_grad():
    print("重载后输出:", tuple(model_loaded(torch.randn(1, 3, 32, 32).to(DEVICE)).shape))

# ==============================================================================
# 五、模型测试
# ==============================================================================
# %%
te_loss, te_acc, preds, labels = evaluate(model_loaded, test_loader, loss_fn)
print(f"测试集准确率: {te_acc:.2%}")

# 混淆矩阵（行归一化）
cm = np.zeros((10, 10))
for t, p in zip(labels.numpy(), preds.numpy()):
    cm[t, p] += 1
cm = cm / cm.sum(1, keepdims=True)

fig, ax = plt.subplots(figsize=(6.5, 5.6))
im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(10)); ax.set_xticklabels(CN_NAMES, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(10)); ax.set_yticklabels(CN_NAMES, fontsize=8)
ax.set_xlabel("predicted"); ax.set_ylabel("true", labelpad=10)
for i in range(10):
    for j in range(10):
        ax.text(j, i, f"{cm[i,j]*100:.0f}", ha="center", va="center", fontsize=7,
                color="white" if cm[i, j] > .5 else "#333")
plt.colorbar(im, ax=ax, fraction=.046); plt.tight_layout(); show_fig()

# %%
def predict_image(pil_img):
    """输入 PIL 图片，返回 {类别: 概率}（top-3）"""
    x = test_tf(pil_img.convert("RGB").resize((32, 32))).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        prob = model_loaded(x).softmax(1)[0].cpu().numpy()
    top = prob.argsort()[::-1][:3]
    return {CLASSES[i]: float(prob[i]) for i in top}


# 抽 8 张测试图看效果
torch.manual_seed(0)
idxs = np.random.choice(len(test_set), 8, replace=False)
fig, axes = plt.subplots(2, 4, figsize=(10.4, 6.2))
fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.02, wspace=0.18, hspace=0.32)
for ax, idx in zip(axes.ravel(), idxs):
    img, true = test_set[idx]
    pil = Image.fromarray((np.clip(img.permute(1, 2, 0).numpy() * np.array(CIFAR_STD) + np.array(CIFAR_MEAN), 0, 1) * 255).astype(np.uint8))
    probs = predict_image(pil)
    pred = max(probs, key=probs.get)
    ax.imshow(pil); ax.axis("off")
    ax.set_title(f"pred: {CN_NAMES[CLASSES.index(pred)]} ({probs[pred]:.0%})\ntrue: {CN_NAMES[true]}",
                 fontsize=9, color="#2F855A" if pred == CLASSES[true] else "#C53030")
show_fig()

# ==============================================================================
# 六、Gradio 界面
# ==============================================================================
# %%
import os
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr

# 准备几张示例图
ex_dir = Path("gradio_examples_32"); ex_dir.mkdir(exist_ok=True)
examples = []
for i, idx in enumerate([3, 8, 12, 25, 44, 66]):
    img, _ = test_set[idx]
    arr = (np.clip(img.permute(1, 2, 0).numpy() * np.array(CIFAR_STD) + np.array(CIFAR_MEAN), 0, 1) * 255).astype(np.uint8)
    p = ex_dir / f"example_{i}.png"
    Image.fromarray(arr).save(p); examples.append(str(p))

def predict_api(img):
    if img is None:
        return None
    return predict_image(Image.fromarray(img))

demo = gr.Interface(
    fn=predict_api,
    inputs=gr.Image(type="numpy", label="输入图像"),
    outputs=gr.Label(num_top_classes=3, label="分类结果"),
    examples=examples,
    title="ViT 图像分类（CIFAR-10，32×32）",
    description="上传或选择一张图片。图片会缩放到 32×32（CIFAR 分辨率）后送入 ViT。",
)

# 脚本里用阻塞式 launch：进程不退出，服务一直可用；Ctrl+C 结束
demo.launch(server_name="127.0.0.1")
