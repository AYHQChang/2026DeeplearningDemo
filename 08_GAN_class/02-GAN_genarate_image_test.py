import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

# ====================== 3. 定义生成器（G） ======================
# 输入：100维随机噪声 → 输出：28×28×1的手写数字图像
LATENT_DIM=100
class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()
        self.model = nn.Sequential(
            # 第一步：将100维噪声映射到7×7×256的特征图
            nn.Linear(LATENT_DIM, 7*7*256),
            nn.BatchNorm1d(7*7*256),  # 批量归一化，提升训练稳定性
            nn.ReLU(True),  # 激活函数，True表示inplace操作
            
            # 重塑为4维张量：(batch_size, 256, 7, 7)
            nn.Unflatten(1, (256, 7, 7)),
            
            # 转置卷积（上采样）：7×7 → 14×14
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            
            # 转置卷积：14×14 → 28×28
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            
            # 最后一层：输出1通道，激活函数用Tanh（归一化到[-1,1]）
            nn.ConvTranspose2d(64, 1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Tanh()
        )
    def forward(self, x):
        return self.model(x)
    
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 注意调整GPU的卡号
generator=Generator().to(DEVICE)
generator.load_state_dict(torch.load("generator_final.pt"))
noise = torch.randn(1, 100, device=DEVICE)  # 生成随机噪声

generator.eval()  # 推理模式，关闭dropout/bn

# 生成噪声
noise = torch.randn(1, 100, device=DEVICE)
with torch.no_grad():  # 推理不要计算梯度，省显存
    fake_imgs = generator(noise)

# 反归一化：[-1,1] → [0,1]
def denorm(x):
    return (x + 1) / 2

img = denorm(fake_imgs.squeeze(0))  # [1, H, W]
img = img.squeeze(0)                # [H, W] 灰度图需要2维

# 转cpu，plt只能读取cpu张量
img = img.cpu()

plt.imshow(img, cmap="gray")
plt.axis("off")  # 关掉坐标轴，好看一点
plt.show()

