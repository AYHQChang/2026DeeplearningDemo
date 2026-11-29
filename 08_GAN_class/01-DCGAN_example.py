import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

# ====================== 1. 超参数设置（教学重点：理解每个参数的作用） ======================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 优先用GPU
BATCH_SIZE = 128  # 批次大小，影响训练稳定性和速度
LATENT_DIM = 100  # 随机噪声的维度
EPOCHS = 20  # 训练轮数（教学演示用20轮，可增加到50+）
LR = 0.0002  # 学习率（GAN对学习率敏感，常用0.0002）
BETA1 = 0.5  # Adam优化器的beta1参数（GAN常用0.5）

# ====================== 2. 数据加载与预处理 ======================
# 预处理：转为张量 + 归一化到[-1,1]（配合生成器的Tanh激活）
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))  # 单通道灰度图，均值和标准差都设为0.5
])

# 加载MNIST数据集（自动下载）
train_dataset = datasets.MNIST(
    root="./data", train=True, download=True, transform=transform
)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

# ====================== 3. 定义生成器（G） ======================
# 输入：100维随机噪声 → 输出：28×28×1的手写数字图像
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

# ====================== 4. 定义判别器（D） ======================
# 输入：28×28×1的图像 → 输出：0~1的概率（1=真实，0=假）
class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            # 卷积层：28×28 → 14×14
            nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),  # LeakyReLU避免梯度消失
            
            # 卷积层：14×14 → 7×7
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 卷积层：7×7 → 3×3（可选，简化版可省略）
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 展平为一维
            nn.Flatten(),
            
            # 输出单个概率值
            nn.Linear(256*7*7, 1),
            nn.Sigmoid()  # 压缩到0~1
        )

    def forward(self, x):
        return self.model(x)

# ====================== 5. 初始化模型、损失函数、优化器 ======================
# 初始化生成器和判别器
generator = Generator().to(DEVICE)
discriminator = Discriminator().to(DEVICE)

# 损失函数：二元交叉熵（BCELoss）
criterion = nn.BCELoss()

# 优化器：Adam（GAN的标配）
optimizer_G = optim.Adam(generator.parameters(), lr=LR, betas=(BETA1, 0.999))
optimizer_D = optim.Adam(discriminator.parameters(), lr=LR, betas=(BETA1, 0.999))

# ====================== 6. 定义可视化函数（教学演示用） ======================
def plot_generated_images(generator, latent_dim, device, epoch=0):
    # 生成固定噪声（方便对比不同轮次的生成效果）
    fixed_noise = torch.randn(16, latent_dim, device=device)  # 生成16张图
    generator.eval()  # 评估模式（关闭批量归一化的更新）
    with torch.no_grad():  # 不计算梯度，节省内存
        fake_imgs = generator(fixed_noise).cpu()  # 转到CPU
    
    # 反归一化：从[-1,1]转回[0,1]
    fake_imgs = (fake_imgs + 1) / 2.0
    
    # 绘制16张图（4×4网格）
    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    axes = axes.flatten()
    for i in range(16):
        axes[i].imshow(fake_imgs[i].squeeze(0), cmap="gray")  # squeeze去掉通道维度
        axes[i].axis("off")
    fig.suptitle(f"Generated Images - Epoch {epoch}", fontsize=16)
    plt.tight_layout()
    plt.show()
    generator.train()  # 回到训练模式

# ====================== 7. 训练循环（GAN核心） ======================
# 记录损失
losses_G = []
losses_D = []

print("开始训练...")
for epoch in range(EPOCHS):
    for i, (real_imgs, _) in enumerate(train_loader):
        batch_size = real_imgs.size(0)
        real_imgs = real_imgs.to(DEVICE)
        
        # ---------------------- 第一步：训练判别器（D） ----------------------
        # 目标：D能准确区分真实样本（标签1）和生成样本（标签0）
        optimizer_D.zero_grad()  # 清空梯度
        
        # 1.1 训练D识别真实样本
        label_real = torch.ones(batch_size, 1, device=DEVICE) * 0.9  # 标签平滑（0.9而非1，提升稳定性）
        output_real = discriminator(real_imgs)
        loss_D_real = criterion(output_real, label_real)
        
        # 1.2 训练D识别生成样本
        noise = torch.randn(batch_size, LATENT_DIM, device=DEVICE)  # 生成随机噪声
        fake_imgs = generator(noise)  # G生成假样本
        label_fake = torch.zeros(batch_size, 1, device=DEVICE)
        output_fake = discriminator(fake_imgs.detach())  # detach：切断G的梯度传播（只训练D）
        loss_D_fake = criterion(output_fake, label_fake)
        
        # 1.3 总D损失 & 反向传播
        loss_D = loss_D_real + loss_D_fake
        loss_D.backward()
        optimizer_D.step()
        
        # ---------------------- 第二步：训练生成器（G） ----------------------
        # 目标：让D把G生成的假样本判断为真实（标签1）
        optimizer_G.zero_grad()  # 清空梯度
        
        label_fake_gan = torch.ones(batch_size, 1, device=DEVICE)
        output_fake_gan = discriminator(fake_imgs)  # 重新计算D的输出（用更新后的D）
        loss_G = criterion(output_fake_gan, label_fake_gan)
        
        # 反向传播 & 更新G
        loss_G.backward()
        optimizer_G.step()
        
        # ---------------------- 打印训练信息 ----------------------
        if i % 100 == 0:  # 每100个批次打印一次
            print(f"Epoch [{epoch+1}/{EPOCHS}], Batch [{i}/{len(train_loader)}], "
                  f"Loss D: {loss_D.item():.4f}, Loss G: {loss_G.item():.4f}")
    
    # 记录损失
    losses_G.append(loss_G.item())
    losses_D.append(loss_D.item())
    
    # 每轮训练后可视化生成的图像
    plot_generated_images(generator, LATENT_DIM, DEVICE, epoch+1)

# ====================== 8. 绘制损失曲线（教学分析用） ======================
plt.figure(figsize=(10, 5))
plt.plot(losses_G, label="Generator Loss")
plt.plot(losses_D, label="Discriminator Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("GAN Training Loss Curve")
plt.legend()
plt.show()