import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")  # 无界面后端：只把图保存成文件，不弹窗、无需手动关闭
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image  # 用PIL读取图像，兼容中文路径

# ====================== 1. 超参数设置 ======================
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")  # 注意调整GPU的卡号
BATCH_SIZE = 128  # 批次大小，影响训练稳定性和速度
LATENT_DIM = 100  # 随机噪声的维度
IMG_SIZE = 28  # 图像尺寸（保持原示例的28×28结构）
IMG_CHANNELS = 3  # 图像通道数：彩色RGB=3（生成彩色图像）
EPOCHS = 300  # 训练轮数
LR = 0.0002  # 学习率（GAN对学习率敏感，根据实验效果调整）
BETA1 = 0.5  # Adam优化器的beta1参数（GAN常用0.5）

# 生成图像的保存设置（训练过程中不弹窗显示，全部保存到文件夹，跑完再统一查看）
SAMPLE_INTERVAL = 10  # 每隔10轮保存一次生成图像
SAVE_DIR = "./dcgan_generated"  # 生成图像/曲线图的保存目录
os.makedirs(SAVE_DIR, exist_ok=True)  # 目录不存在则自动创建

# ====================== 2. 数据加载与预处理 ======================
DATA_DIR = "./realimg"  # 自建数据集：realimg 文件夹下直接放图像文件

# 预处理：缩放为28×28 + 转为张量 + 归一化到[-1,1]（配合生成器的Tanh激活）
# 注：保留RGB三通道，不做灰度化，这样生成器学习并生成的是彩色图像
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),  # 统一尺寸，匹配生成器/判别器的28×28结构
    transforms.ToTensor(),  # 输出形状 [3, 28, 28] 的彩色张量
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # 三通道RGB，均值和标准差都设为0.5
])


# 自定义数据集：读取 realimg 文件夹下的图像（替代 datasets.MNIST）
class RealImageDataset(torch.utils.data.Dataset):
    def __init__(self, root, transform=None):
        self.root = root
        self.transform = transform
        # 只保留图像文件，跳过子文件夹和其他文件
        self.img_paths = sorted(
            os.path.join(root, name)
            for name in os.listdir(root)
            if os.path.isfile(os.path.join(root, name))
            and name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
        )
        if len(self.img_paths) == 0:
            raise FileNotFoundError(f"在 {root} 中没有找到图像文件，请检查数据集路径！")
        print(f"共加载 {len(self.img_paths)} 张图像，来自：{root}")

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        # 用PIL打开（可正确处理中文路径），统一转成RGB三通道，保留彩色信息（不转灰度）
        image = Image.open(self.img_paths[idx]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, 0  # 占位标签（GAN训练不需要真实类别标签）


# 加载自建数据集 realimg（替代原MNIST自动下载）
train_dataset = RealImageDataset(root=DATA_DIR, transform=transform)
# 说明：realimg 中图像数量较少，BATCH_SIZE=128 时每轮只有1个批次；
#       若想让每轮有更多更新次数，可调小 BATCH_SIZE 或增大 EPOCHS
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)


# ====================== 3. 定义生成器（G） ======================
# 输入：100维随机噪声 → 输出：28×28×3的彩色图像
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

            # 最后一层：输出3通道（RGB彩色图像），激活函数用Tanh（归一化到[-1,1]）
            nn.ConvTranspose2d(64, IMG_CHANNELS, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Tanh()
        )

    def forward(self, x):
        return self.model(x)


# ====================== 4. 定义判别器（D） ======================
# 输入：28×28×3的彩色图像 → 输出：0~1的概率（1=真实，0=假）
class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            # 卷积层：28×28 → 14×14（输入为3通道彩色图）
            nn.Conv2d(IMG_CHANNELS, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),  # LeakyReLU避免梯度消失

            # 卷积层：14×14 → 7×7
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            # 卷积层：7×7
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


# ====================== 6. 定义生成图像的保存函数（训练中只看日志，不弹窗） ======================
def save_generated_images(generator, latent_dim, device, epoch, save_dir=SAVE_DIR):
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
        # 张量形状[3,28,28] → 转为[28,28,3]才能用matplotlib显示彩色图
        img = fake_imgs[i].permute(1, 2, 0).numpy()
        axes[i].imshow(img)  # 三通道彩色图，无需cmap="gray"
        axes[i].axis("off")
    fig.suptitle(f"Generated Images - Epoch {epoch}", fontsize=16)
    plt.tight_layout()

    # 保存为图片文件（不调用plt.show()，避免弹窗占住程序）
    save_path = os.path.join(save_dir, f"generated_epoch_{epoch:03d}.png")
    fig.savefig(save_path, dpi=100)
    plt.close(fig)  # 关闭图形，释放内存
    print(f"已保存生成图像：{save_path}")

    generator.train()  # 开启训练模式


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
        label_fake = torch.zeros(batch_size, 1, device=DEVICE)  #（batch_size,1）的标签0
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

    # 每轮打印一次本轮的损失，方便观察训练过程
    print(f"===== Epoch [{epoch+1}/{EPOCHS}] 完成, Loss D: {loss_D.item():.4f}, Loss G: {loss_G.item():.4f} =====")

    # 每隔SAMPLE_INTERVAL轮（以及最后一轮）保存一次生成图像，训练中不弹窗
    if (epoch + 1) % SAMPLE_INTERVAL == 0 or (epoch + 1) == EPOCHS:
        save_generated_images(generator, LATENT_DIM, DEVICE, epoch+1)

# ====================== 8. 保存损失曲线（教学分析用，不弹窗） ======================
fig = plt.figure(figsize=(10, 5))
plt.plot(losses_G, label="Generator Loss")
plt.plot(losses_D, label="Discriminator Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("GAN Training Loss Curve")
plt.legend()
plt.tight_layout()
curve_path = os.path.join(SAVE_DIR, "loss_curve.png")
fig.savefig(curve_path, dpi=100)
plt.close(fig)
print(f"损失曲线已保存：{curve_path}")

# 模型保存
torch.save(generator.state_dict(), 'generator_final.pt')
torch.save(discriminator.state_dict(), 'discriminator_final.pt')
print(f"全部完成！生成图像保存在：{SAVE_DIR}，模型已保存为 generator_final.pt / discriminator_final.pt")
