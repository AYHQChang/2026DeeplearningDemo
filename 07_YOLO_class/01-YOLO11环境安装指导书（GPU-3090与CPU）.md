# YOLO11 环境安装指导书

适用：已安装 Conda、当前环境已装 PyTorch 的实验室机器和服务器

两个方案：① GPU（RTX 3090，24 GB 显存）　② 纯 CPU

## 0　官方网站

- https://docs.ultralytics.com/zh/quickstart

## 1　通用检查（两部分都要先做）

   1.1 **激活已装好 PyTorch 的环境**

终端输入：

```bash
conda activate 你的环境名
```


命令行开头出现 (你的环境名) 才算激活成功。

### 1.2　检查 PyTorch 是否适配本机

在 Python>=3.8 且 PyTorch>=1.8 的环境中安装或更新 ultralytics 包

```bash
conda  list
```

在输出列表中检查Python、pytorch版本

## 2　方案一：GPU 服务器（RTX 3090）

### 2.1　安装 ultralytics

```bash
pip install ultralytics numpy==1.26.4 -i https://pypi.tuna.tsinghua.edu.cn/simple
```

约10分钟

### 2.3　验证安装

```bash
yolo checks
```

能正常输出机器的环境配置即安装成功。

### 2.4　跑一次推理

**1.在服务器上创建YOLO文件夹**

**2.在YOLO文件夹下创建weights文件夹，把老师发的权重文件拉取到服务器上**

**3.把测试图像bus.jpg拉取到YOLO文件夹下**

**4.复制YOLO文件夹的路径，通过cd命令把当前目录切换到YOLO**

```text
在终端输入：cd /data/AItest/**自己用户名**/YOLO
验证，在终端输入：pwd
显示：/data/AItest/DL0250/YOLO，即为成功，其中DL0250为自己的用户名
```

5.**终端输入以下命令进行测试**

```bash
yolo predict model=/data/AItest/DL0250/YOLO/weights/yolo11n.pt source="bus.jpg" save=True
```

### 2.5　跑一次小训练

```bash
yolo detect train model=yolo11n.pt data=coco8.yaml epochs=5 imgsz=640 batch=8 device=0
coco8.yaml 是官方 8 张图的小数据集，首次自动下载；3090 上 5 轮约 1～2 分钟。结果在 runs/detect/train/，weights/best.pt 可直接用于后续推理。
```

![](01-YOLO11环境安装指导书（GPU-3090与CPU）.media/image1.png)

### 2.6　GPU 常见问题

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| coco8.yaml下载超时 | 网络原因 | 使用老师发的数据集 |
| 报 out of memory | batch / imgsz 太大 | 训练时用 batch=4、imgsz=480 |
| 下载 yolo11n.pt 超时 | 网络问题 | 将老师发的权重放到指定位置（weighs文件夹下，如下图所示），再执行命令 |

![](01-YOLO11环境安装指导书（GPU-3090与CPU）.media/image2.png) ![](01-YOLO11环境安装指导书（GPU-3090与CPU）.media/image3.png)

## 3　方案二：纯 CPU 机器（使用实验室电脑）

### 3.1　查看当前安装环境

```bash
conda env list
```

### 3.2　激活安装pytorch的环境

```bash
conda activate torch
```

检查python、torch版本

```text
Conda list
```

查看Python、torch的版本是否满足安装要求：Python>=3.8 且 PyTorch>=1.8。

### 3.2　安装 ultralytics

```bash
pip install -U ultralytics -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 3.3　验证安装

```bash
yolo checks
能显示 Setup complete 即成功。
```

### 3.4　跑一次推理

```bash
yolo predict model=yolo11n.pt source="https://ultralytics.com/images/bus.jpg" save=True
CPU 上单张约 0.1～0.5 秒，结果同样保存在 runs/detect/predict/。
```

### 3.5　课堂演示用的小训练

```bash
yolo detect train model=yolo11n.pt data=coco8.yaml epochs=1 imgsz=320 batch=4 device=cpu workers=0
```

CPU 训练很慢（8 张图 1 轮也要几十秒到数分钟）。课堂只跑 1-2 轮，正式训练在 GPU 机器上做。

## 附录 A　新建 Conda 环境（环境不适配时使用）

以下版本组合已在 RTX 3090 与纯 CPU 机器上验证，**课程内统一使用这一套**，不要各自升级。

### A-0　推荐依赖版本表

| 组件 | GPU 方案（RTX 3090） | CPU 方案 |
| --- | --- | --- |
| Python | 3.11（3.10 亦可） | 3.11（3.10 亦可） |
| PyTorch | 2.6.0+cu124 | 2.6.0+cpu |
| torchvision | 0.21.0+cu124（须与 torch 配对） | 0.21.0+cpu |
| ultralytics | 8.3.x（YOLO11） | 8.3.x（YOLO11） |
| numpy | 1.26.4 | 1.26.4 |
| opencv-python | 4.10.0.84 | 4.10.0.84 |

若 nvidia-smi 的 CUDA Version 低于 12.4（驱动较旧，不要更新服务器的CUDA version），把 **cu124** 换成 **cu121，**并把 torch / torchvision 改为 **2.5.1 / 0.20.1**，其余不变。

### A-1　GPU 环境（RTX 3090）

```bash
conda create -n yolo11 python=3.11 -y
conda activate yolo11
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -c "import torch;print(torch.__version__, torch.cuda.is_available())"
pip install "ultralytics==8.3.*" "numpy==1.26.4" "opencv-python==4.10.0.84" -i https://pypi.tuna.tsinghua.edu.cn/simple
yolo checks
```

安装完第 3 行后，第 4 行必须输出 **True** 才能继续；若为 False，先检查驱动，或改用 cu121 组合（见 A-0 末段说明）。

### A-2　CPU 环境

```bash
conda create -n yolo11-cpu python=3.11 -y
conda activate yolo11-cpu
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
pip install "ultralytics==8.3.*" "numpy==1.26.4" "opencv-python==4.10.0.84" -i https://pypi.tuna.tsinghua.edu.cn/simple
yolo checks
```

### A-3　备份 / 迁移环境（选做）

```bash
conda env export > yolo11_env.yaml
conda env create -f yolo11_env.yaml
```

换机房机器时，可直接用导出的 yaml 重建同一套环境。

## 附录 B　命令速查

| 用途 | 命令 |
| --- | --- |
| 查看所有环境 | conda env list |
| 激活环境 | conda activate 环境名 |
| 查看显卡 / 驱动 | nvidia-smi |
| 检查 torch 是否用得上 GPU | python -c "import torch;print(torch.cuda.is_available())" |
| 安装 ultralytics | pip install -U ultralytics -i https://pypi.tuna.tsinghua.edu.cn/simple |
| 环境自检 | yolo checks |
| 推理（图片 / 视频） | yolo predict model=yolo11n.pt source=路径 |
| 训练 | yolo detect train model=yolo11n.pt data=数据集.yaml epochs=100 imgsz=640 |
| 验证 | yolo detect val model=runs/detect/train/weights/best.pt data=数据集.yaml |

## 环境配置阶段核验-作业

1. yolo checks 结果截图保存到“姓名-学号后3位.docx”文档中。

2. 能跑通 yolo predict 并看到带检测框的结果图，截图截图保存到“姓名-学号后3位.docx”文档中。

3. 能跑通 yolo detect train 并看到Epoch跑出结果，截图截图保存到“姓名-学号后3位.docx”文档中。
