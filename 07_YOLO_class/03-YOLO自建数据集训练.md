# 自建数据集上使用YOLO实现目标检测

一、预训练YOLO模型处理自建数据集的问题：

自己数据集中图像，在微调模型之前的预测结果。

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")  # 加载预训练的 YOLO11n 检测模型
results = model(r"G:\03---教学-课程资料---- 自己上课资料\2026-2027第一学期深度学习\YOLO目标检测\datasets\shape_sort\images\test\part_0055.jpg", save=True)
```

![](03-YOLO自建数据集训练.media/image1.png)

二、自己数据集上训练模型

### 1、数据集构建

方法1：采集图像->标注软件添加标注；

(1) 采集图像（小组讨论确定）：讨论确定检测什么目标，分工从网上爬取或手动下载100张包含自己拟检测目标的照片。确定的检测类别应为YOLO11n.pt目前不能检测到的类别。

(2) 按比例（8:2）划分训练集、测试集。

(3) 安装labelimg

labelimg 不再维护，和高版本 Python 兼容性差：

**新建一个独立的 Python3.8 虚拟环境专门跑 labelimg，不和 yolo 共用**

```bash
conda create -n label python=3.8
conda activate label
pip install labelimg -i https://pypi.tuna.tsinghua.edu.cn/simple
```

![](03-YOLO自建数据集训练.media/image2.png)

后面操作跟02-YOLO更换数据集训练.docx。
