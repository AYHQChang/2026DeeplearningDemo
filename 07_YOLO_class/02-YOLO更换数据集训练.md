# 新数据集上使用YOLO实现目标检测

一、预训练YOLO模型处理自建数据集的问题：

自己数据集中图像，在微调模型之前的预测结果。

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")  # 加载预训练的 YOLO11n 检测模型
results = model(r"G:\03---教学-课程资料---- 自己上课资料\2026-2027第一学期深度学习\YOLO目标检测\datasets\shape_sort\images\test\part_0055.jpg", save=True)
```

![](02-YOLO更换数据集训练.media/image1.jpeg) ![](02-YOLO更换数据集训练.media/image2.jpeg)

（a）新数据集训练前                     （b）训练后

二、新数据集上训练模型（微调模型）

### 1、数据集检查

![](02-YOLO更换数据集训练.media/image3.png)

**Images中存放图像数据**

![](02-YOLO更换数据集训练.media/image4.png)

![](02-YOLO更换数据集训练.media/image5.png) ![](02-YOLO更换数据集训练.media/image6.png)

**Labels文件夹中存放标签数据**

![](02-YOLO更换数据集训练.media/image7.png)

![](02-YOLO更换数据集训练.media/image8.png)

**标签文件名与图像名称对应**

**标签中**part_0000.txt 的内容：

![](02-YOLO更换数据集训练.media/image9.png)

part_0000.txt 的内容：

```text
  2 0.518750 0.593750 0.178125 0.225000
→ 类别 triangle，像素框 [275, 308, 389, 452]
  2 0.719531 0.177344 0.235937 0.201563
→ 类别 triangle，像素框 [385, 49, 536, 178]
```

每个 `.txt` 一行一个目标：`类别id cx cy w h`，**全部归一化到 0~1**。

```text
图片 640×480，目标外接框左上角 (100,80)、右下角 (260,320)，类别 id = 2

cx = ((100+260)/2) / 640 = 0.28125
cy = (( 80+320)/2) / 480 = 0.416667
w  = (260-100)     / 640 = 0.25
h  = (320- 80)     / 480 = 0.5

→  2 0.281250 0.416667 0.250000 0.500000
```

（3）将已有的数据集添加到当前目录下

![](02-YOLO更换数据集训练.media/image10.png)

（4）上传xml_to_yolo.py文件到数据集目录下，将xml转换为,txt格式，代码见附录。

转换以后会生成images、labels等相关文件

### 2、根据自己数据集的路径和类别，创建.yaml文件

该案例创建后如下：

![](02-YOLO更换数据集训练.media/image11.png)

3、编写代码，开始训练。

训练前，先通过nvidia-smi命令查看那一块卡空闲，下列示例代码中指定是第4块显卡上运行代码。

提醒：model.train（）中相关参数，根据自己实际情况进行相应调整。

```python
DATA_YAML="G://03---教学-课程资料---- 自己上课资料/2026-2027第一学期深度学习/YOLO目标检测/datasets/shape_sort/data.yaml"
MODEL_NAME = "yolo11n.pt"        # 想更高精度换 yolo11s.pt
EPOCHS     = 40                  # 500 张以内 40~100
BATCH      = 16
IMGSZ      = 640
RUN_NAME   = "shape_sort_yolo11n"

train_args = dict(
    data      = str(DATA_YAML),
    epochs    = EPOCHS,
    imgsz     = IMGSZ,
    batch     = BATCH,
    device    = "cuda:0",
    workers   = 0,
    optimizer = "auto",
    lr0       = 0.01,
    lrf       = 0.01,
    patience  = 15,
    amp       = True,
    cache     = True,            # 小数据集：内存缓存，训练快很多
    seed      = 0,
    #project   = str(RUNS_DIR),
    name      = RUN_NAME,
    exist_ok  = True,
    plots     = True,
)

model = YOLO(MODEL_NAME)
train_res = model.train(**train_args)

RUN_DIR = Path(model.trainer.save_dir)
BEST_PT = RUN_DIR / "weights" / "best.pt"
print(fr"\n输出目录：{RUN_DIR}")
print(f"最佳权重：{BEST_PT}")
```

4、训练完成后保存的相关数据，不再一一列举，同学们自行查看。

![](02-YOLO更换数据集训练.media/image12.png) ![](02-YOLO更换数据集训练.media/image13.png) ![](02-YOLO更换数据集训练.media/image14.png)

![](02-YOLO更换数据集训练.media/image15.png)

5、保存模型

![](02-YOLO更换数据集训练.media/image16.png)

6、使用保存好的模型部署推理

命令行输入：yolo predict model=/data/yanhuaiping/runs/detect/train15/weights/best.pt source='15.jpg'

![](02-YOLO更换数据集训练.media/image17.png)

![](02-YOLO更换数据集训练.media/image18.png)

程序运行完，若找不到predict6,刷新一下即可。

![](02-YOLO更换数据集训练.media/image19.png)

原图和检测结果图对比

![](02-YOLO更换数据集训练.media/image1.jpeg) ![](02-YOLO更换数据集训练.media/image2.jpeg)

（a）新数据集训练前                     （b）训练后

至此，YOLOv11在自己数据集上进行训练、部署推理的工作已完成。

任务：

1、同学们分组完成上述实验，争取每个人都能完成一遍；

2、更换检测数据集，完成上述任务；

3、实际应用，发现实际生活中哪些场景对应的是目标检测任务，自己从无到有，构建数据集，完成上述任务。

4、设计优化的可视化界面，实现目标检测任务的展示。

