排水管道缺陷语义分割数据集

共4055张图像，均为原图，未经过数据增强

按照我国规程CJJ181-2012标注了7类缺陷

数据集包括图片和相应标注文件，有VOC数据集格式，文件后缀为.xml，可用于大部分模型训练。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6fb9da37ae7f4a708dffc069b854e27e.png)
排水管道缺陷分割数据集![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5ee307ca176244efbc978dc09ca594da.png)


共4055张图像，均为原图，未经过数据增强![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/20d55a64a36d48a794aecbd96daac4d1.png)


按照我国规程CJJ181-2012标注了7类缺陷![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5271c92e343c4db98a018a074461999f.png)


数据集包括图片和相应标注文件，有VOC数据集格式，文件后缀为.xml，可用于大部分模型训练。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/c9fc0d1ad6d24ada9c568602dfbecf4b.png)
完整训练脚本

```bash
from ultralytics import YOLO

# 加载预训练的YOLOv8s-seg模型
model = YOLO('yolov8s-seg.pt')

# 训练模型
results = model.train(
    data='sewer_defect_dataset/data.yaml',
    epochs=100,
    batch=16,
    imgsz=640,
    save_period=-1,  # 不保存中间权重
    project='runs/segment/sewer_defect',
    name='yolov8s_seg_sewer'
)

# 评估模型
metrics = model.val(data='sewer_defect_dataset/data.yaml')
print(metrics)

# 测试模型
test_image_path = 'path/to/test/image.jpg'
img = cv2.imread(test_image_path)

# 进行预测
results = model(img)

# 显示结果
for result in results:
    boxes = result.boxes.cpu().numpy()
    masks = result.masks.cpu().numpy()
    for box, mask in zip(boxes, masks):
        r = box.xyxy[0].astype(int)
        cls = int(box.cls[0])
        conf = box.conf[0]
        label = f'{model.names[cls]} {conf:.2f}'
        
        # 绘制边界框
        cv2.rectangle(img, (r[0], r[1]), (r[2], r[3]), (0, 255, 0), 2)
        cv2.putText(img, label, (r[0], r[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        # 绘制掩码
        mask = mask.data[0]
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]))
        mask = (mask * 255).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, contours, -1, (0, 255, 0), 2)

plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.show()




```
好的，让我们详细介绍如何使用排水管道缺陷分割数据集来训练一个分割模型。这个数据集包含4055张图像，并且标注格式为VOC（Visual Object Classes）格式的XML文件，适用于大多数分割模型训练。

### 数据集介绍

#### 基本信息
- **类别**: 7类缺陷（裂缝、腐蚀、破损、渗漏、变形、淤积、堵塞）
- **格式**: 图片（JPEG/PNG）和标注文件（XML）
- **数量**: 4055 张图片
- **标注格式**: VOC 格式
- **标准**: 按照我国规程CJJ181-2012标注

### 数据集结构

假设数据集的目录结构如下：

```
sewer_defect_dataset/
├── images/
│   ├── img1.jpg
│   ├── img2.jpg
│   └── ...
├── annotations/
│   ├── img1.xml
│   ├── img2.xml
│   └── ...
├── data.yaml
└── README.md
```

### 类别标签文件 (`data.yaml`)



### 步骤概述

1. **安装依赖项**
2. **准备数据集**
3. **将VOC格式转换为YOLO格式**
4. **划分数据集**
5. **编写训练脚本**
6. **运行训练脚本**
7. **评估模型**
8. **推理与测试**

### 详细步骤

#### 1. 安装依赖项

确保你已经安装了必要的Python库：

```bash
pip install ultralytics opencv-python lxml pandas scikit-learn
```

#### 2. 准备数据集

确保你的数据集目录结构如上述所示，并且所有图片和对应的XML标注文件都在正确的文件夹中。

#### 3. 将VOC格式转换为YOLO格式

我们可以使用一个Python脚本来完成这一任务。以下是一个示例脚本：



将上述代码保存为 `convert_voc_to_yolo.py` 并运行：

```bash
python convert_voc_to_yolo.py
```

这将把所有的VOC XML标注文件转换为YOLO TXT格式，并按比例划分为训练集和验证集。

#### 4. 编写训练脚本

由于我们正在处理的是分割任务而不是检测任务，我们需要使用一个适合分割的模型。Ultralytics的YOLOv8也支持分割任务。我们将使用YOLOv8s-seg模型进行训练。

创建一个训练脚本来启动训练过程。



将上述代码保存为 `train_yolov8seg.py`。

#### 5. 运行训练脚本

在终端中运行训练脚本：

```bash
python train_yolov8seg.py
```

#### 6. 评估模型

训练完成后，可以使用验证集评估模型性能。



将上述代码保存为 `evaluate_yolov8seg.py` 并运行：

```bash
python evaluate_yolov8seg.py
```

#### 7. 推理与测试

使用训练好的模型进行推理和测试。



将上述代码保存为 `infer_yolov8seg.py` 并运行：

```bash
python infer_yolov8seg.py
```

#### 8. 可视化训练结果

你可以使用Ultralytics提供的工具来可视化训练过程中的损失曲线、mAP等指标。

```bash
tensorboard --logdir runs/segment/sewer_defect/yolov8s_seg_sewer
```

然后在浏览器中打开 `http://localhost:6006` 查看TensorBoard界面。

### 总结

通过以上步骤，你可以成功地使用排水管道缺陷分割数据集训练一个YOLOv8分割模型。这个模型能够有效地识别并分割排水管道中的各种缺陷。

### 其他注意事项

- **数据增强**: 为了提高模型的泛化能力，可以考虑使用数据增强技术。
- **超参数调优**: 根据实际情况调整训练的超参数，如学习率、批量大小等。
- **硬件加速**: 如果可能，使用GPU加速训练过程，以加快训练速度。

以下是一个完整的训练脚本示例，包含了所有必要的步骤：

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/86f785c4ba354012b0a89517a2f08db9.png)


将上述代码保存为 `train_yolov8seg.py` 并运行即可完成整个训练、评估和测试流程。
