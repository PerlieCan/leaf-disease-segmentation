# 叶片病害语义分割

基于 PyTorch 与 segmentation_models_pytorch 的叶片病害区域语义分割项目。采用 U-Net 结构，以 ResNet18 为编码器，对叶片病害区域做二分类分割，使用 IoU / Dice 评估。

## 文件说明
- `train.py`：自定义 Dataset（图像-掩膜配对）、训练、验证、指标计算与预测可视化
- `ShuJuChuLi.py`：将图像与掩膜按 8:2 随机划分为训练集与验证集

## 方法与配置
- 模型：U-Net，编码器 ResNet18（加载 ImageNet 预训练权重）
- 损失函数：BCEWithLogitsLoss
- 优化器：Adam（lr=0.0001，weight_decay=0.0001）
- 学习率调度：CosineAnnealingLR（T_max=10，eta_min=0.00001）
- 防过拟合：L2 权重衰减 + 早停（patience=10）+ 训练集数据增强（随机翻转、旋转）
- 输入分辨率：224×224，BatchSize=16，Epoch=50
- 指标：IoU、Dice
- 环境：Python 3.11.14，PyTorch 2.1.0+cu128，GPU：NVIDIA GeForce RTX 5060 Laptop

## 问题排查
可视化时标注与预测结果均为全黑。检查发现数据集中标注掩码的像素值为 0 和 38（0 代表背景，38 代表病害区域），归一化到 [0,1] 后病害区域变为 0.149。原代码使用 `mask = (mask > 0.5)` 二值化，导致病害区域被误判为背景。将阈值调整为 0.1 后，标注与预测结果正常显示。

## 运行说明
代码中 `D:\pythonstudy\...` 为本地数据路径，运行前请改为自己的数据集目录。数据集与模型权重文件未上传。
