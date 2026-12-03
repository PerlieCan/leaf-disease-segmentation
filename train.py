#训练
#导包

import os
import random

import matplotlib.pyplot as plt
import torch
import numpy as np
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
from torchvision import models
import segmentation_models_pytorch as smp
from PIL import Image
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

class SegmentationDataset(Dataset):
    def __init__(self, root, image_transform=None, mask_transform=None, is_train=True):
        """

        :param root:
        数据集根目录"images"和"masks"在该目录下
        :param image_transform:图像预处理
        :param mask_transform: 掩码预处理

        """
        self.root = root
        self.image_transform = image_transform
        self.mask_transform = mask_transform
        self.is_train = is_train
        self.image_dir = os.path.join(root, "images")
        self.mask_dir = os.path.join(root, "masks")

        if not os.path.exists(self.image_dir):
            raise ValueError(f"图像目录不存在：{self.image_dir}")
        if not os.path.exists(self.mask_dir):
            raise ValueError(f"掩码目录不存在：{self.mask_dir}")

        self.images = sorted(os.listdir(self.image_dir))

    def __len__(self):
        """
        :return:返回样本数量
        """
        return len(self.images)
    def __getitem__(self, index):
        """

        :param index: 样本索引
        :return: 处理后的图像及其掩码
        """
        image_path = os.path.join(self.image_dir, self.images[index])
        mask_name = self.images[index].replace(".jpg",".png")
        mask_path = os.path.join(self.mask_dir, mask_name)
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        if self.image_transform:
            image = self.image_transform(image)
        if self.mask_transform:
            mask = self.mask_transform(mask)

        if self.is_train:
            if random.random() < 0.5:
                image = image.flip(dims = (2,))
                mask = mask.flip(dims = (2,))
            if random.random() < 0.5:
                image = transforms.functional.rotate(image, angle=15)
                mask = transforms.functional.rotate(mask, angle=15)

        mask = (mask > 0.1).float()
        return image, mask

train_root = r"D:\pythonstudy\数据集\datasets2\train"
val_root = r"D:\pythonstudy\数据集\datasets2\val"

#训练集数据预处理
train_image_transform = transforms.Compose([
    transforms.Resize((224,224)),#统一尺寸
    transforms.ToTensor(),#转为张量1
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

train_mask_transform = transforms.Compose([
    transforms.Resize((224,224)),#统一尺寸
    transforms.ToTensor()#转为张量
])


#测试及数据预处理
val_image_transform= transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_mask_transform= transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

#加载数据集
train_dataset =SegmentationDataset(
    train_root,
    image_transform = train_image_transform,
    mask_transform  = train_mask_transform,
    is_train = True
)
val_dataset = SegmentationDataset(
    val_root,
    image_transform = val_image_transform,
    mask_transform = val_mask_transform,
    is_train = False
)
train_dataloader = DataLoader(train_dataset,batch_size = 16,shuffle = True)
val_dataloader = DataLoader(val_dataset,batch_size = 16)

#模型
model = smp.Unet(
    encoder_name = "resnet18",
    encoder_weights = None,
    in_channels = 3,
    classes = 1,
    activation=None
)
encoder = model.encoder
pretrained_weights = torch.load(r"D:\pythonstudy\Task_2\resnet18-5c106cde.pth",weights_only= False)
model_dict = model.encoder.state_dict()
pretrained_dict = {k: v for k, v in pretrained_weights.items() if k in model_dict}
# 更新模型字典
model_dict.update(pretrained_dict)
model.encoder.load_state_dict(model_dict)

##训练配置

#设备配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

#损失函数和优化器
criterion = torch.nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(),lr = 0.0001,weight_decay=0.0001)
scheduler = CosineAnnealingLR(optimizer, T_max=10, eta_min=0.00001)

##训练
train_loss_list = []
val_loss_list = []
train_iou_list = []
val_iou_list = []
train_dice_list = []
val_dice_list = []

epochs = 50
patience = 10
counter = 0
# 训练
best_val_loss = float("inf")
for epoch in range(epochs):
    model.train()
    total_loss = 0
    total_iou = 0
    total_dice = 0

    for images, masks in train_dataloader:
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        pred = model(images)
        loss = criterion(pred, masks)
        loss.backward()
        optimizer.step()

        pred_bin = (torch.sigmoid(pred) > 0.5).float()#预测结果二值化
        pred_np = pred_bin.cpu().numpy().astype(bool)
        target_np = masks.cpu().numpy().astype(bool)
        intersection = np.logical_and(pred_np, target_np).sum()#计算交集
        union = np.logical_or(pred_np, target_np).sum()#计算并集
        target_sum = target_np.sum()
        pred_sum = pred_np.sum()
        if union == 0:
            iou = 1.0 if target_sum == 0 else 0.0
        else:
            iou = intersection / union
        if (target_sum + pred_sum) == 0:
            dice = 1.0
        else:
            dice = (2 * intersection) / (target_sum + pred_sum)
        total_loss += loss.item() * images.size(0)
        total_iou += iou * images.size(0)
        total_dice += dice * images.size(0)

    train_loss = total_loss / len(train_dataloader.dataset)
    train_iou = total_iou / len(train_dataloader.dataset)
    train_dice = total_dice / len(train_dataloader.dataset)



    #验证
    model.eval()
    val_loss = 0
    val_iou = 0
    val_dice = 0
    with torch.no_grad():
        for images, masks in val_dataloader:
            images = images.to(device)
            masks = masks.to(device)
            pred = model(images)
            loss = criterion(pred, masks)

            # 同样直接在这里算指标
            pred_bin = (torch.sigmoid(pred) > 0.5).float()
            pred_np = pred_bin.cpu().numpy().astype(bool)
            target_np = masks.cpu().numpy().astype(bool)
            intersection = np.logical_and(pred_np, target_np).sum()
            union = np.logical_or(pred_np, target_np).sum()
            target_sum = target_np.sum()
            pred_sum = pred_np.sum()
            if union == 0:
                iou = 1.0 if target_sum == 0 else 0.0
            else:
                iou = intersection / union
            if (target_sum + pred_sum) == 0:
                dice = 1.0
            else:
                dice = (2 * intersection) / (target_sum + pred_sum)
            val_loss += loss.item() * images.size(0)
            val_iou += iou * images.size(0)
            val_dice += dice * images.size(0)
    val_loss = val_loss / len(val_dataloader.dataset)
    val_iou = val_iou / len(val_dataloader.dataset)
    val_dice = val_dice / len(val_dataloader.dataset)

    # 更新学习率
    scheduler.step()
    # 保存指标到列表
    train_loss_list.append(train_loss)
    val_loss_list.append(val_loss)
    train_iou_list.append(train_iou)
    val_iou_list.append(val_iou)
    train_dice_list.append(train_dice)
    val_dice_list.append(val_dice)

    print(f"Epoch:{epoch + 1}/{epochs}")
    print(f"Train Loss:{train_loss:.4f}, IoU:{train_iou:.4f}, Dice:{train_dice:.4f}\n")
    print(f"Val   Loss:{val_loss:.4f}, IoU:{val_iou:.4f}, Dice:{val_dice:.4f}\n")

    if val_loss <= best_val_loss:
        best_val_loss = val_loss
        counter = 0
        torch.save(model.state_dict(), "best_model.pth")
    else:
        counter += 1
        if counter >= patience:
            print("Early stopping")
            break
##曲线
# Loss曲线
epochs_range = range(1,len(train_loss_list)+1)
plt.figure(figsize=(18,5))
plt.subplot(1, 3, 1)
plt.plot(train_loss_list,label="Train Loss")
plt.plot(val_loss_list,label="Val Loss")
plt.title("Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
# mIoU曲线
plt.subplot(1, 3, 2)
plt.plot(epochs_range, train_iou_list, 'b-', label='Train mIoU')
plt.plot(epochs_range, val_iou_list, 'r-', label='Val mIoU')
plt.title('mIoU')
plt.xlabel('Epoch')
plt.ylabel('mIoU')
plt.legend()
# Dice曲线
plt.subplot(1, 3, 3)
plt.plot(epochs_range, train_dice_list, 'b-', label='Train Dice')
plt.plot(epochs_range, val_dice_list, 'r-', label='Val Dice')
plt.title('Dice')
plt.xlabel('Epoch')
plt.ylabel('Dice')
plt.legend()
plt.tight_layout()
plt.savefig('metrics_curve.png')
plt.show()

#预测阶段
# 预测阶段
with torch.no_grad():
    batch = next(iter(val_dataloader))
    images, masks = batch
    indices = random.sample(range(images.size(0)), 4)
    for i in indices:
        img = images[i].cpu().numpy().transpose(1, 2, 0)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = std * img + mean
        img = np.clip(img, 0, 1)

        mask = masks[i].squeeze().cpu().numpy()
        pred = model(images[i:i+1].to(device))
        pred = torch.sigmoid(pred).squeeze().cpu().numpy()  # 先不取 0.5，看概率图

        plt.figure(figsize=(15,6))
        plt.subplot(131)
        plt.imshow(img)
        plt.title('Input')
        plt.axis('off')

        plt.subplot(132)
        plt.imshow(mask, cmap='gray', vmin=0, vmax=1)  # 强制显示范围
        plt.title('Mask')
        plt.axis('off')

        plt.subplot(133)
        plt.imshow(pred, cmap='gray', vmin=0, vmax=1)  # 强制显示范围
        plt.title('Pred')
        plt.axis('off')

        plt.tight_layout()
        plt.show()


torch.save(model.state_dict(), "final_model.pth")
print("模型已保存")
