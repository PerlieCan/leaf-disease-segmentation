import os
import shutil
import random

# 数据集的根目录
root_dir = r"D:\pythonstudy\数据集\datasets2"
#原图和增强图的存放目录
source_folder = ["data","aug_data"]
# 对每个类别随机打乱并按照8:2划分
for folder in source_folder:
    # 原始图片所在的文件夹
    original_images_path = os.path.join(root_dir, folder,folder,"images")
    original_masks_path = os.path.join(root_dir, folder,folder,"masks")
    # 目标文件夹
    train_images_path = os.path.join(root_dir, "train","images")
    train_masks_path = os.path.join(root_dir, "train","masks")
    val_images_path = os.path.join(root_dir, "val","images")
    val_masks_path = os.path.join(root_dir, "val","masks")
    os.makedirs(train_images_path, exist_ok=True)
    os.makedirs(train_masks_path, exist_ok=True)
    os.makedirs(val_images_path , exist_ok=True)
    os.makedirs(val_masks_path, exist_ok=True)
    # 提取文件夹里所有jpg和png 图片
    imgs = [f for f in os.listdir(original_images_path) if f.lower().endswith(('.jpg','.png'))]
    if len(imgs) == 0:
        print('文件夹里没有找到jpg或png文件')
        continue
    # 按照比例随机划分
    random.shuffle(imgs)
    split_idx = int(len(imgs) * 0.8)
    train_imgs = imgs[:split_idx]
    val_imgs = imgs[split_idx:]
    # 复制文件
    for img in train_imgs:
        shutil.copy2(os.path.join(original_images_path, img), train_images_path)
        mask_name = os.path.splitext(img)[0] + ".png"
        shutil.copy2(os.path.join(original_masks_path, mask_name), train_masks_path)
    for img in val_imgs:
        shutil.copy2(os.path.join(original_images_path, img), val_images_path)
        mask_name = os.path.splitext(img)[0] + ".png"
        shutil.copy2(os.path.join(original_masks_path, mask_name), val_masks_path)

    print(f"{folder} 划分完成：训练集有{len(train_imgs)}张，验证集有{len(val_imgs)}张")