import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import nibabel as nib
from scipy import ndimage
import pandas as pd
from pathlib import Path
import torch.nn.functional as F
from config import Config

class Medical3DDataset(Dataset):
    def __init__(self, csv_path, transform=None, is_train=True):
        """
        Args:
            csv_path: 包含图像路径和标签的CSV文件
            transform: 数据增强
            is_train: 是否为训练集
        """
        self.config = Config()
        self.df = pd.read_csv(csv_path)
        self.transform = transform
        self.is_train = is_train
        
    def __len__(self):
        return len(self.df)
    
    def normalize_volume(self, volume):
        """对3D医学影像进行归一化"""
        # 去除异常值（使用百分位数）
        p_low = np.percentile(volume, 0.5)
        p_high = np.percentile(volume, 99.5)
        volume = np.clip(volume, p_low, p_high)
        
        # Z-score归一化
        mean = np.mean(volume)
        std = np.std(volume)
        if std > 0:
            volume = (volume - mean) / std
        else:
            volume = volume - mean
            
        # 可选：归一化到[0,1]
        # volume = (volume - volume.min()) / (volume.max() - volume.min() + 1e-8)
        
        return volume
    
    def resize_volume(self, volume, target_size):
        """调整3D体积大小"""
        # 计算缩放因子
        depth, height, width = volume.shape
        target_depth, target_height, target_width = target_size
        
        # 计算缩放比例
        depth_factor = target_depth / depth
        height_factor = target_height / height
        width_factor = target_width / width
        
        # 使用插值调整大小
        volume = ndimage.zoom(
            volume,
            (depth_factor, height_factor, width_factor),
            order=1  # 线性插值
        )
        
        return volume
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # 加载nii文件
        img_path = row['image_path']
        nii_img = nib.load(img_path)
        volume = nii_img.get_fdata().astype(np.float32)
        
        # 归一化
        volume = self.normalize_volume(volume)
        
        # Resize到目标尺寸
        volume = self.resize_volume(volume, self.config.image_size)
        
        # 添加通道维度 (1, D, H, W)
        volume = np.expand_dims(volume, axis=0)
        
        # 转换为tensor
        volume = torch.FloatTensor(volume)
        
        # 标签
        label = torch.tensor(row['label'], dtype=torch.long)
        
        # 处理变量（treatment variable）- 因果推断的关键
        # 这里假设CSV中有'treatment'列，可以是扫描设备类型、造影剂使用等
        treatment = torch.tensor(row.get('treatment', 0), dtype=torch.float32).view(-1)
        
        # 可选：协变量（confounders）
        # 例如：年龄、性别、扫描参数等
        covariates = torch.tensor(
            row.get('covariates', [0.0]), 
            dtype=torch.float32
        )
        
        # 数据增强（仅训练时）
        if self.transform and self.is_train:
            volume = self.transform(volume)
        
        return {
            'image': volume,
            'label': label,
            'treatment': treatment,
            'covariates': covariates,
            'image_path': img_path
        }


def get_data_loaders():
    config = Config()
    
    # 创建数据集
    train_dataset = Medical3DDataset(config.train_csv, is_train=True)
    test_dataset = Medical3DDataset(config.test_csv, is_train=False)
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True
    )
    
    return train_loader, test_loader


if __name__ == "__main__":
    # 测试数据加载器
    train_loader, test_loader = get_data_loaders()
    batch = next(iter(train_loader))
    print(f"Batch image shape: {batch['image'].shape}")
    print(f"Batch label shape: {batch['label'].shape}")
    print(f"Batch treatment shape: {batch['treatment'].shape}")