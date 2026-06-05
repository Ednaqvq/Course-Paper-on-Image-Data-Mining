import torch
from pathlib import Path

class Config:
    # 数据路径
    data_dir = Path("./data")
    train_csv = data_dir / "train_labels.csv"
    test_csv = data_dir / "test_labels.csv"
    
    # 数据参数
    image_size = (128, 128, 64)  # (rows, cols, slices) - 根据您的GPU内存调整
    batch_size = 4  # 3D图像batch size要小
    num_workers = 4
    
    # 模型参数
    in_channels = 1  # 单通道医学影像
    base_channels = 32
    num_classes = 2
    dropout_rate = 0.3
    
    # 因果推断参数
    treatment_dim = 1  # 处理变量维度（例如：治疗类型、扫描设备等）
    use_propensity_weighting = True
    alpha = 0.5  # 平衡分类损失和倾向得分损失
    
    # 训练参数
    epochs = 100
    lr = 1e-4
    weight_decay = 1e-5
    patience = 10  # Early stopping耐心值
    
    # 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 保存路径
    checkpoint_dir = Path("./checkpoints")
    log_dir = Path("./logs")
    
    def __init__(self):
        self.checkpoint_dir.mkdir(exist_ok=True)
        self.log_dir.mkdir(exist_ok=True)