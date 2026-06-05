import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm
import numpy as np
from config import Config

class ResidualBlock3D(nn.Module):
    """3D残差块"""
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, 
                         stride=stride, bias=False),
                nn.BatchNorm3d(out_channels)
            )
            
    def forward(self, x):
        residual = self.shortcut(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return F.relu(out)


class CausalFeatureExtractor(nn.Module):
    """因果感知特征提取器"""
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # 3D卷积编码器
        self.encoder = nn.Sequential(
            # 输入: (1, D, H, W)
            nn.Conv3d(config.in_channels, config.base_channels, 
                     kernel_size=7, stride=2, padding=3),
            nn.BatchNorm3d(config.base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=3, stride=2, padding=1),
            
            # 残差块
            ResidualBlock3D(config.base_channels, config.base_channels*2, stride=2),
            ResidualBlock3D(config.base_channels*2, config.base_channels*2),
            
            ResidualBlock3D(config.base_channels*2, config.base_channels*4, stride=2),
            ResidualBlock3D(config.base_channels*4, config.base_channels*4),
            
            ResidualBlock3D(config.base_channels*4, config.base_channels*8, stride=2),
            ResidualBlock3D(config.base_channels*8, config.base_channels*8),
        )
        
        # 全局平均池化
        self.global_pool = nn.AdaptiveAvgPool3d(1)
        
        # 特征维度
        self.feature_dim = config.base_channels * 8
        
    def forward(self, x):
        features = self.encoder(x)
        pooled = self.global_pool(features)
        return pooled.view(pooled.size(0), -1), features


class PropensityNet(nn.Module):
    """倾向得分网络（用于因果推断）"""
    def __init__(self, feature_dim, treatment_dim, hidden_dim=128):
        super().__init__()
        
        # 使用协变量预测处理变量的倾向得分
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim//2),
            nn.BatchNorm1d(hidden_dim//2),
            nn.ReLU(),
            nn.Linear(hidden_dim//2, treatment_dim),
            nn.Sigmoid()  # 输出倾向得分
        )
        
    def forward(self, features):
        return self.net(features)


class CausalClassifier(nn.Module):
    """因果感知分类器（基于TARNet架构）"""
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # 共享特征提取器
        self.feature_extractor = CausalFeatureExtractor(config)
        
        # 倾向得分网络
        self.propensity_net = PropensityNet(
            self.feature_extractor.feature_dim,
            config.treatment_dim
        )
        
        # 处理特定分支
        self.treatment_branches = nn.ModuleDict({
            '0': self._create_branch(),  # control group
            '1': self._create_branch()   # treatment group
        })
        
        # 共享输出层
        self.fc = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(128, config.num_classes)
        )
        
    def _create_branch(self):
        return nn.Sequential(
            nn.Linear(self.feature_extractor.feature_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(self.config.dropout_rate)
        )
    
    def forward(self, x, treatment=None, covariates=None, mode='train'):
        """
        Args:
            x: 输入图像
            treatment: 处理变量
            covariates: 协变量
            mode: 'train' 或 'inference'
        """
        # 提取特征
        features, spatial_features = self.feature_extractor(x)
        
        if mode == 'train':
            # 训练时：计算倾向得分
            propensity_scores = self.propensity_net(features)
            
            # 根据处理变量选择分支
            outputs = []
            for i in range(x.size(0)):
                t = int(treatment[i].item()) if treatment is not None else 0
                branch = self.treatment_branches[str(t)]
                branch_features = branch(features[i].unsqueeze(0))
                output = self.fc(branch_features)
                outputs.append(output)
            
            logits = torch.cat(outputs, dim=0)
            
            return {
                'logits': logits,
                'features': features,
                'propensity_scores': propensity_scores,
                'spatial_features': spatial_features
            }
        
        else:
            # 推理时：使用两个分支的加权平均
            # 这有助于减少选择偏差
            all_outputs = []
            for t in [0, 1]:
                branch = self.treatment_branches[str(t)]
                branch_features = branch(features)
                output = self.fc(branch_features)
                all_outputs.append(output.unsqueeze(1))
            
            # 堆叠并平均
            all_outputs = torch.cat(all_outputs, dim=1)
            logits = all_outputs.mean(dim=1)
            
            return {
                'logits': logits,
                'features': features
            }


class CausalRegularizer(nn.Module):
    """因果正则化器"""
    def __init__(self, alpha=0.1):
        super().__init__()
        self.alpha = alpha
        
    def forward(self, features, treatment, propensity_scores):
        """
        计算IPW（逆概率加权）损失
        """
        # 平衡特征分布
        treatment = treatment.view(-1, 1)
        
        # IPW权重
        weights = 1.0 / (propensity_scores * treatment + 
                        (1 - propensity_scores) * (1 - treatment) + 1e-8)
        
        # 标准化权重
        weights = weights / weights.mean()
        
        # 计算加权特征差异
        treated_features = features[treatment.squeeze() == 1]
        control_features = features[treatment.squeeze() == 0]
        
        if len(treated_features) > 0 and len(control_features) > 0:
            # 计算特征分布差异
            mean_diff = torch.abs(treated_features.mean(0) - control_features.mean(0))
            cov_treated = torch.cov(treated_features.T)
            cov_control = torch.cov(control_features.T)
            cov_diff = torch.norm(cov_treated - cov_control, p='fro')
            
            return self.alpha * (mean_diff.mean() + 0.1 * cov_diff)
        
        return torch.tensor(0.0, device=features.device)


if __name__ == "__main__":
    config = Config()
    model = CausalClassifier(config).to(config.device)
    
    # 测试模型
    test_input = torch.randn(2, 1, *config.image_size)
    test_treatment = torch.tensor([[0], [1]], dtype=torch.float32)
    
    output = model(test_input, test_treatment, mode='train')
    print(f"Output logits shape: {output['logits'].shape}")
    print(f"Propensity scores shape: {output['propensity_scores'].shape}")