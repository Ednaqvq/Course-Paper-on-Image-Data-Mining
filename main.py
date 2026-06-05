import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
from pathlib import Path
import time
import json
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from config import Config
from data_loader import get_data_loaders
from model import CausalClassifier, CausalRegularizer

class CausalTrainer:
    def __init__(self, config):
        self.config = config
        self.device = config.device
        
        # 数据加载器
        self.train_loader, self.test_loader = get_data_loaders()
        
        # 模型
        self.model = CausalClassifier(config).to(self.device)
        
        # 因果正则化器
        self.causal_regularizer = CausalRegularizer(alpha=config.alpha)
        
        # 损失函数
        self.classification_criterion = nn.CrossEntropyLoss()
        self.propensity_criterion = nn.BCELoss()
        
        # 优化器
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay
        )
        
        # 学习率调度器
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )
        
        # 记录器
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'propensity_loss': [],
            'causal_loss': []
        }
        
    def calculate_metrics(self, outputs, labels):
        """计算准确率、精确率、召回率、F1"""
        _, predicted = torch.max(outputs, 1)
        correct = (predicted == labels).sum().item()
        total = labels.size(0)
        accuracy = correct / total
        
        # 计算精确率、召回率、F1
        if total > 0:
            tp = ((predicted == 1) & (labels == 1)).sum().item()
            fp = ((predicted == 1) & (labels == 0)).sum().item()
            fn = ((predicted == 0) & (labels == 1)).sum().item()
            
            precision = tp / (tp + fp + 1e-8)
            recall = tp / (tp + fn + 1e-8)
            f1 = 2 * precision * recall / (precision + recall + 1e-8)
        else:
            precision = recall = f1 = 0.0
            
        return accuracy, precision, recall, f1
    
    def train_epoch(self, epoch):
        self.model.train()
        total_loss = 0
        total_correct = 0
        total_samples = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        
        for batch_idx, batch in enumerate(pbar):
            # 获取数据
            images = batch['image'].to(self.device)
            labels = batch['label'].to(self.device)
            treatments = batch['treatment'].to(self.device)
            
            # 前向传播
            outputs = self.model(images, treatments, mode='train')
            
            # 计算损失
            # 1. 分类损失
            cls_loss = self.classification_criterion(outputs['logits'], labels)
            
            # 2. 倾向得分损失（预测处理变量）
            propensity_loss = self.propensity_criterion(
                outputs['propensity_scores'],
                treatments
            )
            
            # 3. 因果正则化损失
            causal_loss = self.causal_regularizer(
                outputs['features'],
                treatments,
                outputs['propensity_scores']
            )
            
            # 总损失
            if self.config.use_propensity_weighting:
                # IPW加权
                weights = 1.0 / (outputs['propensity_scores'] * treatments + 
                               (1 - outputs['propensity_scores']) * (1 - treatments) + 1e-8)
                weights = weights / weights.mean()
                weighted_cls_loss = (weights * cls_loss).mean()
                loss = weighted_cls_loss + 0.1 * propensity_loss + causal_loss
            else:
                loss = cls_loss + 0.1 * propensity_loss + causal_loss
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # 统计
            total_loss += loss.item()
            accuracy, _, _, _ = self.calculate_metrics(outputs['logits'], labels)
            total_correct += accuracy * labels.size(0)
            total_samples += labels.size(0)
            
            # 更新进度条
            pbar.set_postfix({
                'loss': loss.item(),
                'acc': accuracy,
                'cls_loss': cls_loss.item(),
                'prop_loss': propensity_loss.item(),
                'causal_loss': causal_loss.item()
            })
            
            # 记录历史
            self.history['propensity_loss'].append(propensity_loss.item())
            self.history['causal_loss'].append(causal_loss.item())
        
        avg_loss = total_loss / len(self.train_loader)
        avg_acc = total_correct / total_samples
        
        return avg_loss, avg_acc
    
    def validate(self):
        self.model.eval()
        total_loss = 0
        total_correct = 0
        total_samples = 0
        
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in self.test_loader:
                images = batch['image'].to(self.device)
                labels = batch['label'].to(self.device)
                
                # 推理模式（使用双分支平均）
                outputs = self.model(images, mode='inference')
                
                # 计算损失
                loss = self.classification_criterion(outputs['logits'], labels)
                total_loss += loss.item()
                
                # 计算指标
                accuracy, _, _, _ = self.calculate_metrics(outputs['logits'], labels)
                total_correct += accuracy * labels.size(0)
                total_samples += labels.size(0)
                
                # 收集预测结果
                _, predicted = torch.max(outputs['logits'], 1)
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(self.test_loader)
        avg_acc = total_correct / total_samples
        
        # 计算详细指标
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        
        from sklearn.metrics import classification_report, confusion_matrix
        report = classification_report(all_labels, all_predictions, 
                                      target_names=['Class 0', 'Class 1'])
        cm = confusion_matrix(all_labels, all_predictions)
        
        return avg_loss, avg_acc, report, cm
    
    def train(self):
        best_val_acc = 0
        patience_counter = 0
        
        print(f"Starting training on {self.device}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.test_loader.dataset)}")
        
        for epoch in range(1, self.config.epochs + 1):
            print(f"\n{'='*50}")
            print(f"Epoch {epoch}/{self.config.epochs}")
            
            # 训练
            train_loss, train_acc = self.train_epoch(epoch)
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            
            # 验证
            val_loss, val_acc, report, cm = self.validate()
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            print(f"\nTrain Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            print(f"\nClassification Report:")
            print(report)
            print(f"\nConfusion Matrix:")
            print(cm)
            
            # 学习率调度
            self.scheduler.step(val_loss)
            
            # 保存最佳模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                self.save_checkpoint(epoch, best=True)
                print(f"New best model saved with accuracy: {val_acc:.4f}")
            else:
                patience_counter += 1
            
            # 定期保存检查点
            if epoch % 10 == 0:
                self.save_checkpoint(epoch)
            
            # Early stopping
            if patience_counter >= self.config.patience:
                print(f"Early stopping triggered after {epoch} epochs")
                break
        
        # 保存最终模型
        self.save_checkpoint(self.config.epochs, final=True)
        
        # 保存训练历史
        self.save_history()
        
        print(f"\nTraining completed. Best validation accuracy: {best_val_acc:.4f}")
        
        return best_val_acc
    
    def save_checkpoint(self, epoch, best=False, final=False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'history': self.history,
            'best_val_acc': max(self.history['val_acc']) if self.history['val_acc'] else 0
        }
        
        if best:
            path = self.config.checkpoint_dir / 'best_model.pth'
        elif final:
            path = self.config.checkpoint_dir / 'final_model.pth'
        else:
            path = self.config.checkpoint_dir / f'checkpoint_epoch_{epoch}.pth'
        
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")
    
    def save_history(self):
        history_path = self.config.log_dir / 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump({k: [float(v) for v in vals] for k, vals in self.history.items()}, f)
        
        # 保存为numpy格式
        np.save(self.config.log_dir / 'history.npy', self.history)
        print(f"Training history saved to {history_path}")
    
    def load_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.history = checkpoint['history']
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")


def main():
    config = Config()
    
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    
    # 创建训练器并开始训练
    trainer = CausalTrainer(config)
    best_acc = trainer.train()
    
    print(f"\n{'='*50}")
    print(f"Training completed. Best accuracy: {best_acc:.4f}")
    
    # 加载最佳模型进行最终测试
    print("\nTesting best model...")
    trainer.load_checkpoint(config.checkpoint_dir / 'best_model.pth')
    val_loss, val_acc, report, cm = trainer.validate()
    
    print(f"\nBest Model Results:")
    print(f"Validation Accuracy: {val_acc:.4f}")
    print(f"Classification Report:\n{report}")
    print(f"Confusion Matrix:\n{cm}")


if __name__ == "__main__":
    main()