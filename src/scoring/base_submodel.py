from abc import ABC, abstractmethod
from typing import Dict, Tuple, Optional, Any
import numpy as np
import yaml
import os
import joblib


class BaseSubModel(ABC):
    """
    品相评分子模型基类
    所有维度评分子模型都必须继承此类并实现抽象方法
    """

    def __init__(self, config_path: str = 'config/config.yaml', model_name: str = 'base'):
        """
        初始化子模型

        Args:
            config_path: 配置文件路径
            model_name: 子模型名称，用于标识和保存加载
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        self.scoring_config = self.config.get('scoring', {})
        self.model_config = self.scoring_config.get('submodels', {}).get(model_name, {})
        
        self.model_name = model_name
        self.model = None
        self.is_trained = False
        
        self.weights_config = self.scoring_config.get('weights_multi_dim', {
            'texture': 0.40,
            'shape': 0.30,
            'cortex': 0.20,
            'size_symmetry': 0.10
        })

    @abstractmethod
    def extract_features(self, image: np.ndarray, mask: Optional[np.ndarray] = None, 
                         deep_features: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        提取该维度特定的特征

        Args:
            image: 输入图像（BGR格式）
            mask: 分割掩码（可选）
            deep_features: 深度特征（可选）

        Returns:
            特征字典 {特征名: 特征值}
        """
        pass

    @abstractmethod
    def predict_score(self, features: Dict[str, float]) -> Tuple[float, Dict[str, Any]]:
        """
        根据特征预测评分

        Args:
            features: 特征字典

        Returns:
            (评分值 0-100, 详细信息字典)
        """
        pass

    def train(self, training_data: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
        """
        训练子模型（如果有模型的话）

        Args:
            training_data: 训练数据数组，形状为 (n_samples, n_features)
            labels: 标签数组，形状为 (n_samples,)

        Returns:
            训练结果信息字典
        """
        return {
            'model_name': self.model_name,
            'samples': len(labels) if labels is not None else 0,
            'status': 'skipped',
            'message': '此子模型使用规则评分，无需训练'
        }

    def save_model(self, save_path: str) -> bool:
        """
        保存模型到文件

        Args:
            save_path: 保存路径

        Returns:
            是否保存成功
        """
        if self.model is None:
            return False
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump(self.model, save_path)
        return True

    def load_model(self, load_path: str) -> bool:
        """
        从文件加载模型

        Args:
            load_path: 模型文件路径

        Returns:
            是否加载成功
        """
        if not os.path.exists(load_path):
            return False
        
        self.model = joblib.load(load_path)
        self.is_trained = True
        return True

    def evaluate(self, test_data: np.ndarray, test_labels: np.ndarray) -> Dict[str, float]:
        """
        评估模型性能

        Args:
            test_data: 测试数据
            test_labels: 测试标签

        Returns:
            评估指标字典
        """
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        
        predictions = []
        for i in range(len(test_data)):
            features = {f'feature_{j}': test_data[i, j] for j in range(test_data.shape[1])}
            score, _ = self.predict_score(features)
            predictions.append(score)
        
        predictions = np.array(predictions)
        
        return {
            'mse': mean_squared_error(test_labels, predictions),
            'rmse': np.sqrt(mean_squared_error(test_labels, predictions)),
            'mae': mean_absolute_error(test_labels, predictions),
            'r2': r2_score(test_labels, predictions)
        }
