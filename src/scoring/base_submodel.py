from abc import ABC, abstractmethod
from typing import Dict, Tuple, Optional, Any
import numpy as np
import yaml
import os
import joblib
import warnings


DEFAULT_CONFIG = {
    'scoring': {
        'weights': {
            'shape': 0.35,
            'texture': 0.30,
            'symmetry': 0.20,
            'size': 0.15
        },
        'weights_multi_dim': {
            'texture': 0.40,
            'shape': 0.30,
            'cortex': 0.20,
            'size_symmetry': 0.10
        },
        'submodels': {
            'texture': {'name': '纹路评分子模型', 'feature_dim': 256},
            'shape': {'name': '形状评分子模型', 'feature_dim': 64},
            'cortex': {'name': '皮质评分子模型', 'feature_dim': 128},
            'size_symmetry': {'name': '尺寸对称评分子模型', 'feature_dim': 32}
        },
        'aging_detection': {
            'chemical': {
                'color_uniformity_threshold': 0.85,
                'blue_bias_threshold': 0.15,
                'gloss_uniformity_threshold': 0.90
            },
            'dye': {
                'saturation_threshold': 0.85,
                'channel_correlation_threshold': 0.95,
                'gradient_smoothness_threshold': 0.90
            },
            'heat': {
                'dark_spots_threshold': 0.15,
                'color_irregularity_threshold': 0.40
            }
        },
        'grades': [
            {'name': '极品', 'min_score': 90},
            {'name': '精品', 'min_score': 80},
            {'name': '上品', 'min_score': 70},
            {'name': '中品', 'min_score': 60},
            {'name': '下品', 'min_score': 0}
        ]
    },
    'feature_extraction': {
        'model': 'resnet50',
        'pretrained': True,
        'feature_dim': 2048,
        'normalization': {
            'mean': [0.485, 0.456, 0.406],
            'std': [0.229, 0.224, 0.225]
        },
        'device': 'cuda'
    },
    'preprocessing': {
        'target_size': [224, 224],
        'segmentation_threshold': 127,
        'enhancement': {
            'contrast': 1.2,
            'brightness': 0,
            'sharpness': 1.5
        },
        'edge_detection': {
            'lower_threshold': 50,
            'upper_threshold': 150,
            'aperture_size': 3
        }
    },
    'database': {
        'db_path': 'data/walnut.db',
        'feature_table': 'walnut_features',
        'profile_table': 'walnut_profiles'
    },
    'matching': {
        'similarity_threshold': 0.85,
        'top_k': 5,
        'method': 'cosine'
    },
    'paths': {
        'raw_data': 'data/raw',
        'processed_data': 'data/processed',
        'models': 'models'
    }
}


def find_config_file(config_path: Optional[str] = None) -> Tuple[str, bool]:
    """
    查找配置文件

    Args:
        config_path: 传入的配置路径

    Returns:
        (实际配置文件路径, 是否找到有效配置)
    """
    search_paths = []

    if config_path:
        if os.path.isabs(config_path):
            search_paths.append(config_path)
        else:
            search_paths.append(config_path)

            current_dir = os.getcwd()
            search_paths.append(os.path.join(current_dir, config_path))

            script_dir = os.path.dirname(os.path.abspath(__file__))
            search_paths.append(os.path.join(script_dir, '..', '..', config_path))
            search_paths.append(os.path.join(script_dir, '..', config_path))
    else:
        current_dir = os.getcwd()
        search_paths.append(os.path.join(current_dir, 'config', 'config.yaml'))
        search_paths.append(os.path.join(current_dir, 'config.yaml'))

        script_dir = os.path.dirname(os.path.abspath(__file__))
        search_paths.append(os.path.join(script_dir, '..', '..', 'config', 'config.yaml'))
        search_paths.append(os.path.join(script_dir, '..', 'config', 'config.yaml'))

    for path in search_paths:
        abs_path = os.path.abspath(path)
        if os.path.exists(abs_path) and os.path.isfile(abs_path):
            return abs_path, True

    return '', False


def load_config(config_path: Optional[str] = None,
                use_default_on_missing: bool = True,
                verbose: bool = False) -> Tuple[Dict, bool, str]:
    """
    加载配置文件

    Args:
        config_path: 配置文件路径
        use_default_on_missing: 配置文件不存在时是否使用默认配置
        verbose: 是否输出详细信息

    Returns:
        (配置字典, 是否使用了默认配置, 实际使用的配置路径或来源)
    """
    actual_path, found = find_config_file(config_path)

    if found:
        try:
            with open(actual_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)

            if config is None:
                config = {}

            if verbose:
                print(f"已加载配置文件: {actual_path}")

            return config, False, actual_path

        except yaml.YAMLError as e:
            if verbose:
                warnings.warn(f"配置文件格式错误: {actual_path}, 错误: {e}")
        except Exception as e:
            if verbose:
                warnings.warn(f"加载配置文件失败: {actual_path}, 错误: {e}")

    if use_default_on_missing:
        if verbose:
            warnings.warn(
                f"配置文件不存在或加载失败: {config_path if config_path else '默认路径'}, 将使用内置默认配置"
            )
        return DEFAULT_CONFIG.copy(), True, '内置默认配置'

    raise FileNotFoundError(
        f"无法找到配置文件: {config_path if config_path else '默认路径'}\n"
        f"搜索路径: {find_config_file(config_path)[0] if config_path else '多个默认位置'}"
    )


class BaseSubModel(ABC):
    """
    品相评分子模型基类
    所有维度评分子模型都必须继承此类并实现抽象方法
    """

    def __init__(self,
                 config_path: Optional[str] = None,
                 model_name: str = 'base',
                 use_default_config: bool = True,
                 verbose: bool = False):
        """
        初始化子模型

        Args:
            config_path: 配置文件路径（可选，会自动搜索）
            model_name: 子模型名称，用于标识和保存加载
            use_default_config: 配置文件不存在时是否使用默认配置
            verbose: 是否输出详细信息

        Raises:
            FileNotFoundError: 当配置文件不存在且不使用默认配置时
        """
        self.config, self.using_default_config, self.config_used = load_config(
            config_path=config_path,
            use_default_on_missing=use_default_config,
            verbose=verbose
        )

        if self.using_default_config and verbose:
            warnings.warn(f"{model_name} 使用内置默认配置，建议创建 config/config.yaml 文件进行自定义配置")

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
