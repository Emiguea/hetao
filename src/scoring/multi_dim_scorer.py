import numpy as np
import cv2
from typing import Dict, Tuple, Optional, Any, List
from dataclasses import dataclass, field
import warnings

from .base_submodel import (
    BaseSubModel,
    load_config,
    find_config_file,
    DEFAULT_CONFIG
)
from .texture_submodel import TextureSubModel
from .shape_submodel import ShapeSubModel
from .cortex_submodel import CortexSubModel, AgingDetectionResult, AgingType, RiskLevel
from .size_symmetry_submodel import SizeSymmetrySubModel


@dataclass
class DimensionScore:
    dimension: str
    dimension_name: str
    weight: float
    score: float
    detail_info: Dict[str, Any]


@dataclass
class MultiDimScoreResult:
    total_score: float
    grade: str
    dimension_scores: Dict[str, DimensionScore]
    weights: Dict[str, float]
    aging_detection: Optional[AgingDetectionResult] = None
    warnings: List[str] = field(default_factory=list)


class MultiDimScorer:
    """
    多维品相评分管理器
    整合四个维度的独立评分子模型，进行加权融合
    权重配置：纹路(40%) + 形状(30%) + 皮质(20%) + 尺寸对称(10%)
    """

    DEFAULT_WEIGHTS = {
        'texture': 0.40,
        'shape': 0.30,
        'cortex': 0.20,
        'size_symmetry': 0.10
    }

    DEFAULT_GRADES = [
        {'name': '极品', 'min_score': 90},
        {'name': '精品', 'min_score': 80},
        {'name': '上品', 'min_score': 70},
        {'name': '中品', 'min_score': 60},
        {'name': '下品', 'min_score': 0}
    ]

    def __init__(self,
                 config_path: Optional[str] = None,
                 use_default_config: bool = True,
                 verbose: bool = False):
        """
        初始化多维评分管理器

        Args:
            config_path: 配置文件路径（可选，会自动搜索）
            use_default_config: 配置文件不存在时是否使用默认配置
            verbose: 是否输出详细信息

        Raises:
            FileNotFoundError: 当配置文件不存在且不使用默认配置时
        """
        self.config_path = config_path
        self.verbose = verbose

        self.config, self.using_default_config, self.config_used = load_config(
            config_path=config_path,
            use_default_on_missing=use_default_config,
            verbose=verbose
        )

        if self.using_default_config and verbose:
            warnings.warn("MultiDimScorer 使用内置默认配置，建议创建 config/config.yaml 文件进行自定义配置")

        self.weights = self._extract_weights()
        self.grades = self._extract_grades()

        self._init_submodels(use_default_config=use_default_config, verbose=verbose)

    def _extract_weights(self) -> Dict[str, float]:
        """
        从配置中提取权重

        Returns:
            权重组典
        """
        scoring_config = self.config.get('scoring', {})

        if 'weights_multi_dim' in scoring_config:
            return scoring_config['weights_multi_dim'].copy()

        return self.DEFAULT_WEIGHTS.copy()

    def _extract_grades(self) -> List[Dict]:
        """
        从配置中提取等级配置

        Returns:
            等级配置列表
        """
        scoring_config = self.config.get('scoring', {})

        if 'grades' in scoring_config:
            return scoring_config['grades'].copy()

        return self.DEFAULT_GRADES.copy()

    def _init_submodels(self, use_default_config: bool, verbose: bool):
        """
        初始化四个子模型

        Args:
            use_default_config: 配置文件不存在时是否使用默认配置
            verbose: 是否输出详细信息
        """
        self.submodels: Dict[str, BaseSubModel] = {
            'texture': TextureSubModel(
                config_path=self.config_path,
                use_default_config=use_default_config,
                verbose=verbose
            ),
            'shape': ShapeSubModel(
                config_path=self.config_path,
                use_default_config=use_default_config,
                verbose=verbose
            ),
            'cortex': CortexSubModel(
                config_path=self.config_path,
                use_default_config=use_default_config,
                verbose=verbose
            ),
            'size_symmetry': SizeSymmetrySubModel(
                config_path=self.config_path,
                use_default_config=use_default_config,
                verbose=verbose
            )
        }

    def set_weights(self, weights: Dict[str, float]) -> None:
        """
        设置自定义权重

        Args:
            weights: 权重组典，如 {'texture': 0.40, 'shape': 0.30, ...}
        """
        required_keys = {'texture', 'shape', 'cortex', 'size_symmetry'}
        if not required_keys.issubset(weights.keys()):
            raise ValueError(f"权重必须包含所有维度: {required_keys}")

        total = sum(weights.values())
        if not (0.99 <= total <= 1.01):
            raise ValueError(f"权重之和必须接近1.0，当前为: {total}")

        self.weights = weights.copy()

    def set_grades(self, grades: List[Dict]) -> None:
        """
        设置自定义等级配置

        Args:
            grades: 等级配置列表，每个元素包含 'name' 和 'min_score'
        """
        if not grades:
            raise ValueError("等级配置不能为空")

        for grade in grades:
            if 'name' not in grade or 'min_score' not in grade:
                raise ValueError("每个等级配置必须包含 'name' 和 'min_score'")

        self.grades = grades.copy()

    def get_grade(self, score: float) -> str:
        """
        根据评分确定等级

        Args:
            score: 综合评分

        Returns:
            等级名称
        """
        sorted_grades = sorted(self.grades, key=lambda x: x['min_score'], reverse=True)

        for grade_info in sorted_grades:
            if score >= grade_info['min_score']:
                return grade_info['name']

        return sorted_grades[-1]['name']

    def score_image(self,
                    image: np.ndarray,
                    mask: Optional[np.ndarray] = None,
                    deep_features: Optional[np.ndarray] = None) -> MultiDimScoreResult:
        """
        对图像进行多维评分

        Args:
            image: 输入图像（BGR格式）
            mask: 分割掩码（可选）
            deep_features: 深度特征（可选）

        Returns:
            多维评分结果
        """
        dimension_scores: Dict[str, DimensionScore] = {}
        all_features: Dict[str, Dict] = {}
        warnings: List[str] = []
        aging_result: Optional[AgingDetectionResult] = None

        for dim_name, submodel in self.submodels.items():
            features = submodel.extract_features(image, mask, deep_features)
            all_features[dim_name] = features

            score, detail_info = submodel.predict_score(features)

            weight = self.weights.get(dim_name, 0.0)

            dimension_scores[dim_name] = DimensionScore(
                dimension=dim_name,
                dimension_name=detail_info.get('dimension_name', dim_name),
                weight=weight,
                score=score,
                detail_info=detail_info
            )

            if dim_name == 'cortex':
                if 'aging_detection' in detail_info:
                    aging_info = detail_info['aging_detection']
                    if aging_info.get('is_artificial', False):
                        warnings.extend(aging_info.get('warnings', []))
                        aging_result = AgingDetectionResult(
                            is_artificial=aging_info['is_artificial'],
                            aging_type=AgingType(aging_info['aging_type']),
                            risk_level=RiskLevel(aging_info['risk_level']),
                            confidence=aging_info['confidence'],
                            indicators=aging_info.get('indicators', {}),
                            warnings=aging_info.get('warnings', [])
                        )

        total_score = self._calculate_weighted_score(dimension_scores)

        grade = self.get_grade(total_score)

        return MultiDimScoreResult(
            total_score=round(total_score, 2),
            grade=grade,
            dimension_scores=dimension_scores,
            weights=self.weights.copy(),
            aging_detection=aging_result,
            warnings=warnings
        )

    def score_features(self,
                       texture_features: Optional[Dict[str, float]] = None,
                       shape_features: Optional[Dict[str, float]] = None,
                       cortex_features: Optional[Dict[str, float]] = None,
                       size_symmetry_features: Optional[Dict[str, float]] = None) -> MultiDimScoreResult:
        """
        对已提取的特征进行评分

        Args:
            texture_features: 纹路特征
            shape_features: 形状特征
            cortex_features: 皮质特征
            size_symmetry_features: 尺寸对称特征

        Returns:
            多维评分结果
        """
        dimension_scores: Dict[str, DimensionScore] = {}
        warnings: List[str] = []
        aging_result: Optional[AgingDetectionResult] = None

        features_map = {
            'texture': texture_features,
            'shape': shape_features,
            'cortex': cortex_features,
            'size_symmetry': size_symmetry_features
        }

        for dim_name, features in features_map.items():
            if features is None:
                features = {}

            submodel = self.submodels[dim_name]
            score, detail_info = submodel.predict_score(features)

            weight = self.weights.get(dim_name, 0.0)

            dimension_scores[dim_name] = DimensionScore(
                dimension=dim_name,
                dimension_name=detail_info.get('dimension_name', dim_name),
                weight=weight,
                score=score,
                detail_info=detail_info
            )

            if dim_name == 'cortex':
                if 'aging_detection' in detail_info:
                    aging_info = detail_info['aging_detection']
                    if aging_info.get('is_artificial', False):
                        warnings.extend(aging_info.get('warnings', []))
                        aging_result = AgingDetectionResult(
                            is_artificial=aging_info['is_artificial'],
                            aging_type=AgingType(aging_info['aging_type']),
                            risk_level=RiskLevel(aging_info['risk_level']),
                            confidence=aging_info['confidence'],
                            indicators=aging_info.get('indicators', {}),
                            warnings=aging_info.get('warnings', [])
                        )

        total_score = self._calculate_weighted_score(dimension_scores)

        grade = self.get_grade(total_score)

        return MultiDimScoreResult(
            total_score=round(total_score, 2),
            grade=grade,
            dimension_scores=dimension_scores,
            weights=self.weights.copy(),
            aging_detection=aging_result,
            warnings=warnings
        )

    def _calculate_weighted_score(self, dimension_scores: Dict[str, DimensionScore]) -> float:
        """
        计算加权总分

        Args:
            dimension_scores: 各维度评分

        Returns:
            加权总分
        """
        total = 0.0

        for dim_name, dim_score in dimension_scores.items():
            weight = dim_score.weight
            score = dim_score.score
            total += score * weight

        return min(100.0, max(0.0, total))

    def extract_all_features(self,
                             image: np.ndarray,
                             mask: Optional[np.ndarray] = None,
                             deep_features: Optional[np.ndarray] = None) -> Dict[str, Dict[str, float]]:
        """
        提取所有维度的特征

        Args:
            image: 输入图像
            mask: 分割掩码
            deep_features: 深度特征

        Returns:
            各维度特征字典
        """
        all_features = {}

        for dim_name, submodel in self.submodels.items():
            features = submodel.extract_features(image, mask, deep_features)
            all_features[dim_name] = features

        return all_features

    def detect_aging(self,
                     image: Optional[np.ndarray] = None,
                     cortex_features: Optional[Dict[str, float]] = None,
                     mask: Optional[np.ndarray] = None) -> AgingDetectionResult:
        """
        检测人工做旧处理

        Args:
            image: 输入图像（可选）
            cortex_features: 皮质特征（可选）
            mask: 分割掩码（可选）

        Returns:
            做旧检测结果
        """
        cortex_model: CortexSubModel = self.submodels['cortex']

        if cortex_features is None:
            if image is None:
                raise ValueError("必须提供图像或皮质特征")

            cortex_features = cortex_model.extract_features(image, mask)

        return cortex_model.detect_aging(cortex_features)

    def get_result_as_dict(self, result: MultiDimScoreResult) -> Dict[str, Any]:
        """
        将评分结果转换为字典格式

        Args:
            result: 多维评分结果

        Returns:
            字典格式的结果
        """
        dimension_scores_dict = {}
        for dim_name, dim_score in result.dimension_scores.items():
            dimension_scores_dict[dim_name] = {
                'dimension': dim_score.dimension,
                'dimension_name': dim_score.dimension_name,
                'weight': dim_score.weight,
                'score': dim_score.score,
                'detail': dim_score.detail_info
            }

        aging_dict = None
        if result.aging_detection is not None:
            aging_dict = {
                'is_artificial': result.aging_detection.is_artificial,
                'aging_type': result.aging_detection.aging_type.value,
                'risk_level': result.aging_detection.risk_level.value,
                'confidence': round(result.aging_detection.confidence, 2),
                'indicators': result.aging_detection.indicators,
                'warnings': result.aging_detection.warnings
            }

        return {
            'total_score': result.total_score,
            'grade': result.grade,
            'dimension_scores': dimension_scores_dict,
            'weights': result.weights,
            'aging_detection': aging_dict,
            'warnings': result.warnings
        }

    def train_submodel(self,
                       dimension: str,
                       training_data: np.ndarray,
                       labels: np.ndarray) -> Dict[str, Any]:
        """
        训练指定维度的子模型

        Args:
            dimension: 维度名称（texture/shape/cortex/size_symmetry）
            training_data: 训练数据
            labels: 标签数据

        Returns:
            训练结果
        """
        if dimension not in self.submodels:
            raise ValueError(f"未知的维度: {dimension}，可用维度: {list(self.submodels.keys())}")

        submodel = self.submodels[dimension]
        return submodel.train(training_data, labels)

    def save_submodel(self, dimension: str, save_path: str) -> bool:
        """
        保存指定维度的子模型

        Args:
            dimension: 维度名称
            save_path: 保存路径

        Returns:
            是否成功
        """
        if dimension not in self.submodels:
            raise ValueError(f"未知的维度: {dimension}")

        return self.submodels[dimension].save_model(save_path)

    def load_submodel(self, dimension: str, load_path: str) -> bool:
        """
        加载指定维度的子模型

        Args:
            dimension: 维度名称
            load_path: 模型路径

        Returns:
            是否成功
        """
        if dimension not in self.submodels:
            raise ValueError(f"未知的维度: {dimension}")

        return self.submodels[dimension].load_model(load_path)

    def evaluate_submodel(self,
                           dimension: str,
                           test_data: np.ndarray,
                           test_labels: np.ndarray) -> Dict[str, float]:
        """
        评估指定维度的子模型

        Args:
            dimension: 维度名称
            test_data: 测试数据
            test_labels: 测试标签

        Returns:
            评估指标
        """
        if dimension not in self.submodels:
            raise ValueError(f"未知的维度: {dimension}")

        return self.submodels[dimension].evaluate(test_data, test_labels)
