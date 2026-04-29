import numpy as np
import cv2
from typing import Dict, Tuple, Optional, Any
from .base_submodel import BaseSubModel


class TextureSubModel(BaseSubModel):
    """
    纹路评分子模型（权重40%）
    评估维度：
    - 纹理丰富度：纹路的清晰度和密度
    - 纹理复杂度：纹路的变化多样性
    - 纹理均匀性：纹路分布是否均匀
    - 纹理深度感：纹路的深浅层次感
    """

    def __init__(self,
                 config_path: Optional[str] = None,
                 use_default_config: bool = True,
                 verbose: bool = False):
        """
        初始化纹路评分子模型

        Args:
            config_path: 配置文件路径（可选，会自动搜索）
            use_default_config: 配置文件不存在时是否使用默认配置
            verbose: 是否输出详细信息
        """
        super().__init__(
            config_path=config_path,
            model_name='texture',
            use_default_config=use_default_config,
            verbose=verbose
        )
        self.weight = self.weights_config.get('texture', 0.40)

    def extract_features(self, image: np.ndarray, mask: Optional[np.ndarray] = None, 
                         deep_features: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        提取纹路相关特征

        Args:
            image: 输入图像（BGR格式）
            mask: 分割掩码（可选）
            deep_features: 深度特征（可选）

        Returns:
            纹路特征字典
        """
        features = {}

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        if mask is not None:
            kernel = np.ones((3, 3), np.uint8)
            mask_eroded = cv2.erode(mask, kernel, iterations=2)
            gray = cv2.bitwise_and(gray, gray, mask=mask_eroded)

        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist = hist.flatten() / (hist.sum() + 1e-10)

        features['texture_mean'] = float(np.mean(gray[gray > 0])) if np.any(gray > 0) else 0.0
        features['texture_std'] = float(np.std(gray[gray > 0])) if np.any(gray > 0) else 0.0

        entropy = -np.sum(hist * np.log2(hist + 1e-10))
        features['texture_entropy'] = float(entropy)

        contrast = np.mean((gray - features['texture_mean']) ** 2)
        features['texture_contrast'] = float(contrast)

        uniformity = np.sum(hist ** 2)
        features['texture_uniformity'] = float(uniformity)

        lbp_features = self._compute_lbp_features(gray)
        features.update(lbp_features)

        glcm_features = self._compute_glcm_features(gray)
        features.update(glcm_features)

        edge_features = self._compute_edge_features(gray)
        features.update(edge_features)

        if deep_features is not None:
            deep_stat = self._compute_deep_texture_features(deep_features)
            features.update(deep_stat)

        return features

    def _compute_lbp_features(self, gray: np.ndarray) -> Dict[str, float]:
        """
        计算LBP（局部二值模式）特征

        Args:
            gray: 灰度图像

        Returns:
            LBP特征字典
        """
        features = {}

        lbp = np.zeros_like(gray)
        radius = 1
        num_points = 8

        for i in range(radius, gray.shape[0] - radius):
            for j in range(radius, gray.shape[1] - radius):
                center = gray[i, j]
                code = 0
                for k in range(num_points):
                    theta = 2 * np.pi * k / num_points
                    x = int(i + radius * np.sin(theta))
                    y = int(j + radius * np.cos(theta))
                    if gray[x, y] >= center:
                        code |= (1 << k)
                lbp[i, j] = code

        hist, _ = np.histogram(lbp.flatten(), bins=256, range=(0, 256))
        hist = hist.astype('float')
        hist /= (hist.sum() + 1e-10)

        features['texture_lbp_energy'] = float(np.sum(hist ** 2))
        features['texture_lbp_entropy'] = float(-np.sum(hist * np.log2(hist + 1e-10)))

        pattern_count = np.sum(hist > 0.001)
        features['texture_lbp_pattern_diversity'] = float(pattern_count / 256)

        return features

    def _compute_glcm_features(self, gray: np.ndarray) -> Dict[str, float]:
        """
        计算灰度共生矩阵（GLCM）特征

        Args:
            gray: 灰度图像

        Returns:
            GLCM特征字典
        """
        features = {}

        gray_quantized = (gray / 16).astype(np.uint8)

        glcm_0 = self._compute_glcm_single(gray_quantized, dx=1, dy=0)
        glcm_90 = self._compute_glcm_single(gray_quantized, dx=0, dy=1)

        glcm_0 = glcm_0 / (glcm_0.sum() + 1e-10)
        glcm_90 = glcm_90 / (glcm_90.sum() + 1e-10)

        glcm = (glcm_0 + glcm_90) / 2

        i, j = np.indices(glcm.shape)
        contrast = np.sum(glcm * (i - j) ** 2)
        homogeneity = np.sum(glcm / (1 + np.abs(i - j)))
        energy = np.sum(glcm ** 2)
        entropy = -np.sum(glcm * np.log2(glcm + 1e-10))

        features['texture_glcm_contrast'] = float(contrast)
        features['texture_glcm_homogeneity'] = float(homogeneity)
        features['texture_glcm_energy'] = float(energy)
        features['texture_glcm_entropy'] = float(entropy)

        return features

    def _compute_glcm_single(self, gray: np.ndarray, dx: int, dy: int) -> np.ndarray:
        """
        计算单一方向的GLCM

        Args:
            gray: 量化后的灰度图像
            dx: x方向偏移
            dy: y方向偏移

        Returns:
            GLCM矩阵
        """
        glcm = np.zeros((16, 16), dtype=np.float32)

        for i in range(gray.shape[0] - abs(dy)):
            for j in range(gray.shape[1] - abs(dx)):
                val1 = gray[i, j]
                val2 = gray[i + dy, j + dx]
                if 0 <= val1 < 16 and 0 <= val2 < 16:
                    glcm[val1, val2] += 1

        return glcm

    def _compute_edge_features(self, gray: np.ndarray) -> Dict[str, float]:
        """
        计算边缘相关特征

        Args:
            gray: 灰度图像

        Returns:
            边缘特征字典
        """
        features = {}

        edges = cv2.Canny(gray, 50, 150)

        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        features['texture_edge_density'] = float(edge_density)

        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)

        features['texture_grad_mean'] = float(np.mean(grad_mag))
        features['texture_grad_std'] = float(np.std(grad_mag))
        features['texture_grad_max'] = float(np.max(grad_mag))

        strong_edges = grad_mag > 50
        features['texture_strong_edge_ratio'] = float(np.sum(strong_edges) / (grad_mag.size + 1e-10))

        return features

    def _compute_deep_texture_features(self, deep_features: np.ndarray) -> Dict[str, float]:
        """
        从深度特征中提取纹理相关统计量

        Args:
            deep_features: 深度特征向量

        Returns:
            深度纹理特征字典
        """
        features = {}

        features['texture_deep_mean'] = float(np.mean(deep_features))
        features['texture_deep_std'] = float(np.std(deep_features))
        features['texture_deep_max'] = float(np.max(deep_features))
        features['texture_deep_min'] = float(np.min(deep_features))

        features['texture_deep_activation_ratio'] = float(np.sum(deep_features > 0.1) / len(deep_features))

        diff = np.diff(deep_features)
        features['texture_deep_variation'] = float(np.mean(np.abs(diff)))

        return features

    def predict_score(self, features: Dict[str, float]) -> Tuple[float, Dict[str, Any]]:
        """
        预测纹路评分

        Args:
            features: 纹路特征字典

        Returns:
            (综合评分 0-100, 详细评分信息)
        """
        detail_scores = {}

        richness_score = self._score_texture_richness(features)
        detail_scores['richness'] = {
            'score': richness_score,
            'weight': 0.30,
            'description': '纹理丰富度 - 纹路清晰度和密度'
        }

        complexity_score = self._score_texture_complexity(features)
        detail_scores['complexity'] = {
            'score': complexity_score,
            'weight': 0.25,
            'description': '纹理复杂度 - 纹路变化多样性'
        }

        uniformity_score = self._score_texture_uniformity(features)
        detail_scores['uniformity'] = {
            'score': uniformity_score,
            'weight': 0.25,
            'description': '纹理均匀性 - 纹路分布均匀度'
        }

        depth_score = self._score_texture_depth(features)
        detail_scores['depth'] = {
            'score': depth_score,
            'weight': 0.20,
            'description': '纹理深度感 - 纹路深浅层次感'
        }

        total_score = (
            richness_score * 0.30 +
            complexity_score * 0.25 +
            uniformity_score * 0.25 +
            depth_score * 0.20
        )

        total_score = min(100.0, max(0.0, total_score))

        detail_info = {
            'dimension': 'texture',
            'dimension_name': '纹路',
            'weight': self.weight,
            'total_score': round(total_score, 2),
            'sub_scores': detail_scores,
            'features_used': list(features.keys())
        }

        return round(total_score, 2), detail_info

    def _score_texture_richness(self, features: Dict[str, float]) -> float:
        """
        计算纹理丰富度评分

        Args:
            features: 特征字典

        Returns:
            评分 0-100
        """
        score = 50.0

        entropy = features.get('texture_entropy', 5.0)
        if entropy >= 7.5:
            entropy_score = 100
        elif entropy >= 6.5:
            entropy_score = 80 + (entropy - 6.5) * 20
        elif entropy >= 5.0:
            entropy_score = 60 + (entropy - 5.0) * 13.33
        else:
            entropy_score = max(0, 60 - (5.0 - entropy) * 10)
        score += entropy_score * 0.35

        lbp_pattern = features.get('texture_lbp_pattern_diversity', 0.3)
        if lbp_pattern >= 0.6:
            lbp_score = 100
        elif lbp_pattern >= 0.4:
            lbp_score = 70 + (lbp_pattern - 0.4) * 150
        elif lbp_pattern >= 0.2:
            lbp_score = 50 + (lbp_pattern - 0.2) * 100
        else:
            lbp_score = max(0, 50 - (0.2 - lbp_pattern) * 100)
        score += lbp_score * 0.35

        edge_density = features.get('texture_edge_density', 0.1)
        if 0.15 <= edge_density <= 0.35:
            edge_score = 100
        elif 0.10 <= edge_density <= 0.40:
            if edge_density < 0.15:
                edge_score = 70 + (edge_density - 0.10) * 600
            else:
                edge_score = 70 + (0.40 - edge_density) * 600
        else:
            edge_score = max(0, 50 - abs(edge_density - 0.25) * 200)
        score += edge_score * 0.30

        return min(100, max(0, score))

    def _score_texture_complexity(self, features: Dict[str, float]) -> float:
        """
        计算纹理复杂度评分

        Args:
            features: 特征字典

        Returns:
            评分 0-100
        """
        score = 50.0

        glcm_contrast = features.get('texture_glcm_contrast', 10.0)
        if 15 <= glcm_contrast <= 40:
            contrast_score = 100
        elif 5 <= glcm_contrast <= 60:
            if glcm_contrast < 15:
                contrast_score = 70 + (glcm_contrast - 5) * 3
            else:
                contrast_score = 70 + (60 - glcm_contrast) * 1.5
        else:
            contrast_score = max(0, 50 - abs(glcm_contrast - 27.5) * 0.5)
        score += contrast_score * 0.35

        glcm_entropy = features.get('texture_glcm_entropy', 3.0)
        if glcm_entropy >= 5.0:
            entropy_score = 100
        elif glcm_entropy >= 3.5:
            entropy_score = 70 + (glcm_entropy - 3.5) * 20
        elif glcm_entropy >= 2.0:
            entropy_score = 50 + (glcm_entropy - 2.0) * 13.33
        else:
            entropy_score = max(0, 50 - (2.0 - glcm_entropy) * 10)
        score += entropy_score * 0.35

        grad_std = features.get('texture_grad_std', 10.0)
        if 15 <= grad_std <= 35:
            grad_score = 100
        elif 10 <= grad_std <= 50:
            if grad_std < 15:
                grad_score = 70 + (grad_std - 10) * 6
            else:
                grad_score = 70 + (50 - grad_std) * 2
        else:
            grad_score = max(0, 50 - abs(grad_std - 25) * 1)
        score += grad_score * 0.30

        return min(100, max(0, score))

    def _score_texture_uniformity(self, features: Dict[str, float]) -> float:
        """
        计算纹理均匀性评分

        Args:
            features: 特征字典

        Returns:
            评分 0-100
        """
        score = 50.0

        uniformity = features.get('texture_uniformity', 0.05)
        if 0.03 <= uniformity <= 0.08:
            uniform_score = 100
        elif 0.015 <= uniformity <= 0.12:
            if uniformity < 0.03:
                uniform_score = 70 + (uniformity - 0.015) * 2000
            else:
                uniform_score = 70 + (0.12 - uniformity) * 1000
        else:
            uniform_score = max(0, 50 - abs(uniformity - 0.055) * 500)
        score += uniform_score * 0.40

        glcm_homogeneity = features.get('texture_glcm_homogeneity', 0.4)
        if 0.5 <= glcm_homogeneity <= 0.8:
            homo_score = 100
        elif 0.3 <= glcm_homogeneity <= 0.9:
            if glcm_homogeneity < 0.5:
                homo_score = 70 + (glcm_homogeneity - 0.3) * 150
            else:
                homo_score = 70 + (0.9 - glcm_homogeneity) * 100
        else:
            homo_score = max(0, 50 - abs(glcm_homogeneity - 0.6) * 100)
        score += homo_score * 0.35

        lbp_energy = features.get('texture_lbp_energy', 0.03)
        if 0.02 <= lbp_energy <= 0.06:
            lbp_score = 100
        elif 0.01 <= lbp_energy <= 0.10:
            if lbp_energy < 0.02:
                lbp_score = 70 + (lbp_energy - 0.01) * 3000
            else:
                lbp_score = 70 + (0.10 - lbp_energy) * 750
        else:
            lbp_score = max(0, 50 - abs(lbp_energy - 0.04) * 500)
        score += lbp_score * 0.25

        return min(100, max(0, score))

    def _score_texture_depth(self, features: Dict[str, float]) -> float:
        """
        计算纹理深度感评分

        Args:
            features: 特征字典

        Returns:
            评分 0-100
        """
        score = 50.0

        contrast = features.get('texture_contrast', 1000.0)
        if 1500 <= contrast <= 3000:
            contrast_score = 100
        elif 800 <= contrast <= 4000:
            if contrast < 1500:
                contrast_score = 70 + (contrast - 800) * 0.043
            else:
                contrast_score = 70 + (4000 - contrast) * 0.02
        else:
            contrast_score = max(0, 50 - abs(contrast - 2250) * 0.01)
        score += contrast_score * 0.35

        strong_edge_ratio = features.get('texture_strong_edge_ratio', 0.05)
        if 0.08 <= strong_edge_ratio <= 0.20:
            edge_score = 100
        elif 0.04 <= strong_edge_ratio <= 0.30:
            if strong_edge_ratio < 0.08:
                edge_score = 70 + (strong_edge_ratio - 0.04) * 750
            else:
                edge_score = 70 + (0.30 - strong_edge_ratio) * 500
        else:
            edge_score = max(0, 50 - abs(strong_edge_ratio - 0.14) * 300)
        score += edge_score * 0.35

        grad_mean = features.get('texture_grad_mean', 20.0)
        if 25 <= grad_mean <= 50:
            grad_score = 100
        elif 15 <= grad_mean <= 70:
            if grad_mean < 25:
                grad_score = 70 + (grad_mean - 15) * 3
            else:
                grad_score = 70 + (70 - grad_mean) * 1.2
        else:
            grad_score = max(0, 50 - abs(grad_mean - 37.5) * 0.5)
        score += grad_score * 0.30

        return min(100, max(0, score))
