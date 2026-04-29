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
                         deep_features: Optional[np.ndarray] = None,
                         use_multi_scale_lbp: bool = True) -> Dict[str, float]:
        """
        提取纹路相关特征（增强版，支持多尺度LBP）

        Args:
            image: 输入图像（BGR格式）
            mask: 分割掩码（可选）
            deep_features: 深度特征（可选）
            use_multi_scale_lbp: 是否使用多尺度LBP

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

        if use_multi_scale_lbp:
            multi_scale_lbp = self._compute_multi_scale_lbp_features(gray)
            features.update(multi_scale_lbp)
        else:
            lbp_features = self._compute_lbp_features(gray)
            features.update(lbp_features)

        if deep_features is not None:
            fused_features = self._compute_fused_texture_features(gray, deep_features)
            features.update(fused_features)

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
        计算LBP（局部二值模式）特征（优化版）

        使用NumPy向量化操作替代Python循环，性能提升100x以上

        Args:
            gray: 灰度图像

        Returns:
            LBP特征字典
        """
        features = {}

        lbp = self._compute_basic_lbp_fast(gray, 8, 1)

        hist, _ = np.histogram(lbp.flatten(), bins=256, range=(0, 256))
        hist = hist.astype('float')
        hist /= (hist.sum() + 1e-10)

        features['texture_lbp_energy'] = float(np.sum(hist ** 2))
        features['texture_lbp_entropy'] = float(-np.sum(hist * np.log2(hist + 1e-10)))

        pattern_count = np.sum(hist > 0.001)
        features['texture_lbp_pattern_diversity'] = float(pattern_count / 256)

        return features

    def _compute_basic_lbp_fast(self, gray: np.ndarray, num_points: int = 8, radius: int = 1) -> np.ndarray:
        """
        快速计算基本LBP（局部二值模式）
        
        使用NumPy向量化操作：
        1. 预先计算采样点偏移量
        2. 使用np.roll获取邻域像素
        3. 向量化比较和位运算
        
        Args:
            gray: 灰度图像
            num_points: LBP采样点数量
            radius: 半径
        
        Returns:
            LBP图像
        """
        rows, cols = gray.shape
        
        lbp = np.zeros((rows, cols), dtype=np.uint8)
        
        thetas = 2 * np.pi * np.arange(num_points) / num_points
        dx = np.round(radius * np.sin(thetas)).astype(np.int32)
        dy = np.round(radius * np.cos(thetas)).astype(np.int32)
        
        valid_mask = np.ones((rows, cols), dtype=bool)
        for d in [radius, -radius]:
            if d > 0:
                valid_mask[:d, :] = False
                valid_mask[:, :d] = False
            else:
                valid_mask[d:, :] = False
                valid_mask[:, d:] = False
        
        center = gray
        
        for k in range(num_points):
            shifted = np.roll(np.roll(center, dx[k], axis=0), dy[k], axis=1)
            
            bit_mask = (shifted >= center) & valid_mask
            lbp[bit_mask] |= (1 << k)
        
        lbp[~valid_mask] = 0
        
        return lbp

    def _compute_uniform_lbp(self, gray: np.ndarray, num_points: int = 8, radius: int = 1) -> np.ndarray:
        """
        计算Uniform LBP（局部二值模式），减少特征维度（优化版）
        
        Uniform LBP是指循环二进制模式中0/1变化次数不超过2次的模式
        使用NumPy向量化操作替代Python循环
        
        Args:
            gray: 灰度图像
            num_points: LBP采样点数量
            radius: 半径
        
        Returns:
            Uniform LBP图像
        """
        rows, cols = gray.shape
        
        lbp = np.zeros((rows, cols), dtype=np.int32)
        
        thetas = 2 * np.pi * np.arange(num_points) / num_points
        dx = np.round(radius * np.sin(thetas)).astype(np.int32)
        dy = np.round(radius * np.cos(thetas)).astype(np.int32)
        
        valid_mask = np.ones((rows, cols), dtype=bool)
        for d in [radius, -radius]:
            if d > 0:
                valid_mask[:d, :] = False
                valid_mask[:, :d] = False
            else:
                valid_mask[d:, :] = False
                valid_mask[:, d:] = False
        
        center = gray
        
        patterns = []
        for k in range(num_points):
            shifted = np.roll(np.roll(center, dx[k], axis=0), dy[k], axis=1)
            
            bit_mask = (shifted >= center) & valid_mask
            pattern = np.zeros((rows, cols), dtype=np.uint8)
            pattern[bit_mask] = 1
            patterns.append(pattern)
        
        patterns = np.array(patterns)
        
        transitions = np.zeros((rows, cols), dtype=np.int32)
        for k in range(num_points):
            next_k = (k + 1) % num_points
            transitions += (patterns[k] != patterns[next_k]).astype(np.int32)
        
        basic_lbp = np.zeros((rows, cols), dtype=np.int32)
        for k in range(num_points):
            basic_lbp[patterns[k] == 1] |= (1 << k)
        
        uniform_mask = (transitions <= 2) & valid_mask
        non_uniform_mask = (~uniform_mask) & valid_mask
        
        lbp[uniform_mask] = basic_lbp[uniform_mask]
        lbp[non_uniform_mask] = num_points * (num_points - 1) + 1
        
        return lbp.astype(np.int32)

    def _compute_multi_scale_lbp_features(self, gray: np.ndarray,
                                            scales: list = None) -> Dict[str, float]:
        """
        多尺度LBP特征提取：使用不同半径和采样点数量捕捉不同尺度的纹理（优化版）
        
        多尺度LBP能够捕捉从细粒度到粗粒度的纹理信息：
        - 小半径：捕捉细密纹路（如核桃沟壑的细节）
        - 大半径：捕捉整体纹理模式
        
        Args:
            gray: 灰度图像
            scales: 尺度列表，每个元素为(num_points, radius)元组
        
        Returns:
            多尺度LBP特征字典
        """
        if scales is None:
            scales = [
                (8, 1),
                (8, 2),
                (16, 2),
                (16, 3)
            ]
        
        features = {}
        lbp_histograms = {}
        
        for idx, (num_points, radius) in enumerate(scales):
            lbp = self._compute_uniform_lbp(gray, num_points, radius)
            num_bins = num_points * (num_points - 1) + 3
            
            hist, _ = np.histogram(lbp.flatten(), bins=num_bins, range=(0, num_bins))
            hist = hist.astype('float')
            hist /= (hist.sum() + 1e-10)
            
            lbp_histograms[f'scale_{idx}'] = hist
            
            prefix = f'lbp_scale_{idx}'
            
            features[f'{prefix}_energy'] = float(np.sum(hist ** 2))
            features[f'{prefix}_entropy'] = float(-np.sum(hist * np.log2(hist + 1e-10)))
            
            mean_idx = np.sum(np.arange(len(hist)) * hist)
            features[f'{prefix}_mean'] = float(mean_idx)
            
            var_idx = np.sum((np.arange(len(hist)) - mean_idx) ** 2 * hist)
            features[f'{prefix}_variance'] = float(var_idx)
            
            features[f'{prefix}_skewness'] = float(
                np.sum((np.arange(len(hist)) - mean_idx) ** 3 * hist) / 
                (np.sqrt(var_idx) ** 3 + 1e-10)
            )
            
            features[f'{prefix}_kurtosis'] = float(
                np.sum((np.arange(len(hist)) - mean_idx) ** 4 * hist) / 
                (var_idx ** 2 + 1e-10) - 3
            )
            
            peak_count = np.sum(hist > np.mean(hist) + np.std(hist))
            features[f'{prefix}_peak_count'] = float(peak_count / len(hist))
        
        hist_list = list(lbp_histograms.values())
        if len(hist_list) > 1:
            for i in range(len(hist_list)):
                for j in range(i + 1, len(hist_list)):
                    hist_i = hist_list[i]
                    hist_j = hist_list[j]
                    
                    min_len = min(len(hist_i), len(hist_j))
                    hist_i_resized = hist_i[:min_len]
                    hist_j_resized = hist_j[:min_len]
                    
                    correlation = np.corrcoef(hist_i_resized, hist_j_resized)[0, 1]
                    features[f'lbp_corr_{i}_{j}'] = float(correlation if not np.isnan(correlation) else 0.0)
        
        fine_scale_energy = features.get('lbp_scale_0_energy', 0.1)
        coarse_scale_energy = features.get('lbp_scale_3_energy', 0.1)
        features['lbp_fine_coarse_ratio'] = float(fine_scale_energy / (coarse_scale_energy + 1e-10))
        
        return features

    def _compute_fused_texture_features(self, 
                                          gray: np.ndarray,
                                          deep_features: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        融合多尺度LBP和深度特征，弥补CNN对细密纹路捕捉不足
        
        Args:
            gray: 灰度图像
            deep_features: 深度特征（可选）
        
        Returns:
            融合特征字典
        """
        features = {}
        
        multi_scale_lbp = self._compute_multi_scale_lbp_features(gray)
        features.update(multi_scale_lbp)
        
        if deep_features is not None:
            features['fused_deep_mean'] = float(np.mean(deep_features))
            features['fused_deep_std'] = float(np.std(deep_features))
            features['fused_deep_activation'] = float(np.sum(deep_features > 0.1) / len(deep_features))
            
            lbp_energies = [multi_scale_lbp.get(f'lbp_scale_{i}_energy', 0.1) for i in range(4)]
            avg_lbp_energy = np.mean(lbp_energies)
            
            deep_norm = np.linalg.norm(deep_features)
            features['fused_lbp_deep_ratio'] = float(avg_lbp_energy / (deep_norm + 1e-10))
        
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
        计算纹理丰富度评分（增强版，支持多尺度LBP）

        纹理丰富度评估纹路的清晰度和密度：
        - 多尺度LBP：细粒度尺度捕捉细密纹路，粗粒度尺度捕捉整体模式
        - 细粒度/粗粒度能量比：衡量细密纹路的丰富程度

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
        score += entropy_score * 0.30

        multi_scale_lbp_score = 50.0
        lbp_energies = []
        for i in range(4):
            energy_key = f'lbp_scale_{i}_energy'
            if energy_key in features:
                lbp_energies.append(features[energy_key])
        
        if lbp_energies:
            avg_energy = np.mean(lbp_energies)
            if avg_energy >= 0.06:
                multi_scale_lbp_score = 100
            elif avg_energy >= 0.04:
                multi_scale_lbp_score = 80 + (avg_energy - 0.04) * 1000
            elif avg_energy >= 0.02:
                multi_scale_lbp_score = 60 + (avg_energy - 0.02) * 1000
            else:
                multi_scale_lbp_score = max(0, 60 - (0.02 - avg_energy) * 1000)
        
        fine_coarse_ratio = features.get('lbp_fine_coarse_ratio', 1.0)
        if fine_coarse_ratio >= 1.5:
            ratio_score = 100
        elif fine_coarse_ratio >= 1.0:
            ratio_score = 80 + (fine_coarse_ratio - 1.0) * 40
        elif fine_coarse_ratio >= 0.8:
            ratio_score = 60 + (fine_coarse_ratio - 0.8) * 100
        else:
            ratio_score = max(0, 60 - (0.8 - fine_coarse_ratio) * 100)
        
        multi_scale_lbp_combined = (multi_scale_lbp_score * 0.6 + ratio_score * 0.4)
        score += multi_scale_lbp_combined * 0.35

        lbp_pattern = features.get('texture_lbp_pattern_diversity', 0.3)
        if 'lbp_scale_0_energy' not in features:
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
        score += edge_score * 0.35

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
