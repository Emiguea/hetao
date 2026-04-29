import numpy as np
import cv2
from typing import Dict, Tuple, Optional, Any, List
from dataclasses import dataclass
from enum import Enum
from .base_submodel import BaseSubModel


class AgingType(Enum):
    NATURAL = "自然成熟"
    ARTIFICIAL_CHEMICAL = "药水浸泡"
    ARTIFICIAL_DYE = "染色做旧"
    ARTIFICIAL_HEAT = "加热做旧"
    UNCERTAIN = "待确认"


class RiskLevel(Enum):
    LOW = "低风险"
    MEDIUM = "中等风险"
    HIGH = "高风险"
    VERY_HIGH = "极高风险"


@dataclass
class AgingDetectionResult:
    is_artificial: bool
    aging_type: AgingType
    risk_level: RiskLevel
    confidence: float
    indicators: Dict[str, float]
    warnings: List[str]


class CortexSubModel(BaseSubModel):
    """
    皮质评分子模型（权重20%）
    评估维度：
    - 颜色自然度：基于颜色直方图统计，判断皮质颜色是否自然
    - 光泽度：表面光泽度分析，区分自然包浆与人工处理
    - 成熟度：通过颜色分布判断自然成熟程度
    - 做旧检测：识别药水浸泡、染色、加热等人工做旧处理

    核心功能：
    1. 颜色直方图统计 - 分析RGB/HSV各通道分布
    2. 光泽度分析 - 通过高光区域、反射特性判断
    3. 做旧检测 - 识别药水浸泡的人工做旧特征
    """

    def __init__(self,
                 config_path: Optional[str] = None,
                 use_default_config: bool = True,
                 verbose: bool = False):
        """
        初始化皮质评分子模型

        Args:
            config_path: 配置文件路径（可选，会自动搜索）
            use_default_config: 配置文件不存在时是否使用默认配置
            verbose: 是否输出详细信息
        """
        super().__init__(
            config_path=config_path,
            model_name='cortex',
            use_default_config=use_default_config,
            verbose=verbose
        )
        self.weight = self.weights_config.get('cortex', 0.20)

        self._init_color_reference_ranges()
        self._init_aging_detection_thresholds()

    def _init_color_reference_ranges(self):
        """
        初始化文玩核桃颜色参考范围
        基于真实文玩核桃的颜色统计
        """
        self.natural_color_ranges = {
            'hsv': {
                'young': {'h_low': 15, 'h_high': 30, 's_low': 0.3, 's_high': 0.6, 'v_low': 0.4, 'v_high': 0.7},
                'medium': {'h_low': 20, 'h_high': 35, 's_low': 0.4, 's_high': 0.7, 'v_low': 0.35, 'v_high': 0.65},
                'mature': {'h_low': 25, 'h_high': 40, 's_low': 0.5, 's_high': 0.8, 'v_low': 0.3, 'v_high': 0.6},
                'old': {'h_low': 10, 'h_high': 30, 's_low': 0.2, 's_high': 0.5, 'v_low': 0.2, 'v_high': 0.5}
            },
            'rgb': {
                'young': {'r_low': 180, 'r_high': 220, 'g_low': 140, 'g_high': 180, 'b_low': 80, 'b_high': 120},
                'medium': {'r_low': 160, 'r_high': 200, 'g_low': 120, 'g_high': 160, 'b_low': 60, 'b_high': 100},
                'mature': {'r_low': 140, 'r_high': 180, 'g_low': 100, 'g_high': 140, 'b_low': 50, 'b_high': 90},
                'old': {'r_low': 100, 'r_high': 150, 'g_low': 70, 'g_high': 120, 'b_low': 40, 'b_high': 80}
            }
        }

    def _init_aging_detection_thresholds(self):
        """
        初始化做旧检测阈值
        """
        self.aging_thresholds = {
            'chemical': {
                'color_uniformity': 0.85,
                'blue_channel_bias': 0.15,
                'gloss_uniformity': 0.90,
                'edge_color_diff': 0.3
            },
            'dye': {
                'color_saturation': 0.85,
                'channel_correlation': 0.95,
                'gradient_smoothness': 0.90
            },
            'heat': {
                'dark_spots_ratio': 0.15,
                'color_irregularity': 0.40,
                'texture_smoothness': 0.80
            }
        }

    def extract_features(self, image: np.ndarray, mask: Optional[np.ndarray] = None, 
                         deep_features: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        提取皮质相关特征

        Args:
            image: 输入图像（BGR格式）
            mask: 分割掩码（可选）
            deep_features: 深度特征（可选）

        Returns:
            皮质特征字典
        """
        features = {}

        if mask is not None:
            kernel = np.ones((5, 5), np.uint8)
            mask_eroded = cv2.erode(mask, kernel, iterations=2)
            roi = cv2.bitwise_and(image, image, mask=mask_eroded)
            valid_mask = mask_eroded > 0
        else:
            roi = image
            valid_mask = np.ones(image.shape[:2], dtype=bool)

        color_hist_features = self._extract_color_histogram_features(roi, valid_mask)
        features.update(color_hist_features)

        hsv_features = self._extract_hsv_color_features(roi, valid_mask)
        features.update(hsv_features)

        gloss_features = self._extract_gloss_features(roi, valid_mask)
        features.update(gloss_features)

        texture_features = self._extract_cortex_texture_features(roi, valid_mask)
        features.update(texture_features)

        aging_indicators = self._extract_aging_indicators(roi, valid_mask)
        features.update(aging_indicators)

        if deep_features is not None:
            deep_cortex_features = self._compute_deep_cortex_features(deep_features)
            features.update(deep_cortex_features)

        return features

    def _extract_color_histogram_features(self, image: np.ndarray, 
                                           valid_mask: np.ndarray) -> Dict[str, float]:
        """
        提取颜色直方图统计特征

        Args:
            image: ROI图像
            valid_mask: 有效区域掩码

        Returns:
            颜色直方图特征字典
        """
        features = {}

        if not np.any(valid_mask):
            return features

        b, g, r = cv2.split(image)

        for channel_name, channel_data in [('b', b), ('g', g), ('r', r)]:
            valid_pixels = channel_data[valid_mask]

            if len(valid_pixels) > 0:
                features[f'cortex_{channel_name}_mean'] = float(np.mean(valid_pixels))
                features[f'cortex_{channel_name}_std'] = float(np.std(valid_pixels))
                features[f'cortex_{channel_name}_median'] = float(np.median(valid_pixels))
                features[f'cortex_{channel_name}_min'] = float(np.min(valid_pixels))
                features[f'cortex_{channel_name}_max'] = float(np.max(valid_pixels))

                hist, _ = np.histogram(valid_pixels, bins=256, range=(0, 256))
                hist = hist.astype('float')
                hist /= (hist.sum() + 1e-10)

                features[f'cortex_{channel_name}_entropy'] = float(-np.sum(hist * np.log2(hist + 1e-10)))
                features[f'cortex_{channel_name}_uniformity'] = float(np.sum(hist ** 2))
                features[f'cortex_{channel_name}_skewness'] = float(self._compute_skewness(valid_pixels))
                features[f'cortex_{channel_name}_kurtosis'] = float(self._compute_kurtosis(valid_pixels))

        r_mean = features.get('cortex_r_mean', 128)
        g_mean = features.get('cortex_g_mean', 128)
        b_mean = features.get('cortex_b_mean', 128)

        features['cortex_rg_ratio'] = float(r_mean / (g_mean + 1e-10))
        features['cortex_rb_ratio'] = float(r_mean / (b_mean + 1e-10))
        features['cortex_gb_ratio'] = float(g_mean / (b_mean + 1e-10))

        total_mean = (r_mean + g_mean + b_mean) / 3
        if total_mean > 0:
            features['cortex_r_dominance'] = float(r_mean / total_mean)
            features['cortex_g_dominance'] = float(g_mean / total_mean)
            features['cortex_b_dominance'] = float(b_mean / total_mean)
        else:
            features['cortex_r_dominance'] = 0.33
            features['cortex_g_dominance'] = 0.33
            features['cortex_b_dominance'] = 0.33

        color_std = np.std([r_mean, g_mean, b_mean])
        features['cortex_color_balance'] = float(1.0 / (1.0 + color_std / 100.0))

        return features

    def _compute_skewness(self, data: np.ndarray) -> float:
        """计算偏度"""
        n = len(data)
        if n < 3:
            return 0.0

        mean = np.mean(data)
        std = np.std(data)

        if std == 0:
            return 0.0

        skewness = np.sum(((data - mean) / std) ** 3) * n / ((n - 1) * (n - 2))
        return skewness

    def _compute_kurtosis(self, data: np.ndarray) -> float:
        """计算峰度"""
        n = len(data)
        if n < 4:
            return 0.0

        mean = np.mean(data)
        std = np.std(data)

        if std == 0:
            return 0.0

        kurtosis = (np.sum(((data - mean) / std) ** 4) * n * (n + 1) / 
                    ((n - 1) * (n - 2) * (n - 3)) - 
                    3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))
        return kurtosis

    def _extract_hsv_color_features(self, image: np.ndarray, 
                                     valid_mask: np.ndarray) -> Dict[str, float]:
        """
        提取HSV颜色空间特征

        Args:
            image: ROI图像
            valid_mask: 有效区域掩码

        Returns:
            HSV特征字典
        """
        features = {}

        if not np.any(valid_mask):
            return features

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)

        for channel_name, channel_data in [('h', h), ('s', s), ('v', v)]:
            valid_pixels = channel_data[valid_mask]

            if len(valid_pixels) > 0:
                features[f'cortex_{channel_name}_mean'] = float(np.mean(valid_pixels))
                features[f'cortex_{channel_name}_std'] = float(np.std(valid_pixels))

        h_mean = features.get('cortex_h_mean', 90)
        s_mean = features.get('cortex_s_mean', 128)
        v_mean = features.get('cortex_v_mean', 128)

        maturity_score = self._calculate_maturity_from_hsv(h_mean, s_mean, v_mean)
        features['cortex_maturity_score'] = float(maturity_score)

        naturalness_score = self._calculate_color_naturalness(h_mean, s_mean, v_mean)
        features['cortex_color_naturalness'] = float(naturalness_score)

        return features

    def _calculate_maturity_from_hsv(self, h: float, s: float, v: float) -> float:
        """
        根据HSV值计算成熟度评分

        Args:
            h: 色相 (0-179)
            s: 饱和度 (0-255)
            v: 明度 (0-255)

        Returns:
            成熟度评分 0-100
        """
        h_norm = h / 179.0
        s_norm = s / 255.0
        v_norm = v / 255.0

        young_score = self._gaussian_membership(h_norm, 22.5/179, 7.5/179) * \
                       self._gaussian_membership(s_norm, 0.45, 0.15) * \
                       self._gaussian_membership(v_norm, 0.55, 0.15)

        medium_score = self._gaussian_membership(h_norm, 27.5/179, 7.5/179) * \
                        self._gaussian_membership(s_norm, 0.55, 0.15) * \
                        self._gaussian_membership(v_norm, 0.50, 0.15)

        mature_score = self._gaussian_membership(h_norm, 32.5/179, 7.5/179) * \
                        self._gaussian_membership(s_norm, 0.65, 0.15) * \
                        self._gaussian_membership(v_norm, 0.45, 0.15)

        old_score = self._gaussian_membership(h_norm, 20.0/179, 10.0/179) * \
                     self._gaussian_membership(s_norm, 0.35, 0.15) * \
                     self._gaussian_membership(v_norm, 0.35, 0.15)

        total = young_score + medium_score + mature_score + old_score
        if total > 0:
            maturity_value = (
                young_score * 25 +
                medium_score * 50 +
                mature_score * 75 +
                old_score * 90
            ) / total
        else:
            maturity_value = 50.0

        return min(100.0, max(0.0, maturity_value))

    def _gaussian_membership(self, x: float, mean: float, sigma: float) -> float:
        """高斯隶属函数"""
        return np.exp(-((x - mean) ** 2) / (2 * sigma ** 2))

    def _calculate_color_naturalness(self, h: float, s: float, v: float) -> float:
        """
        计算颜色自然度评分

        Args:
            h: 色相
            s: 饱和度
            v: 明度

        Returns:
            自然度评分 0-100
        """
        h_norm = h / 179.0
        s_norm = s / 255.0
        v_norm = v / 255.0

        in_natural_range = False
        for stage, ranges in self.natural_color_ranges['hsv'].items():
            if (ranges['h_low']/179 <= h_norm <= ranges['h_high']/179 and
                ranges['s_low'] <= s_norm <= ranges['s_high'] and
                ranges['v_low'] <= v_norm <= ranges['v_high']):
                in_natural_range = True
                break

        if not in_natural_range:
            naturalness = 40.0
        else:
            naturalness = 80.0

        if s_norm > 0.85:
            naturalness -= 20.0

        if s_norm < 0.1:
            naturalness -= 10.0

        if v_norm > 0.9 or v_norm < 0.1:
            naturalness -= 15.0

        return min(100.0, max(0.0, naturalness))

    def _extract_gloss_features(self, image: np.ndarray, 
                                 valid_mask: np.ndarray) -> Dict[str, float]:
        """
        提取光泽度特征

        Args:
            image: ROI图像
            valid_mask: 有效区域掩码

        Returns:
            光泽度特征字典
        """
        features = {}

        if not np.any(valid_mask):
            return features

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        valid_gray = gray[valid_mask]

        if len(valid_gray) > 0:
            features['cortex_gray_mean'] = float(np.mean(valid_gray))
            features['cortex_gray_std'] = float(np.std(valid_gray))

        high_gloss_threshold = 200
        gloss_mask = (gray > high_gloss_threshold) & valid_mask
        gloss_ratio = np.sum(gloss_mask) / (np.sum(valid_mask) + 1e-10)
        features['cortex_high_gloss_ratio'] = float(gloss_ratio)

        _, binary_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        valid_binary = binary_otsu[valid_mask]
        bright_ratio = np.sum(valid_binary > 0) / (len(valid_binary) + 1e-10)
        features['cortex_bright_ratio_otsu'] = float(bright_ratio)

        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)

        valid_grad = grad_mag[valid_mask]
        if len(valid_grad) > 0:
            features['cortex_grad_mean'] = float(np.mean(valid_grad))
            features['cortex_grad_std'] = float(np.std(valid_grad))

        glossiness = self._calculate_glossiness(gray, valid_mask)
        features['cortex_glossiness_score'] = float(glossiness)

        reflection_features = self._extract_reflection_features(image, valid_mask)
        features.update(reflection_features)

        return features

    def _calculate_glossiness(self, gray: np.ndarray, valid_mask: np.ndarray) -> float:
        """
        计算光泽度评分

        Args:
            gray: 灰度图像
            valid_mask: 有效区域掩码

        Returns:
            光泽度评分 0-100
        """
        valid_gray = gray[valid_mask]

        if len(valid_gray) == 0:
            return 50.0

        mean_val = np.mean(valid_gray)
        std_val = np.std(valid_gray)

        high_gloss = valid_gray > 200
        high_gloss_ratio = np.sum(high_gloss) / len(valid_gray)

        very_bright = valid_gray > 220
        very_bright_ratio = np.sum(very_bright) / len(valid_gray)

        gloss_score = 50.0

        if high_gloss_ratio > 0.1:
            gloss_score += min(30, high_gloss_ratio * 300)
        elif high_gloss_ratio > 0.02:
            gloss_score += high_gloss_ratio * 500

        if very_bright_ratio > 0.02:
            gloss_score -= very_bright_ratio * 200

        if std_val < 20:
            gloss_score -= 10
        elif std_val > 60:
            gloss_score += min(10, (std_val - 60) * 0.5)

        return min(100.0, max(0.0, gloss_score))

    def _extract_reflection_features(self, image: np.ndarray, 
                                      valid_mask: np.ndarray) -> Dict[str, float]:
        """
        提取反射特性特征

        Args:
            image: ROI图像
            valid_mask: 有效区域掩码

        Returns:
            反射特征字典
        """
        features = {}

        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        valid_l = l[valid_mask]

        if len(valid_l) > 0:
            features['cortex_lab_l_mean'] = float(np.mean(valid_l))
            features['cortex_lab_l_std'] = float(np.std(valid_l))

            high_l = valid_l > 80
            high_l_ratio = np.sum(high_l) / len(valid_l)
            features['cortex_high_l_ratio'] = float(high_l_ratio)

        ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycrcb)

        valid_y = y[valid_mask]
        if len(valid_y) > 0:
            features['cortex_y_mean'] = float(np.mean(valid_y))
            features['cortex_y_std'] = float(np.std(valid_y))

        return features

    def _extract_cortex_texture_features(self, image: np.ndarray, 
                                          valid_mask: np.ndarray) -> Dict[str, float]:
        """
        提取皮质纹理特征

        Args:
            image: ROI图像
            valid_mask: 有效区域掩码

        Returns:
            皮质纹理特征字典
        """
        features = {}

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        glcm_features = self._compute_glcm_contrast(gray, valid_mask)
        features.update(glcm_features)

        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        valid_lap = laplacian[valid_mask]

        if len(valid_lap) > 0:
            features['cortex_laplacian_var'] = float(np.var(valid_lap))
            features['cortex_laplacian_mean'] = float(np.mean(np.abs(valid_lap)))

        return features

    def _compute_glcm_contrast(self, gray: np.ndarray, valid_mask: np.ndarray) -> Dict[str, float]:
        """
        计算GLCM对比度特征

        Args:
            gray: 灰度图像
            valid_mask: 有效区域掩码

        Returns:
            GLCM特征字典
        """
        features = {}

        if not np.any(valid_mask):
            return features

        quantized = (gray / 32).astype(np.uint8)

        glcm = np.zeros((8, 8), dtype=np.float32)
        for i in range(gray.shape[0] - 1):
            for j in range(gray.shape[1] - 1):
                if valid_mask[i, j] and valid_mask[i, j+1]:
                    val1 = quantized[i, j]
                    val2 = quantized[i, j+1]
                    if 0 <= val1 < 8 and 0 <= val2 < 8:
                        glcm[val1, val2] += 1

        glcm = glcm / (glcm.sum() + 1e-10)

        i, j = np.indices(glcm.shape)
        contrast = np.sum(glcm * (i - j) ** 2)
        homogeneity = np.sum(glcm / (1 + np.abs(i - j)))
        energy = np.sum(glcm ** 2)

        features['cortex_glcm_contrast'] = float(contrast)
        features['cortex_glcm_homogeneity'] = float(homogeneity)
        features['cortex_glcm_energy'] = float(energy)

        return features

    def _extract_aging_indicators(self, image: np.ndarray, 
                                    valid_mask: np.ndarray) -> Dict[str, float]:
        """
        提取做旧检测指标

        Args:
            image: ROI图像
            valid_mask: 有效区域掩码

        Returns:
            做旧检测指标字典
        """
        features = {}

        b, g, r = cv2.split(image)

        valid_r = r[valid_mask]
        valid_g = g[valid_mask]
        valid_b = b[valid_mask]

        if len(valid_r) > 0:
            r_mean = np.mean(valid_r)
            g_mean = np.mean(valid_g)
            b_mean = np.mean(valid_b)

            total = r_mean + g_mean + b_mean + 1e-10
            blue_bias = (b_mean / total) - 0.33
            features['cortex_blue_bias'] = float(blue_bias)

            color_uniformity = 1.0 - (np.std(valid_r) + np.std(valid_g) + np.std(valid_b)) / 300.0
            features['cortex_color_uniformity'] = float(max(0, color_uniformity))

            if len(valid_r) > 1:
                rg_corr = np.corrcoef(valid_r, valid_g)[0, 1] if len(valid_r) > 1 else 0.5
                rb_corr = np.corrcoef(valid_r, valid_b)[0, 1] if len(valid_r) > 1 else 0.5
                features['cortex_rg_correlation'] = float(rg_corr if not np.isnan(rg_corr) else 0.5)
                features['cortex_rb_correlation'] = float(rb_corr if not np.isnan(rb_corr) else 0.5)

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)

        valid_grad = grad_mag[valid_mask]
        if len(valid_grad) > 0:
            grad_std = np.std(valid_grad)
            gradient_smoothness = 1.0 / (1.0 + grad_std / 50.0)
            features['cortex_gradient_smoothness'] = float(gradient_smoothness)

        dark_spots = (gray < 50) & valid_mask
        dark_ratio = np.sum(dark_spots) / (np.sum(valid_mask) + 1e-10)
        features['cortex_dark_spots_ratio'] = float(dark_ratio)

        return features

    def _compute_deep_cortex_features(self, deep_features: np.ndarray) -> Dict[str, float]:
        """
        从深度特征中提取皮质相关统计量

        Args:
            deep_features: 深度特征向量

        Returns:
            深度皮质特征字典
        """
        features = {}

        features['cortex_deep_colorfulness'] = float(np.std(deep_features) * 10)
        features['cortex_deep_activation_spread'] = float(
            np.percentile(deep_features, 75) - np.percentile(deep_features, 25)
        )

        return features

    def detect_aging(self, features: Dict[str, float]) -> AgingDetectionResult:
        """
        检测人工做旧处理

        Args:
            features: 皮质特征字典

        Returns:
            做旧检测结果
        """
        indicators = {}
        warnings = []

        chemical_score = self._detect_chemical_aging(features, indicators)
        dye_score = self._detect_dye_aging(features, indicators)
        heat_score = self._detect_heat_aging(features, indicators)

        indicators['chemical_score'] = chemical_score
        indicators['dye_score'] = dye_score
        indicators['heat_score'] = heat_score

        is_artificial = False
        aging_type = AgingType.NATURAL
        confidence = 0.0
        risk_level = RiskLevel.LOW

        max_score = max(chemical_score, dye_score, heat_score)

        if max_score > 0.7:
            is_artificial = True
            confidence = max_score

            if chemical_score == max_score:
                aging_type = AgingType.ARTIFICIAL_CHEMICAL
                warnings.append("检测到药水浸泡特征：颜色过于均匀，蓝色通道偏高")
            elif dye_score == max_score:
                aging_type = AgingType.ARTIFICIAL_DYE
                warnings.append("检测到染色做旧特征：饱和度异常，颜色过渡不自然")
            else:
                aging_type = AgingType.ARTIFICIAL_HEAT
                warnings.append("检测到加热做旧特征：局部黑斑，颜色分布不规则")

            if max_score > 0.9:
                risk_level = RiskLevel.VERY_HIGH
                warnings.append("极高风险：强烈建议专业鉴定")
            elif max_score > 0.8:
                risk_level = RiskLevel.HIGH
                warnings.append("高风险：存在明显人工处理痕迹")
            else:
                risk_level = RiskLevel.MEDIUM
                warnings.append("中等风险：需要进一步确认")

        elif max_score > 0.4:
            confidence = max_score
            aging_type = AgingType.UNCERTAIN
            risk_level = RiskLevel.MEDIUM
            warnings.append("存在可疑特征，建议进一步检查")

        return AgingDetectionResult(
            is_artificial=is_artificial,
            aging_type=aging_type,
            risk_level=risk_level,
            confidence=confidence,
            indicators=indicators,
            warnings=warnings
        )

    def _detect_chemical_aging(self, features: Dict[str, float], 
                                indicators: Dict[str, float]) -> float:
        """
        检测药水浸泡做旧

        药水浸泡特征：
        1. 颜色过于均匀（自然皮质应有颜色变化）
        2. 蓝色通道偏高（药水浸泡常导致偏蓝）
        3. 光泽度异常均匀
        4. 边缘与中心颜色差异小
        """
        score = 0.0

        color_uniformity = features.get('cortex_color_uniformity', 0.5)
        indicators['color_uniformity'] = color_uniformity
        if color_uniformity > self.aging_thresholds['chemical']['color_uniformity']:
            score += 0.35

        blue_bias = features.get('cortex_blue_bias', 0.0)
        indicators['blue_bias'] = blue_bias
        if blue_bias > self.aging_thresholds['chemical']['blue_channel_bias']:
            score += 0.30

        glossiness = features.get('cortex_glossiness_score', 50)
        indicators['glossiness'] = glossiness
        if glossiness > 80:
            score += 0.20

        color_naturalness = features.get('cortex_color_naturalness', 80)
        indicators['color_naturalness'] = color_naturalness
        if color_naturalness < 50:
            score += 0.15

        return min(1.0, score)

    def _detect_dye_aging(self, features: Dict[str, float], 
                           indicators: Dict[str, float]) -> float:
        """
        检测染色做旧

        染色做旧特征：
        1. 饱和度异常偏高
        2. 颜色通道相关性异常
        3. 梯度过于平滑（自然纹理应有变化）
        """
        score = 0.0

        s_mean = features.get('cortex_s_mean', 128)
        s_norm = s_mean / 255.0
        indicators['saturation'] = s_norm
        if s_norm > self.aging_thresholds['dye']['color_saturation']:
            score += 0.35

        rg_corr = features.get('cortex_rg_correlation', 0.5)
        rb_corr = features.get('cortex_rb_correlation', 0.5)
        indicators['rg_correlation'] = rg_corr
        indicators['rb_correlation'] = rb_corr

        avg_corr = (rg_corr + rb_corr) / 2
        if avg_corr > self.aging_thresholds['dye']['channel_correlation']:
            score += 0.30

        gradient_smoothness = features.get('cortex_gradient_smoothness', 0.5)
        indicators['gradient_smoothness'] = gradient_smoothness
        if gradient_smoothness > self.aging_thresholds['dye']['gradient_smoothness']:
            score += 0.25

        color_naturalness = features.get('cortex_color_naturalness', 80)
        if color_naturalness < 60:
            score += 0.10

        return min(1.0, score)

    def _detect_heat_aging(self, features: Dict[str, float], 
                            indicators: Dict[str, float]) -> float:
        """
        检测加热做旧

        加热做旧特征：
        1. 局部黑斑比例高
        2. 颜色分布不规则
        3. 纹理过于平滑（加热导致表面变化）
        """
        score = 0.0

        dark_spots_ratio = features.get('cortex_dark_spots_ratio', 0.0)
        indicators['dark_spots_ratio'] = dark_spots_ratio
        if dark_spots_ratio > self.aging_thresholds['heat']['dark_spots_ratio']:
            score += 0.40

        color_uniformity = features.get('cortex_color_uniformity', 0.5)
        indicators['color_irregularity'] = 1.0 - color_uniformity
        if (1.0 - color_uniformity) > self.aging_thresholds['heat']['color_irregularity']:
            score += 0.30

        cortex_std = features.get('cortex_gray_std', 30)
        indicators['cortex_std'] = cortex_std
        if cortex_std < 20:
            score += 0.20

        glcm_contrast = features.get('cortex_glcm_contrast', 5.0)
        indicators['glcm_contrast'] = glcm_contrast
        if glcm_contrast < 2.0:
            score += 0.10

        return min(1.0, score)

    def predict_score(self, features: Dict[str, float]) -> Tuple[float, Dict[str, Any]]:
        """
        预测皮质评分

        Args:
            features: 皮质特征字典

        Returns:
            (综合评分 0-100, 详细评分信息)
        """
        detail_scores = {}

        color_naturalness_score = self._score_color_naturalness(features)
        detail_scores['color_naturalness'] = {
            'score': color_naturalness_score,
            'weight': 0.30,
            'description': '颜色自然度 - 基于颜色直方图统计'
        }

        glossiness_score = self._score_glossiness(features)
        detail_scores['glossiness'] = {
            'score': glossiness_score,
            'weight': 0.25,
            'description': '光泽度 - 表面光泽度分析'
        }

        maturity_score = self._score_maturity(features)
        detail_scores['maturity'] = {
            'score': maturity_score,
            'weight': 0.25,
            'description': '成熟度 - 自然成熟程度'
        }

        aging_result = self.detect_aging(features)
        aging_penalty = self._calculate_aging_penalty(aging_result)
        detail_scores['aging_risk'] = {
            'score': max(0, 100 - aging_penalty * 100),
            'weight': 0.20,
            'description': '做旧风险 - 人工处理检测'
        }

        base_score = (
            color_naturalness_score * 0.30 +
            glossiness_score * 0.25 +
            maturity_score * 0.25 +
            max(0, 100 - aging_penalty * 100) * 0.20
        )

        final_score = base_score * (1.0 - aging_penalty * 0.3)
        final_score = min(100.0, max(0.0, final_score))

        detail_info = {
            'dimension': 'cortex',
            'dimension_name': '皮质',
            'weight': self.weight,
            'total_score': round(final_score, 2),
            'sub_scores': detail_scores,
            'aging_detection': {
                'is_artificial': aging_result.is_artificial,
                'aging_type': aging_result.aging_type.value,
                'risk_level': aging_result.risk_level.value,
                'confidence': round(aging_result.confidence, 2),
                'indicators': aging_result.indicators,
                'warnings': aging_result.warnings
            },
            'features_used': list(features.keys())
        }

        return round(final_score, 2), detail_info

    def _score_color_naturalness(self, features: Dict[str, float]) -> float:
        """
        计算颜色自然度评分

        Args:
            features: 特征字典

        Returns:
            评分 0-100
        """
        score = 50.0

        color_naturalness = features.get('cortex_color_naturalness', 60)
        score += color_naturalness * 0.40

        h_mean = features.get('cortex_h_mean', 90)
        h_norm = h_mean / 179.0

        if 0.08 <= h_norm <= 0.25:
            hue_score = 100
        elif 0.05 <= h_norm <= 0.30:
            if h_norm < 0.08:
                hue_score = 70 + (h_norm - 0.05) * 1000
            else:
                hue_score = 70 + (0.30 - h_norm) * 666
        else:
            hue_score = max(0, 50 - abs(h_norm - 0.165) * 200)
        score += hue_score * 0.30

        s_mean = features.get('cortex_s_mean', 128)
        s_norm = s_mean / 255.0

        if 0.35 <= s_norm <= 0.75:
            sat_score = 100
        elif 0.20 <= s_norm <= 0.90:
            if s_norm < 0.35:
                sat_score = 70 + (s_norm - 0.20) * 200
            else:
                sat_score = 70 + (0.90 - s_norm) * 133
        else:
            sat_score = max(0, 50 - abs(s_norm - 0.55) * 100)
        score += sat_score * 0.30

        return min(100, max(0, score))

    def _score_glossiness(self, features: Dict[str, float]) -> float:
        """
        计算光泽度评分

        Args:
            features: 特征字典

        Returns:
            评分 0-100
        """
        score = 50.0

        glossiness = features.get('cortex_glossiness_score', 50)
        score += glossiness * 0.50

        high_gloss_ratio = features.get('cortex_high_gloss_ratio', 0.0)
        if 0.02 <= high_gloss_ratio <= 0.15:
            gloss_ratio_score = 100
        elif 0.005 <= high_gloss_ratio <= 0.25:
            if high_gloss_ratio < 0.02:
                gloss_ratio_score = 70 + (high_gloss_ratio - 0.005) * 2000
            else:
                gloss_ratio_score = 70 + (0.25 - high_gloss_ratio) * 600
        else:
            gloss_ratio_score = max(0, 50 - abs(high_gloss_ratio - 0.085) * 300)
        score += gloss_ratio_score * 0.30

        laplacian_var = features.get('cortex_laplacian_var', 100)
        if 50 <= laplacian_var <= 300:
            texture_score = 100
        elif 20 <= laplacian_var <= 500:
            if laplacian_var < 50:
                texture_score = 70 + (laplacian_var - 20) * 1.2
            else:
                texture_score = 70 + (500 - laplacian_var) * 0.4
        else:
            texture_score = max(0, 50 - abs(laplacian_var - 175) * 0.2)
        score += texture_score * 0.20

        return min(100, max(0, score))

    def _score_maturity(self, features: Dict[str, float]) -> float:
        """
        计算成熟度评分

        Args:
            features: 特征字典

        Returns:
            评分 0-100
        """
        maturity_score_val = features.get('cortex_maturity_score', 50)

        v_mean = features.get('cortex_v_mean', 128)
        v_norm = v_mean / 255.0

        if 0.3 <= v_norm <= 0.6:
            brightness_adjust = 1.0
        elif 0.2 <= v_norm <= 0.75:
            if v_norm < 0.3:
                brightness_adjust = 0.8 + (v_norm - 0.2) * 2
            else:
                brightness_adjust = 0.8 + (0.75 - v_norm) * 1.33
        else:
            brightness_adjust = 0.6

        final_score = maturity_score_val * brightness_adjust

        return min(100, max(0, final_score))

    def _calculate_aging_penalty(self, aging_result: AgingDetectionResult) -> float:
        """
        计算做旧惩罚系数

        Args:
            aging_result: 做旧检测结果

        Returns:
            惩罚系数 0-1
        """
        if not aging_result.is_artificial:
            if aging_result.risk_level == RiskLevel.MEDIUM:
                return 0.10
            return 0.0

        penalty_map = {
            RiskLevel.LOW: 0.10,
            RiskLevel.MEDIUM: 0.25,
            RiskLevel.HIGH: 0.50,
            RiskLevel.VERY_HIGH: 0.75
        }

        base_penalty = penalty_map.get(aging_result.risk_level, 0.25)

        confidence_penalty = aging_result.confidence * 0.3

        return min(1.0, base_penalty + confidence_penalty)
