import numpy as np
import cv2
from typing import Dict, Tuple, Optional, Any
from .base_submodel import BaseSubModel


class ShapeSubModel(BaseSubModel):
    """
    形状评分子模型（权重30%）
    评估维度：
    - 形状规整度：圆形度、凸性、椭圆拟合度
    - 轮廓平滑度：边缘曲率变化、轮廓复杂度
    - 形状饱满度：面积占比、填充率
    - 特征形状匹配：与标准品种形状的相似度
    """

    def __init__(self,
                 config_path: Optional[str] = None,
                 use_default_config: bool = True,
                 verbose: bool = False):
        """
        初始化形状评分子模型

        Args:
            config_path: 配置文件路径（可选，会自动搜索）
            use_default_config: 配置文件不存在时是否使用默认配置
            verbose: 是否输出详细信息
        """
        super().__init__(
            config_path=config_path,
            model_name='shape',
            use_default_config=use_default_config,
            verbose=verbose
        )
        self.weight = self.weights_config.get('shape', 0.30)

    def extract_features(self, image: np.ndarray, mask: Optional[np.ndarray] = None, 
                         deep_features: Optional[np.ndarray] = None,
                         use_hog: bool = True) -> Dict[str, float]:
        """
        提取形状相关特征（增强版，支持HOG特征）

        Args:
            image: 输入图像（BGR格式）
            mask: 分割掩码（必需）
            deep_features: 深度特征（可选）
            use_hog: 是否使用HOG特征

        Returns:
            形状特征字典
        """
        features = {}

        if mask is None:
            mask = self._auto_segment(image)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if len(contours) == 0:
            return features

        max_contour = max(contours, key=cv2.contourArea)

        basic_geo_features = self._extract_basic_geometric_features(max_contour)
        features.update(basic_geo_features)

        circularity_features = self._extract_circularity_features(max_contour, basic_geo_features)
        features.update(circularity_features)

        convexity_features = self._extract_convexity_features(max_contour)
        features.update(convexity_features)

        ellipse_features = self._extract_ellipse_features(max_contour)
        features.update(ellipse_features)

        contour_features = self._extract_contour_smoothness_features(max_contour)
        features.update(contour_features)

        fullness_features = self._extract_fullness_features(mask, max_contour)
        features.update(fullness_features)

        hu_moments = self._extract_hu_moments(max_contour)
        features.update(hu_moments)

        if use_hog:
            hog_features = self._compute_hog_features(image)
            features.update(hog_features)

            shape_type_features = self._classify_shape_type(features)
            features.update(shape_type_features)

        if deep_features is not None:
            shape_deep_features = self._compute_deep_shape_features(deep_features)
            features.update(shape_deep_features)

        return features

    def _compute_hog_features(self, image: np.ndarray,
                               orientations: int = 9,
                               pixels_per_cell: tuple = (8, 8),
                               cells_per_block: tuple = (2, 2)) -> Dict[str, float]:
        """
        计算HOG（方向梯度直方图）特征，用于形状描述
        
        HOG特征对边缘方向和强度进行编码，特别适合描述：
        - 整体形状轮廓
        - 矮桩vs高桩等形态差异
        - 边缘的方向性特征
        
        Args:
            image: 输入图像（BGR格式）
            orientations: 梯度方向 bin 数量
            pixels_per_cell: 每个cell的像素数
            cells_per_block: 每个block的cell数
        
        Returns:
            HOG统计特征字典
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        try:
            win_size = (gray.shape[1] // pixels_per_cell[1] * pixels_per_cell[1],
                       gray.shape[0] // pixels_per_cell[0] * pixels_per_cell[0])
            
            hog = cv2.HOGDescriptor(
                _winSize=win_size,
                _blockSize=(cells_per_block[1] * pixels_per_cell[1],
                           cells_per_block[0] * pixels_per_cell[0]),
                _blockStride=(pixels_per_cell[1], pixels_per_cell[0]),
                _cellSize=(pixels_per_cell[1], pixels_per_cell[0]),
                _nbins=orientations
            )
            
            resized = cv2.resize(gray, win_size)
            hog_raw = hog.compute(resized)
            
            features = {}
            
            features['hog_mean'] = float(np.mean(hog_raw))
            features['hog_std'] = float(np.std(hog_raw))
            features['hog_max'] = float(np.max(hog_raw))
            features['hog_min'] = float(np.min(hog_raw))
            
            features['hog_energy'] = float(np.sum(hog_raw ** 2))
            features['hog_entropy'] = float(-np.sum(hog_raw * np.log2(hog_raw + 1e-10)))
            
            features['hog_sparsity'] = float(np.sum(np.abs(hog_raw) < 0.01) / len(hog_raw))
            
            q1 = np.percentile(hog_raw, 25)
            q3 = np.percentile(hog_raw, 75)
            features['hog_iqr'] = float(q3 - q1)
            
            features['hog_skewness'] = float(
                np.sum((hog_raw - np.mean(hog_raw)) ** 3) / 
                (np.std(hog_raw) ** 3 * len(hog_raw) + 1e-10)
            )
            
            features['hog_kurtosis'] = float(
                np.sum((hog_raw - np.mean(hog_raw)) ** 4) / 
                (np.std(hog_raw) ** 4 * len(hog_raw) + 1e-10) - 3
            )
            
            half_len = len(hog_raw) // 2
            if half_len > 0:
                left_half = hog_raw[:half_len]
                right_half = hog_raw[half_len:]
                
                min_len = min(len(left_half), len(right_half))
                left_half = left_half[:min_len]
                right_half = right_half[:min_len]
                
                correlation = np.corrcoef(left_half, right_half)[0, 1]
                features['hog_symmetry_correlation'] = float(correlation if not np.isnan(correlation) else 0.0)
                
                features['hog_left_right_diff'] = float(np.mean(np.abs(left_half - right_half)))
            
            return features
            
        except Exception as e:
            return {
                'hog_mean': 0.0,
                'hog_std': 0.0,
                'hog_max': 0.0,
                'hog_min': 0.0,
                'hog_energy': 0.0,
                'hog_entropy': 0.0,
                'hog_sparsity': 0.0,
                'hog_iqr': 0.0,
                'hog_skewness': 0.0,
                'hog_kurtosis': 0.0,
                'hog_symmetry_correlation': 0.0,
                'hog_left_right_diff': 0.0
            }

    def _classify_shape_type(self, features: Dict[str, float]) -> Dict[str, float]:
        """
        形状类型分类：解决"矮桩vs高桩"等形态分类问题
        
        形状类型定义：
        - 矮桩（矮墩型）：宽高比 > 1.1，横向较宽
        - 高桩（细长型）：宽高比 < 0.9，纵向较长
        - 正桩（标准型）：0.9 <= 宽高比 <= 1.1，接近圆形
        
        Args:
            features: 形状特征字典
        
        Returns:
            形状类型特征字典
        """
        shape_features = {}
        
        aspect_ratio = features.get('shape_aspect_ratio', 1.0)
        ellipse_axis_ratio = features.get('shape_ellipse_axis_ratio', 1.0)
        eccentricity = features.get('shape_eccentricity', 0.0)
        
        avg_ratio = (aspect_ratio + ellipse_axis_ratio) / 2
        
        if avg_ratio > 1.1:
            shape_type = 0.0
            shape_type_name = '矮桩'
            shape_confidence = min(1.0, (avg_ratio - 1.1) * 5.0)
        elif avg_ratio < 0.9:
            shape_type = 2.0
            shape_type_name = '高桩'
            shape_confidence = min(1.0, (0.9 - avg_ratio) * 5.0)
        else:
            shape_type = 1.0
            shape_type_name = '正桩'
            if avg_ratio >= 0.95 and avg_ratio <= 1.05:
                shape_confidence = min(1.0, (0.05 - abs(avg_ratio - 1.0)) * 10.0)
            else:
                shape_confidence = 0.5
        
        shape_features['shape_type'] = shape_type
        shape_features['shape_type_confidence'] = shape_confidence
        shape_features['shape_type_ratio'] = avg_ratio
        
        shape_features['shape_is_short_stump'] = float(1.0 if avg_ratio > 1.1 else 0.0)
        shape_features['shape_is_tall'] = float(1.0 if avg_ratio < 0.9 else 0.0)
        shape_features['shape_is_standard'] = float(1.0 if 0.9 <= avg_ratio <= 1.1 else 0.0)
        
        shape_features['shape_eccentricity_score'] = float(1.0 - eccentricity)
        
        hog_symmetry = features.get('hog_symmetry_correlation', 0.5)
        shape_features['shape_hog_symmetry'] = float(hog_symmetry)
        
        return shape_features

    def _auto_segment(self, image: np.ndarray) -> np.ndarray:
        """
        自动分割图像（当mask未提供时）

        Args:
            image: 输入图像

        Returns:
            分割掩码
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        binary = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2
        )

        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if len(contours) == 0:
            return np.ones_like(gray) * 255

        max_contour = max(contours, key=cv2.contourArea)
        mask = np.zeros_like(binary)
        cv2.drawContours(mask, [max_contour], 0, 255, -1)

        return mask

    def _extract_basic_geometric_features(self, contour: np.ndarray) -> Dict[str, float]:
        """
        提取基础几何特征

        Args:
            contour: 轮廓点集

        Returns:
            基础几何特征字典
        """
        features = {}

        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)

        features['shape_area'] = float(area)
        features['shape_perimeter'] = float(perimeter)

        x, y, w, h = cv2.boundingRect(contour)
        features['shape_bounding_x'] = float(x)
        features['shape_bounding_y'] = float(y)
        features['shape_bounding_width'] = float(w)
        features['shape_bounding_height'] = float(h)

        if h > 0:
            features['shape_aspect_ratio'] = float(w / h)
        else:
            features['shape_aspect_ratio'] = 1.0

        rect = cv2.minAreaRect(contour)
        (cx, cy), (width, height), angle = rect
        features['shape_min_rect_center_x'] = float(cx)
        features['shape_min_rect_center_y'] = float(cy)
        features['shape_min_rect_width'] = float(width)
        features['shape_min_rect_height'] = float(height)
        features['shape_min_rect_angle'] = float(angle)

        if height > 0:
            features['shape_min_rect_ratio'] = float(width / height)
        else:
            features['shape_min_rect_ratio'] = 1.0

        (center_x, center_y), radius = cv2.minEnclosingCircle(contour)
        features['shape_enclosing_circle_x'] = float(center_x)
        features['shape_enclosing_circle_y'] = float(center_y)
        features['shape_enclosing_circle_radius'] = float(radius)

        return features

    def _extract_circularity_features(self, contour: np.ndarray, 
                                       basic_features: Dict[str, float]) -> Dict[str, float]:
        """
        提取圆形度特征

        Args:
            contour: 轮廓点集
            basic_features: 基础几何特征

        Returns:
            圆形度特征字典
        """
        features = {}

        area = basic_features.get('shape_area', 0)
        perimeter = basic_features.get('shape_perimeter', 0)

        if perimeter > 0:
            circularity = 4 * np.pi * area / (perimeter ** 2)
            features['shape_circularity'] = float(circularity)
        else:
            features['shape_circularity'] = 0.0

        radius = basic_features.get('shape_enclosing_circle_radius', 0)
        if radius > 0:
            circle_area = np.pi * radius ** 2
            if circle_area > 0:
                area_ratio = area / circle_area
                features['shape_circle_area_ratio'] = float(area_ratio)
            else:
                features['shape_circle_area_ratio'] = 0.0
        else:
            features['shape_circle_area_ratio'] = 0.0

        return features

    def _extract_convexity_features(self, contour: np.ndarray) -> Dict[str, float]:
        """
        提取凸性特征

        Args:
            contour: 轮廓点集

        Returns:
            凸性特征字典
        """
        features = {}

        area = cv2.contourArea(contour)

        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)

        features['shape_hull_area'] = float(hull_area)

        if hull_area > 0:
            convexity = area / hull_area
            features['shape_convexity'] = float(convexity)
        else:
            features['shape_convexity'] = 0.0

        if len(hull) >= 3:
            hull_perimeter = cv2.arcLength(hull, True)
            contour_perimeter = cv2.arcLength(contour, True)

            if hull_perimeter > 0:
                perimeter_ratio = contour_perimeter / hull_perimeter
                features['shape_hull_perimeter_ratio'] = float(perimeter_ratio)
            else:
                features['shape_hull_perimeter_ratio'] = 1.0
        else:
            features['shape_hull_perimeter_ratio'] = 1.0

        hull_points = hull.squeeze()
        if len(hull_points) >= 4:
            defects = cv2.convexityDefects(contour, cv2.convexHull(contour, returnPoints=False))
            if defects is not None:
                defect_depths = []
                for i in range(defects.shape[0]):
                    s, e, f, d = defects[i, 0]
                    defect_depths.append(d / 256.0)

                if defect_depths:
                    features['shape_defect_count'] = float(len(defect_depths))
                    features['shape_defect_max_depth'] = float(max(defect_depths))
                    features['shape_defect_mean_depth'] = float(np.mean(defect_depths))
                    features['shape_defect_std_depth'] = float(np.std(defect_depths))
                else:
                    features['shape_defect_count'] = 0.0
                    features['shape_defect_max_depth'] = 0.0
                    features['shape_defect_mean_depth'] = 0.0
                    features['shape_defect_std_depth'] = 0.0
            else:
                features['shape_defect_count'] = 0.0
                features['shape_defect_max_depth'] = 0.0
                features['shape_defect_mean_depth'] = 0.0
                features['shape_defect_std_depth'] = 0.0
        else:
            features['shape_defect_count'] = 0.0
            features['shape_defect_max_depth'] = 0.0
            features['shape_defect_mean_depth'] = 0.0
            features['shape_defect_std_depth'] = 0.0

        return features

    def _extract_ellipse_features(self, contour: np.ndarray) -> Dict[str, float]:
        """
        提取椭圆拟合特征

        Args:
            contour: 轮廓点集

        Returns:
            椭圆特征字典
        """
        features = {}

        if len(contour) >= 5:
            ellipse = cv2.fitEllipse(contour)
            (cx, cy), (major_axis, minor_axis), angle = ellipse

            features['shape_ellipse_center_x'] = float(cx)
            features['shape_ellipse_center_y'] = float(cy)
            features['shape_ellipse_major_axis'] = float(major_axis)
            features['shape_ellipse_minor_axis'] = float(minor_axis)
            features['shape_ellipse_angle'] = float(angle)

            if minor_axis > 0:
                axis_ratio = major_axis / minor_axis
                features['shape_ellipse_axis_ratio'] = float(axis_ratio)

                eccentricity = np.sqrt(1 - (minor_axis / major_axis) ** 2)
                features['shape_eccentricity'] = float(eccentricity)
            else:
                features['shape_ellipse_axis_ratio'] = 1.0
                features['shape_eccentricity'] = 0.0

            area = cv2.contourArea(contour)
            ellipse_area = np.pi * (major_axis / 2) * (minor_axis / 2)
            if ellipse_area > 0:
                ellipse_fit_ratio = area / ellipse_area
                features['shape_ellipse_fit_ratio'] = float(ellipse_fit_ratio)
            else:
                features['shape_ellipse_fit_ratio'] = 1.0
        else:
            features['shape_ellipse_center_x'] = 0.0
            features['shape_ellipse_center_y'] = 0.0
            features['shape_ellipse_major_axis'] = 0.0
            features['shape_ellipse_minor_axis'] = 0.0
            features['shape_ellipse_angle'] = 0.0
            features['shape_ellipse_axis_ratio'] = 1.0
            features['shape_eccentricity'] = 0.0
            features['shape_ellipse_fit_ratio'] = 1.0

        return features

    def _extract_contour_smoothness_features(self, contour: np.ndarray) -> Dict[str, float]:
        """
        提取轮廓平滑度特征

        Args:
            contour: 轮廓点集

        Returns:
            轮廓平滑度特征字典
        """
        features = {}

        if len(contour) < 10:
            features['shape_contour_smoothness'] = 1.0
            features['shape_curvature_variance'] = 0.0
            features['shape_corner_count'] = 0.0
            return features

        contour_squeezed = contour.squeeze()
        if len(contour_squeezed.shape) < 2:
            features['shape_contour_smoothness'] = 1.0
            features['shape_curvature_variance'] = 0.0
            features['shape_corner_count'] = 0.0
            return features

        n_points = len(contour_squeezed)
        curvatures = []

        for i in range(n_points):
            prev_idx = (i - 5) % n_points
            next_idx = (i + 5) % n_points

            p_prev = contour_squeezed[prev_idx]
            p_curr = contour_squeezed[i]
            p_next = contour_squeezed[next_idx]

            v1 = p_prev - p_curr
            v2 = p_next - p_curr

            norm_v1 = np.linalg.norm(v1)
            norm_v2 = np.linalg.norm(v2)

            if norm_v1 > 0 and norm_v2 > 0:
                cos_angle = np.dot(v1, v2) / (norm_v1 * norm_v2)
                cos_angle = np.clip(cos_angle, -1.0, 1.0)
                angle = np.arccos(cos_angle)
                curvatures.append(angle)
            else:
                curvatures.append(0.0)

        curvatures = np.array(curvatures)

        features['shape_curvature_mean'] = float(np.mean(curvatures))
        features['shape_curvature_std'] = float(np.std(curvatures))
        features['shape_curvature_max'] = float(np.max(curvatures))
        features['shape_curvature_min'] = float(np.min(curvatures))

        corner_threshold = np.pi * 0.7
        corner_count = np.sum(curvatures < corner_threshold)
        features['shape_corner_count'] = float(corner_count)

        if len(curvatures) > 1:
            curvature_changes = np.abs(np.diff(curvatures))
            features['shape_curvature_change_mean'] = float(np.mean(curvature_changes))
            features['shape_curvature_change_std'] = float(np.std(curvature_changes))
        else:
            features['shape_curvature_change_mean'] = 0.0
            features['shape_curvature_change_std'] = 0.0

        if features['shape_curvature_std'] > 0:
            smoothness = 1.0 / (1.0 + features['shape_curvature_std'])
            features['shape_contour_smoothness'] = float(smoothness)
        else:
            features['shape_contour_smoothness'] = 1.0

        return features

    def _extract_fullness_features(self, mask: np.ndarray, contour: np.ndarray) -> Dict[str, float]:
        """
        提取形状饱满度特征

        Args:
            mask: 分割掩码
            contour: 轮廓点集

        Returns:
            饱满度特征字典
        """
        features = {}

        area = cv2.contourArea(contour)
        x, y, w, h = cv2.boundingRect(contour)
        bounding_area = w * h

        if bounding_area > 0:
            fill_ratio = area / bounding_area
            features['shape_fill_ratio'] = float(fill_ratio)
        else:
            features['shape_fill_ratio'] = 0.0

        moments = cv2.moments(contour)
        if moments['m00'] > 0:
            centroid_x = moments['m10'] / moments['m00']
            centroid_y = moments['m01'] / moments['m00']

            mu20 = moments['mu20'] / moments['m00']
            mu02 = moments['mu02'] / moments['m00']
            mu11 = moments['mu11'] / moments['m00']

            features['shape_centroid_offset_x'] = float(centroid_x - w / 2)
            features['shape_centroid_offset_y'] = float(centroid_y - h / 2)

            if mu20 + mu02 > 0:
                orientation = 0.5 * np.arctan2(2 * mu11, mu20 - mu02)
                features['shape_orientation'] = float(orientation)
            else:
                features['shape_orientation'] = 0.0
        else:
            features['shape_centroid_offset_x'] = 0.0
            features['shape_centroid_offset_y'] = 0.0
            features['shape_orientation'] = 0.0

        return features

    def _extract_hu_moments(self, contour: np.ndarray) -> Dict[str, float]:
        """
        提取Hu矩特征（形状不变矩）

        Args:
            contour: 轮廓点集

        Returns:
            Hu矩特征字典
        """
        features = {}

        moments = cv2.moments(contour)
        hu_moments = cv2.HuMoments(moments).flatten()

        for i, hu in enumerate(hu_moments):
            features[f'shape_hu_{i+1}'] = float(hu)

            if hu != 0:
                features[f'shape_hu_{i+1}_log'] = float(-np.sign(hu) * np.log10(np.abs(hu)))
            else:
                features[f'shape_hu_{i+1}_log'] = 0.0

        return features

    def _compute_deep_shape_features(self, deep_features: np.ndarray) -> Dict[str, float]:
        """
        从深度特征中提取形状相关统计量

        Args:
            deep_features: 深度特征向量

        Returns:
            深度形状特征字典
        """
        features = {}

        features['shape_deep_sparsity'] = float(np.sum(np.abs(deep_features) < 0.01) / len(deep_features))

        sorted_features = np.sort(np.abs(deep_features))[::-1]
        top_10_pct = sorted_features[:len(sorted_features) // 10]
        features['shape_deep_top_activation_ratio'] = float(np.sum(top_10_pct) / (np.sum(sorted_features) + 1e-10))

        features['shape_deep_activation_entropy'] = float(
            -np.sum(np.abs(deep_features) * np.log(np.abs(deep_features) + 1e-10))
        )

        return features

    def predict_score(self, features: Dict[str, float]) -> Tuple[float, Dict[str, Any]]:
        """
        预测形状评分

        Args:
            features: 形状特征字典

        Returns:
            (综合评分 0-100, 详细评分信息)
        """
        detail_scores = {}

        regularity_score = self._score_shape_regularity(features)
        detail_scores['regularity'] = {
            'score': regularity_score,
            'weight': 0.35,
            'description': '形状规整度 - 圆形度、凸性、椭圆拟合度'
        }

        smoothness_score = self._score_contour_smoothness(features)
        detail_scores['smoothness'] = {
            'score': smoothness_score,
            'weight': 0.25,
            'description': '轮廓平滑度 - 边缘曲率变化、轮廓复杂度'
        }

        fullness_score = self._score_shape_fullness(features)
        detail_scores['fullness'] = {
            'score': fullness_score,
            'weight': 0.25,
            'description': '形状饱满度 - 面积占比、填充率'
        }

        symmetry_score = self._score_shape_symmetry(features)
        detail_scores['symmetry'] = {
            'score': symmetry_score,
            'weight': 0.15,
            'description': '形状对称性 - 基于Hu矩的形状对称性'
        }

        total_score = (
            regularity_score * 0.35 +
            smoothness_score * 0.25 +
            fullness_score * 0.25 +
            symmetry_score * 0.15
        )

        total_score = min(100.0, max(0.0, total_score))

        detail_info = {
            'dimension': 'shape',
            'dimension_name': '形状',
            'weight': self.weight,
            'total_score': round(total_score, 2),
            'sub_scores': detail_scores,
            'features_used': list(features.keys())
        }

        return round(total_score, 2), detail_info

    def _score_shape_regularity(self, features: Dict[str, float]) -> float:
        """
        计算形状规整度评分

        Args:
            features: 特征字典

        Returns:
            评分 0-100
        """
        score = 50.0

        circularity = features.get('shape_circularity', 0.5)
        if circularity >= 0.9:
            circularity_score = 100
        elif circularity >= 0.8:
            circularity_score = 80 + (circularity - 0.8) * 200
        elif circularity >= 0.7:
            circularity_score = 60 + (circularity - 0.7) * 200
        else:
            circularity_score = max(0, 60 - (0.7 - circularity) * 100)
        score += circularity_score * 0.30

        convexity = features.get('shape_convexity', 0.8)
        if convexity >= 0.95:
            convexity_score = 100
        elif convexity >= 0.9:
            convexity_score = 80 + (convexity - 0.9) * 400
        elif convexity >= 0.85:
            convexity_score = 60 + (convexity - 0.85) * 400
        else:
            convexity_score = max(0, 60 - (0.85 - convexity) * 100)
        score += convexity_score * 0.30

        ellipse_fit = features.get('shape_ellipse_fit_ratio', 0.8)
        if ellipse_fit >= 0.95:
            ellipse_score = 100
        elif ellipse_fit >= 0.9:
            ellipse_score = 80 + (ellipse_fit - 0.9) * 400
        elif ellipse_fit >= 0.8:
            ellipse_score = 60 + (ellipse_fit - 0.8) * 200
        else:
            ellipse_score = max(0, 60 - (0.8 - ellipse_fit) * 100)
        score += ellipse_score * 0.20

        circle_area_ratio = features.get('shape_circle_area_ratio', 0.7)
        if circle_area_ratio >= 0.9:
            circle_score = 100
        elif circle_area_ratio >= 0.8:
            circle_score = 80 + (circle_area_ratio - 0.8) * 200
        elif circle_area_ratio >= 0.7:
            circle_score = 60 + (circle_area_ratio - 0.7) * 200
        else:
            circle_score = max(0, 60 - (0.7 - circle_area_ratio) * 100)
        score += circle_score * 0.20

        return min(100, max(0, score))

    def _score_contour_smoothness(self, features: Dict[str, float]) -> float:
        """
        计算轮廓平滑度评分

        Args:
            features: 特征字典

        Returns:
            评分 0-100
        """
        score = 50.0

        smoothness = features.get('shape_contour_smoothness', 0.5)
        if smoothness >= 0.9:
            smoothness_score = 100
        elif smoothness >= 0.7:
            smoothness_score = 75 + (smoothness - 0.7) * 125
        elif smoothness >= 0.5:
            smoothness_score = 50 + (smoothness - 0.5) * 125
        else:
            smoothness_score = max(0, 50 - (0.5 - smoothness) * 100)
        score += smoothness_score * 0.40

        corner_count = features.get('shape_corner_count', 5.0)
        if corner_count <= 3:
            corner_score = 100
        elif corner_count <= 8:
            corner_score = 85 - (corner_count - 3) * 3
        elif corner_count <= 15:
            corner_score = 70 - (corner_count - 8) * 2
        else:
            corner_score = max(0, 56 - (corner_count - 15) * 1)
        score += corner_score * 0.30

        curvature_std = features.get('shape_curvature_std', 0.5)
        if curvature_std <= 0.2:
            curvature_score = 100
        elif curvature_std <= 0.4:
            curvature_score = 80 + (0.4 - curvature_std) * 100
        elif curvature_std <= 0.6:
            curvature_score = 60 + (0.6 - curvature_std) * 100
        else:
            curvature_score = max(0, 60 - (curvature_std - 0.6) * 50)
        score += curvature_score * 0.30

        return min(100, max(0, score))

    def _score_shape_fullness(self, features: Dict[str, float]) -> float:
        """
        计算形状饱满度评分

        Args:
            features: 特征字典

        Returns:
            评分 0-100
        """
        score = 50.0

        fill_ratio = features.get('shape_fill_ratio', 0.6)
        if fill_ratio >= 0.85:
            fill_score = 100
        elif fill_ratio >= 0.75:
            fill_score = 80 + (fill_ratio - 0.75) * 200
        elif fill_ratio >= 0.6:
            fill_score = 60 + (fill_ratio - 0.6) * 133.33
        else:
            fill_score = max(0, 60 - (0.6 - fill_ratio) * 100)
        score += fill_score * 0.40

        aspect_ratio = features.get('shape_aspect_ratio', 1.0)
        aspect_deviation = abs(aspect_ratio - 1.0)
        if aspect_deviation <= 0.05:
            aspect_score = 100
        elif aspect_deviation <= 0.15:
            aspect_score = 85 - (aspect_deviation - 0.05) * 150
        elif aspect_deviation <= 0.25:
            aspect_score = 70 - (aspect_deviation - 0.15) * 100
        else:
            aspect_score = max(0, 60 - (aspect_deviation - 0.25) * 50)
        score += aspect_score * 0.35

        centroid_offset_x = features.get('shape_centroid_offset_x', 0.0)
        centroid_offset_y = features.get('shape_centroid_offset_y', 0.0)
        offset_magnitude = np.sqrt(centroid_offset_x ** 2 + centroid_offset_y ** 2)

        if offset_magnitude <= 5.0:
            offset_score = 100
        elif offset_magnitude <= 15.0:
            offset_score = 85 - (offset_magnitude - 5.0) * 1.5
        elif offset_magnitude <= 30.0:
            offset_score = 70 - (offset_magnitude - 15.0) * 1.0
        else:
            offset_score = max(0, 55 - (offset_magnitude - 30.0) * 0.5)
        score += offset_score * 0.25

        return min(100, max(0, score))

    def _score_shape_symmetry(self, features: Dict[str, float]) -> float:
        """
        计算形状对称性评分（基于Hu矩）

        Args:
            features: 特征字典

        Returns:
            评分 0-100
        """
        score = 50.0

        hu_symmetry_score = 50.0
        for i in range(1, 5):
            hu_key = f'shape_hu_{i}'
            if hu_key in features:
                hu_value = abs(features[hu_key])
                if hu_value < 0.001:
                    hu_symmetry_score += 12.5
                elif hu_value < 0.01:
                    hu_symmetry_score += 7.5
                elif hu_value < 0.1:
                    hu_symmetry_score += 2.5

        hu_score = min(100, hu_symmetry_score)
        score += hu_score * 0.50

        ellipse_axis_ratio = features.get('shape_ellipse_axis_ratio', 1.0)
        axis_deviation = abs(ellipse_axis_ratio - 1.0)
        if axis_deviation <= 0.1:
            axis_score = 100
        elif axis_deviation <= 0.2:
            axis_score = 80 + (0.2 - axis_deviation) * 200
        elif axis_deviation <= 0.3:
            axis_score = 60 + (0.3 - axis_deviation) * 200
        else:
            axis_score = max(0, 60 - (axis_deviation - 0.3) * 100)
        score += axis_score * 0.50

        return min(100, max(0, score))
