import numpy as np
import cv2
from typing import Dict, Tuple, Optional, Any, List
from .base_submodel import BaseSubModel


class SizeSymmetrySubModel(BaseSubModel):
    """
    尺寸对称评分子模型（权重10%）
    评估维度：
    - 尺寸大小：核桃的实际尺寸（与标准品种对比）
    - 左右对称性：水平镜像对称度
    - 上下对称性：垂直镜像对称度
    - 中心对称性：旋转对称度
    """

    def __init__(self,
                 config_path: Optional[str] = None,
                 use_default_config: bool = True,
                 verbose: bool = False):
        """
        初始化尺寸对称评分子模型

        Args:
            config_path: 配置文件路径（可选，会自动搜索）
            use_default_config: 配置文件不存在时是否使用默认配置
            verbose: 是否输出详细信息
        """
        super().__init__(
            config_path=config_path,
            model_name='size_symmetry',
            use_default_config=use_default_config,
            verbose=verbose
        )
        self.weight = self.weights_config.get('size_symmetry', 0.10)

        self._init_standard_size_ranges()

    def _init_standard_size_ranges(self):
        """
        初始化标准尺寸范围（基于常见文玩核桃品种）
        尺寸单位：假设为像素，基于224x224图像
        """
        self.standard_size_ranges = {
            'small': {'min_radius': 60, 'max_radius': 75, 'score_base': 60},
            'medium': {'min_radius': 75, 'max_radius': 90, 'score_base': 80},
            'large': {'min_radius': 90, 'max_radius': 105, 'score_base': 100},
            'extra_large': {'min_radius': 105, 'max_radius': 120, 'score_base': 90}
        }

    def extract_features(self, image: np.ndarray, mask: Optional[np.ndarray] = None, 
                         deep_features: Optional[np.ndarray] = None) -> Dict[str, float]:
        """
        提取尺寸和对称相关特征

        Args:
            image: 输入图像（BGR格式）
            mask: 分割掩码（可选）
            deep_features: 深度特征（可选）

        Returns:
            尺寸对称特征字典
        """
        features = {}

        if mask is None:
            mask = self._auto_segment(image)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if len(contours) == 0:
            return features

        max_contour = max(contours, key=cv2.contourArea)

        size_features = self._extract_size_features(max_contour, mask)
        features.update(size_features)

        symmetry_features = self._extract_symmetry_features(image, mask, max_contour)
        features.update(symmetry_features)

        if deep_features is not None:
            deep_symmetry_features = self._compute_deep_symmetry_features(deep_features)
            features.update(deep_symmetry_features)

        return features

    def _auto_segment(self, image: np.ndarray) -> np.ndarray:
        """
        自动分割图像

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

    def _extract_size_features(self, contour: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        """
        提取尺寸特征

        Args:
            contour: 轮廓点集
            mask: 分割掩码

        Returns:
            尺寸特征字典
        """
        features = {}

        area = cv2.contourArea(contour)
        features['size_area'] = float(area)

        perimeter = cv2.arcLength(contour, True)
        features['size_perimeter'] = float(perimeter)

        x, y, w, h = cv2.boundingRect(contour)
        features['size_bounding_x'] = float(x)
        features['size_bounding_y'] = float(y)
        features['size_bounding_width'] = float(w)
        features['size_bounding_height'] = float(h)

        if h > 0:
            features['size_aspect_ratio'] = float(w / h)
        else:
            features['size_aspect_ratio'] = 1.0

        (center_x, center_y), radius = cv2.minEnclosingCircle(contour)
        features['size_center_x'] = float(center_x)
        features['size_center_y'] = float(center_y)
        features['size_radius'] = float(radius)
        features['size_diameter'] = float(radius * 2)

        moments = cv2.moments(contour)
        if moments['m00'] > 0:
            centroid_x = moments['m10'] / moments['m00']
            centroid_y = moments['m01'] / moments['m00']
            features['size_centroid_x'] = float(centroid_x)
            features['size_centroid_y'] = float(centroid_y)

            center_offset_x = centroid_x - (x + w / 2)
            center_offset_y = centroid_y - (y + h / 2)
            features['size_center_offset_x'] = float(center_offset_x)
            features['size_center_offset_y'] = float(center_offset_y)
            features['size_center_offset_magnitude'] = float(
                np.sqrt(center_offset_x ** 2 + center_offset_y ** 2)
            )

        if len(contour) >= 5:
            ellipse = cv2.fitEllipse(contour)
            (cx, cy), (major_axis, minor_axis), angle = ellipse
            features['size_ellipse_major_axis'] = float(major_axis)
            features['size_ellipse_minor_axis'] = float(minor_axis)
            features['size_ellipse_angle'] = float(angle)

            if minor_axis > 0:
                features['size_ellipse_axis_ratio'] = float(major_axis / minor_axis)
            else:
                features['size_ellipse_axis_ratio'] = 1.0

        size_category, size_score = self._classify_size(radius)
        features['size_category_score'] = float(size_score)
        features['size_category'] = float(self._size_category_to_code(size_category))

        return features

    def _classify_size(self, radius: float) -> Tuple[str, float]:
        """
        根据半径分类尺寸

        Args:
            radius: 最小外接圆半径

        Returns:
            (尺寸类别, 基础评分)
        """
        for category, range_info in self.standard_size_ranges.items():
            if range_info['min_radius'] <= radius <= range_info['max_radius']:
                range_mid = (range_info['min_radius'] + range_info['max_radius']) / 2
                deviation = abs(radius - range_mid) / (range_info['max_radius'] - range_info['min_radius'])
                adjusted_score = range_info['score_base'] * (1.0 - deviation * 0.3)
                return category, adjusted_score

        if radius < self.standard_size_ranges['small']['min_radius']:
            return 'small', 40.0
        else:
            return 'extra_large', 70.0

    def _size_category_to_code(self, category: str) -> float:
        """
        尺寸类别转换为编码

        Args:
            category: 尺寸类别

        Returns:
            数值编码
        """
        category_codes = {
            'small': 1.0,
            'medium': 2.0,
            'large': 3.0,
            'extra_large': 4.0
        }
        return category_codes.get(category, 2.0)

    def _extract_symmetry_features(self, image: np.ndarray, mask: np.ndarray,
                                     contour: np.ndarray) -> Dict[str, float]:
        """
        提取对称性特征

        Args:
            image: 输入图像
            mask: 分割掩码
            contour: 轮廓点集

        Returns:
            对称性特征字典
        """
        features = {}

        x, y, w, h = cv2.boundingRect(contour)

        roi_mask = mask[y:y+h, x:x+w]
        roi_image = image[y:y+h, x:x+w]

        if roi_mask.size == 0:
            return features

        h_symmetry = self._compute_horizontal_symmetry(roi_mask, roi_image)
        features['symmetry_horizontal'] = float(h_symmetry)

        v_symmetry = self._compute_vertical_symmetry(roi_mask, roi_image)
        features['symmetry_vertical'] = float(v_symmetry)

        contour_symmetry = self._compute_contour_symmetry(contour)
        features['symmetry_contour'] = float(contour_symmetry)

        hu_symmetry = self._compute_hu_symmetry(contour)
        features['symmetry_hu'] = float(hu_symmetry)

        overall_symmetry = (h_symmetry + v_symmetry + contour_symmetry + hu_symmetry) / 4.0
        features['symmetry_overall'] = float(overall_symmetry)

        return features

    def _compute_horizontal_symmetry(self, mask: np.ndarray, image: np.ndarray) -> float:
        """
        计算水平对称性（左右对称）

        Args:
            mask: ROI掩码
            image: ROI图像

        Returns:
            对称度 0-1
        """
        h, w = mask.shape[:2]
        if w < 10:
            return 0.5

        mid_w = w // 2

        left_mask = mask[:, :mid_w]
        right_mask = mask[:, mid_w:]

        right_mask_flipped = cv2.flip(right_mask, 1)

        min_w = min(left_mask.shape[1], right_mask_flipped.shape[1])
        left_mask_aligned = left_mask[:, :min_w]
        right_mask_aligned = right_mask_flipped[:, :min_w]

        intersection = np.logical_and(left_mask_aligned > 0, right_mask_aligned > 0)
        union = np.logical_or(left_mask_aligned > 0, right_mask_aligned > 0)

        if np.sum(union) == 0:
            mask_symmetry = 0.5
        else:
            mask_symmetry = np.sum(intersection) / np.sum(union)

        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        left_gray = gray[:, :mid_w]
        right_gray = gray[:, mid_w:]
        right_gray_flipped = cv2.flip(right_gray, 1)

        left_gray_aligned = left_gray[:, :min_w]
        right_gray_aligned = right_gray_flipped[:, :min_w]

        valid_mask = np.logical_and(left_mask_aligned > 0, right_mask_aligned > 0)

        if np.sum(valid_mask) > 0:
            left_valid = left_gray_aligned[valid_mask].astype(np.float32)
            right_valid = right_gray_aligned[valid_mask].astype(np.float32)

            if np.std(left_valid) > 0 and np.std(right_valid) > 0:
                correlation = np.corrcoef(left_valid, right_valid)[0, 1]
                if not np.isnan(correlation):
                    intensity_symmetry = (correlation + 1) / 2
                else:
                    intensity_symmetry = 0.5
            else:
                intensity_symmetry = 0.5
        else:
            intensity_symmetry = 0.5

        return mask_symmetry * 0.6 + intensity_symmetry * 0.4

    def _compute_vertical_symmetry(self, mask: np.ndarray, image: np.ndarray) -> float:
        """
        计算垂直对称性（上下对称）

        Args:
            mask: ROI掩码
            image: ROI图像

        Returns:
            对称度 0-1
        """
        h, w = mask.shape[:2]
        if h < 10:
            return 0.5

        mid_h = h // 2

        top_mask = mask[:mid_h, :]
        bottom_mask = mask[mid_h:, :]

        bottom_mask_flipped = cv2.flip(bottom_mask, 0)

        min_h = min(top_mask.shape[0], bottom_mask_flipped.shape[0])
        top_mask_aligned = top_mask[:min_h, :]
        bottom_mask_aligned = bottom_mask_flipped[:min_h, :]

        intersection = np.logical_and(top_mask_aligned > 0, bottom_mask_aligned > 0)
        union = np.logical_or(top_mask_aligned > 0, bottom_mask_aligned > 0)

        if np.sum(union) == 0:
            mask_symmetry = 0.5
        else:
            mask_symmetry = np.sum(intersection) / np.sum(union)

        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        top_gray = gray[:mid_h, :]
        bottom_gray = gray[mid_h:, :]
        bottom_gray_flipped = cv2.flip(bottom_gray, 0)

        top_gray_aligned = top_gray[:min_h, :]
        bottom_gray_aligned = bottom_gray_flipped[:min_h, :]

        valid_mask = np.logical_and(top_mask_aligned > 0, bottom_mask_aligned > 0)

        if np.sum(valid_mask) > 0:
            top_valid = top_gray_aligned[valid_mask].astype(np.float32)
            bottom_valid = bottom_gray_aligned[valid_mask].astype(np.float32)

            if np.std(top_valid) > 0 and np.std(bottom_valid) > 0:
                correlation = np.corrcoef(top_valid, bottom_valid)[0, 1]
                if not np.isnan(correlation):
                    intensity_symmetry = (correlation + 1) / 2
                else:
                    intensity_symmetry = 0.5
            else:
                intensity_symmetry = 0.5
        else:
            intensity_symmetry = 0.5

        return mask_symmetry * 0.6 + intensity_symmetry * 0.4

    def _compute_contour_symmetry(self, contour: np.ndarray) -> float:
        """
        计算轮廓对称性

        Args:
            contour: 轮廓点集

        Returns:
            对称度 0-1
        """
        if len(contour) < 10:
            return 0.5

        contour_squeezed = contour.squeeze()
        if len(contour_squeezed.shape) < 2:
            return 0.5

        moments = cv2.moments(contour)
        if moments['m00'] == 0:
            return 0.5

        centroid_x = moments['m10'] / moments['m00']
        centroid_y = moments['m01'] / moments['m00']

        centered_points = contour_squeezed - np.array([centroid_x, centroid_y])

        mirrored_h = centered_points.copy()
        mirrored_h[:, 0] = -mirrored_h[:, 0]

        mirrored_v = centered_points.copy()
        mirrored_v[:, 1] = -mirrored_v[:, 1]

        h_distances = []
        v_distances = []

        for point in centered_points:
            min_h_dist = np.min(np.linalg.norm(mirrored_h - point, axis=1))
            min_v_dist = np.min(np.linalg.norm(mirrored_v - point, axis=1))
            h_distances.append(min_h_dist)
            v_distances.append(min_v_dist)

        h_symmetry = 1.0 / (1.0 + np.mean(h_distances) / 50.0)
        v_symmetry = 1.0 / (1.0 + np.mean(v_distances) / 50.0)

        return (h_symmetry + v_symmetry) / 2.0

    def _compute_hu_symmetry(self, contour: np.ndarray) -> float:
        """
        基于Hu矩计算对称性

        Args:
            contour: 轮廓点集

        Returns:
            对称度 0-1
        """
        if len(contour) < 5:
            return 0.5

        moments = cv2.moments(contour)
        hu_moments = cv2.HuMoments(moments).flatten()

        symmetry_score = 0.5

        for i in range(4):
            hu_value = abs(hu_moments[i])
            if hu_value < 0.001:
                symmetry_score += 0.125
            elif hu_value < 0.01:
                symmetry_score += 0.075
            elif hu_value < 0.1:
                symmetry_score += 0.025

        return min(1.0, symmetry_score)

    def _compute_deep_symmetry_features(self, deep_features: np.ndarray) -> Dict[str, float]:
        """
        从深度特征中提取对称相关统计量

        Args:
            deep_features: 深度特征向量

        Returns:
            深度对称特征字典
        """
        features = {}

        half_len = len(deep_features) // 2
        first_half = deep_features[:half_len]
        second_half = deep_features[half_len:2*half_len]

        if len(first_half) > 0 and len(second_half) > 0:
            if np.std(first_half) > 0 and np.std(second_half) > 0:
                correlation = np.corrcoef(first_half, second_half)[0, 1]
                if not np.isnan(correlation):
                    features['symmetry_deep_correlation'] = float((correlation + 1) / 2)
                else:
                    features['symmetry_deep_correlation'] = 0.5
            else:
                features['symmetry_deep_correlation'] = 0.5

            diff_ratio = np.sum(np.abs(first_half - second_half)) / (np.sum(np.abs(first_half)) + 1e-10)
            features['symmetry_deep_diff_ratio'] = float(1.0 / (1.0 + diff_ratio))
        else:
            features['symmetry_deep_correlation'] = 0.5
            features['symmetry_deep_diff_ratio'] = 0.5

        return features

    def predict_score(self, features: Dict[str, float]) -> Tuple[float, Dict[str, Any]]:
        """
        预测尺寸对称评分

        Args:
            features: 尺寸对称特征字典

        Returns:
            (综合评分 0-100, 详细评分信息)
        """
        detail_scores = {}

        size_score = self._score_size(features)
        detail_scores['size'] = {
            'score': size_score,
            'weight': 0.40,
            'description': '尺寸大小 - 与标准品种对比'
        }

        horizontal_sym_score = self._score_horizontal_symmetry(features)
        detail_scores['horizontal_symmetry'] = {
            'score': horizontal_sym_score,
            'weight': 0.20,
            'description': '左右对称性 - 水平镜像对称度'
        }

        vertical_sym_score = self._score_vertical_symmetry(features)
        detail_scores['vertical_symmetry'] = {
            'score': vertical_sym_score,
            'weight': 0.20,
            'description': '上下对称性 - 垂直镜像对称度'
        }

        overall_sym_score = self._score_overall_symmetry(features)
        detail_scores['overall_symmetry'] = {
            'score': overall_sym_score,
            'weight': 0.20,
            'description': '综合对称性 - 整体对称度评估'
        }

        total_score = (
            size_score * 0.40 +
            horizontal_sym_score * 0.20 +
            vertical_sym_score * 0.20 +
            overall_sym_score * 0.20
        )

        total_score = min(100.0, max(0.0, total_score))

        detail_info = {
            'dimension': 'size_symmetry',
            'dimension_name': '尺寸对称',
            'weight': self.weight,
            'total_score': round(total_score, 2),
            'sub_scores': detail_scores,
            'features_used': list(features.keys())
        }

        return round(total_score, 2), detail_info

    def _score_size(self, features: Dict[str, float]) -> float:
        """
        计算尺寸大小评分

        Args:
            features: 特征字典

        Returns:
            评分 0-100
        """
        score = 50.0

        category_score = features.get('size_category_score', 70.0)
        score += category_score * 0.50

        radius = features.get('size_radius', 80)
        if 80 <= radius <= 100:
            radius_score = 100
        elif 70 <= radius <= 110:
            if radius < 80:
                radius_score = 75 + (radius - 70) * 2.5
            else:
                radius_score = 75 + (110 - radius) * 1.25
        elif 60 <= radius <= 120:
            if radius < 70:
                radius_score = 50 + (radius - 60) * 2.5
            else:
                radius_score = 50 + (120 - radius) * 1.25
        else:
            radius_score = max(0, 40 - abs(radius - 90) * 0.5)
        score += radius_score * 0.30

        center_offset = features.get('size_center_offset_magnitude', 5.0)
        if center_offset <= 3.0:
            offset_score = 100
        elif center_offset <= 8.0:
            offset_score = 85 - (center_offset - 3.0) * 3
        elif center_offset <= 15.0:
            offset_score = 70 - (center_offset - 8.0) * 2
        else:
            offset_score = max(0, 56 - (center_offset - 15.0) * 1)
        score += offset_score * 0.20

        return min(100, max(0, score))

    def _score_horizontal_symmetry(self, features: Dict[str, float]) -> float:
        """
        计算左右对称性评分

        Args:
            features: 特征字典

        Returns:
            评分 0-100
        """
        h_symmetry = features.get('symmetry_horizontal', 0.5)

        if h_symmetry >= 0.90:
            score = 100
        elif h_symmetry >= 0.80:
            score = 85 + (h_symmetry - 0.80) * 150
        elif h_symmetry >= 0.70:
            score = 70 + (h_symmetry - 0.70) * 150
        elif h_symmetry >= 0.50:
            score = 50 + (h_symmetry - 0.50) * 100
        else:
            score = max(0, 50 - (0.50 - h_symmetry) * 100)

        return score

    def _score_vertical_symmetry(self, features: Dict[str, float]) -> float:
        """
        计算上下对称性评分

        Args:
            features: 特征字典

        Returns:
            评分 0-100
        """
        v_symmetry = features.get('symmetry_vertical', 0.5)

        if v_symmetry >= 0.85:
            score = 100
        elif v_symmetry >= 0.75:
            score = 80 + (v_symmetry - 0.75) * 200
        elif v_symmetry >= 0.60:
            score = 60 + (v_symmetry - 0.60) * 133
        else:
            score = max(0, 60 - (0.60 - v_symmetry) * 100)

        return score

    def _score_overall_symmetry(self, features: Dict[str, float]) -> float:
        """
        计算综合对称性评分

        Args:
            features: 特征字典

        Returns:
            评分 0-100
        """
        overall = features.get('symmetry_overall', 0.5)
        contour = features.get('symmetry_contour', 0.5)
        hu = features.get('symmetry_hu', 0.5)

        combined = overall * 0.5 + contour * 0.3 + hu * 0.2

        if combined >= 0.88:
            score = 100
        elif combined >= 0.78:
            score = 85 + (combined - 0.78) * 150
        elif combined >= 0.65:
            score = 65 + (combined - 0.65) * 154
        else:
            score = max(0, 65 - (0.65 - combined) * 100)

        return score
