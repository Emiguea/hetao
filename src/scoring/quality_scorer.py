import numpy as np
from typing import Dict, Tuple, Optional
import yaml


class QualityScorer:
    """
    文玩核桃品相评分类
    功能：根据形状规整度、纹理丰富度、对称性、尺寸大小等特征进行综合评分
    """

    def __init__(self, config_path: str = 'config/config.yaml'):
        """
        初始化评分器

        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)['scoring']

        self.weights = self.config['weights']
        self.grades = self.config['grades']

    def score_shape(self, shape_features: Dict) -> float:
        """
        计算形状规整度评分

        Args:
            shape_features: 形状特征字典

        Returns:
            形状评分（0-100）
        """
        score = 50.0  # 基础分

        # 圆形度评分（越接近1越好）
        if 'shape_circularity' in shape_features:
            circularity = shape_features['shape_circularity']
            # 圆形度0.7-1.0为优秀
            if circularity >= 0.9:
                circularity_score = 100
            elif circularity >= 0.8:
                circularity_score = 80 + (circularity - 0.8) * 200
            elif circularity >= 0.7:
                circularity_score = 60 + (circularity - 0.7) * 200
            else:
                circularity_score = max(0, 60 - (0.7 - circularity) * 100)
            score += circularity_score * 0.4
        else:
            score += 50 * 0.4

        # 凸性评分（越接近1越好）
        if 'shape_convexity' in shape_features:
            convexity = shape_features['shape_convexity']
            # 凸性0.85-1.0为优秀
            if convexity >= 0.95:
                convexity_score = 100
            elif convexity >= 0.9:
                convexity_score = 80 + (convexity - 0.9) * 400
            elif convexity >= 0.85:
                convexity_score = 60 + (convexity - 0.85) * 400
            else:
                convexity_score = max(0, 60 - (0.85 - convexity) * 100)
            score += convexity_score * 0.3
        else:
            score += 50 * 0.3

        # 椭圆离心率评分（越低越圆）
        if 'shape_eccentricity' in shape_features:
            eccentricity = shape_features['shape_eccentricity']
            # 离心率0-0.3为优秀
            if eccentricity <= 0.1:
                eccentricity_score = 100
            elif eccentricity <= 0.2:
                eccentricity_score = 90 - (eccentricity - 0.1) * 100
            elif eccentricity <= 0.3:
                eccentricity_score = 80 - (eccentricity - 0.2) * 100
            else:
                eccentricity_score = max(0, 80 - (eccentricity - 0.3) * 50)
            score += eccentricity_score * 0.3
        else:
            score += 50 * 0.3

        return min(100, max(0, score))

    def score_texture(self, texture_features: Dict, deep_features: Optional[np.ndarray] = None) -> float:
        """
        计算纹理丰富度评分

        Args:
            texture_features: 纹理特征字典
            deep_features: 深度特征（可选）

        Returns:
            纹理评分（0-100）
        """
        score = 50.0  # 基础分

        # 纹理熵评分（熵越高纹理越丰富）
        if 'texture_entropy' in texture_features:
            entropy = texture_features['texture_entropy']
            # 熵5-8为优秀
            if entropy >= 7.5:
                entropy_score = 100
            elif entropy >= 6.5:
                entropy_score = 80 + (entropy - 6.5) * 20
            elif entropy >= 5.0:
                entropy_score = 60 + (entropy - 5.0) * 13.33
            else:
                entropy_score = max(0, 60 - (5.0 - entropy) * 10)
            score += entropy_score * 0.35
        else:
            score += 50 * 0.35

        # 纹理对比度评分（适中为好）
        if 'texture_contrast' in texture_features:
            contrast = texture_features['texture_contrast']
            # 对比度1000-3000为优秀
            if 1500 <= contrast <= 2500:
                contrast_score = 100
            elif 1000 <= contrast <= 3000:
                if contrast < 1500:
                    contrast_score = 80 + (contrast - 1000) * 0.04
                else:
                    contrast_score = 80 + (3000 - contrast) * 0.04
            else:
                contrast_score = max(0, 80 - abs(contrast - 2000) * 0.02)
            score += contrast_score * 0.25
        else:
            score += 50 * 0.25

        # 纹理均匀性评分（适中为好）
        if 'texture_uniformity' in texture_features:
            uniformity = texture_features['texture_uniformity']
            # 均匀性0.02-0.08为优秀
            if 0.04 <= uniformity <= 0.06:
                uniformity_score = 100
            elif 0.02 <= uniformity <= 0.08:
                if uniformity < 0.04:
                    uniformity_score = 80 + (uniformity - 0.02) * 1000
                else:
                    uniformity_score = 80 + (0.08 - uniformity) * 1000
            else:
                uniformity_score = max(0, 80 - abs(uniformity - 0.05) * 500)
            score += uniformity_score * 0.2
        else:
            score += 50 * 0.2

        # LBP能量评分（适中为好）
        if 'texture_lbp_energy' in texture_features:
            lbp_energy = texture_features['texture_lbp_energy']
            # LBP能量0.02-0.06为优秀
            if 0.03 <= lbp_energy <= 0.05:
                lbp_score = 100
            elif 0.02 <= lbp_energy <= 0.06:
                if lbp_energy < 0.03:
                    lbp_score = 80 + (lbp_energy - 0.02) * 2000
                else:
                    lbp_score = 80 + (0.06 - lbp_energy) * 2000
            else:
                lbp_score = max(0, 80 - abs(lbp_energy - 0.04) * 1000)
            score += lbp_score * 0.2
        else:
            score += 50 * 0.2

        # 如果有深度特征，可以使用深度特征的方差来增强纹理评分
        if deep_features is not None:
            deep_std = np.std(deep_features)
            # 深度特征的标准差在一定范围内表示纹理丰富
            if 0.1 <= deep_std <= 0.3:
                deep_score = 90
            elif 0.05 <= deep_std <= 0.4:
                deep_score = 75
            else:
                deep_score = 50
            # 深度特征作为微调项
            score = score * 0.95 + deep_score * 0.05

        return min(100, max(0, score))

    def score_symmetry(self, shape_features: Dict, deep_features: Optional[np.ndarray] = None) -> float:
        """
        计算对称性评分

        Args:
            shape_features: 形状特征字典
            deep_features: 深度特征（可选）

        Returns:
            对称性评分（0-100）
        """
        score = 50.0  # 基础分

        # 宽高比评分（接近1越好）
        if 'shape_aspect_ratio' in shape_features:
            aspect_ratio = shape_features['shape_aspect_ratio']
            # 宽高比0.9-1.1为优秀
            if 0.95 <= aspect_ratio <= 1.05:
                aspect_score = 100
            elif 0.9 <= aspect_ratio <= 1.1:
                if aspect_ratio < 0.95:
                    aspect_score = 80 + (aspect_ratio - 0.9) * 400
                else:
                    aspect_score = 80 + (1.1 - aspect_ratio) * 400
            else:
                aspect_score = max(0, 80 - abs(aspect_ratio - 1.0) * 100)
            score += aspect_score * 0.4
        else:
            score += 50 * 0.4

        # 椭圆长短轴比评分（接近1越好）
        if 'shape_ellipse_major_axis' in shape_features and 'shape_ellipse_minor_axis' in shape_features:
            major_axis = shape_features['shape_ellipse_major_axis']
            minor_axis = shape_features['shape_ellipse_minor_axis']

            if minor_axis > 0:
                axis_ratio = major_axis / minor_axis
                # 轴比0.9-1.1为优秀
                if 0.95 <= axis_ratio <= 1.05:
                    axis_score = 100
                elif 0.9 <= axis_ratio <= 1.1:
                    if axis_ratio < 0.95:
                        axis_score = 80 + (axis_ratio - 0.9) * 400
                    else:
                        axis_score = 80 + (1.1 - axis_ratio) * 400
                else:
                    axis_score = max(0, 80 - abs(axis_ratio - 1.0) * 100)
                score += axis_score * 0.4
            else:
                score += 50 * 0.4
        else:
            score += 50 * 0.4

        # Hu矩的对称性（基于Hu矩的前两个矩）
        hu_symmetry_score = 50.0
        for i in range(1, 5):  # 检查Hu1到Hu4的对称性
            key = f'shape_hu_{i}'
            if key in shape_features:
                hu_value = abs(shape_features[key])
                # Hu矩值越小表示越对称
                if hu_value < 0.001:
                    hu_symmetry_score += 25
                elif hu_value < 0.01:
                    hu_symmetry_score += 15
                elif hu_value < 0.1:
                    hu_symmetry_score += 5
        score += (hu_symmetry_score / 100) * 20

        return min(100, max(0, score))

    def score_size(self, shape_features: Dict) -> float:
        """
        计算尺寸大小评分

        Args:
            shape_features: 形状特征字典

        Returns:
            尺寸评分（0-100）
        """
        score = 50.0  # 基础分

        # 面积评分
        if 'shape_area' in shape_features:
            area = shape_features['shape_area']
            # 假设图像尺寸为224x224，核桃面积在15000-35000为优秀
            if 20000 <= area <= 30000:
                area_score = 100
            elif 15000 <= area <= 35000:
                if area < 20000:
                    area_score = 80 + (area - 15000) * 0.004
                else:
                    area_score = 80 + (35000 - area) * 0.004
            else:
                area_score = max(0, 80 - abs(area - 25000) * 0.002)
            score += area_score * 0.5
        else:
            score += 50 * 0.5

        # 半径评分
        if 'shape_radius' in shape_features:
            radius = shape_features['shape_radius']
            # 半径70-100为优秀
            if 80 <= radius <= 95:
                radius_score = 100
            elif 70 <= radius <= 105:
                if radius < 80:
                    radius_score = 80 + (radius - 70) * 2
                else:
                    radius_score = 80 + (105 - radius) * 2
            else:
                radius_score = max(0, 80 - abs(radius - 87.5) * 1)
            score += radius_score * 0.5
        else:
            score += 50 * 0.5

        return min(100, max(0, score))

    def calculate_total_score(self,
                              shape_features: Dict,
                              texture_features: Dict,
                              deep_features: Optional[np.ndarray] = None) -> Tuple[float, Dict, str]:
        """
        计算综合评分

        Args:
            shape_features: 形状特征字典
            texture_features: 纹理特征字典
            deep_features: 深度特征（可选）

        Returns:
            (综合评分, 各维度评分字典, 等级)
        """
        # 计算各维度评分
        shape_score = self.score_shape(shape_features)
        texture_score = self.score_texture(texture_features, deep_features)
        symmetry_score = self.score_symmetry(shape_features, deep_features)
        size_score = self.score_size(shape_features)

        # 计算加权总分
        total_score = (
            shape_score * self.weights['shape'] +
            texture_score * self.weights['texture'] +
            symmetry_score * self.weights['symmetry'] +
            size_score * self.weights['size']
        )

        # 确定等级
        grade = self.get_grade(total_score)

        # 整理各维度评分
        dimension_scores = {
            'shape': shape_score,
            'texture': texture_score,
            'symmetry': symmetry_score,
            'size': size_score,
            'total': total_score
        }

        return round(total_score, 2), dimension_scores, grade

    def get_grade(self, score: float) -> str:
        """
        根据评分确定等级

        Args:
            score: 综合评分

        Returns:
            等级名称
        """
        # 按评分从高到低排序
        sorted_grades = sorted(self.grades, key=lambda x: x['min_score'], reverse=True)

        for grade_info in sorted_grades:
            if score >= grade_info['min_score']:
                return grade_info['name']

        return sorted_grades[-1]['name']

    def score_features(self, features: Dict) -> Dict:
        """
        对特征字典进行评分

        Args:
            features: 特征字典（包含shape_features, texture_features, deep_features）

        Returns:
            评分结果字典
        """
        shape_features = features.get('shape_features', {})
        texture_features = features.get('texture_features', {})
        deep_features = features.get('deep_features', None)

        total_score, dimension_scores, grade = self.calculate_total_score(
            shape_features, texture_features, deep_features
        )

        return {
            'total_score': total_score,
            'dimension_scores': dimension_scores,
            'grade': grade,
            'weights': self.weights
        }
