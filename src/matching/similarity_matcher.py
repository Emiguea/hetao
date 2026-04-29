import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy.spatial.distance import cosine, euclidean
import yaml


class SimilarityMatcher:
    """
    文玩核桃相似度匹配类
    功能：计算特征向量相似度、数据库检索、配对匹配
    """

    def __init__(self, config_path: str = 'config/config.yaml'):
        """
        初始化匹配器

        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)['matching']

        self.similarity_threshold = self.config['similarity_threshold']
        self.top_k = self.config['top_k']
        self.method = self.config['method']

    def normalize_features(self, features: np.ndarray) -> np.ndarray:
        """
        归一化特征向量

        Args:
            features: 特征向量

        Returns:
            归一化后的特征向量
        """
        # L2归一化
        norm = np.linalg.norm(features)
        if norm > 0:
            return features / norm
        return features

    def cosine_similarity(self, feat1: np.ndarray, feat2: np.ndarray) -> float:
        """
        计算余弦相似度

        Args:
            feat1: 特征向量1
            feat2: 特征向量2

        Returns:
            余弦相似度（0-1，越接近1越相似）
        """
        # 归一化
        feat1_norm = self.normalize_features(feat1)
        feat2_norm = self.normalize_features(feat2)

        # 计算点积
        dot_product = np.dot(feat1_norm, feat2_norm)

        # 确保在[0, 1]范围内
        return max(0.0, min(1.0, dot_product))

    def euclidean_similarity(self, feat1: np.ndarray, feat2: np.ndarray) -> float:
        """
        计算基于欧氏距离的相似度

        Args:
            feat1: 特征向量1
            feat2: 特征向量2

        Returns:
            相似度（0-1，越接近1越相似）
        """
        # 计算欧氏距离
        distance = euclidean(feat1, feat2)

        # 转换为相似度（使用高斯核）
        sigma = 10.0  # 带宽参数
        similarity = np.exp(-distance ** 2 / (2 * sigma ** 2))

        return float(similarity)

    def combined_similarity(self, feat1: np.ndarray, feat2: np.ndarray,
                            shape_features1: Optional[Dict] = None,
                            shape_features2: Optional[Dict] = None,
                            texture_features1: Optional[Dict] = None,
                            texture_features2: Optional[Dict] = None) -> float:
        """
        计算组合相似度（深度特征 + 形状特征 + 纹理特征）

        Args:
            feat1: 深度特征向量1
            feat2: 深度特征向量2
            shape_features1: 形状特征1
            shape_features2: 形状特征2
            texture_features1: 纹理特征1
            texture_features2: 纹理特征2

        Returns:
            组合相似度
        """
        # 深度特征相似度（权重最高）
        if self.method == 'cosine':
            deep_sim = self.cosine_similarity(feat1, feat2)
        else:
            deep_sim = self.euclidean_similarity(feat1, feat2)

        # 形状特征相似度
        shape_sim = 0.5
        if shape_features1 and shape_features2:
            shape_sim = self._calculate_shape_similarity(shape_features1, shape_features2)

        # 纹理特征相似度
        texture_sim = 0.5
        if texture_features1 and texture_features2:
            texture_sim = self._calculate_texture_similarity(texture_features1, texture_features2)

        # 加权组合
        combined_sim = (
            deep_sim * 0.7 +
            shape_sim * 0.2 +
            texture_sim * 0.1
        )

        return combined_sim

    def _calculate_shape_similarity(self, shape1: Dict, shape2: Dict) -> float:
        """
        计算形状特征相似度

        Args:
            shape1: 形状特征1
            shape2: 形状特征2

        Returns:
            形状相似度
        """
        similarities = []

        # 圆形度相似度
        if 'shape_circularity' in shape1 and 'shape_circularity' in shape2:
            c1 = shape1['shape_circularity']
            c2 = shape2['shape_circularity']
            sim = 1.0 - abs(c1 - c2)
            similarities.append(max(0.0, sim))

        # 凸性相似度
        if 'shape_convexity' in shape1 and 'shape_convexity' in shape2:
            c1 = shape1['shape_convexity']
            c2 = shape2['shape_convexity']
            sim = 1.0 - abs(c1 - c2)
            similarities.append(max(0.0, sim))

        # 宽高比相似度
        if 'shape_aspect_ratio' in shape1 and 'shape_aspect_ratio' in shape2:
            a1 = shape1['shape_aspect_ratio']
            a2 = shape2['shape_aspect_ratio']
            sim = 1.0 - min(abs(a1 - a2), 1.0)
            similarities.append(max(0.0, sim))

        # 面积相似度
        if 'shape_area' in shape1 and 'shape_area' in shape2:
            a1 = shape1['shape_area']
            a2 = shape2['shape_area']
            max_area = max(a1, a2)
            if max_area > 0:
                sim = min(a1, a2) / max_area
                similarities.append(sim)

        # Hu矩相似度
        hu_similarities = []
        for i in range(1, 8):
            key1 = f'shape_hu_{i}'
            if key1 in shape1 and key1 in shape2:
                h1 = abs(shape1[key1])
                h2 = abs(shape2[key1])
                max_val = max(h1, h2, 1e-6)
                sim = 1.0 - abs(h1 - h2) / max_val
                hu_similarities.append(max(0.0, sim))

        if hu_similarities:
            similarities.append(np.mean(hu_similarities))

        if similarities:
            return float(np.mean(similarities))
        return 0.5

    def _calculate_texture_similarity(self, texture1: Dict, texture2: Dict) -> float:
        """
        计算纹理特征相似度

        Args:
            texture1: 纹理特征1
            texture2: 纹理特征2

        Returns:
            纹理相似度
        """
        similarities = []

        # 熵相似度
        if 'texture_entropy' in texture1 and 'texture_entropy' in texture2:
            e1 = texture1['texture_entropy']
            e2 = texture2['texture_entropy']
            max_entropy = max(e1, e2, 1.0)
            sim = 1.0 - abs(e1 - e2) / max_entropy
            similarities.append(max(0.0, sim))

        # 对比度相似度
        if 'texture_contrast' in texture1 and 'texture_contrast' in texture2:
            c1 = texture1['texture_contrast']
            c2 = texture2['texture_contrast']
            max_contrast = max(c1, c2, 1.0)
            sim = 1.0 - abs(c1 - c2) / max_contrast
            similarities.append(max(0.0, sim))

        # 均匀性相似度
        if 'texture_uniformity' in texture1 and 'texture_uniformity' in texture2:
            u1 = texture1['texture_uniformity']
            u2 = texture2['texture_uniformity']
            max_uniformity = max(u1, u2, 1e-6)
            sim = 1.0 - abs(u1 - u2) / max_uniformity
            similarities.append(max(0.0, sim))

        # LBP能量相似度
        if 'texture_lbp_energy' in texture1 and 'texture_lbp_energy' in texture2:
            l1 = texture1['texture_lbp_energy']
            l2 = texture2['texture_lbp_energy']
            max_lbp = max(l1, l2, 1e-6)
            sim = 1.0 - abs(l1 - l2) / max_lbp
            similarities.append(max(0.0, sim))

        if similarities:
            return float(np.mean(similarities))
        return 0.5

    def find_similar(self,
                     query_features: np.ndarray,
                     database_features: List[Dict],
                     exclude_id: Optional[str] = None,
                     top_k: Optional[int] = None,
                     threshold: Optional[float] = None,
                     use_combined: bool = False) -> List[Dict]:
        """
        在数据库中查找相似的核桃

        Args:
            query_features: 查询特征向量
            database_features: 数据库中的特征列表
            exclude_id: 要排除的核桃ID（通常是查询核桃自身）
            top_k: 返回的最大数量
            threshold: 相似度阈值
            use_combined: 是否使用组合相似度

        Returns:
            匹配结果列表，按相似度从高到低排序
        """
        if top_k is None:
            top_k = self.top_k
        if threshold is None:
            threshold = self.similarity_threshold

        matches = []

        for item in database_features:
            # 跳过要排除的ID
            if exclude_id and item.get('walnut_id') == exclude_id:
                continue

            # 计算相似度
            if use_combined:
                similarity = self.combined_similarity(
                    query_features,
                    item['deep_features'],
                    None,  # 查询的形状特征需要额外传入
                    item.get('shape_features'),
                    None,  # 查询的纹理特征需要额外传入
                    item.get('texture_features')
                )
            else:
                if self.method == 'cosine':
                    similarity = self.cosine_similarity(query_features, item['deep_features'])
                else:
                    similarity = self.euclidean_similarity(query_features, item['deep_features'])

            # 应用阈值过滤
            if similarity >= threshold:
                matches.append({
                    'walnut_id': item.get('walnut_id'),
                    'name': item.get('name'),
                    'score': item.get('score'),
                    'grade': item.get('grade'),
                    'similarity': round(similarity, 4),
                    'deep_features': item.get('deep_features'),
                    'shape_features': item.get('shape_features'),
                    'texture_features': item.get('texture_features')
                })

        # 按相似度降序排序
        matches.sort(key=lambda x: x['similarity'], reverse=True)

        # 返回前K个
        return matches[:top_k]

    def match_pair(self,
                   features1: np.ndarray,
                   features2: np.ndarray,
                   shape_features1: Optional[Dict] = None,
                   shape_features2: Optional[Dict] = None,
                   texture_features1: Optional[Dict] = None,
                   texture_features2: Optional[Dict] = None) -> Dict:
        """
        匹配两颗核桃是否为一对

        Args:
            features1: 核桃1的深度特征
            features2: 核桃2的深度特征
            shape_features1: 核桃1的形状特征
            shape_features2: 核桃2的形状特征
            texture_features1: 核桃1的纹理特征
            texture_features2: 核桃2的纹理特征

        Returns:
            匹配结果字典
        """
        # 计算组合相似度
        similarity = self.combined_similarity(
            features1, features2,
            shape_features1, shape_features2,
            texture_features1, texture_features2
        )

        # 计算各维度相似度
        if self.method == 'cosine':
            deep_sim = self.cosine_similarity(features1, features2)
        else:
            deep_sim = self.euclidean_similarity(features1, features2)

        shape_sim = self._calculate_shape_similarity(
            shape_features1 or {}, shape_features2 or {}
        )

        texture_sim = self._calculate_texture_similarity(
            texture_features1 or {}, texture_features2 or {}
        )

        # 判断是否匹配
        is_match = similarity >= self.similarity_threshold

        # 匹配等级
        if similarity >= 0.95:
            match_level = '完美匹配'
        elif similarity >= 0.90:
            match_level = '高度匹配'
        elif similarity >= 0.85:
            match_level = '良好匹配'
        elif similarity >= 0.80:
            match_level = '一般匹配'
        else:
            match_level = '不匹配'

        return {
            'is_match': is_match,
            'similarity': round(similarity, 4),
            'match_level': match_level,
            'threshold': self.similarity_threshold,
            'dimension_similarities': {
                'deep_features': round(deep_sim, 4),
                'shape_features': round(shape_sim, 4),
                'texture_features': round(texture_sim, 4)
            }
        }

    def batch_match(self,
                    query_features: np.ndarray,
                    database_features: List[Dict],
                    batch_size: int = 100) -> List[Dict]:
        """
        批量匹配（适用于大型数据库）

        Args:
            query_features: 查询特征向量
            database_features: 数据库特征列表
            batch_size: 批处理大小

        Returns:
            匹配结果列表
        """
        all_matches = []

        # 分批处理
        for i in range(0, len(database_features), batch_size):
            batch = database_features[i:i + batch_size]
            batch_matches = self.find_similar(query_features, batch, top_k=len(batch), threshold=0.0)
            all_matches.extend(batch_matches)

        # 排序并返回前K个
        all_matches.sort(key=lambda x: x['similarity'], reverse=True)
        return all_matches[:self.top_k]

    def evaluate_matching_quality(self,
                                   matches: List[Dict],
                                   ground_truth: Optional[List[str]] = None) -> Dict:
        """
        评估匹配质量

        Args:
            matches: 匹配结果列表
            ground_truth: 真实匹配ID列表

        Returns:
            质量评估字典
        """
        if not matches:
            return {
                'avg_similarity': 0.0,
                'max_similarity': 0.0,
                'min_similarity': 0.0,
                'matches_count': 0,
                'precision': 0.0 if ground_truth else None
            }

        similarities = [m['similarity'] for m in matches]

        evaluation = {
            'avg_similarity': round(float(np.mean(similarities)), 4),
            'max_similarity': round(float(np.max(similarities)), 4),
            'min_similarity': round(float(np.min(similarities)), 4),
            'matches_count': len(matches)
        }

        # 如果有真实标签，计算精确率
        if ground_truth:
            matched_ids = [m['walnut_id'] for m in matches]
            true_positives = len(set(matched_ids) & set(ground_truth))
            precision = true_positives / len(matched_ids) if matched_ids else 0.0
            evaluation['precision'] = round(precision, 4)

        return evaluation
