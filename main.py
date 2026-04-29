"""
文玩核桃检测与匹配系统
功能：单颗核桃拍照录入、品相自动评分、相似度匹配配对、历史藏品检索
"""

import os
import uuid
from typing import Dict, List, Optional, Tuple
from datetime import datetime

from src.preprocessing import ImageProcessor
from src.feature_extraction import FeatureExtractor
from src.database import DatabaseManager
from src.scoring import QualityScorer
from src.matching import SimilarityMatcher


class WalnutSystem:
    """
    文玩核桃系统主类
    整合所有模块功能，提供统一的接口
    """

    def __init__(self, config_path: str = 'config/config.yaml'):
        """
        初始化系统

        Args:
            config_path: 配置文件路径
        """
        self.config_path = config_path

        # 初始化各个模块
        self.image_processor = ImageProcessor(config_path)
        self.feature_extractor = FeatureExtractor(config_path)
        self.database_manager = DatabaseManager(config_path)
        self.quality_scorer = QualityScorer(config_path)
        self.similarity_matcher = SimilarityMatcher(config_path)

        print("文玩核桃检测与匹配系统初始化完成")

    def generate_walnut_id(self) -> str:
        """
        生成唯一的核桃ID

        Returns:
            核桃ID（格式：WALNUT_YYYYMMDD_UUID）
        """
        date_str = datetime.now().strftime('%Y%m%d')
        unique_id = str(uuid.uuid4())[:8].upper()
        return f"WALNUT_{date_str}_{unique_id}"

    def add_walnut(self,
                   image_path: str,
                   name: Optional[str] = None,
                   category: Optional[str] = None,
                   origin: Optional[str] = None,
                   acquisition_date: Optional[str] = None,
                   acquisition_price: Optional[float] = None,
                   description: Optional[str] = None,
                   save_processed: bool = True) -> Dict:
        """
        添加单颗核桃（拍照录入）

        Args:
            image_path: 图像文件路径
            name: 核桃名称
            category: 品类
            origin: 产地
            acquisition_date: 收购日期
            acquisition_price: 收购价格
            description: 描述
            save_processed: 是否保存处理后的图像

        Returns:
            添加结果字典
        """
        print(f"正在处理核桃图像: {image_path}")

        # 1. 图像预处理
        processed_result = self.image_processor.process_image(image_path, save_processed)

        # 2. 特征提取
        features = self.feature_extractor.extract_features(
            processed_result['enhanced'],
            processed_result['mask']
        )

        # 3. 品相评分
        scoring_result = self.quality_scorer.score_features(features)

        # 4. 生成核桃ID
        walnut_id = self.generate_walnut_id()

        # 5. 保存到数据库
        # 保存档案
        self.database_manager.add_walnut_profile(
            walnut_id=walnut_id,
            name=name,
            category=category,
            origin=origin,
            acquisition_date=acquisition_date,
            acquisition_price=acquisition_price,
            description=description,
            image_path=image_path,
            score=scoring_result['total_score'],
            grade=scoring_result['grade']
        )

        # 保存特征
        self.database_manager.add_walnut_features(
            walnut_id=walnut_id,
            deep_features=features['deep_features'],
            texture_features=features['texture_features'],
            shape_features=features['shape_features'],
            feature_dim=features['feature_dim']
        )

        # 整理结果
        result = {
            'walnut_id': walnut_id,
            'image_path': image_path,
            'scoring_result': scoring_result,
            'feature_dim': features['feature_dim'],
            'processed_images': {
                'resized': processed_result['resized'],
                'segmented': processed_result['segmented'],
                'corrected': processed_result['corrected'],
                'enhanced': processed_result['enhanced'],
                'edges': processed_result['edges']
            } if save_processed else None
        }

        print(f"核桃添加成功！ID: {walnut_id}")
        print(f"综合评分: {scoring_result['total_score']}")
        print(f"等级: {scoring_result['grade']}")

        return result

    def score_walnut(self, image_path: str) -> Dict:
        """
        对核桃图像进行品相自动评分

        Args:
            image_path: 图像文件路径

        Returns:
            评分结果字典
        """
        print(f"正在对核桃进行品相评分: {image_path}")

        # 1. 图像预处理
        processed_result = self.image_processor.process_image(image_path, save_processed=False)

        # 2. 特征提取
        features = self.feature_extractor.extract_features(
            processed_result['enhanced'],
            processed_result['mask']
        )

        # 3. 品相评分
        scoring_result = self.quality_scorer.score_features(features)

        result = {
            'total_score': scoring_result['total_score'],
            'grade': scoring_result['grade'],
            'dimension_scores': scoring_result['dimension_scores'],
            'weights': scoring_result['weights']
        }

        print(f"评分完成！")
        print(f"综合评分: {result['total_score']}")
        print(f"等级: {result['grade']}")
        print(f"各维度评分: {result['dimension_scores']}")

        return result

    def find_match(self,
                   query_image_path: str,
                   top_k: Optional[int] = None,
                   threshold: Optional[float] = None,
                   use_combined: bool = True) -> Dict:
        """
        相似度匹配配对

        Args:
            query_image_path: 查询图像路径
            top_k: 返回的最大匹配数量
            threshold: 相似度阈值
            use_combined: 是否使用组合相似度

        Returns:
            匹配结果字典
        """
        print(f"正在查找相似核桃: {query_image_path}")

        # 1. 预处理查询图像
        processed_result = self.image_processor.process_image(query_image_path, save_processed=False)

        # 2. 提取查询特征
        query_features = self.feature_extractor.extract_features(
            processed_result['enhanced'],
            processed_result['mask']
        )

        # 3. 获取数据库中所有特征
        database_features = self.database_manager.get_all_features()

        if not database_features:
            return {
                'query_image': query_image_path,
                'matches': [],
                'message': '数据库中没有核桃数据'
            }

        # 4. 查找相似核桃
        matches = self.similarity_matcher.find_similar(
            query_features['deep_features'],
            database_features,
            top_k=top_k,
            threshold=threshold,
            use_combined=use_combined
        )

        # 整理结果
        result = {
            'query_image': query_image_path,
            'query_feature_dim': query_features['feature_dim'],
            'matches': matches,
            'total_in_database': len(database_features),
            'matches_count': len(matches)
        }

        print(f"匹配完成！")
        print(f"数据库中共有 {result['total_in_database']} 颗核桃")
        print(f"找到 {result['matches_count']} 个相似核桃")

        for i, match in enumerate(matches[:5], 1):
            print(f"  匹配{i}: ID={match['walnut_id']}, 相似度={match['similarity']}, 等级={match.get('grade', '未知')}")

        return result

    def match_two_walnuts(self,
                          image_path1: str,
                          image_path2: str) -> Dict:
        """
        匹配两颗核桃是否为一对

        Args:
            image_path1: 核桃1图像路径
            image_path2: 核桃2图像路径

        Returns:
            匹配结果字典
        """
        print(f"正在匹配两颗核桃: {image_path1} vs {image_path2}")

        # 预处理两颗核桃
        processed1 = self.image_processor.process_image(image_path1, save_processed=False)
        processed2 = self.image_processor.process_image(image_path2, save_processed=False)

        # 提取特征
        features1 = self.feature_extractor.extract_features(
            processed1['enhanced'], processed1['mask']
        )
        features2 = self.feature_extractor.extract_features(
            processed2['enhanced'], processed2['mask']
        )

        # 进行匹配
        match_result = self.similarity_matcher.match_pair(
            features1['deep_features'],
            features2['deep_features'],
            features1.get('shape_features'),
            features2.get('shape_features'),
            features1.get('texture_features'),
            features2.get('texture_features')
        )

        result = {
            'image1': image_path1,
            'image2': image_path2,
            'match_result': match_result
        }

        print(f"匹配完成！")
        print(f"是否匹配: {'是' if match_result['is_match'] else '否'}")
        print(f"相似度: {match_result['similarity']}")
        print(f"匹配等级: {match_result['match_level']}")
        print(f"各维度相似度: {match_result['dimension_similarities']}")

        return result

    def search_walnuts(self,
                       name: Optional[str] = None,
                       category: Optional[str] = None,
                       origin: Optional[str] = None,
                       min_score: Optional[float] = None,
                       max_score: Optional[float] = None,
                       grade: Optional[str] = None,
                       limit: int = 100) -> List[Dict]:
        """
        历史藏品检索

        Args:
            name: 名称（模糊搜索）
            category: 品类
            origin: 产地
            min_score: 最低评分
            max_score: 最高评分
            grade: 等级
            limit: 返回数量限制

        Returns:
            符合条件的核桃列表
        """
        print("正在检索历史藏品...")

        results = self.database_manager.search_walnuts(
            name=name,
            category=category,
            origin=origin,
            min_score=min_score,
            max_score=max_score,
            grade=grade,
            limit=limit
        )

        print(f"检索完成，找到 {len(results)} 条记录")

        for i, walnut in enumerate(results[:10], 1):
            print(f"  {i}. ID={walnut['walnut_id']}, 名称={walnut.get('name', '未命名')}, "
                  f"评分={walnut.get('score')}, 等级={walnut.get('grade')}")

        return results

    def get_walnut_detail(self, walnut_id: str) -> Optional[Dict]:
        """
        获取核桃详细信息

        Args:
            walnut_id: 核桃ID

        Returns:
            核桃详细信息字典
        """
        print(f"正在获取核桃详情: {walnut_id}")

        # 获取档案信息
        profile = self.database_manager.get_walnut_profile(walnut_id)
        if profile is None:
            print(f"未找到核桃: {walnut_id}")
            return None

        # 获取特征信息
        features = self.database_manager.get_walnut_features(walnut_id)

        result = {
            'profile': profile,
            'features': features
        }

        print(f"核桃详情:")
        print(f"  ID: {profile['walnut_id']}")
        print(f"  名称: {profile.get('name', '未命名')}")
        print(f"  评分: {profile.get('score')}")
        print(f"  等级: {profile.get('grade')}")
        if features:
            print(f"  特征维度: {features.get('feature_dim')}")

        return result

    def get_statistics(self) -> Dict:
        """
        获取系统统计信息

        Returns:
            统计信息字典
        """
        print("正在获取系统统计信息...")

        stats = self.database_manager.get_statistics()

        print(f"系统统计:")
        print(f"  总藏品数: {stats['total_count']}")
        print(f"  评分统计: {stats['score_statistics']}")
        print(f"  等级分布: {stats['grade_distribution']}")

        return stats

    def update_walnut(self, walnut_id: str, **kwargs) -> bool:
        """
        更新核桃信息

        Args:
            walnut_id: 核桃ID
            **kwargs: 要更新的字段

        Returns:
            是否更新成功
        """
        print(f"正在更新核桃信息: {walnut_id}")

        success = self.database_manager.update_walnut_profile(walnut_id, **kwargs)

        if success:
            print("更新成功")
        else:
            print("更新失败或无变化")

        return success

    def delete_walnut(self, walnut_id: str) -> bool:
        """
        删除核桃

        Args:
            walnut_id: 核桃ID

        Returns:
            是否删除成功
        """
        print(f"正在删除核桃: {walnut_id}")

        success = self.database_manager.delete_walnut(walnut_id)

        if success:
            print("删除成功")
        else:
            print("删除失败")

        return success


def main():
    """
    主函数示例
    """
    print("=" * 50)
    print("文玩核桃检测与匹配系统")
    print("=" * 50)

    # 初始化系统
    system = WalnutSystem()

    # 示例：获取统计信息
    print("\n【系统统计】")
    system.get_statistics()

    print("\n系统已就绪，可以使用以下功能：")
    print("1. add_walnut() - 单颗核桃拍照录入")
    print("2. score_walnut() - 品相自动评分")
    print("3. find_match() - 相似度匹配配对")
    print("4. match_two_walnuts() - 匹配两颗核桃是否为一对")
    print("5. search_walnuts() - 历史藏品检索")
    print("6. get_walnut_detail() - 获取核桃详情")
    print("7. get_statistics() - 获取系统统计")
    print("8. update_walnut() - 更新核桃信息")
    print("9. delete_walnut() - 删除核桃")


if __name__ == '__main__':
    main()
