import sqlite3
import numpy as np
import json
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
import os
import yaml


class DatabaseManager:
    """
    文玩核桃数据库管理类
    功能：SQLite数据库连接、表创建、特征向量存储、核桃档案管理、数据检索
    """

    def __init__(self, config_path: str = 'config/config.yaml'):
        """
        初始化数据库管理器

        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)['database']

        self.db_path = self.config['db_path']
        self.feature_table = self.config['feature_table']
        self.profile_table = self.config['profile_table']

        # 确保数据库目录存在
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)

        # 初始化数据库
        self._init_database()

    def _get_connection(self) -> sqlite3.Connection:
        """
        获取数据库连接

        Returns:
            SQLite连接对象
        """
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_database(self) -> None:
        """
        初始化数据库，创建必要的表
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        # 创建核桃档案表
        cursor.execute(f'''
            CREATE TABLE IF NOT EXISTS {self.profile_table} (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                walnut_id TEXT UNIQUE NOT NULL,
                name TEXT,
                category TEXT,
                origin TEXT,
                acquisition_date TEXT,
                acquisition_price REAL,
                description TEXT,
                image_path TEXT,
                score REAL,
                grade TEXT,
                texture_score REAL,
                shape_score REAL,
                cortex_score REAL,
                size_symmetry_score REAL,
                multi_dim_score REAL,
                multi_dim_grade TEXT,
                is_artificial_aging INTEGER DEFAULT 0,
                aging_type TEXT,
                aging_risk_level TEXT,
                aging_confidence REAL,
                aging_warnings TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # 创建特征向量表
        cursor.execute(f'''
            CREATE TABLE IF NOT EXISTS {self.feature_table} (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                walnut_id TEXT NOT NULL,
                deep_features BLOB NOT NULL,
                texture_features TEXT,
                shape_features TEXT,
                cortex_features TEXT,
                size_symmetry_features TEXT,
                feature_dim INTEGER,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (walnut_id) REFERENCES {self.profile_table}(walnut_id) ON DELETE CASCADE
            )
        ''')

        # 创建评分历史表（用于跟踪评分变更）
        cursor.execute(f'''
            CREATE TABLE IF NOT EXISTS scoring_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                walnut_id TEXT NOT NULL,
                score_type TEXT,
                old_score REAL,
                new_score REAL,
                old_grade TEXT,
                new_grade TEXT,
                score_details TEXT,
                changed_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (walnut_id) REFERENCES {self.profile_table}(walnut_id) ON DELETE CASCADE
            )
        ''')

        # 创建索引以提高查询性能
        cursor.execute(f'CREATE INDEX IF NOT EXISTS idx_walnut_id ON {self.profile_table}(walnut_id)')
        cursor.execute(f'CREATE INDEX IF NOT EXISTS idx_score ON {self.profile_table}(score)')
        cursor.execute(f'CREATE INDEX IF NOT EXISTS idx_grade ON {self.profile_table}(grade)')
        cursor.execute(f'CREATE INDEX IF NOT EXISTS idx_multi_dim_score ON {self.profile_table}(multi_dim_score)')
        cursor.execute(f'CREATE INDEX IF NOT EXISTS idx_aging_risk ON {self.profile_table}(aging_risk_level)')

        conn.commit()
        conn.close()

    def _serialize_features(self, features: np.ndarray) -> bytes:
        """
        序列化特征向量为二进制数据

        Args:
            features: 特征向量

        Returns:
            二进制数据
        """
        return features.tobytes()

    def _deserialize_features(self, data: bytes, feature_dim: int) -> np.ndarray:
        """
        反序列化二进制数据为特征向量

        Args:
            data: 二进制数据
            feature_dim: 特征维度

        Returns:
            特征向量（1D数组）
        """
        features = np.frombuffer(data, dtype=np.float32)
        expected_length = feature_dim
        actual_length = len(features)

        if actual_length != expected_length:
            raise ValueError(
                f"特征维度不匹配：期望 {expected_length} 个元素，实际 {actual_length} 个元素。"
                f"请检查存储时的特征维度是否正确。"
            )

        return features

    def _dict_to_json(self, data: Dict) -> str:
        """
        字典转换为JSON字符串

        Args:
            data: 字典数据

        Returns:
            JSON字符串
        """
        return json.dumps(data, ensure_ascii=False)

    def _json_to_dict(self, json_str: str) -> Dict:
        """
        JSON字符串转换为字典

        Args:
            json_str: JSON字符串

        Returns:
            字典数据
        """
        if json_str is None:
            return {}
        return json.loads(json_str)

    def add_walnut_profile(self,
                           walnut_id: str,
                           name: Optional[str] = None,
                           category: Optional[str] = None,
                           origin: Optional[str] = None,
                           acquisition_date: Optional[str] = None,
                           acquisition_price: Optional[float] = None,
                           description: Optional[str] = None,
                           image_path: Optional[str] = None,
                           score: Optional[float] = None,
                           grade: Optional[str] = None,
                           texture_score: Optional[float] = None,
                           shape_score: Optional[float] = None,
                           cortex_score: Optional[float] = None,
                           size_symmetry_score: Optional[float] = None,
                           multi_dim_score: Optional[float] = None,
                           multi_dim_grade: Optional[str] = None,
                           is_artificial_aging: Optional[bool] = None,
                           aging_type: Optional[str] = None,
                           aging_risk_level: Optional[str] = None,
                           aging_confidence: Optional[float] = None,
                           aging_warnings: Optional[List[str]] = None) -> int:
        """
        添加核桃档案

        Args:
            walnut_id: 核桃唯一标识
            name: 名称
            category: 品类
            origin: 产地
            acquisition_date: 收购日期
            acquisition_price: 收购价格
            description: 描述
            image_path: 图像路径
            score: 传统单维评分
            grade: 传统单维等级
            texture_score: 纹路评分
            shape_score: 形状评分
            cortex_score: 皮质评分
            size_symmetry_score: 尺寸对称评分
            multi_dim_score: 多维综合评分
            multi_dim_grade: 多维综合等级
            is_artificial_aging: 是否人工做旧
            aging_type: 做旧类型
            aging_risk_level: 风险等级
            aging_confidence: 置信度
            aging_warnings: 风险警告列表

        Returns:
            插入的记录ID
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        aging_warnings_json = None
        if aging_warnings:
            aging_warnings_json = self._dict_to_json(aging_warnings)

        is_artificial_int = 1 if is_artificial_aging else 0 if is_artificial_aging is not None else None

        try:
            cursor.execute(f'''
                INSERT INTO {self.profile_table}
                (walnut_id, name, category, origin, acquisition_date, 
                 acquisition_price, description, image_path, score, grade,
                 texture_score, shape_score, cortex_score, size_symmetry_score,
                 multi_dim_score, multi_dim_grade,
                 is_artificial_aging, aging_type, aging_risk_level, aging_confidence, aging_warnings,
                 created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                walnut_id, name, category, origin, acquisition_date,
                acquisition_price, description, image_path, score, grade,
                texture_score, shape_score, cortex_score, size_symmetry_score,
                multi_dim_score, multi_dim_grade,
                is_artificial_int, aging_type, aging_risk_level, aging_confidence, aging_warnings_json,
                datetime.now().isoformat(), datetime.now().isoformat()
            ))

            profile_id = cursor.lastrowid
            conn.commit()
            return profile_id

        except sqlite3.IntegrityError:
            conn.rollback()
            raise ValueError(f"核桃ID已存在: {walnut_id}")

        finally:
            conn.close()

    def add_walnut_features(self,
                            walnut_id: str,
                            deep_features: np.ndarray,
                            texture_features: Optional[Dict] = None,
                            shape_features: Optional[Dict] = None,
                            cortex_features: Optional[Dict] = None,
                            size_symmetry_features: Optional[Dict] = None,
                            feature_dim: Optional[int] = None) -> int:
        """
        添加核桃特征向量

        Args:
            walnut_id: 核桃唯一标识
            deep_features: 深度特征向量
            texture_features: 纹理/纹路特征字典
            shape_features: 形状特征字典
            cortex_features: 皮质特征字典
            size_symmetry_features: 尺寸对称特征字典
            feature_dim: 特征维度

        Returns:
            插入的记录ID
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        deep_features_blob = self._serialize_features(deep_features.astype(np.float32))
        texture_features_json = self._dict_to_json(texture_features) if texture_features else None
        shape_features_json = self._dict_to_json(shape_features) if shape_features else None
        cortex_features_json = self._dict_to_json(cortex_features) if cortex_features else None
        size_symmetry_features_json = self._dict_to_json(size_symmetry_features) if size_symmetry_features else None

        if feature_dim is None:
            feature_dim = len(deep_features)

        try:
            cursor.execute(f'''
                INSERT INTO {self.feature_table}
                (walnut_id, deep_features, texture_features, shape_features, 
                 cortex_features, size_symmetry_features, feature_dim, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                walnut_id, deep_features_blob, texture_features_json,
                shape_features_json, cortex_features_json, size_symmetry_features_json,
                feature_dim, datetime.now().isoformat()
            ))

            feature_id = cursor.lastrowid
            conn.commit()
            return feature_id

        except sqlite3.IntegrityError:
            conn.rollback()
            raise ValueError(f"无法添加特征，核桃ID不存在: {walnut_id}")

        finally:
            conn.close()

    def get_walnut_profile(self, walnut_id: str) -> Optional[Dict]:
        """
        获取核桃档案

        Args:
            walnut_id: 核桃唯一标识

        Returns:
            核桃档案字典，不存在则返回None
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute(f'''
            SELECT * FROM {self.profile_table} WHERE walnut_id = ?
        ''', (walnut_id,))

        row = cursor.fetchone()
        conn.close()

        if row is None:
            return None

        return dict(row)

    def get_walnut_features(self, walnut_id: str) -> Optional[Dict]:
        """
        获取核桃特征向量

        Args:
            walnut_id: 核桃唯一标识

        Returns:
            特征字典，不存在则返回None
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute(f'''
            SELECT * FROM {self.feature_table} WHERE walnut_id = ?
            ORDER BY created_at DESC LIMIT 1
        ''', (walnut_id,))

        row = cursor.fetchone()
        conn.close()

        if row is None:
            return None

        row_dict = dict(row)
        feature_dim = row_dict['feature_dim']

        row_dict['deep_features'] = self._deserialize_features(
            row_dict['deep_features'], feature_dim
        )

        row_dict['texture_features'] = self._json_to_dict(row_dict['texture_features'])
        row_dict['shape_features'] = self._json_to_dict(row_dict['shape_features'])
        row_dict['cortex_features'] = self._json_to_dict(row_dict.get('cortex_features'))
        row_dict['size_symmetry_features'] = self._json_to_dict(row_dict.get('size_symmetry_features'))

        return row_dict

    def get_all_walnut_ids(self) -> List[str]:
        """
        获取所有核桃ID

        Returns:
            核桃ID列表
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute(f'''
            SELECT walnut_id FROM {self.profile_table} ORDER BY created_at DESC
        ''')

        rows = cursor.fetchall()
        conn.close()

        return [row['walnut_id'] for row in rows]

    def get_all_features(self) -> List[Dict]:
        """
        获取所有核桃的特征向量

        Returns:
            特征字典列表
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute(f'''
            SELECT f.*, p.name, p.score, p.grade,
                   p.texture_score, p.shape_score, p.cortex_score, p.size_symmetry_score,
                   p.multi_dim_score, p.multi_dim_grade,
                   p.is_artificial_aging, p.aging_type, p.aging_risk_level
            FROM {self.feature_table} f
            JOIN {self.profile_table} p ON f.walnut_id = p.walnut_id
            ORDER BY f.created_at DESC
        ''')

        rows = cursor.fetchall()
        conn.close()

        features_list = []
        for row in rows:
            row_dict = dict(row)
            feature_dim = row_dict['feature_dim']

            row_dict['deep_features'] = self._deserialize_features(
                row_dict['deep_features'], feature_dim
            )

            row_dict['texture_features'] = self._json_to_dict(row_dict['texture_features'])
            row_dict['shape_features'] = self._json_to_dict(row_dict['shape_features'])
            row_dict['cortex_features'] = self._json_to_dict(row_dict.get('cortex_features'))
            row_dict['size_symmetry_features'] = self._json_to_dict(row_dict.get('size_symmetry_features'))

            features_list.append(row_dict)

        return features_list

    def update_walnut_profile(self, walnut_id: str, **kwargs) -> bool:
        """
        更新核桃档案

        Args:
            walnut_id: 核桃唯一标识
            **kwargs: 要更新的字段和值

        Returns:
            是否更新成功
        """
        allowed_fields = [
            'name', 'category', 'origin', 'acquisition_date',
            'acquisition_price', 'description', 'image_path', 'score', 'grade',
            'texture_score', 'shape_score', 'cortex_score', 'size_symmetry_score',
            'multi_dim_score', 'multi_dim_grade',
            'is_artificial_aging', 'aging_type', 'aging_risk_level',
            'aging_confidence', 'aging_warnings'
        ]

        update_fields = {k: v for k, v in kwargs.items() if k in allowed_fields}

        if 'is_artificial_aging' in update_fields:
            update_fields['is_artificial_aging'] = 1 if update_fields['is_artificial_aging'] else 0

        if 'aging_warnings' in update_fields and isinstance(update_fields['aging_warnings'], list):
            update_fields['aging_warnings'] = self._dict_to_json(update_fields['aging_warnings'])

        if not update_fields:
            return False

        update_fields['updated_at'] = datetime.now().isoformat()

        set_clause = ', '.join([f"{k} = ?" for k in update_fields.keys()])
        values = list(update_fields.values()) + [walnut_id]

        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute(f'''
            UPDATE {self.profile_table} SET {set_clause} WHERE walnut_id = ?
        ''', values)

        rows_affected = cursor.rowcount
        conn.commit()
        conn.close()

        return rows_affected > 0

    def update_multi_dim_score(self,
                                walnut_id: str,
                                multi_dim_score: float,
                                multi_dim_grade: str,
                                texture_score: Optional[float] = None,
                                shape_score: Optional[float] = None,
                                cortex_score: Optional[float] = None,
                                size_symmetry_score: Optional[float] = None,
                                aging_detection: Optional[Dict] = None) -> bool:
        """
        更新多维评分结果

        Args:
            walnut_id: 核桃唯一标识
            multi_dim_score: 多维综合评分
            multi_dim_grade: 多维综合等级
            texture_score: 纹路评分
            shape_score: 形状评分
            cortex_score: 皮质评分
            size_symmetry_score: 尺寸对称评分
            aging_detection: 做旧检测结果字典

        Returns:
            是否更新成功
        """
        update_fields = {
            'multi_dim_score': multi_dim_score,
            'multi_dim_grade': multi_dim_grade
        }

        if texture_score is not None:
            update_fields['texture_score'] = texture_score
        if shape_score is not None:
            update_fields['shape_score'] = shape_score
        if cortex_score is not None:
            update_fields['cortex_score'] = cortex_score
        if size_symmetry_score is not None:
            update_fields['size_symmetry_score'] = size_symmetry_score

        if aging_detection:
            update_fields['is_artificial_aging'] = 1 if aging_detection.get('is_artificial', False) else 0
            update_fields['aging_type'] = aging_detection.get('aging_type')
            update_fields['aging_risk_level'] = aging_detection.get('risk_level')
            update_fields['aging_confidence'] = aging_detection.get('confidence')
            if aging_detection.get('warnings'):
                update_fields['aging_warnings'] = self._dict_to_json(aging_detection['warnings'])

        return self.update_walnut_profile(walnut_id, **update_fields)

    def add_scoring_history(self,
                            walnut_id: str,
                            score_type: str,
                            old_score: Optional[float] = None,
                            new_score: Optional[float] = None,
                            old_grade: Optional[str] = None,
                            new_grade: Optional[str] = None,
                            score_details: Optional[Dict] = None) -> int:
        """
        添加评分历史记录

        Args:
            walnut_id: 核桃唯一标识
            score_type: 评分类型（'traditional' 或 'multi_dim'）
            old_score: 旧评分
            new_score: 新评分
            old_grade: 旧等级
            new_grade: 新等级
            score_details: 评分详情字典

        Returns:
            插入的记录ID
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        details_json = None
        if score_details:
            details_json = self._dict_to_json(score_details)

        try:
            cursor.execute('''
                INSERT INTO scoring_history
                (walnut_id, score_type, old_score, new_score, old_grade, new_grade, score_details, changed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                walnut_id, score_type, old_score, new_score,
                old_grade, new_grade, details_json, datetime.now().isoformat()
            ))

            history_id = cursor.lastrowid
            conn.commit()
            return history_id

        except sqlite3.IntegrityError:
            conn.rollback()
            raise ValueError(f"无法添加评分历史，核桃ID不存在: {walnut_id}")

        finally:
            conn.close()

    def get_scoring_history(self, walnut_id: str, limit: int = 50) -> List[Dict]:
        """
        获取核桃的评分历史

        Args:
            walnut_id: 核桃唯一标识
            limit: 返回记录数量限制

        Returns:
            评分历史列表
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute('''
            SELECT * FROM scoring_history 
            WHERE walnut_id = ? 
            ORDER BY changed_at DESC 
            LIMIT ?
        ''', (walnut_id, limit))

        rows = cursor.fetchall()
        conn.close()

        history_list = []
        for row in rows:
            row_dict = dict(row)
            if row_dict.get('score_details'):
                row_dict['score_details'] = self._json_to_dict(row_dict['score_details'])
            history_list.append(row_dict)

        return history_list

    def delete_walnut(self, walnut_id: str) -> bool:
        """
        删除核桃（包括档案和特征）

        Args:
            walnut_id: 核桃唯一标识

        Returns:
            是否删除成功
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        # 先删除特征（外键约束）
        cursor.execute(f'''
            DELETE FROM {self.feature_table} WHERE walnut_id = ?
        ''', (walnut_id,))

        # 删除档案
        cursor.execute(f'''
            DELETE FROM {self.profile_table} WHERE walnut_id = ?
        ''', (walnut_id,))

        rows_affected = cursor.rowcount
        conn.commit()
        conn.close()

        return rows_affected > 0

    def search_walnuts(self,
                       name: Optional[str] = None,
                       category: Optional[str] = None,
                       origin: Optional[str] = None,
                       min_score: Optional[float] = None,
                       max_score: Optional[float] = None,
                       grade: Optional[str] = None,
                       limit: int = 100) -> List[Dict]:
        """
        搜索核桃档案

        Args:
            name: 名称（模糊搜索）
            category: 品类
            origin: 产地
            min_score: 最低评分
            max_score: 最高评分
            grade: 等级
            limit: 返回数量限制

        Returns:
            符合条件的核桃档案列表
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        query = f'''
            SELECT * FROM {self.profile_table} WHERE 1=1
        '''
        params = []

        if name:
            query += ' AND name LIKE ?'
            params.append(f'%{name}%')

        if category:
            query += ' AND category = ?'
            params.append(category)

        if origin:
            query += ' AND origin LIKE ?'
            params.append(f'%{origin}%')

        if min_score is not None:
            query += ' AND score >= ?'
            params.append(min_score)

        if max_score is not None:
            query += ' AND score <= ?'
            params.append(max_score)

        if grade:
            query += ' AND grade = ?'
            params.append(grade)

        query += ' ORDER BY score DESC, created_at DESC LIMIT ?'
        params.append(limit)

        cursor.execute(query, params)
        rows = cursor.fetchall()
        conn.close()

        return [dict(row) for row in rows]

    def get_statistics(self) -> Dict:
        """
        获取数据库统计信息

        Returns:
            统计信息字典
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        stats = {}

        # 总数量
        cursor.execute(f'SELECT COUNT(*) as count FROM {self.profile_table}')
        stats['total_count'] = cursor.fetchone()['count']

        # 各等级数量
        cursor.execute(f'''
            SELECT grade, COUNT(*) as count 
            FROM {self.profile_table} 
            GROUP BY grade 
            ORDER BY count DESC
        ''')
        stats['grade_distribution'] = {row['grade']: row['count'] for row in cursor.fetchall() if row['grade']}

        # 评分统计
        cursor.execute(f'''
            SELECT 
                AVG(score) as avg_score,
                MIN(score) as min_score,
                MAX(score) as max_score
            FROM {self.profile_table}
            WHERE score IS NOT NULL
        ''')
        score_stats = cursor.fetchone()
        stats['score_statistics'] = {
            'average': score_stats['avg_score'],
            'minimum': score_stats['min_score'],
            'maximum': score_stats['max_score']
        }

        conn.close()
        return stats
