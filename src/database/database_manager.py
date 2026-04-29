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
                feature_dim INTEGER,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (walnut_id) REFERENCES {self.profile_table}(walnut_id) ON DELETE CASCADE
            )
        ''')

        # 创建索引以提高查询性能
        cursor.execute(f'CREATE INDEX IF NOT EXISTS idx_walnut_id ON {self.profile_table}(walnut_id)')
        cursor.execute(f'CREATE INDEX IF NOT EXISTS idx_score ON {self.profile_table}(score)')
        cursor.execute(f'CREATE INDEX IF NOT EXISTS idx_grade ON {self.profile_table}(grade)')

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
                           grade: Optional[str] = None) -> int:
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
            score: 评分
            grade: 等级

        Returns:
            插入的记录ID
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        try:
            cursor.execute(f'''
                INSERT INTO {self.profile_table}
                (walnut_id, name, category, origin, acquisition_date, 
                 acquisition_price, description, image_path, score, grade, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                walnut_id, name, category, origin, acquisition_date,
                acquisition_price, description, image_path, score, grade,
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
                            feature_dim: Optional[int] = None) -> int:
        """
        添加核桃特征向量

        Args:
            walnut_id: 核桃唯一标识
            deep_features: 深度特征向量
            texture_features: 纹理特征字典
            shape_features: 形状特征字典
            feature_dim: 特征维度

        Returns:
            插入的记录ID
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        # 序列化特征
        deep_features_blob = self._serialize_features(deep_features.astype(np.float32))
        texture_features_json = self._dict_to_json(texture_features) if texture_features else None
        shape_features_json = self._dict_to_json(shape_features) if shape_features else None

        # 确定特征维度
        if feature_dim is None:
            feature_dim = len(deep_features)

        try:
            cursor.execute(f'''
                INSERT INTO {self.feature_table}
                (walnut_id, deep_features, texture_features, shape_features, feature_dim, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                walnut_id, deep_features_blob, texture_features_json,
                shape_features_json, feature_dim, datetime.now().isoformat()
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

        # 反序列化特征
        row_dict = dict(row)
        feature_dim = row_dict['feature_dim']

        row_dict['deep_features'] = self._deserialize_features(
            row_dict['deep_features'], feature_dim
        )

        row_dict['texture_features'] = self._json_to_dict(row_dict['texture_features'])
        row_dict['shape_features'] = self._json_to_dict(row_dict['shape_features'])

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
            SELECT f.*, p.name, p.score, p.grade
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
        allowed_fields = ['name', 'category', 'origin', 'acquisition_date',
                          'acquisition_price', 'description', 'image_path', 'score', 'grade']

        # 过滤允许的字段
        update_fields = {k: v for k, v in kwargs.items() if k in allowed_fields}

        if not update_fields:
            return False

        # 添加更新时间
        update_fields['updated_at'] = datetime.now().isoformat()

        # 构建更新语句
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
