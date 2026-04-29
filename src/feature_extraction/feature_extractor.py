import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
from typing import Dict, Tuple, Optional
import yaml
import cv2


class FeatureExtractor:
    """
    文玩核桃特征提取类
    功能：使用ResNet50提取图像的深度特征，包括纹理特征和形状特征
    """

    def __init__(self, config_path: str = 'config/config.yaml'):
        """
        初始化特征提取器

        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)['feature_extraction']

        self.model_name = self.config['model']
        self.pretrained = self.config['pretrained']
        self.feature_dim = self.config['feature_dim']
        self.device = torch.device(self.config['device'] if torch.cuda.is_available() else 'cpu')

        # 图像预处理变换
        self.transform = self._build_transform()

        # 加载模型
        self.model = self._load_model()

        # 设置为评估模式
        self.model.eval()

    def _build_transform(self) -> transforms.Compose:
        """
        构建图像预处理变换

        Returns:
            变换组合
        """
        mean = self.config['normalization']['mean']
        std = self.config['normalization']['std']

        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])

    def _load_model(self) -> nn.Module:
        """
        加载ResNet50模型

        Returns:
            加载的模型
        """
        if self.model_name == 'resnet50':
            # 加载预训练的ResNet50
            weights = models.ResNet50_Weights.DEFAULT if self.pretrained else None
            model = models.resnet50(weights=weights)

            # 移除最后的全连接层，保留平均池化层的输出
            # ResNet50的avgpool输出维度是2048
            modules = list(model.children())[:-1]
            model = nn.Sequential(*modules)
        else:
            raise ValueError(f"不支持的模型类型: {self.model_name}")

        # 移动到指定设备
        model = model.to(self.device)

        return model

    def preprocess_image(self, image: np.ndarray) -> torch.Tensor:
        """
        预处理图像（OpenCV格式 -> PyTorch张量）

        Args:
            image: OpenCV格式的图像（BGR）

        Returns:
            预处理后的图像张量
        """
        # 转换BGR到RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 转换为PIL Image
        pil_image = Image.fromarray(image_rgb)

        # 应用变换
        tensor = self.transform(pil_image)

        # 添加batch维度
        tensor = tensor.unsqueeze(0)

        # 移动到指定设备
        tensor = tensor.to(self.device)

        return tensor

    def extract_deep_features(self, image_tensor: torch.Tensor) -> np.ndarray:
        """
        提取深度特征（使用ResNet50）

        Args:
            image_tensor: 预处理后的图像张量

        Returns:
            特征向量
        """
        with torch.no_grad():
            # 前向传播
            features = self.model(image_tensor)

            # 扁平化特征
            features = features.view(features.size(0), -1)

            # 转换为numpy数组
            features_np = features.cpu().numpy().flatten()

        return features_np

    def extract_texture_features(self, image: np.ndarray) -> Dict[str, float]:
        """
        提取传统纹理特征（作为深度特征的补充）

        Args:
            image: 输入图像

        Returns:
            纹理特征字典
        """
        # 转换为灰度图
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        features = {}

        # 计算灰度直方图统计特征
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist = hist.flatten() / hist.sum()

        # 均值
        mean = np.mean(gray)
        features['texture_mean'] = float(mean)

        # 标准差
        std = np.std(gray)
        features['texture_std'] = float(std)

        # 熵
        entropy = -np.sum(hist * np.log2(hist + 1e-10))
        features['texture_entropy'] = float(entropy)

        # 对比度
        contrast = np.mean((gray - mean) ** 2)
        features['texture_contrast'] = float(contrast)

        # 均匀性
        uniformity = np.sum(hist ** 2)
        features['texture_uniformity'] = float(uniformity)

        # 计算LBP特征的统计量（简化版）
        lbp_hist = self._compute_lbp_histogram(gray)
        features['texture_lbp_energy'] = float(np.sum(lbp_hist ** 2))
        features['texture_lbp_entropy'] = float(-np.sum(lbp_hist * np.log2(lbp_hist + 1e-10)))

        return features

    def _compute_lbp_histogram(self, gray: np.ndarray, num_points: int = 8, radius: int = 1) -> np.ndarray:
        """
        计算LBP（局部二值模式）直方图

        Args:
            gray: 灰度图像
            num_points: LBP采样点数量
            radius: 半径

        Returns:
            LBP直方图
        """
        # 简化的LBP实现
        lbp = np.zeros_like(gray)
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

        # 计算直方图
        hist, _ = np.histogram(lbp.flatten(), bins=256, range=(0, 256))
        hist = hist.astype('float')
        hist /= (hist.sum() + 1e-10)

        return hist

    def extract_shape_features_from_image(self, image: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
        """
        从图像和掩码中提取形状特征

        Args:
            image: 输入图像
            mask: 分割掩码

        Returns:
            形状特征字典
        """
        features = {}

        # 查找轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if len(contours) == 0:
            return features

        # 获取最大轮廓
        max_contour = max(contours, key=cv2.contourArea)

        # 基础几何特征
        area = cv2.contourArea(max_contour)
        perimeter = cv2.arcLength(max_contour, True)

        features['shape_area'] = float(area)
        features['shape_perimeter'] = float(perimeter)

        # 圆形度
        if perimeter > 0:
            circularity = 4 * np.pi * area / (perimeter ** 2)
            features['shape_circularity'] = float(circularity)

        # 最小外接矩形
        rect = cv2.minAreaRect(max_contour)
        width, height = rect[1]
        features['shape_width'] = float(width)
        features['shape_height'] = float(height)

        # 宽高比
        if height > 0:
            aspect_ratio = width / height
            features['shape_aspect_ratio'] = float(aspect_ratio)

        # 最小外接圆
        (x, y), radius = cv2.minEnclosingCircle(max_contour)
        features['shape_radius'] = float(radius)

        # 凸包特征
        hull = cv2.convexHull(max_contour)
        hull_area = cv2.contourArea(hull)
        features['shape_hull_area'] = float(hull_area)

        # 凸性
        if hull_area > 0:
            convexity = area / hull_area
            features['shape_convexity'] = float(convexity)

        # 拟合椭圆
        if len(max_contour) >= 5:
            ellipse = cv2.fitEllipse(max_contour)
            (cx, cy), (MA, ma), angle = ellipse
            features['shape_ellipse_major_axis'] = float(MA)
            features['shape_ellipse_minor_axis'] = float(ma)
            features['shape_ellipse_angle'] = float(angle)

            # 椭圆离心率
            if MA > 0:
                eccentricity = np.sqrt(1 - (ma / MA) ** 2) if MA >= ma else np.sqrt(1 - (MA / ma) ** 2)
                features['shape_eccentricity'] = float(eccentricity)

        # Hu矩（形状不变矩）
        moments = cv2.moments(max_contour)
        hu_moments = cv2.HuMoments(moments).flatten()

        for i, hu in enumerate(hu_moments):
            features[f'shape_hu_{i+1}'] = float(hu)

        return features

    def extract_features(self, image: np.ndarray, mask: Optional[np.ndarray] = None) -> Dict:
        """
        综合提取所有特征

        Args:
            image: 输入图像
            mask: 分割掩码（可选）

        Returns:
            特征字典
        """
        # 预处理图像
        image_tensor = self.preprocess_image(image)

        # 提取深度特征
        deep_features = self.extract_deep_features(image_tensor)

        # 提取纹理特征
        texture_features = self.extract_texture_features(image)

        # 提取形状特征
        shape_features = {}
        if mask is not None:
            shape_features = self.extract_shape_features_from_image(image, mask)

        # 合并所有特征
        all_features = {
            'deep_features': deep_features,
            'texture_features': texture_features,
            'shape_features': shape_features,
            'feature_dim': len(deep_features)
        }

        return all_features

    def extract_features_from_path(self, image_path: str, mask_path: Optional[str] = None) -> Dict:
        """
        从文件路径提取特征

        Args:
            image_path: 图像文件路径
            mask_path: 掩码文件路径（可选）

        Returns:
            特征字典
        """
        # 加载图像
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法加载图像: {image_path}")

        # 加载掩码
        mask = None
        if mask_path:
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError(f"无法加载掩码: {mask_path}")

        # 提取特征
        return self.extract_features(image, mask)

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
