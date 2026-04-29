import cv2
import numpy as np
from typing import Tuple, Optional, Dict
import yaml


class ImageProcessor:
    """
    文玩核桃图像预处理类
    功能：图像加载、背景分割、图像校正、图像增强、特征预处理
    """

    def __init__(self, config_path: str = 'config/config.yaml'):
        """
        初始化图像处理器

        Args:
            config_path: 配置文件路径
        """
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)['preprocessing']

        self.target_size = tuple(self.config['target_size'])
        self.segmentation_threshold = self.config['segmentation_threshold']
        self.enhancement_params = self.config['enhancement']
        self.edge_params = self.config['edge_detection']

    def load_image(self, image_path: str) -> np.ndarray:
        """
        加载图像

        Args:
            image_path: 图像文件路径

        Returns:
            加载的图像（BGR格式）
        """
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法加载图像: {image_path}")
        return image

    def save_image(self, image: np.ndarray, save_path: str) -> None:
        """
        保存图像

        Args:
            image: 要保存的图像
            save_path: 保存路径
        """
        cv2.imwrite(save_path, image)

    def resize_image(self, image: np.ndarray) -> np.ndarray:
        """
        调整图像尺寸

        Args:
            image: 输入图像

        Returns:
            调整尺寸后的图像
        """
        return cv2.resize(image, self.target_size, interpolation=cv2.INTER_AREA)

    def background_segmentation(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        背景分割（使用自适应阈值和形态学操作）

        Args:
            image: 输入图像

        Returns:
            分割后的图像和掩码
        """
        # 转换为灰度图
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # 高斯模糊
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # 自适应阈值分割
        binary = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            11,
            2
        )

        # 形态学操作：去除噪声
        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

        # 查找最大轮廓（假设核桃是最大的物体）
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if len(contours) > 0:
            # 找到最大轮廓
            max_contour = max(contours, key=cv2.contourArea)

            # 创建掩码
            mask = np.zeros_like(binary)
            cv2.drawContours(mask, [max_contour], 0, 255, -1)

            # 应用掩码到原始图像
            segmented = cv2.bitwise_and(image, image, mask=mask)

            return segmented, mask
        else:
            # 如果没有找到轮廓，返回原图和全白掩码
            return image, np.ones_like(gray) * 255

    def image_correction(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        图像校正（旋转、透视变换等）

        Args:
            image: 输入图像
            mask: 分割掩码

        Returns:
            校正后的图像
        """
        # 查找轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if len(contours) == 0:
            return image

        # 获取最大轮廓
        max_contour = max(contours, key=cv2.contourArea)

        # 获取最小外接矩形
        rect = cv2.minAreaRect(max_contour)
        box = cv2.boxPoints(rect)
        box = np.int0(box)

        # 获取矩形的角度
        angle = rect[2]

        # 调整角度（确保旋转到正确方向）
        if angle < -45:
            angle = 90 + angle

        # 获取旋转中心和旋转矩阵
        (h, w) = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)

        # 执行旋转
        rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

        return rotated

    def image_enhancement(self, image: np.ndarray) -> np.ndarray:
        """
        图像增强（对比度、亮度、锐化）

        Args:
            image: 输入图像

        Returns:
            增强后的图像
        """
        # 调整对比度和亮度
        alpha = self.enhancement_params['contrast']
        beta = self.enhancement_params['brightness']
        enhanced = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

        # 锐化
        sharpness = self.enhancement_params['sharpness']
        if sharpness > 1.0:
            kernel = np.array([[-1, -1, -1],
                               [-1, 9, -1],
                               [-1, -1, -1]])
            enhanced = cv2.filter2D(enhanced, -1, kernel)

        return enhanced

    def edge_detection(self, image: np.ndarray) -> np.ndarray:
        """
        边缘检测

        Args:
            image: 输入图像

        Returns:
            边缘图像
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        edges = cv2.Canny(
            blurred,
            self.edge_params['lower_threshold'],
            self.edge_params['upper_threshold'],
            apertureSize=self.edge_params['aperture_size']
        )

        return edges

    def extract_shape_features(self, mask: np.ndarray) -> Dict[str, float]:
        """
        提取形状特征

        Args:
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

        # 计算面积
        area = cv2.contourArea(max_contour)
        features['area'] = float(area)

        # 计算周长
        perimeter = cv2.arcLength(max_contour, True)
        features['perimeter'] = float(perimeter)

        # 计算圆形度
        if perimeter > 0:
            circularity = 4 * np.pi * area / (perimeter ** 2)
            features['circularity'] = float(circularity)

        # 计算最小外接矩形
        rect = cv2.minAreaRect(max_contour)
        width, height = rect[1]
        features['width'] = float(width)
        features['height'] = float(height)

        # 计算宽高比
        if height > 0:
            aspect_ratio = width / height
            features['aspect_ratio'] = float(aspect_ratio)

        # 计算最小外接圆
        (x, y), radius = cv2.minEnclosingCircle(max_contour)
        features['radius'] = float(radius)
        features['center_x'] = float(x)
        features['center_y'] = float(y)

        # 计算凸包面积
        hull = cv2.convexHull(max_contour)
        hull_area = cv2.contourArea(hull)
        features['hull_area'] = float(hull_area)

        # 计算凸性（面积比）
        if hull_area > 0:
            convexity = area / hull_area
            features['convexity'] = float(convexity)

        return features

    def process_image(self, image_path: str, save_processed: bool = False) -> Dict:
        """
        完整的图像处理流程

        Args:
            image_path: 输入图像路径
            save_processed: 是否保存处理后的图像

        Returns:
            处理结果字典
        """
        # 加载图像
        original = self.load_image(image_path)

        # 调整尺寸
        resized = self.resize_image(original)

        # 背景分割
        segmented, mask = self.background_segmentation(resized)

        # 图像校正
        corrected = self.image_correction(segmented, mask)

        # 图像增强
        enhanced = self.image_enhancement(corrected)

        # 边缘检测
        edges = self.edge_detection(enhanced)

        # 提取形状特征
        shape_features = self.extract_shape_features(mask)

        # 保存处理后的图像
        if save_processed:
            import os
            filename = os.path.basename(image_path)
            name, ext = os.path.splitext(filename)

            self.save_image(resized, f'data/processed/{name}_resized{ext}')
            self.save_image(segmented, f'data/processed/{name}_segmented{ext}')
            self.save_image(corrected, f'data/processed/{name}_corrected{ext}')
            self.save_image(enhanced, f'data/processed/{name}_enhanced{ext}')
            self.save_image(edges, f'data/processed/{name}_edges{ext}')

        return {
            'original': original,
            'resized': resized,
            'segmented': segmented,
            'corrected': corrected,
            'enhanced': enhanced,
            'edges': edges,
            'mask': mask,
            'shape_features': shape_features
        }
