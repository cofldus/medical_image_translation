"""
의료 영상 전처리 모듈
- Hounsfield Unit 정규화
- Window Leveling
- 데이터 증강
"""
import numpy as np
import cv2
from PIL import Image
import torch
from torchvision import transforms


def normalize_hounsfield_unit(image, window_center=40, window_width=400):
    """
    Hounsfield Unit 정규화 (CT 영상)
    Window Leveling 적용
    """
    # HU 범위로 클리핑
    image = np.clip(image, window_center - window_width // 2, 
                    window_center + window_width // 2)
    
    # [0, 255] 범위로 정규화
    image = ((image - (window_center - window_width // 2)) / window_width) * 255
    image = np.clip(image, 0, 255).astype(np.uint8)
    
    return image


def apply_median_filter(image, kernel_size=3):
    """Median Filter로 노이즈 제거"""
    return cv2.medianBlur(image, kernel_size)


def augment_image(image, rotation_range=15, brightness_range=0.1, contrast_range=0.1):
    """
    의료 영상 데이터 증강
    - 회전: ±15도
    - 밝기 조정: ±10%
    - 대비 조정: ±10%
    """
    # 회전
    angle = np.random.uniform(-rotation_range, rotation_range)
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    image = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    
    # 밝기 조정
    brightness = np.random.uniform(1 - brightness_range, 1 + brightness_range)
    image = np.clip(image * brightness, 0, 255).astype(np.uint8)
    
    # 대비 조정
    contrast = np.random.uniform(1 - contrast_range, 1 + contrast_range)
    mean = image.mean()
    image = np.clip((image - mean) * contrast + mean, 0, 255).astype(np.uint8)
    
    return image


class MedicalImageTransform:
    """의료 영상 변환 클래스"""
    def __init__(self, image_size=512, is_training=True, apply_augmentation=True):
        self.image_size = image_size
        self.is_training = is_training
        self.apply_augmentation = apply_augmentation
        
        # 기본 변환
        transform_list = [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])  # [-1, 1] 범위로 정규화
        ]
        
        if is_training and apply_augmentation:
            # 학습 시 증강 추가
            transform_list.insert(1, transforms.RandomHorizontalFlip(p=0.5))
        
        self.transform = transforms.Compose(transform_list)
    
    def __call__(self, image):
        # PIL Image로 변환
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        # 그레이스케일로 변환
        if image.mode != 'L':
            image = image.convert('L')
        
        return self.transform(image)

