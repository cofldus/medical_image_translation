"""
ResNet 기반 Generator 구현
의료 영상의 해부학적 구조를 보존하며 스타일 변환
"""
import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    """ResNet Residual Block"""
    def __init__(self, in_channels):
        super(ResidualBlock, self).__init__()
        
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=0, bias=False),
            nn.InstanceNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=0, bias=False),
            nn.InstanceNorm2d(in_channels)
        )
    
    def forward(self, x):
        return x + self.block(x)


class Generator(nn.Module):
    """
    ResNet 기반 Generator
    - 인코더: 다운샘플링으로 구조적 특징 추출
    - 중간: 9개 Residual Block으로 구조 보존
    - 디코더: 업샘플링으로 원본 해상도 복원
    """
    def __init__(self, input_channels=1, output_channels=1, num_residual_blocks=9, init_filters=64):
        super(Generator, self).__init__()
        
        # 인코더 (다운샘플링)
        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_channels, init_filters, kernel_size=7, padding=0, bias=False),
            nn.InstanceNorm2d(init_filters),
            nn.ReLU(inplace=True)
        ]
        
        # 다운샘플링
        in_channels = init_filters
        for _ in range(2):
            out_channels = in_channels * 2
            model += [
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
                nn.InstanceNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ]
            in_channels = out_channels
        
        # Residual Blocks (구조 보존 핵심)
        for _ in range(num_residual_blocks):
            model += [ResidualBlock(in_channels)]
        
        # 업샘플링
        for _ in range(2):
            out_channels = in_channels // 2
            model += [
                nn.ConvTranspose2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, output_padding=1, bias=False),
                nn.InstanceNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ]
            in_channels = out_channels
        
        # 출력 레이어
        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, output_channels, kernel_size=7, padding=0),
            nn.Tanh()  # [-1, 1] 범위로 정규화
        ]
        
        self.model = nn.Sequential(*model)
    
    def forward(self, x):
        return self.model(x)


def create_generator(input_channels=1, output_channels=1, num_residual_blocks=9):
    """Generator 생성 헬퍼 함수"""
    return Generator(input_channels, output_channels, num_residual_blocks)

