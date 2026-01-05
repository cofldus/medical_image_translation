"""
PatchGAN Discriminator 구현
의료 영상의 국소 패턴(조직 경계, 뼈 윤곽) 판별
"""
import torch
import torch.nn as nn


def spectral_norm(module):
    """Spectral Normalization 적용"""
    return nn.utils.spectral_norm(module)


class Discriminator(nn.Module):
    """
    PatchGAN Discriminator
    - 70×70 패치 단위로 판별
    - 의료 영상의 고주파 디테일 포착
    """
    def __init__(self, input_channels=1, patch_size=70, use_spectral_norm=True):
        super(Discriminator, self).__init__()
        
        self.use_spectral_norm = use_spectral_norm
        
        def conv_block(in_channels, out_channels, stride=2, padding=1):
            conv = nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=stride, padding=padding, bias=False)
            if use_spectral_norm:
                conv = spectral_norm(conv)
            return conv
        
        # PatchGAN 구조
        self.model = nn.Sequential(
            # 첫 번째 블록
            conv_block(input_channels, 64, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 두 번째 블록
            conv_block(64, 128, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 세 번째 블록
            conv_block(128, 256, stride=2, padding=1),
            nn.InstanceNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 네 번째 블록
            conv_block(256, 512, stride=1, padding=1),  # stride=1로 패치 크기 유지
            nn.InstanceNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 출력 레이어 (70×70 패치)
            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1)
        )
    
    def forward(self, x):
        return self.model(x)


def create_discriminator(input_channels=1, patch_size=70, use_spectral_norm=True):
    """Discriminator 생성 헬퍼 함수"""
    return Discriminator(input_channels, patch_size, use_spectral_norm)

