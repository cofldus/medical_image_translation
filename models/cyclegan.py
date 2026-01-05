"""
CycleGAN 통합 모델
CT ↔ MRI 양방향 변환
"""
import torch
import torch.nn as nn
from .generator import Generator
from .discriminator import Discriminator


class CycleGAN(nn.Module):
    """
    CycleGAN 모델
    - Generator G: CT → MRI
    - Generator F: MRI → CT
    - Discriminator DX: CT 판별
    - Discriminator DY: MRI 판별
    """
    def __init__(self, config):
        super(CycleGAN, self).__init__()
        
        # Generators
        self.G_CT2MRI = Generator(
            input_channels=config.CHANNELS,
            output_channels=config.CHANNELS,
            num_residual_blocks=config.NUM_RESIDUAL_BLOCKS,
            init_filters=config.INIT_FILTERS
        )
        
        self.F_MRI2CT = Generator(
            input_channels=config.CHANNELS,
            output_channels=config.CHANNELS,
            num_residual_blocks=config.NUM_RESIDUAL_BLOCKS,
            init_filters=config.INIT_FILTERS
        )
        
        # Discriminators
        self.D_CT = Discriminator(
            input_channels=config.CHANNELS,
            patch_size=config.PATCH_SIZE,
            use_spectral_norm=config.USE_SPECTRAL_NORM
        )
        
        self.D_MRI = Discriminator(
            input_channels=config.CHANNELS,
            patch_size=config.PATCH_SIZE,
            use_spectral_norm=config.USE_SPECTRAL_NORM
        )
    
    def forward(self, ct, mri):
        """
        Forward pass
        Returns:
            - fake_mri: CT → MRI 변환 결과
            - fake_ct: MRI → CT 변환 결과
            - rec_ct: CT → MRI → CT (Cycle)
            - rec_mri: MRI → CT → MRI (Cycle)
        """
        # CT → MRI
        fake_mri = self.G_CT2MRI(ct)
        
        # MRI → CT
        fake_ct = self.F_MRI2CT(mri)
        
        # Cycle: CT → MRI → CT
        rec_ct = self.F_MRI2CT(fake_mri)
        
        # Cycle: MRI → CT → MRI
        rec_mri = self.G_CT2MRI(fake_ct)
        
        return {
            'fake_mri': fake_mri,
            'fake_ct': fake_ct,
            'rec_ct': rec_ct,
            'rec_mri': rec_mri
        }

