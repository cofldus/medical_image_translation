"""
결과 시각화 유틸리티
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision.utils import make_grid


def denormalize(tensor):
    """[-1, 1] 범위를 [0, 1]로 변환"""
    return (tensor + 1) / 2.0


def save_comparison_images(real_ct, fake_mri, rec_ct, real_mri, fake_ct, rec_mri, 
                          save_path, num_images=4):
    """
    변환 결과 비교 이미지 저장
    """
    fig, axes = plt.subplots(num_images, 6, figsize=(18, 4 * num_images))
    
    for i in range(num_images):
        # CT → MRI 변환
        axes[i, 0].imshow(denormalize(real_ct[i]).squeeze().cpu().numpy(), cmap='gray')
        axes[i, 0].set_title('Real CT')
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(denormalize(fake_mri[i]).squeeze().cpu().numpy(), cmap='gray')
        axes[i, 1].set_title('Fake MRI (CT→MRI)')
        axes[i, 1].axis('off')
        
        axes[i, 2].imshow(denormalize(rec_ct[i]).squeeze().cpu().numpy(), cmap='gray')
        axes[i, 2].set_title('Reconstructed CT')
        axes[i, 2].axis('off')
        
        # MRI → CT 변환
        axes[i, 3].imshow(denormalize(real_mri[i]).squeeze().cpu().numpy(), cmap='gray')
        axes[i, 3].set_title('Real MRI')
        axes[i, 3].axis('off')
        
        axes[i, 4].imshow(denormalize(fake_ct[i]).squeeze().cpu().numpy(), cmap='gray')
        axes[i, 4].set_title('Fake CT (MRI→CT)')
        axes[i, 4].axis('off')
        
        axes[i, 5].imshow(denormalize(rec_mri[i]).squeeze().cpu().numpy(), cmap='gray')
        axes[i, 5].set_title('Reconstructed MRI')
        axes[i, 5].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def calculate_ssim(img1, img2):
    """SSIM 계산 (간단한 버전)"""
    from skimage.metrics import structural_similarity as ssim
    
    img1_np = denormalize(img1).squeeze().cpu().numpy()
    img2_np = denormalize(img2).squeeze().cpu().numpy()
    
    return ssim(img1_np, img2_np, data_range=1.0)


def calculate_psnr(img1, img2):
    """PSNR 계산"""
    mse = torch.mean((denormalize(img1) - denormalize(img2)) ** 2)
    if mse == 0:
        return float('inf')
    psnr = 20 * torch.log10(1.0 / torch.sqrt(mse))
    return psnr.item()

