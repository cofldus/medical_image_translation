"""
모델 평가 스크립트
"""
import os
import torch
import argparse
from tqdm import tqdm

from config import Config
from models.cyclegan import CycleGAN
from data.dataset import create_dataloaders
from utils.visualization import save_comparison_images, calculate_ssim, calculate_psnr


def evaluate(checkpoint_path):
    config = Config()
    device = config.DEVICE
    
    # 모델 로드
    model = CycleGAN(config).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    print(f"Checkpoint SSIM: {checkpoint.get('ssim', 'N/A')}")
    
    # 테스트 데이터로더
    _, test_loader = create_dataloaders(config)
    
    # 평가
    total_ssim_ct = 0.0
    total_ssim_mri = 0.0
    total_psnr_ct = 0.0
    total_psnr_mri = 0.0
    num_samples = 0
    
    os.makedirs('evaluation_results', exist_ok=True)
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_loader, desc="Evaluating")):
            real_ct = batch['ct'].to(device)
            real_mri = batch['mri'].to(device)
            
            outputs = model(real_ct, real_mri)
            
            # 메트릭 계산
            for i in range(real_ct.size(0)):
                ssim_ct = calculate_ssim(real_ct[i:i+1], outputs['rec_ct'][i:i+1])
                ssim_mri = calculate_ssim(real_mri[i:i+1], outputs['rec_mri'][i:i+1])
                psnr_ct = calculate_psnr(real_ct[i:i+1], outputs['rec_ct'][i:i+1])
                psnr_mri = calculate_psnr(real_mri[i:i+1], outputs['rec_mri'][i:i+1])
                
                total_ssim_ct += ssim_ct
                total_ssim_mri += ssim_mri
                total_psnr_ct += psnr_ct
                total_psnr_mri += psnr_mri
                num_samples += 1
            
            # 첫 번째 배치 시각화
            if batch_idx == 0:
                save_path = os.path.join('evaluation_results', 'sample_results.png')
                save_comparison_images(
                    real_ct[:config.NUM_VISUALIZE],
                    outputs['fake_mri'][:config.NUM_VISUALIZE],
                    outputs['rec_ct'][:config.NUM_VISUALIZE],
                    real_mri[:config.NUM_VISUALIZE],
                    outputs['fake_ct'][:config.NUM_VISUALIZE],
                    outputs['rec_mri'][:config.NUM_VISUALIZE],
                    save_path,
                    num_images=min(config.NUM_VISUALIZE, real_ct.size(0))
                )
    
    # 평균 메트릭
    avg_ssim_ct = total_ssim_ct / num_samples
    avg_ssim_mri = total_ssim_mri / num_samples
    avg_ssim = (avg_ssim_ct + avg_ssim_mri) / 2
    
    avg_psnr_ct = total_psnr_ct / num_samples
    avg_psnr_mri = total_psnr_mri / num_samples
    avg_psnr = (avg_psnr_ct + avg_psnr_mri) / 2
    
    print("\n" + "="*50)
    print("Evaluation Results")
    print("="*50)
    print(f"SSIM (CT Cycle): {avg_ssim_ct:.4f}")
    print(f"SSIM (MRI Cycle): {avg_ssim_mri:.4f}")
    print(f"SSIM (Average): {avg_ssim:.4f}")
    print(f"PSNR (CT Cycle): {avg_psnr_ct:.2f} dB")
    print(f"PSNR (MRI Cycle): {avg_psnr_mri:.2f} dB")
    print(f"PSNR (Average): {avg_psnr:.2f} dB")
    print("="*50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pth',
                       help='Path to checkpoint file')
    args = parser.parse_args()
    
    evaluate(args.checkpoint)

