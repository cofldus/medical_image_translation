"""
CycleGAN 학습 스크립트
"""
import os
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from config import Config
from models.cyclegan import CycleGAN
from losses.losses import CycleGANLoss
from data.dataset import create_dataloaders
from utils.visualization import save_comparison_images, calculate_ssim, calculate_psnr


def train():
    config = Config()
    
    # 디렉토리 생성
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(config.SAVE_IMAGES_DIR, exist_ok=True)
    os.makedirs(config.TENSORBOARD_DIR, exist_ok=True)
    
    # 디바이스
    device = config.DEVICE
    print(f"Using device: {device}")
    
    # 데이터로더
    train_loader, test_loader = create_dataloaders(config)
    
    # 모델
    model = CycleGAN(config).to(device)
    
    # Loss 함수
    criterion = CycleGANLoss(
        lambda_cycle=config.LAMBDA_CYCLE,
        lambda_identity=config.LAMBDA_IDENTITY,
        lambda_perceptual=config.LAMBDA_PERCEPTUAL,
        label_smoothing=config.LABEL_SMOOTHING
    )
    
    # 옵티마이저
    optimizer_G = optim.Adam(
        list(model.G_CT2MRI.parameters()) + list(model.F_MRI2CT.parameters()),
        lr=config.LEARNING_RATE_G,
        betas=(config.BETA1, config.BETA2)
    )
    
    optimizer_D = optim.Adam(
        list(model.D_CT.parameters()) + list(model.D_MRI.parameters()),
        lr=config.LEARNING_RATE_D,
        betas=(config.BETA1, config.BETA2)
    )
    
    # 학습률 스케줄러
    def lr_lambda(epoch):
        if epoch < 50:
            return 1.0
        else:
            return 1.0 - (epoch - 50) / 50.0
    
    scheduler_G = optim.lr_scheduler.LambdaLR(optimizer_G, lr_lambda)
    scheduler_D = optim.lr_scheduler.LambdaLR(optimizer_D, lr_lambda)
    
    # TensorBoard
    writer = SummaryWriter(config.TENSORBOARD_DIR)
    
    # 학습 루프
    best_ssim = 0.0
    
    for epoch in range(config.NUM_EPOCHS):
        model.train()
        epoch_loss_G = 0.0
        epoch_loss_D = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.NUM_EPOCHS}")
        
        for batch_idx, batch in enumerate(pbar):
            real_ct = batch['ct'].to(device)
            real_mri = batch['mri'].to(device)
            
            # Forward pass
            outputs = model(real_ct, real_mri)
            fake_mri = outputs['fake_mri']
            fake_ct = outputs['fake_ct']
            rec_ct = outputs['rec_ct']
            rec_mri = outputs['rec_mri']
            
            # Discriminator 업데이트
            optimizer_D.zero_grad()
            
            # CT Discriminator
            disc_ct_real = model.D_CT(real_ct)
            disc_ct_fake = model.D_CT(fake_ct.detach())
            
            # MRI Discriminator
            disc_mri_real = model.D_MRI(real_mri)
            disc_mri_fake = model.D_MRI(fake_mri.detach())
            
            loss_D = criterion.compute_discriminator_loss(
                disc_ct_real, disc_ct_fake,
                disc_mri_real, disc_mri_fake
            )
            
            loss_D['total'].backward()
            optimizer_D.step()
            
            # Generator 업데이트 (2번)
            for _ in range(2):
                optimizer_G.zero_grad()
                
                # Forward pass
                outputs = model(real_ct, real_mri)
                fake_mri = outputs['fake_mri']
                fake_ct = outputs['fake_ct']
                rec_ct = outputs['rec_ct']
                rec_mri = outputs['rec_mri']
                
                # Discriminator 예측
                disc_ct_fake = model.D_CT(fake_ct)
                disc_mri_fake = model.D_MRI(fake_mri)
                
                loss_G = criterion.compute_generator_loss(
                    fake_ct, fake_mri, rec_ct, rec_mri,
                    real_ct, real_mri, disc_ct_fake, disc_mri_fake
                )
                
                loss_G['total'].backward()
                optimizer_G.step()
            
            # Loss 기록
            epoch_loss_G += loss_G['total'].item()
            epoch_loss_D += loss_D['total'].item()
            
            pbar.set_postfix({
                'G_loss': f"{loss_G['total'].item():.4f}",
                'D_loss': f"{loss_D['total'].item():.4f}"
            })
        
        # 학습률 업데이트
        scheduler_G.step()
        scheduler_D.step()
        
        # 평균 Loss
        avg_loss_G = epoch_loss_G / len(train_loader)
        avg_loss_D = epoch_loss_D / len(train_loader)
        
        # TensorBoard 로깅
        writer.add_scalar('Loss/Generator', avg_loss_G, epoch)
        writer.add_scalar('Loss/Discriminator', avg_loss_D, epoch)
        writer.add_scalar('LR/Generator', optimizer_G.param_groups[0]['lr'], epoch)
        writer.add_scalar('LR/Discriminator', optimizer_D.param_groups[0]['lr'], epoch)
        
        # 평가 및 시각화
        if (epoch + 1) % config.SAVE_INTERVAL == 0:
            model.eval()
            with torch.no_grad():
                test_batch = next(iter(test_loader))
                test_ct = test_batch['ct'].to(device)
                test_mri = test_batch['mri'].to(device)
                
                test_outputs = model(test_ct, test_mri)
                
                # SSIM 계산
                ssim_ct = calculate_ssim(test_ct, test_outputs['rec_ct'])
                ssim_mri = calculate_ssim(test_mri, test_outputs['rec_mri'])
                avg_ssim = (ssim_ct + ssim_mri) / 2
                
                writer.add_scalar('Metrics/SSIM', avg_ssim, epoch)
                
                # 이미지 저장
                save_path = os.path.join(
                    config.SAVE_IMAGES_DIR,
                    f'epoch_{epoch+1}.png'
                )
                save_comparison_images(
                    test_ct[:config.NUM_VISUALIZE],
                    test_outputs['fake_mri'][:config.NUM_VISUALIZE],
                    test_outputs['rec_ct'][:config.NUM_VISUALIZE],
                    test_mri[:config.NUM_VISUALIZE],
                    test_outputs['fake_ct'][:config.NUM_VISUALIZE],
                    test_outputs['rec_mri'][:config.NUM_VISUALIZE],
                    save_path,
                    num_images=min(config.NUM_VISUALIZE, test_ct.size(0))
                )
                
                # 체크포인트 저장
                checkpoint = {
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_G_state_dict': optimizer_G.state_dict(),
                    'optimizer_D_state_dict': optimizer_D.state_dict(),
                    'ssim': avg_ssim,
                }
                
                torch.save(checkpoint, os.path.join(config.CHECKPOINT_DIR, f'checkpoint_epoch_{epoch+1}.pth'))
                
                if avg_ssim > best_ssim:
                    best_ssim = avg_ssim
                    torch.save(checkpoint, os.path.join(config.CHECKPOINT_DIR, 'best_model.pth'))
                    print(f"New best model saved! SSIM: {best_ssim:.4f}")
        
        print(f"Epoch {epoch+1}/{config.NUM_EPOCHS} - G_Loss: {avg_loss_G:.4f}, D_Loss: {avg_loss_D:.4f}")
    
    writer.close()
    print("Training completed!")


if __name__ == "__main__":
    train()

