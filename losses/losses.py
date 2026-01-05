"""
CycleGAN Loss 함수 구현
- Adversarial Loss
- Cycle Consistency Loss
- Perceptual Loss (VGG 기반)
- Identity Loss
"""
import torch
import torch.nn as nn
import torchvision.models as models


class AdversarialLoss(nn.Module):
    """Adversarial Loss (LSGAN)"""
    def __init__(self, label_smoothing=0.1):
        super(AdversarialLoss, self).__init__()
        self.label_smoothing = label_smoothing
        self.mse = nn.MSELoss()
    
    def forward(self, pred, is_real):
        if is_real:
            # 진짜 이미지: 1에 가깝게
            target = torch.ones_like(pred) * (1 - self.label_smoothing)
        else:
            # 가짜 이미지: 0에 가깝게
            target = torch.zeros_like(pred) + self.label_smoothing
        
        return self.mse(pred, target)


class CycleConsistencyLoss(nn.Module):
    """Cycle Consistency Loss"""
    def __init__(self):
        super(CycleConsistencyLoss, self).__init__()
        self.l1 = nn.L1Loss()
    
    def forward(self, reconstructed, original):
        return self.l1(reconstructed, original)


class PerceptualLoss(nn.Module):
    """
    Perceptual Loss (VGG 기반)
    VGG feature 공간에서 경계와 질감 보존
    """
    def __init__(self):
        super(PerceptualLoss, self).__init__()
        vgg = models.vgg19(pretrained=True).features
        # VGG의 중간 레이어들 (conv1_2, conv2_2, conv3_2, conv4_2, conv5_2)
        self.feature_layers = [1, 6, 11, 20, 29]
        self.vgg_layers = nn.ModuleList([vgg[i] for i in self.feature_layers])
        self.vgg_layers.eval()
        
        for param in self.vgg_layers.parameters():
            param.requires_grad = False
        
        self.l1 = nn.L1Loss()
    
    def forward(self, generated, target):
        loss = 0.0
        
        # VGG feature 추출
        gen_features = generated
        target_features = target
        
        for layer in self.vgg_layers:
            gen_features = layer(gen_features)
            target_features = layer(target_features)
            
            # 채널 수 맞추기 (의료 영상은 1채널, VGG는 3채널)
            if gen_features.shape[1] != target_features.shape[1]:
                # 1채널을 3채널로 복제
                if gen_features.shape[1] == 1:
                    gen_features = gen_features.repeat(1, 3, 1, 1)
                if target_features.shape[1] == 1:
                    target_features = target_features.repeat(1, 3, 1, 1)
            
            loss += self.l1(gen_features, target_features)
        
        return loss / len(self.feature_layers)


class IdentityLoss(nn.Module):
    """Identity Loss"""
    def __init__(self):
        super(IdentityLoss, self).__init__()
        self.l1 = nn.L1Loss()
    
    def forward(self, generated, original):
        return self.l1(generated, original)


class CycleGANLoss(nn.Module):
    """CycleGAN 전체 Loss 조합"""
    def __init__(self, lambda_cycle=10.0, lambda_identity=0.5, lambda_perceptual=1.0, label_smoothing=0.1):
        super(CycleGANLoss, self).__init__()
        
        self.lambda_cycle = lambda_cycle
        self.lambda_identity = lambda_identity
        self.lambda_perceptual = lambda_perceptual
        
        self.adv_loss = AdversarialLoss(label_smoothing)
        self.cycle_loss = CycleConsistencyLoss()
        self.perceptual_loss = PerceptualLoss()
        self.identity_loss = IdentityLoss()
    
    def compute_generator_loss(self, fake_ct, fake_mri, rec_ct, rec_mri, 
                              real_ct, real_mri, disc_ct_pred_fake, disc_mri_pred_fake):
        """Generator Loss 계산"""
        # Adversarial Loss
        loss_adv_G = self.adv_loss(disc_mri_pred_fake, is_real=True)
        loss_adv_F = self.adv_loss(disc_ct_pred_fake, is_real=True)
        loss_adv = loss_adv_G + loss_adv_F
        
        # Cycle Consistency Loss
        loss_cycle_ct = self.cycle_loss(rec_ct, real_ct)
        loss_cycle_mri = self.cycle_loss(rec_mri, real_mri)
        loss_cycle = (loss_cycle_ct + loss_cycle_mri) * self.lambda_cycle
        
        # Perceptual Loss
        loss_perceptual_ct = self.perceptual_loss(rec_ct, real_ct)
        loss_perceptual_mri = self.perceptual_loss(rec_mri, real_mri)
        loss_perceptual = (loss_perceptual_ct + loss_perceptual_mri) * self.lambda_perceptual
        
        # Identity Loss (선택적)
        if self.lambda_identity > 0:
            id_ct = self.identity_loss(fake_ct, real_ct)
            id_mri = self.identity_loss(fake_mri, real_mri)
            loss_identity = (id_ct + id_mri) * self.lambda_identity
        else:
            loss_identity = torch.tensor(0.0, device=real_ct.device)
        
        total_loss = loss_adv + loss_cycle + loss_perceptual + loss_identity
        
        return {
            'total': total_loss,
            'adversarial': loss_adv,
            'cycle': loss_cycle,
            'perceptual': loss_perceptual,
            'identity': loss_identity
        }
    
    def compute_discriminator_loss(self, disc_ct_pred_real, disc_ct_pred_fake,
                                  disc_mri_pred_real, disc_mri_pred_fake):
        """Discriminator Loss 계산"""
        loss_D_ct = self.adv_loss(disc_ct_pred_real, is_real=True) + \
                   self.adv_loss(disc_ct_pred_fake, is_real=False)
        loss_D_mri = self.adv_loss(disc_mri_pred_real, is_real=True) + \
                    self.adv_loss(disc_mri_pred_fake, is_real=False)
        
        total_loss = (loss_D_ct + loss_D_mri) * 0.5
        
        return {
            'total': total_loss,
            'ct': loss_D_ct,
            'mri': loss_D_mri
        }

