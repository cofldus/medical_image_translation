"""
단일 이미지 추론 스크립트
학습된 모델로 CT 또는 MRI 이미지를 변환
"""
import torch
import argparse
from PIL import Image
import torchvision.transforms as transforms
from pathlib import Path

from config import Config
from models.cyclegan import CycleGAN
from utils.visualization import denormalize


def load_image(image_path, image_size=512):
    """이미지 로드 및 전처리"""
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])  # [-1, 1] 범위로 정규화
    ])
    
    image = Image.open(image_path).convert('L')  # 그레이스케일
    image_tensor = transform(image).unsqueeze(0)  # 배치 차원 추가
    
    return image_tensor, image


def save_image(tensor, save_path):
    """텐서를 이미지로 저장"""
    # [-1, 1] 범위를 [0, 1]로 변환
    image = denormalize(tensor)
    
    # PIL Image로 변환
    image_np = image.squeeze().cpu().numpy()
    image_np = (image_np * 255).astype('uint8')
    
    pil_image = Image.fromarray(image_np, mode='L')
    pil_image.save(save_path)
    print(f"Saved: {save_path}")


def inference_ct_to_mri(ct_path, checkpoint_path, output_path=None):
    """CT를 MRI로 변환"""
    config = Config()
    device = config.DEVICE
    
    # 모델 로드
    model = CycleGAN(config).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    
    # 이미지 로드
    ct_tensor, _ = load_image(ct_path, config.IMAGE_SIZE)
    ct_tensor = ct_tensor.to(device)
    
    # 더미 MRI 생성 (실제로는 사용되지 않음)
    dummy_mri = torch.zeros_like(ct_tensor).to(device)
    
    # 추론
    with torch.no_grad():
        outputs = model(ct_tensor, dummy_mri)
        fake_mri = outputs['fake_mri']
    
    # 저장
    if output_path is None:
        output_path = Path(ct_path).stem + '_to_mri.png'
    
    save_image(fake_mri, output_path)
    print(f"CT → MRI conversion completed: {output_path}")


def inference_mri_to_ct(mri_path, checkpoint_path, output_path=None):
    """MRI를 CT로 변환"""
    config = Config()
    device = config.DEVICE
    
    # 모델 로드
    model = CycleGAN(config).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    
    # 이미지 로드
    mri_tensor, _ = load_image(mri_path, config.IMAGE_SIZE)
    mri_tensor = mri_tensor.to(device)
    
    # 더미 CT 생성 (실제로는 사용되지 않음)
    dummy_ct = torch.zeros_like(mri_tensor).to(device)
    
    # 추론
    with torch.no_grad():
        outputs = model(dummy_ct, mri_tensor)
        fake_ct = outputs['fake_ct']
    
    # 저장
    if output_path is None:
        output_path = Path(mri_path).stem + '_to_ct.png'
    
    save_image(fake_ct, output_path)
    print(f"MRI → CT conversion completed: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Medical Image Translation Inference")
    parser.add_argument('--mode', type=str, required=True, choices=['ct2mri', 'mri2ct'],
                       help='Conversion mode: ct2mri or mri2ct')
    parser.add_argument('--input', type=str, required=True,
                       help='Path to input image')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_model.pth',
                       help='Path to checkpoint file')
    parser.add_argument('--output', type=str, default=None,
                       help='Path to save output image (optional)')
    
    args = parser.parse_args()
    
    if args.mode == 'ct2mri':
        inference_ct_to_mri(args.input, args.checkpoint, args.output)
    elif args.mode == 'mri2ct':
        inference_mri_to_ct(args.input, args.checkpoint, args.output)

