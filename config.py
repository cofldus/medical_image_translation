"""
CycleGAN 의료 영상 변환 프로젝트 설정
"""
import torch

class Config:
    # 데이터 경로
    DATA_ROOT = "data"
    TRAIN_CT_DIR = "data/train/ct"
    TRAIN_MRI_DIR = "data/train/mri"
    TEST_CT_DIR = "data/test/ct"
    TEST_MRI_DIR = "data/test/mri"
    
    # 이미지 설정
    IMAGE_SIZE = 512
    CHANNELS = 1  # 그레이스케일 의료 영상
    
    # 학습 설정
    BATCH_SIZE = 1
    NUM_EPOCHS = 100
    LEARNING_RATE_G = 0.0002
    LEARNING_RATE_D = 0.0001
    BETA1 = 0.5
    BETA2 = 0.999
    
    # Loss 가중치
    LAMBDA_CYCLE = 10.0      # Cycle Consistency Loss
    LAMBDA_IDENTITY = 0.5    # Identity Loss
    LAMBDA_PERCEPTUAL = 1.0  # Perceptual Loss
    
    # Generator 설정
    NUM_RESIDUAL_BLOCKS = 9  # ResNet 블록 수
    INIT_FILTERS = 64
    
    # Discriminator 설정
    PATCH_SIZE = 70  # PatchGAN 크기
    
    # 학습 안정화
    USE_SPECTRAL_NORM = True
    LABEL_SMOOTHING = 0.1
    
    # 체크포인트 설정
    RESUME_FROM_CHECKPOINT = None  # 체크포인트 경로 또는 None
    
    # 디바이스
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 체크포인트
    CHECKPOINT_DIR = "checkpoints"
    SAVE_INTERVAL = 10  # 에포크마다 저장
    
    # 로깅
    LOG_DIR = "logs"
    TENSORBOARD_DIR = "runs"
    
    # 시각화
    SAVE_IMAGES_DIR = "results"
    NUM_VISUALIZE = 4  # 시각화할 이미지 수

