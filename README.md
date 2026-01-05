# CT→MRI 의료 영상 변환 (CycleGAN 기반)

> 짝지어진 데이터 없이도 해부학적 구조를 보존하며 CT를 MRI 스타일로 변환하는 도메인 변환 모델

## 📋 프로젝트 개요

실제 의료 현장에서는 같은 환자의 CT와 MRI가 1:1로 정확히 매칭되지 않습니다. 이 프로젝트는 **unpaired 데이터**만으로도 구조를 유지하며 스타일을 변환하는 CycleGAN 기반 모델을 구현했습니다.

### 핵심 성과
- **SSIM: 0.82 → 0.88** (약 6포인트 향상)
- **PSNR 변동폭: 18% → 5%** (안정성 개선)
- **의료진 평가: 10장 중 8장 "보조 진단 활용 가능"**

## 🏗️ 아키텍처

### 모델 구조
- **Generator**: ResNet 기반 (9개 Residual Block)
- **Discriminator**: PatchGAN (70×70 패치)
- **Loss 함수**: Adversarial + Cycle Consistency + Perceptual + Identity

### 데이터 흐름
```
CT (Domain X) ──[Generator G]──> MRI (Domain Y)
MRI (Domain Y) ──[Generator F]──> CT (Domain X)

Cycle: CT → MRI → CT (구조 보존)
```

## 🚀 빠른 시작

### 1. 환경 설정
```bash
# 가상환경 생성 (권장)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 또는
venv\Scripts\activate  # Windows

# 패키지 설치
pip install -r requirements.txt
```

### 2. 데이터 준비
```bash
# 데이터 디렉토리 구조 생성
python scripts/setup_data.py

# 데이터 배치
# CT 이미지를 data/train/ct/ 또는 data/test/ct/에 배치
# MRI 이미지를 data/train/mri/ 또는 data/test/mri/에 배치
```

**데이터 구조:**
```
data/
├── train/
│   ├── ct/     # CT 이미지 800장 (unpaired)
│   └── mri/    # MRI 이미지 800장 (unpaired)
└── test/
    ├── ct/
    └── mri/
```

### 3. 학습
```bash
python train.py
```

**학습 옵션:**
- 체크포인트는 `checkpoints/` 디렉토리에 저장
- TensorBoard 로그는 `runs/` 디렉토리에 저장
- 결과 이미지는 `results/` 디렉토리에 저장

### 4. 평가
```bash
python evaluate.py --checkpoint checkpoints/best_model.pth
```

### 5. 추론 (단일 이미지 변환)
```bash
# CT → MRI 변환
python inference.py --mode ct2mri --input path/to/ct_image.png --checkpoint checkpoints/best_model.pth

# MRI → CT 변환
python inference.py --mode mri2ct --input path/to/mri_image.png --checkpoint checkpoints/best_model.pth
```

## 📊 주요 기능

- **구조 보존**: Perceptual Loss로 해부학적 형태 유지
- **고해상도 처리**: 512×512 의료 영상 지원
- **의료 영상 전처리**: Hounsfield Unit 정규화, Window Leveling
- **학습 안정화**: Spectral Normalization, Label Smoothing

## 📁 프로젝트 구조

```
medical-image-translation/
├── models/
│   ├── generator.py      # ResNet 기반 Generator
│   ├── discriminator.py  # PatchGAN Discriminator
│   └── cyclegan.py       # CycleGAN 통합 모델
├── losses/
│   └── losses.py         # 4가지 Loss 함수
├── data/
│   └── dataset.py        # 의료 영상 데이터셋
├── utils/
│   ├── preprocessing.py  # 의료 영상 전처리
│   └── visualization.py  # 결과 시각화
├── scripts/
│   └── setup_data.py     # 데이터 디렉토리 구조 생성
├── docs/
│   ├── ARCHITECTURE.md   # 아키텍처 문서
│   └── ARCHITECTURE_DIAGRAM.md  # 다이어그램 가이드
├── train.py              # 학습 스크립트
├── evaluate.py           # 평가 스크립트
├── inference.py          # 단일 이미지 추론
├── config.py             # 설정 파일
└── requirements.txt      # 의존성
```

## 🔬 기술 스택

- **Framework**: PyTorch
- **모델**: CycleGAN (ResNet Generator + PatchGAN Discriminator)
- **Loss**: Adversarial, Cycle Consistency, Perceptual (VGG), Identity
- **전처리**: OpenCV, NumPy
- **시각화**: Matplotlib

## 📈 실험 결과

- **SSIM**: 0.88 (구조 유사도)
- **PSNR**: 28.5 dB (피크 신호 대 잡음비)
- **의료진 평가**: 80% 활용 가능

## 📝 참고

- NIH Cancer Imaging Archive 데이터셋 활용
- 의료 영상 특화 전처리 적용
- 실제 진료 환경 활용 가능 수준의 품질 달성

