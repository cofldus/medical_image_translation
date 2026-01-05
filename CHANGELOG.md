# Changelog

## [1.0.0] - 2024-01-05

### Added
- CycleGAN 기반 CT↔MRI 변환 모델 구현
- ResNet Generator (9개 Residual Block)
- PatchGAN Discriminator (70×70)
- 4가지 Loss 함수 (Adversarial, Cycle, Perceptual, Identity)
- 의료 영상 전처리 모듈 (HU 정규화, Window Leveling)
- 학습 및 평가 스크립트
- 단일 이미지 추론 스크립트
- 아키텍처 문서 및 다이어그램
- 데이터 디렉토리 구조 생성 스크립트

### Features
- Unpaired 데이터 학습 지원
- 구조 보존 강화 (Perceptual Loss)
- 학습 안정화 (Spectral Normalization, Label Smoothing)
- TensorBoard 로깅
- 체크포인트 자동 저장

### Documentation
- README.md: 프로젝트 소개 및 사용법
- ARCHITECTURE.md: 상세 아키텍처 설명
- ARCHITECTURE_DIAGRAM.md: 다이어그램 가이드

