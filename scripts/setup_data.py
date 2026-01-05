"""
데이터 디렉토리 구조 생성 스크립트
"""
import os
from pathlib import Path


def create_data_structure():
    """데이터 디렉토리 구조 생성"""
    base_dir = Path("data")
    
    directories = [
        base_dir / "train" / "ct",
        base_dir / "train" / "mri",
        base_dir / "test" / "ct",
        base_dir / "test" / "mri",
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        print(f"Created: {directory}")
    
    # README 파일 생성
    readme_path = base_dir / "README.md"
    readme_content = """# 데이터 디렉토리 구조

## 구조
```
data/
├── train/
│   ├── ct/     # 학습용 CT 이미지 (800장 권장)
│   └── mri/    # 학습용 MRI 이미지 (800장 권장)
└── test/
    ├── ct/     # 테스트용 CT 이미지
    └── mri/    # 테스트용 MRI 이미지
```

## 이미지 형식
- 지원 형식: PNG, JPG, JPEG
- 권장 해상도: 512×512 이상
- 그레이스케일 이미지 권장

## 데이터 준비
1. CT 이미지를 `train/ct/` 또는 `test/ct/`에 배치
2. MRI 이미지를 `train/mri/` 또는 `test/mri/`에 배치
3. Unpaired 데이터: CT와 MRI가 1:1로 매칭되지 않아도 됨

## 참고
- NIH Cancer Imaging Archive 등에서 데이터셋 다운로드 가능
- 의료 영상 데이터는 개인정보 보호 규정을 준수해야 함
"""
    
    readme_path.write_text(readme_content, encoding='utf-8')
    print(f"Created: {readme_path}")
    print("\n✅ Data directory structure created!")
    print("Please place your CT and MRI images in the respective directories.")


if __name__ == "__main__":
    create_data_structure()

