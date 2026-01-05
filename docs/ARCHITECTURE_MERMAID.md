# 🎨 Medical Image Translation 아키텍처 Mermaid 다이어그램

## 전체 시스템 아키텍처

```mermaid
flowchart TB
 subgraph Data["📊 Data Layer"]
    direction LR
        CT_DATA["CT Images<br/>800 images<br/>Unpaired Dataset"]
        MRI_DATA["MRI Images<br/>800 images<br/>Unpaired Dataset"]
  end
 subgraph Preprocess["🔄 Preprocessing Layer"]
        HU["Hounsfield Unit<br/>Normalization"]
        WINDOW["Window Leveling<br/>Center: 40, Width: 400"]
        AUG["Data Augmentation<br/>Rotation ±15°<br/>Brightness ±10%<br/>Contrast ±10%"]
        RESIZE["Resize 512×512<br/>Normalize -1,1"]
  end
 subgraph CycleGAN["🔄 CycleGAN Model"]
    direction TB
        subgraph Gen["Generators"]
            G["Generator G<br/>CT → MRI<br/>ResNet 9 blocks"]
            F["Generator F<br/>MRI → CT<br/>ResNet 9 blocks"]
        end
        subgraph Disc["Discriminators"]
            DX["Discriminator DX<br/>CT 판별<br/>PatchGAN 70×70"]
            DY["Discriminator DY<br/>MRI 판별<br/>PatchGAN 70×70"]
        end
  end
 subgraph Loss["📉 Loss Functions"]
    direction TB
        ADV["Adversarial Loss<br/>λ = 1.0<br/>LSGAN"]
        CYCLE["Cycle Consistency Loss<br/>λ = 10.0<br/>L1 Loss"]
        PERCEPTUAL["Perceptual Loss<br/>λ = 1.0<br/>VGG-based"]
        IDENTITY["Identity Loss<br/>λ = 0.5<br/>L1 Loss"]
  end
 subgraph Training["🎓 Training Process"]
        OPT_G["Optimizer G<br/>Adam lr=0.0002"]
        OPT_D["Optimizer D<br/>Adam lr=0.0001"]
        SCHEDULER["LR Scheduler<br/>Epoch 1-50: Fixed<br/>Epoch 51-100: Linear Decay"]
        STAB["Stabilization<br/>Spectral Norm<br/>Label Smoothing<br/>G:2, D:1 Update"]
  end
 subgraph Output["📤 Output"]
        CT2MRI["CT → MRI<br/>Fake MRI"]
        MRI2CT["MRI → CT<br/>Fake CT"]
        CYCLE_CT["CT → MRI → CT<br/>Reconstructed CT"]
        CYCLE_MRI["MRI → CT → MRI<br/>Reconstructed MRI"]
  end
    CT_DATA --> Preprocess
    MRI_DATA --> Preprocess
    Preprocess --> CycleGAN
    CycleGAN --> Gen
    CycleGAN --> Disc
    Gen --> Loss
    Disc --> Loss
    Loss --> Training
    Training --> CycleGAN
    CycleGAN --> Output
    
    style Data fill:#E3F2FD
    style Preprocess fill:#FFF3E0
    style CycleGAN fill:#C8E6C9
    style Loss fill:#FFEBEE
    style Training fill:#F3E5F5
    style Output fill:#E8F5E9
```

## CycleGAN 구조 상세

```mermaid
flowchart TB
    subgraph Cycle["Cycle Consistency Flow"]
        CT[CT Image<br/>Domain X] -->|Generator G| MRI_FAKE[Fake MRI<br/>Domain Y]
        MRI_FAKE -->|Generator F| CT_REC[Reconstructed CT<br/>Domain X]
        CT -. Cycle Loss .-> CT_REC
        
        MRI[MRI Image<br/>Domain Y] -->|Generator F| CT_FAKE[Fake CT<br/>Domain X]
        CT_FAKE -->|Generator G| MRI_REC[Reconstructed MRI<br/>Domain Y]
        MRI -. Cycle Loss .-> MRI_REC
    end
    
    subgraph Disc["Discriminator Flow"]
        CT -->|Real| DX[Discriminator DX<br/>CT 판별]
        CT_FAKE -->|Fake| DX
        
        MRI -->|Real| DY[Discriminator DY<br/>MRI 판별]
        MRI_FAKE -->|Fake| DY
    end
    
    style CT fill:#E3F2FD
    style MRI fill:#E3F2FD
    style CT_FAKE fill:#FFE0B2
    style MRI_FAKE fill:#FFE0B2
    style DX fill:#FFCCBC
    style DY fill:#FFCCBC
```

## Generator 구조 (ResNet 기반)

```mermaid
flowchart TD
    INPUT[Input Image<br/>512×512×1] --> ENC1[Encoder Block 1<br/>Conv 7×7, 64 filters<br/>ReflectionPad + InstanceNorm]
    ENC1 --> ENC2[Encoder Block 2<br/>Downsample<br/>Conv 3×3, 128 filters<br/>Stride=2]
    ENC2 --> ENC3[Encoder Block 3<br/>Downsample<br/>Conv 3×3, 256 filters<br/>Stride=2]
    ENC3 --> RES1[Residual Block 1<br/>ReflectionPad + Conv<br/>InstanceNorm + Skip]
    RES1 --> RES2[Residual Block 2]
    RES2 --> RES3[Residual Block 3]
    RES3 --> RES4[Residual Block 4]
    RES4 --> RES5[Residual Block 5]
    RES5 --> RES6[Residual Block 6]
    RES6 --> RES7[Residual Block 7]
    RES7 --> RES8[Residual Block 8]
    RES8 --> RES9[Residual Block 9<br/>구조 보존 핵심]
    RES9 --> DEC1[Decoder Block 1<br/>Upsample<br/>ConvTranspose 3×3, 128<br/>Stride=2]
    DEC1 --> DEC2[Decoder Block 2<br/>Upsample<br/>ConvTranspose 3×3, 64<br/>Stride=2]
    DEC2 --> OUTPUT[Output Layer<br/>Conv 7×7, 1 filter<br/>Tanh Activation<br/>512×512×1]
    
    style INPUT fill:#E3F2FD
    style RES9 fill:#FFE0B2
    style OUTPUT fill:#C8E6C9
```

## Discriminator 구조 (PatchGAN)

```mermaid
flowchart TD
    INPUT[Input Image<br/>512×512×1] --> CONV1[Conv Block 1<br/>Conv 4×4, 64 filters<br/>Stride=2<br/>LeakyReLU 0.2]
    CONV1 --> CONV2[Conv Block 2<br/>Conv 4×4, 128 filters<br/>Stride=2<br/>InstanceNorm<br/>LeakyReLU 0.2]
    CONV2 --> CONV3[Conv Block 3<br/>Conv 4×4, 256 filters<br/>Stride=2<br/>InstanceNorm<br/>LeakyReLU 0.2]
    CONV3 --> CONV4[Conv Block 4<br/>Conv 4×4, 512 filters<br/>Stride=1<br/>InstanceNorm<br/>LeakyReLU 0.2]
    CONV4 --> OUTPUT[Output Layer<br/>Conv 4×4, 1 filter<br/>Stride=1<br/>70×70×1 Patch]
    
    style INPUT fill:#E3F2FD
    style OUTPUT fill:#FFCCBC
```

## Loss 함수 조합

```mermaid
graph TB
    subgraph Losses["Loss Components"]
        ADV[Adversarial Loss<br/>LSGAN<br/>λ = 1.0]
        CYCLE[Cycle Consistency Loss<br/>L1 Loss<br/>λ = 10.0<br/>구조 보존 강조]
        PERCEPTUAL[Perceptual Loss<br/>VGG Feature Loss<br/>λ = 1.0<br/>경계·질감 보존]
        IDENTITY[Identity Loss<br/>L1 Loss<br/>λ = 0.5<br/>불필요한 변화 방지]
    end
    
    TOTAL[Total Generator Loss<br/>= Adv + 10×Cycle + Perceptual + 0.5×Identity]
    
    ADV --> TOTAL
    CYCLE --> TOTAL
    PERCEPTUAL --> TOTAL
    IDENTITY --> TOTAL
    
    style CYCLE fill:#ffcdd2
    style TOTAL fill:#c8e6c9
```

## 학습 프로세스

```mermaid
flowchart TD
    START[Start Training] --> INIT[Initialize Models<br/>Generator G, F<br/>Discriminator DX, DY]
    INIT --> LOAD[Load Data<br/>CT 800장, MRI 800장<br/>Unpaired]
    LOAD --> EPOCH{For each Epoch<br/>1 to 100}
    
    EPOCH --> BATCH{For each Batch}
    BATCH --> FORWARD[Forward Pass<br/>CT → MRI → CT<br/>MRI → CT → MRI]
    FORWARD --> COMPUTE[Compute Losses<br/>Adversarial<br/>Cycle<br/>Perceptual<br/>Identity]
    
    COMPUTE --> UPDATE_D[Update Discriminator<br/>1 time<br/>Adam lr=0.0001]
    UPDATE_D --> UPDATE_G[Update Generator<br/>2 times<br/>Adam lr=0.0002]
    UPDATE_G --> CHECK_BATCH{More Batches?}
    
    CHECK_BATCH -->|Yes| BATCH
    CHECK_BATCH -->|No| EVAL[Evaluation<br/>SSIM, PSNR 계산<br/>이미지 시각화]
    
    EVAL --> SAVE{Save Interval?<br/>Every 10 epochs}
    SAVE -->|Yes| CHECKPOINT[Save Checkpoint<br/>Best Model<br/>Visualization]
    SAVE -->|No| SCHEDULE[Update LR Scheduler]
    
    CHECKPOINT --> SCHEDULE
    SCHEDULE --> CHECK_EPOCH{More Epochs?}
    CHECK_EPOCH -->|Yes| EPOCH
    CHECK_EPOCH -->|No| END[Training Complete<br/>Best Model Saved]
    
    style START fill:#c8e6c9
    style END fill:#c8e6c9
    style COMPUTE fill:#fff3e0
    style CHECKPOINT fill:#e1f5fe
```

## 데이터 전처리 파이프라인

```mermaid
flowchart LR
    RAW[Raw Medical Image<br/>DICOM/NIfTI/PNG] --> HU[Hounsfield Unit<br/>Normalization<br/>Window Leveling]
    HU --> FILTER[Median Filter<br/>Noise Reduction<br/>Kernel: 3×3]
    FILTER --> AUG{Training?}
    AUG -->|Yes| ROTATE[Rotation<br/>±15 degrees]
    ROTATE --> BRIGHT[Brightness<br/>±10%]
    BRIGHT --> CONTRAST[Contrast<br/>±10%]
    AUG -->|No| RESIZE[Resize<br/>512×512]
    CONTRAST --> RESIZE
    RESIZE --> NORM[Normalize<br/>-1 to 1 range]
    NORM --> TENSOR[Tensor Format<br/>Ready for Model]
    
    style RAW fill:#E3F2FD
    style TENSOR fill:#C8E6C9
```

## 학습 안정화 전략

```mermaid
graph TB
    subgraph Stabilization["학습 안정화 기법"]
        SN[Spectral Normalization<br/>Discriminator에 적용<br/>과도한 판별 성능 방지]
        LS[Label Smoothing<br/>0.1<br/>Mode Collapse 방지]
        LR[Learning Rate Schedule<br/>Epoch 1-50: 0.0002 고정<br/>Epoch 51-100: 선형 감소]
        BALANCE[Update Balance<br/>Generator: 2번<br/>Discriminator: 1번<br/>학습 균형 유지]
    end
    
    RESULT[안정적인 학습<br/>SSIM: 0.82 → 0.88]
    
    SN --> RESULT
    LS --> RESULT
    LR --> RESULT
    BALANCE --> RESULT
    
    style Stabilization fill:#fff3e0
    style RESULT fill:#c8e6c9
```

## 평가 메트릭

```mermaid
flowchart TB
    INPUT[Generated Image] --> SSIM[SSIM<br/>Structural Similarity<br/>구조 유사도<br/>Target: 0.88]
    INPUT --> PSNR[PSNR<br/>Peak Signal-to-Noise<br/>신호 대 잡음비<br/>Target: 28.5 dB]
    INPUT --> VISUAL[Visual Inspection<br/>의료진 평가<br/>10장 중 8장 활용 가능]
    
    SSIM --> METRIC[Performance Metrics]
    PSNR --> METRIC
    VISUAL --> METRIC
    
    style INPUT fill:#E3F2FD
    style METRIC fill:#C8E6C9
```

## 전체 시스템 흐름

```mermaid
sequenceDiagram
    participant User
    participant Script
    participant DataLoader
    participant Preprocess
    participant Model as CycleGAN Model
    participant Loss
    participant Optimizer
    participant TensorBoard
    
    User->>Script: python train.py
    Script->>DataLoader: Load CT & MRI images
    DataLoader->>Preprocess: Apply augmentation
    Preprocess->>Model: Batch of images
    
    loop For each batch
        Model->>Model: Forward Pass<br/>CT → MRI → CT<br/>MRI → CT → MRI
        Model->>Loss: Compute Losses
        Loss->>Optimizer: Backward Pass
        Optimizer->>Model: Update Weights
        Model->>TensorBoard: Log Metrics
    end
    
    Model->>Script: Save Checkpoint
    Script->>User: Training Complete
```

## 컴포넌트 의존성

```mermaid
graph TD
    TRAIN[train.py] --> CONFIG[config.py]
    TRAIN --> MODEL[models/cyclegan.py]
    TRAIN --> LOSS[losses/losses.py]
    TRAIN --> DATA[data/dataset.py]
    TRAIN --> VIZ[utils/visualization.py]
    
    MODEL --> GEN[models/generator.py]
    MODEL --> DISC[models/discriminator.py]
    
    DATA --> PREPROC[utils/preprocessing.py]
    
    EVAL[evaluate.py] --> CONFIG
    EVAL --> MODEL
    EVAL --> DATA
    EVAL --> VIZ
    
    INFER[inference.py] --> CONFIG
    INFER --> MODEL
    
    style TRAIN fill:#ffcdd2
    style MODEL fill:#c8e6c9
    style LOSS fill:#fff3e0
```

## 프로젝트 구조

```mermaid
graph TB
    subgraph Project["Medical Image Translation Project"]
        ROOT[medical-image-translation/]
        
        subgraph Models["models/"]
            GEN[generator.py<br/>ResNet Generator]
            DISC[discriminator.py<br/>PatchGAN]
            CYCLE[cyclegan.py<br/>CycleGAN Model]
        end
        
        subgraph Losses["losses/"]
            LOSS_FILE[losses.py<br/>4 Loss Functions]
        end
        
        subgraph Data["data/"]
            DATASET[dataset.py<br/>MedicalImageDataset]
        end
        
        subgraph Utils["utils/"]
            PREPROC[preprocessing.py<br/>HU Normalization]
            VIZ[visualization.py<br/>SSIM, PSNR]
        end
        
        subgraph Scripts["scripts/"]
            SETUP[setup_data.py<br/>Directory Setup]
        end
        
        subgraph Docs["docs/"]
            ARCH[ARCHITECTURE.md]
            DIAGRAM[ARCHITECTURE_DIAGRAM.md]
            MERMAID[ARCHITECTURE_MERMAID.md]
        end
        
        TRAIN[train.py<br/>Training Script]
        EVAL[evaluate.py<br/>Evaluation Script]
        INFER[inference.py<br/>Inference Script]
        CONFIG[config.py<br/>Configuration]
    end
    
    ROOT --> Models
    ROOT --> Losses
    ROOT --> Data
    ROOT --> Utils
    ROOT --> Scripts
    ROOT --> Docs
    ROOT --> TRAIN
    ROOT --> EVAL
    ROOT --> INFER
    ROOT --> CONFIG
    
    style ROOT fill:#E3F2FD
    style Models fill:#C8E6C9
    style Losses fill:#FFF3E0
```

## 핵심 설계 결정

```mermaid
mindmap
  root((CycleGAN<br/>Design Decisions))
    Generator
      ResNet Blocks
        6 blocks: 디테일 부족
        9 blocks: 최적 균형 ✓
        12 blocks: 비효율적
      Structure Preservation
        Residual Connections
        Instance Normalization
    Discriminator
      PatchGAN
        70×70 패치
        국소 패턴 판별
        고주파 디테일 포착
      Spectral Normalization
        학습 안정화
    Loss Functions
      Cycle Loss
        λ = 10.0
        구조 보존 강조
      Perceptual Loss
        VGG-based
        경계·질감 보존
      Identity Loss
        λ = 0.5
        불필요한 변화 방지
    Training
      Learning Rate
        G: 0.0002
        D: 0.0001
      Update Ratio
        G: 2 times
        D: 1 time
      Schedule
        Epoch 1-50: Fixed
        Epoch 51-100: Decay
```

## 사용 예시

이 Mermaid 코드는 다음 플랫폼에서 사용할 수 있습니다:

1. **GitHub/GitLab**: Markdown 파일에 직접 삽입하면 자동 렌더링
2. **Mermaid Live Editor**: https://mermaid.live/
3. **VS Code**: Mermaid 확장 설치 후 미리보기
4. **Notion, Obsidian**: Mermaid 지원
5. **PowerPoint**: Mermaid를 이미지로 변환하여 삽입

### GitHub에서 사용하기

```markdown
## 아키텍처 다이어그램

\`\`\`mermaid
flowchart TB
    A[CT Image] --> B[Generator G]
    B --> C[MRI Image]
\`\`\`
```

이렇게 작성하면 GitHub에서 자동으로 다이어그램이 렌더링됩니다!

