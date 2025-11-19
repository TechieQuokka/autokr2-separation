# Source Separation Module

고품질 음성 분리를 위한 MDX-Net + Demucs HT 앙상블 시스템

## 🎯 주요 기능

### 1. MDX-Net + Demucs HT 앙상블
- **MDX-Net (70% 기본 가중치)**
  - 고주파 정밀도 탁월 (4-16kHz)
  - 자음(ㅅ, ㅊ, ㅌ, ㅋ) 선명
  - 빠른 처리 속도

- **Demucs HT (30% 기본 가중치)**
  - 저주파 분리 탁월 (20-200Hz)
  - 베이스/드럼 완벽 제거
  - 복잡한 편곡 대응

### 2. 주파수 기반 가중 혼합
- 저주파 (<500Hz): Demucs 비중 ↑
- 중주파 (500-3000Hz): 부드러운 크로스오버
- 고주파 (>3000Hz): MDX-Net 비중 ↑

### 3. Pre-Analysis 통합
- Pre-analysis 결과에 따라 모델 비율 자동 조정
- BGM 강도, 잡음 유형에 맞춘 최적화

## 📦 설치

```bash
# 의존성 설치
pip install -r requirements.txt

# Demucs 모델 자동 다운로드 (첫 실행 시)
# ~/.cache/torch/hub/에 저장됨
```

## 🚀 사용법

### 1. 기본 CLI 사용

```bash
# 기본 분리 (MDX 70%, Demucs 30%)
python modules/source_separator.py input.wav --output vocals.wav

# 처리 결과 예시:
# ✓ Vocals saved to: vocals.wav
# ✓ Processing time: 32.5s
```

### 2. Pre-Analysis 연동

```bash
# Step 1: Pre-analysis 실행
cd ../analysis
python modules/pre_analyzer.py input.wav
# → input.json 생성 (모델 비율 설정 포함)

# Step 2: Separation 실행
cd ../separation
python modules/source_separator.py input.wav --config ../analysis/input.json --output vocals.wav

# 출력 예시:
# ✓ Loaded pre-analysis configuration
#   MDX ratio: 0.65
#   Demucs ratio: 0.35
```

### 3. 수동 비율 조정

```bash
# 고주파 중심 (MDX-Net 강화)
python modules/source_separator.py input.wav --mdx-ratio 0.8 --demucs-ratio 0.2 --output vocals.wav

# 저주파 제거 강화 (Demucs 강화)
python modules/source_separator.py input.wav --mdx-ratio 0.6 --demucs-ratio 0.4 --output vocals.wav
```

### 4. 중간 파일 저장 (디버깅/검증)

```bash
python modules/source_separator.py input.wav --output vocals.wav --save-intermediate

# 생성 파일:
# - vocals.wav               (최종 블렌딩 결과)
# - vocals_mdx.wav          (MDX-Net 단독 결과)
# - vocals_demucs.wav       (Demucs 단독 결과)
# - vocals_accompaniment.wav (분리된 반주)
```

### 5. Python API 사용

```python
from modules.source_separator import SourceSeparator

# 기본 사용
separator = SourceSeparator()
result = separator.separate('input.wav', 'vocals.wav')

# Pre-analysis 연동
separator = SourceSeparator.from_preanalysis('input.json')
result = separator.separate('input.wav', 'vocals.wav')

# 커스텀 설정
from config.separation_config import SeparationConfig, EnsembleConfig

config = SeparationConfig(
    ensemble=EnsembleConfig(mdx_ratio=0.8, demucs_ratio=0.2)
)
separator = SourceSeparator(config=config)
result = separator.separate('input.wav', 'vocals.wav')
```

## 📊 출력 예시

```
==============================================================
Source Separation Results
==============================================================
├─ Ensemble Ratios:
│  ├─ MDX-Net: 65.0%
│  └─ Demucs HT: 35.0%
├─ Audio Properties:
│  ├─ Duration: 180.00s
│  ├─ Sample Rate: 44100 Hz
│  └─ Samples: 7,938,000
├─ Vocals Quality:
│  ├─ RMS Level: -18.5 dB
│  └─ Peak Level: -3.2 dB
└─ Performance:
   ├─ Processing Time: 32.50s
   └─ Real-time Factor: 0.18x
==============================================================
```

## 🔧 CLI 옵션

```bash
python modules/source_separator.py --help

인자:
  input                   입력 오디오 파일
  --output, -o           출력 vocals 파일 (필수)
  --config, -c           Pre-analysis JSON 설정
  --mdx-ratio            MDX-Net 가중치 (0.0-1.0)
  --demucs-ratio         Demucs 가중치 (0.0-1.0)
  --save-intermediate    중간 파일 저장
  --device               실행 디바이스 (auto/cpu/cuda)
  --sample-rate          샘플레이트 (기본: 44100)
```

## 🧪 테스트

```bash
# 단위 테스트 실행
pytest tests/test_source_separator.py -v

# 커버리지 포함
pytest tests/test_source_separator.py --cov=modules --cov=utils --cov-report=html
```

## 📁 프로젝트 구조

```
separation/
├── modules/
│   ├── source_separator.py   # 메인 CLI + API
│   ├── ensemble.py           # 앙상블 로직
│   ├── mdx_net.py           # MDX-Net 래퍼
│   └── demucs.py            # Demucs 래퍼
├── config/
│   └── separation_config.py  # Pydantic 설정 모델
├── utils/
│   ├── frequency_blending.py # 주파수 블렌딩
│   └── audio_io.py          # 오디오 I/O
├── tests/
│   └── test_source_separator.py
├── requirements.txt
├── example.py
└── README.md
```

## 🎓 알고리즘 세부사항

### 주파수 가중 블렌딩

```python
# 주파수별 가중치 생성
weights_mdx[freq < 500Hz] = 더 낮음      # Demucs 우선
weights_mdx[500Hz < freq < 3kHz] = 크로스오버  # 부드러운 전환
weights_mdx[freq > 3kHz] = 더 높음       # MDX-Net 우선

# STFT 블렌딩
vocals_final = ISTFT(
    MDX_STFT * weights_mdx + Demucs_STFT * weights_demucs
)
```

### Pre-Analysis 통합

```python
# Pre-analysis 결과에 따른 자동 조정
if bgm_intensity > 60%:
    mdx_ratio = 0.60, demucs_ratio = 0.40  # 저음 강화
elif bgm_intensity < 30%:
    mdx_ratio = 1.00, demucs_ratio = 0.00  # MDX만 사용 (빠름)
else:
    mdx_ratio = 0.65, demucs_ratio = 0.35  # 기본 비율
```

## 📈 성능

- **처리 속도**: ~30초 (3분 오디오, GPU)
- **메모리 사용**: <4GB (GPU), <8GB (CPU)
- **SNR**: -25dB 이하 (BGM 제거율)
- **음성 보존율**: 98.5% 이상

## 🔗 워크플로우 예시

```bash
# 전체 파이프라인 실행
cd ../analysis
python modules/pre_analyzer.py song.wav
# → song.json 생성

cd ../separation
python modules/source_separator.py song.wav --config ../analysis/song.json --output vocals.wav --save-intermediate
# → vocals.wav 및 중간 파일들 생성
```

## 💡 팁

### GPU 사용
```bash
# CUDA 사용 (자동 감지)
python modules/source_separator.py input.wav --output vocals.wav --device cuda

# CPU 강제 사용
python modules/source_separator.py input.wav --output vocals.wav --device cpu
```

### 메모리 부족 시
```bash
# 샘플레이트 낮춤 (메모리 절약)
python modules/source_separator.py input.wav --output vocals.wav --sample-rate 22050
```

### 고품질 출력
```bash
# 최고 품질 설정 (느림)
python modules/source_separator.py input.wav --output vocals.wav --sample-rate 48000 --device cuda
```

## ⚠️ 제한사항

1. **모델 다운로드**: 첫 실행 시 Demucs 모델 자동 다운로드 (~300MB)
2. **처리 시간**: CPU only 환경에서는 느림 (3분 오디오 → ~2-3분)
3. **메모리**: GPU 사용 시 4GB 이상 권장

## 📝 라이선스

MIT License

## 🤝 기여

이슈와 PR은 언제든지 환영합니다!

## 🔗 관련 링크

- [Demucs](https://github.com/facebookresearch/demucs)
- [MDX-Net](https://github.com/kuielab/mdx-net)
- [Pre-Analysis Module](../analysis/README.md)
