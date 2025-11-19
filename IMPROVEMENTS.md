# Source Separation Module - 개선사항

## 적용된 개선사항 (2025-01-19)

### 🔴 Critical 개선

#### 1. MDX-Net Mock 구현 명확화
**문제**: Mock 구현이 조용히 대체되어 사용자가 인지하지 못함

**개선**:
- `allow_mock` 파라미터 추가로 명시적 제어
- Mock 사용 시 명확한 경고 메시지 출력
- `ModelLoadError` 예외 클래스로 실패 처리

**변경 파일**: `modules/mdx_model.py`

```python
# Before
MDXNetModel()  # 조용히 Mock으로 폴백

# After
MDXNetModel(allow_mock=False)  # 실패 시 즉시 에러
# 또는
MDXNetModel(allow_mock=True)   # 명시적 Mock 허용 (테스트용)
```

#### 2. 에러 처리 통일
**개선**:
- 모든 모델에 `ModelLoadError` 커스텀 예외 적용
- ImportError와 RuntimeError 구분
- 명확한 에러 메시지 및 해결 방법 제시

**변경 파일**:
- `modules/mdx_model.py`
- `modules/demucs_model.py`

### 🟡 Important 개선

#### 3. 메모리 관리 개선
**기능**:
- GPU 메모리 자동 체크 및 경고
- 모델 간 GPU 캐시 자동 정리
- OOM 에러 명확한 메시지 처리

**변경 파일**: `modules/ensemble.py`

**추가 기능**:
```python
# GPU 메모리 체크
_check_gpu_memory()  # 2GB 미만 시 경고

# 자동 캐시 정리
_clear_gpu_cache()  # 모델 간 실행 시 자동 호출
```

#### 4. Logging 체계화
**기능**:
- 전체 모듈 logging 통합
- CLI에 `--verbose`, `--log-file` 옵션 추가
- 파일 로그 지원

**새 파일**: `utils/logging_config.py`

**사용법**:
```bash
# 상세 로깅
python modules/source_separator.py input.wav -o vocals.wav --verbose

# 파일 로깅
python modules/source_separator.py input.wav -o vocals.wav --log-file separation.log
```

#### 5. Configuration Validation 강화
**개선**:
- MDX ratio 최소값 검증 (0.3 이상)
- 주파수 범위 검증 (가청 범위)
- Sample rate 표준값 검증
- n_fft power of 2 검증
- hop_length 상대적 검증

**변경 파일**: `config/separation_config.py`

**에러 예시**:
```python
# Before: 잘못된 설정도 통과
config = EnsembleConfig(mdx_ratio=0.1, demucs_ratio=0.9)  # 허용됨

# After: 즉시 에러
config = EnsembleConfig(mdx_ratio=0.1, demucs_ratio=0.9)
# ValueError: mdx_ratio too low (0.10). MDX-Net should have at least 30% weight
```

---

## 개선 효과

### 안정성
- ✅ 모델 로딩 실패 즉시 감지
- ✅ GPU OOM 명확한 에러 메시지
- ✅ 잘못된 설정 즉시 차단

### 디버깅
- ✅ 상세 로그로 문제 추적 용이
- ✅ 파일 로그로 이력 보존
- ✅ 메모리 사용량 모니터링

### 사용성
- ✅ 명확한 에러 메시지
- ✅ 해결 방법 제시
- ✅ 프로덕션 vs 테스트 명확한 구분

---

## 남은 개선 과제 (향후)

### Phase 2: Performance
- [ ] 청크 기반 처리 (긴 오디오)
- [ ] STFT 캐싱
- [ ] 배치 처리 지원

### Phase 3: Quality
- [ ] 통합 테스트 추가
- [ ] 성능 벤치마크
- [ ] Type hints numpy.typing 완성

---

## 마이그레이션 가이드

### API 변경사항

#### 1. SourceSeparator 초기화
```python
# Before
separator = SourceSeparator()

# After (권장 - 프로덕션)
separator = SourceSeparator(allow_mock=False)

# 테스트/개발용만
separator = SourceSeparator(allow_mock=True)
```

#### 2. CLI 옵션 추가
```bash
# 상세 로깅 활성화
python modules/source_separator.py input.wav -o vocals.wav --verbose

# 로그 파일 저장
python modules/source_separator.py input.wav -o vocals.wav --log-file separation.log
```

### 에러 처리
```python
from modules.mdx_model import ModelLoadError
from modules.source_separator import SourceSeparator

try:
    separator = SourceSeparator(allow_mock=False)
    result = separator.separate('input.wav', 'vocals.wav')
except ModelLoadError as e:
    print(f"모델 로딩 실패: {e}")
    # 대응 로직
except RuntimeError as e:
    if "out of memory" in str(e):
        print("GPU 메모리 부족 - CPU 모드로 재시도")
        # CPU 모드로 재시도
```

---

## 테스트 방법

### 1. 정상 동작 테스트
```bash
python modules/source_separator.py test.wav -o vocals.wav --verbose
```

### 2. Mock 모드 테스트 (개발용)
```python
from modules.source_separator import SourceSeparator

separator = SourceSeparator(allow_mock=True)
result = separator.separate('test.wav', 'vocals.wav')
```

### 3. 에러 처리 테스트
```python
# 모델 로딩 실패 테스트
try:
    separator = SourceSeparator(allow_mock=False)
except ModelLoadError as e:
    print(f"예상된 에러: {e}")
```

### 4. 메모리 테스트
```bash
# 긴 오디오로 GPU 메모리 경고 확인
python modules/source_separator.py long_audio.wav -o vocals.wav --verbose
```

---

## 성능 비교

### Before
- Mock 사용 여부 불명확
- GPU OOM 시 cryptic error
- 디버깅 어려움

### After
- 명확한 에러 메시지
- GPU 메모리 미리 경고
- 상세 로그로 추적 가능

---

## 참고 자료

- [Logging Best Practices](https://docs.python.org/3/howto/logging.html)
- [Pydantic Validation](https://docs.pydantic.dev/latest/concepts/validators/)
- [PyTorch Memory Management](https://pytorch.org/docs/stable/notes/cuda.html)
