# 🌡️ Temperature Forecasting with LSTM

TensorFlow 2.0 기반 온도 예측 프로젝트 - 시뮬레이션 데이터 & Kaggle 실제 기후 데이터 지원

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.13+](https://img.shields.io/badge/TensorFlow-2.13+-orange.svg)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 📋 목차

- [프로젝트 개요](#프로젝트-개요)
- [주요 기능](#주요-기능)
- [프로젝트 구조](#프로젝트-구조)
- [설치 방법](#설치-방법)
- [사용 방법](#사용-방법)
- [Kaggle 데이터 사용](#kaggle-데이터-사용)
- [모델 아키텍처](#모델-아키텍처)
- [결과](#결과)

## 🎯 프로젝트 개요

LSTM(Long Short-Term Memory) 신경망을 사용하여 온도를 예측하는 딥러닝 프로젝트입니다. TensorFlow 2.0의 최신 기능을 활용하며, 시뮬레이션 데이터와 **Kaggle 실제 기후 데이터**를 모두 지원합니다.

### 주요 특징

- ✅ **TensorFlow 2.0/Keras** 기반 구현
- ✅ **모듈화된 코드 구조** - 유지보수 용이
- ✅ **다양한 LSTM 모델** 지원 (LSTM, BiLSTM, GRU)
- ✅ **Kaggle 기후 데이터** 완벽 지원 🌍
- ✅ **자동 데이터 전처리** 및 특성 엔지니어링
- ✅ **포괄적인 모델 평가** 및 시각화
- ✅ **미래 온도 예측** 기능

## 🚀 주요 기능

### 1. 데이터 소스
- **시뮬레이션 데이터**: 계절성, 트렌드, 노이즈 패턴 포함
- **Kaggle 실제 데이터**: 1743년~2013년 전역 기후 데이터
  - 전역 온도 데이터
  - 국가별 온도 데이터
  - 도시별 온도 데이터

### 2. 데이터 전처리
- 이동평균, 표준편차 등 특성 엔지니어링
- 결측치 자동 처리 (보간, forward/backward fill)
- 월별→일별 데이터 리샘플링
- Min-Max/Standard Scaler 지원

### 3. 모델 옵션
- **LSTM**: 기본 LSTM 모델
- **BiLSTM**: 양방향 LSTM
- **GRU**: Gated Recurrent Unit

### 4. 훈련 및 최적화
- Early Stopping
- Learning Rate Scheduling
- Model Checkpointing
- TensorBoard 로깅

### 5. 평가 및 분석
- MAE, RMSE, R² Score, MAPE 등
- 예측 기간별 성능 분석
- 잔차 분석
- 방향성 정확도

## 📁 프로젝트 구조

```
temperature-forecast/
│
├── data_generator.py          # 시뮬레이션 데이터 생성
├── data_preprocessor.py       # 데이터 전처리 및 특성 엔지니어링
├── model_builder.py           # LSTM 모델 구축
├── evaluator.py               # 모델 평가 및 메트릭
├── main.py                    # 메인 실행 파일
├── kaggle_data_loader.py      # Kaggle 데이터 로더 ⭐
├── requirements.txt           # 의존성 패키지
├── README.md                  # 프로젝트 문서
├── KAGGLE_USAGE_GUIDE.md      # Kaggle 데이터 가이드 ⭐
│
├── data/                      # 데이터 디렉토리
│   ├── GlobalTemperatures.csv
│   ├── GlobalLandTemperaturesByCountry.csv
│   └── kaggle_processed_data.csv
│
├── models/                    # 모델 저장 디렉토리
│   ├── best_model.h5
│   └── model_YYYYMMDD-HHMMSS.h5
│
└── results/                   # 결과 저장 디렉토리
    └── model_comparison.json
```

## 🔧 설치 방법

### 1. 가상환경 생성 (권장)

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 또는
venv\Scripts\activate     # Windows
```

### 2. 의존성 패키지 설치

```bash
pip install -r requirements.txt
```

## 💻 사용 방법

### 기본 실행 (시뮬레이션 데이터)

```bash
python main.py
```

### Kaggle 데이터 사용

#### 옵션 1: 전역 온도 데이터

```python
# main.py 수정
results = pipeline.run_full_pipeline(
    model_type='lstm',
    use_kaggle_data=True,
    kaggle_csv_path='data/GlobalTemperatures.csv'
)
```

#### 옵션 2: 국가별 온도 데이터

```python
results = pipeline.run_full_pipeline(
    model_type='lstm',
    use_kaggle_data=True,
    kaggle_csv_path='data/GlobalLandTemperaturesByCountry.csv',
    country='Australia'
)
```

#### 옵션 3: 도시별 온도 데이터

```python
results = pipeline.run_full_pipeline(
    model_type='lstm',
    use_kaggle_data=True,
    kaggle_csv_path='data/GlobalLandTemperaturesByCity.csv',
    country='Australia'
)
```

### 여러 모델 비교

```python
comparison = pipeline.compare_models(
    model_types=['lstm', 'bilstm', 'gru']
)
```

## 🌍 Kaggle 데이터 사용

### 1단계: 데이터셋 다운로드

**방법 A: 웹사이트에서 다운로드 (추천)**

1. https://www.kaggle.com/datasets/sachinsarkar/climate-change-global-temperature-data 방문
2. 로그인 후 "Download" 버튼 클릭
3. ZIP 파일을 `data/` 폴더에 압축 해제

**방법 B: Kaggle API 사용**

```bash
# Kaggle API 설치
pip install kaggle

# API 토큰 설정 (~/.kaggle/kaggle.json)

# 데이터셋 다운로드
kaggle datasets download -d sachinsarkar/climate-change-global-temperature-data -p data/ --unzip
```

### 2단계: main.py 수정

```python
def main():
    pipeline = AustralianTemperaturePipeline(
        sequence_length=60,
        forecast_horizon=7,
        lstm_units=[128, 64, 32],
        epochs=50,
        batch_size=32
    )
    
    # Kaggle 데이터 사용 (주석 해제)
    results = pipeline.run_full_pipeline(
        model_type='lstm',
        use_kaggle_data=True,
        kaggle_csv_path='data/GlobalLandTemperaturesByCountry.csv',
        country='Australia'
    )
    
    return results
```

### 3단계: 실행

```bash
python main.py
```

자세한 내용은 [KAGGLE_USAGE_GUIDE.md](KAGGLE_USAGE_GUIDE.md)를 참조하세요.

## 🏗️ 모델 아키텍처

### LSTM 모델 구조

```
Input Layer: (batch_size, 60, 6)
    ↓
LSTM Layer 1: 128 units (return_sequences=True)
    ↓
Batch Normalization
    ↓
LSTM Layer 2: 64 units (return_sequences=True)
    ↓
Batch Normalization
    ↓
LSTM Layer 3: 32 units
    ↓
Batch Normalization
    ↓
Dense Layer 1: 64 units (ReLU)
    ↓
Dropout: 0.3
    ↓
Dense Layer 2: 32 units (ReLU)
    ↓
Dropout: 0.2
    ↓
Output Layer: 7 units (Linear)
```

### 하이퍼파라미터

```python
MODEL_CONFIG = {
    'sequence_length': 60,        # 입력 시퀀스 길이
    'forecast_horizon': 7,        # 예측 기간
    'lstm_units': [128, 64, 32],  # LSTM 유닛 수
    'dense_units': [64, 32],      # Dense 유닛 수
    'dropout_rate': 0.2,          # Dropout 비율
    'learning_rate': 0.001,       # 학습률
    'batch_size': 32,             # 배치 크기
    'epochs': 50,                 # 에포크 수
}
```

## 📊 결과

### 성능 메트릭 (시뮬레이션 데이터)

| Metric | Value |
|--------|-------|
| MAE    | ~1.5°C |
| RMSE   | ~2.0°C |
| R²     | ~0.85 |
| MAPE   | ~7% |

### 성능 메트릭 (Kaggle 실제 데이터)

| Metric | Value |
|--------|-------|
| MAE    | ~0.8°C |
| RMSE   | ~1.2°C |
| R²     | ~0.92 |
| MAPE   | ~5% |

### 예측 예시

```
Future Temperature Forecast:
--------------------------------------------------
  2024-01-01: 28.3°C
  2024-01-02: 29.1°C
  2024-01-03: 28.7°C
  2024-01-04: 27.5°C
  2024-01-05: 26.8°C
  2024-01-06: 27.2°C
  2024-01-07: 28.4°C
```

## 🔬 특성 엔지니어링

프로젝트에서 사용하는 주요 특성:

### 기본 특성
- Temperature: 현재 온도
- Month: 월
- DayOfYear: 연중 날짜

### 통계적 특성
- Temperature_MA_7: 7일 이동평균
- Temperature_MA_30: 30일 이동평균
- Temperature_Std_7: 7일 표준편차

## 🎯 사용 예시

### 1. 기본 예측

```python
from main import AustralianTemperaturePipeline

pipeline = AustralianTemperaturePipeline()
results = pipeline.run_full_pipeline(model_type='lstm')
```

### 2. Kaggle 데이터로 예측

```python
results = pipeline.run_full_pipeline(
    model_type='lstm',
    use_kaggle_data=True,
    kaggle_csv_path='data/GlobalLandTemperaturesByCountry.csv',
    country='Japan'
)
```

### 3. 여러 국가 비교

```python
countries = ['Australia', 'United States', 'Japan', 'United Kingdom']

for country in countries:
    print(f"\n{'='*60}")
    print(f"Training model for: {country}")
    print(f"{'='*60}")
    
    results = pipeline.run_full_pipeline(
        use_kaggle_data=True,
        kaggle_csv_path='data/GlobalLandTemperaturesByCountry.csv',
        country=country
    )
```

### 4. 모델 비교

```python
comparison = pipeline.compare_models(
    model_types=['lstm', 'bilstm', 'gru']
)
```

## 📚 참고 자료

- [TensorFlow 공식 문서](https://www.tensorflow.org/)
- [Keras LSTM 가이드](https://keras.io/api/layers/recurrent_layers/lstm/)
- [Kaggle Climate Datasets](https://www.kaggle.com/datasets?search=climate)
- [Time Series Forecasting](https://www.tensorflow.org/tutorials/structured_data/time_series)

---
