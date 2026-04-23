# 🌡️ Australian Temperature Forecast

LSTM / BiLSTM / GRU 기반 일일 기온 예측 **풀스택 애플리케이션** — FastAPI + TensorFlow 2.x 백엔드와 React + Vite + TypeScript 프런트엔드로 구성되어 있으며, CSV 업로드부터 실시간 학습 모니터링, 저장된 모델을 이용한 7일 예측까지 브라우저에서 바로 수행할 수 있습니다.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.x](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![React 18](https://img.shields.io/badge/React-18-61dafb.svg)](https://react.dev/)
[![Vite 5](https://img.shields.io/badge/Vite-5-646cff.svg)](https://vitejs.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

---

## 🖼️ Demo

### Datasets 패널 — 백엔드 헬스, CSV 업로드, 데이터셋 미리보기
![Datasets Panel](./demo1.png)

### Train 패널 — 학습 설정, SSE 기반 실시간 epoch 모니터링
![Train Panel](./demo2.png)

---

## 📋 목차

- [주요 기능](#-주요-기능)
- [아키텍처](#-아키텍처-한눈에)
- [프로젝트 구조](#-프로젝트-구조)
- [빠른 시작](#-빠른-시작)
- [CLI 사용법](#-cli-사용법)
- [REST API 요약](#-rest-api-요약)
- [설정 & 환경 변수](#%EF%B8%8F-설정--환경-변수)
- [모델 아키텍처](#%EF%B8%8F-모델-아키텍처)
- [테스트](#-테스트)
- [문서](#-문서)

---

## 🚀 주요 기능

- **브라우저 대시보드**: 데이터셋 / 학습 / 모델의 3-탭 SPA. TanStack Query로 서버 상태 동기화.
- **실시간 학습 모니터링**: FastAPI가 Server-Sent Events로 epoch별 loss/val_loss/MAE를 스트리밍 → Recharts 라인 차트에 즉시 반영.
- **학습 잡 관리**: 잡 생성 / 목록 / 상세 / **취소** 지원, 이벤트 소싱 기반.
- **모델 스튜디오**: 학습 완료 모델 목록, 메타데이터·지표 비교, 원하는 데이터셋으로 재예측, 삭제.
- **CSV 업로드**: Date + Temperature 컬럼 검증, 최대 200MB, 업로드 즉시 목록에 반영.
- **모델 3종 지원**: `lstm`, `bilstm`, `gru` 선택 가능.
- **CLI 모드**: 웹 UI 없이도 동일 파이프라인을 `python -m backend.cli`로 실행.
- **Kaggle 글로벌 기후 데이터 호환**: `KaggleClimateDataLoader`가 다양한 컬럼 포맷을 자동 정규화하고 월→일 리샘플링까지 처리.
- **결정성**: `SEED` 환경변수 + TF op determinism(v2.9+)으로 재현 가능한 학습.
- **GPU / CPU 스위치**: `USE_GPU` 하나로 CLI와 API 모두 제어.

---

## 🏗️ 아키텍처 한눈에

```
┌─ Browser (React + Vite + TS) ──────────────┐     ┌─ FastAPI (Uvicorn) ─────────────────────┐
│  App.tsx (탭 셸)                            │     │  api/health        /api/health           │
│   ├─ DatasetsPanel   ─── axios ───────────▶│     │  api/datasets      /api/datasets/*       │
│   ├─ TrainPanel      ─── SSE EventSource ─▶│────▶│  api/trainings     /api/trainings/*      │
│   └─ ModelsPanel     ─── axios ───────────▶│     │  api/models        /api/models/*         │
│   TanStack Query 캐시 + Recharts            │     │                                          │
└─────────────────────────────────────────────┘     │  services/pipeline  ForecastPipelineSvc  │
                                                    │  services/forecast  run_forecast + LRU   │
┌─ CLI (python -m backend.cli) ───────────────────▶│  jobs/training      TrainingRegistry     │
                                                    │  core/*             GPU/seed/logging     │
                                                    │                                          │
                                                    │  TensorFlow / Keras ◀── 동일 ML 모듈 공유 │
                                                    │  └─ data_preprocessor / model_builder    │
                                                    │     evaluator / kaggle_data_loader …     │
                                                    └──────────────────────────────────────────┘
                                                             │
                                                     ┌───────▼────────┐
                                                     │ DATA_DIR (CSV) │
                                                     │ MODEL_DIR      │
                                                     │  *.h5 / *.pkl  │
                                                     │  *.manifest.json│
                                                     └────────────────┘
```

자세한 레이어 책임·런타임 플로우·Mermaid 다이어그램은 [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md) 와 [`docs/UML.md`](./docs/UML.md)를 참고하세요.

---

## 📁 프로젝트 구조

```
australian-temperature-forecast/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI 인스턴스 + lifespan(GPU/로깅/시드)
│   │   ├── api/                 # health / datasets / trainings / models 라우터
│   │   ├── core/                # settings, gpu, logging, seed, state
│   │   ├── jobs/training.py     # TrainingJob / TrainingRegistry (인메모리)
│   │   ├── schemas/             # Pydantic 요청·응답 DTO
│   │   └── services/            # pipeline.py (학습) / forecast.py (추론+LRU캐시)
│   ├── cli.py                   # CLI 진입점
│   ├── data_generator.py        # AustralianTemperatureGenerator (합성 데이터)
│   ├── data_preprocessor.py     # DataPreprocessor / DataLoader
│   ├── model_builder.py         # LSTMModelBuilder (LSTM/BiLSTM/GRU)
│   ├── evaluator.py             # ModelEvaluator / ModelComparator
│   ├── kaggle_data_loader.py    # 외부 CSV 정규화·리샘플링
│   ├── visualizer.py            # (레거시 matplotlib)
│   ├── data/                    # CSV 루트 (DATA_DIR)
│   ├── models/                  # 학습 아티팩트 (MODEL_DIR)
│   ├── tests/                   # pytest 단위/통합
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   │   ├── main.tsx             # QueryClientProvider 루트
│   │   ├── App.tsx              # 탭 네비게이션 + 헬스 카드
│   │   ├── api/client.ts        # axios + DTO 타입 + 엔드포인트 함수
│   │   ├── hooks/
│   │   │   ├── useTrainingStream.ts  # SSE EventSource 훅
│   │   │   └── usePresets.ts         # localStorage 프리셋
│   │   ├── features/
│   │   │   ├── datasets/DatasetsPanel.tsx
│   │   │   ├── training/TrainPanel.tsx
│   │   │   └── models/ModelsPanel.tsx
│   │   ├── components/ui/       # shadcn/ui 기반 Button/Card/Input/Label
│   │   └── lib/utils.ts         # cn() (clsx + tailwind-merge)
│   ├── package.json             # Node 18 / Vite 5 / Tailwind v3
│   ├── tailwind.config.js
│   └── vite.config.ts
│
├── docs/
│   ├── ARCHITECTURE.md          # 아키텍처 상세 문서
│   └── UML.md                   # Mermaid UML 모음 (클래스/시퀀스/상태 등 11종)
│
├── demo1.png                    # Datasets 패널 스크린샷
├── demo2.png                    # Train 패널 스크린샷
├── LICENSE
└── README.md
```

---

## ⚡ 빠른 시작

### 사전 요구 사항

- **Python 3.10+** (TensorFlow 2.x 호환)
- **Node.js 18+**
- (선택) **CUDA 지원 GPU** — 없으면 자동으로 CPU 모드로 폴백

### 1) 백엔드 실행

```bash
cd backend
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 개발 서버 (기본 포트 8000)
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

- 헬스체크: <http://127.0.0.1:8000/api/health>
- OpenAPI 문서: <http://127.0.0.1:8000/docs>

### 2) 프런트엔드 실행

```bash
cd frontend
npm install
npm run dev
```

Vite 개발 서버가 <http://localhost:5173> 에서 뜨며, `/api/*` 요청은 백엔드로 프록시됩니다. CORS는 기본 허용 오리진에 포함되어 있습니다.

### 3) 데이터 넣고 학습 시작

1. **Datasets** 탭에서 `Date`, `Temperature` 컬럼이 있는 CSV를 업로드(또는 기본 제공된 `australian_temperature_data.csv` 활용).
2. **Train** 탭에서 모델/Epochs/Batch/Sequence/Forecast horizon 설정 → `Start training`.
3. 학습 중 epoch 곡선이 SSE로 실시간 렌더링됩니다 (위 `demo2.png` 참고). 필요 시 *Cancel* 가능.
4. 완료되면 **Models** 탭에서 메타데이터·지표 확인, 원하는 데이터셋으로 7일 예측 실행.

---

## 🖥️ CLI 사용법

GUI 없이 동일 파이프라인을 실행할 수 있습니다.

```bash
cd backend
# 합성 데이터로 빠르게 확인
python -m cli --simulated --model lstm --epochs 5

# 업로드된 CSV로 학습
python -m cli --dataset australian_temperature_data.csv --model bilstm --epochs 30

# Kaggle 국가별 데이터셋 + 필터
python -m cli \
  --dataset GlobalLandTemperaturesByCountry.csv \
  --country Australia \
  --model gru --epochs 50 --batch-size 64
```

주요 옵션:

| 옵션 | 설명 |
|---|---|
| `--model {lstm, bilstm, gru}` | 모델 유형 |
| `--epochs`, `--batch-size` | 학습 하이퍼파라미터 |
| `--sequence-length`, `--forecast-horizon` | 입력 윈도우·예측 지평 |
| `--dataset <filename>` | `backend/data/` 내부 CSV |
| `--country <name>` | Kaggle 국가별 CSV에서 필터 |
| `--simulated` | 합성 데이터 사용 |

---

## 🔌 REST API 요약

| Method | Path | 설명 |
|---|---|---|
| `GET`  | `/api/health` | TF 버전, GPU 사용 여부, 디바이스 |
| `GET`  | `/api/datasets` | CSV 목록(크기/컬럼/행수/기간) |
| `POST` | `/api/datasets/upload` | `multipart/form-data`로 CSV 업로드 |
| `GET`  | `/api/datasets/{name}/preview` | 샘플링된 시계열 포인트 |
| `POST` | `/api/trainings` | 학습 잡 생성(비동기), `job_id` 즉시 반환 |
| `GET`  | `/api/trainings` | 잡 목록 |
| `GET`  | `/api/trainings/{id}` | 잡 상세 |
| `GET`  | `/api/trainings/{id}/stream` | **SSE** — stage/epoch/done/error/cancelled |
| `POST` | `/api/trainings/{id}/cancel` | 취소 요청 |
| `GET`  | `/api/models` | 학습된 모델 목록 |
| `GET`  | `/api/models/{name}` | 모델 메타데이터 |
| `DELETE` | `/api/models/{name}` | 모델 3종(.h5/.pkl/.manifest.json) 삭제 |
| `POST` | `/api/models/{name}/forecast` | 지정 데이터셋으로 7일 예측 |

자세한 스키마는 `/docs` (Swagger UI)에서 확인하세요.

---

## ⚙️ 설정 & 환경 변수

| 변수 | 기본값 | 설명 |
|---|---|---|
| `USE_GPU` | `1` | `0/false/no/off` 이면 `CUDA_VISIBLE_DEVICES=-1`로 CPU 강제 |
| `SEED` | `42` | Python/NumPy/TF 시드 — 결정적 학습 |
| `DATA_DIR` | `backend/data` | CSV 저장 루트 |
| `MODEL_DIR` | `backend/models` | 모델 아티팩트 루트 |
| `CORS_ORIGINS` | `http://localhost:5173` | 프런트엔드 오리진 |

학습이 완료되면 MODEL_DIR에 아래 트리플이 생성됩니다:

```
model_20260423-153357.h5                # Keras 가중치 + 아키텍처
model_20260423-153357.preprocessor.pkl  # fit된 MinMaxScaler + feature_columns
model_20260423-153357.manifest.json     # config + metrics + trained_at + last_date
```

이 셋 중 하나라도 빠지면 해당 모델은 목록에서 제외됩니다(`forecast._load` 규약).

---

## 🏗️ 모델 아키텍처

기본 LSTM 모델 구조:

```
Input (batch, sequence_length=60, features=6)
 → LSTM 128 (return_sequences, BatchNorm, dropout=0.2)
 → LSTM  64 (return_sequences, BatchNorm, dropout=0.2)
 → LSTM  32 (BatchNorm)
 → Dense 64 (ReLU, dropout=0.2)
 → Dense 32 (ReLU, dropout=0.3)
 → Dense  7 (linear)        # forecast_horizon
Optimizer: Adam(1e-3)  |  Loss: MSE  |  Metrics: MAE
Callbacks: EarlyStopping(patience=15), ReduceLROnPlateau(factor=0.5, patience=10),
           ModelCheckpoint(best_model.h5), EpochEventCallback (SSE + 취소)
```

입력 피처 6종: `Temperature, Temperature_MA_7, Temperature_MA_30, Temperature_Std_7, Month, DayOfYear`.
시간순 분할(0.7 / 0.15 / 0.15) + MinMaxScaler는 **train split에서만 fit** → 데이터 누수 방지.

`bilstm`, `gru` 옵션은 동일한 구조에서 첫 번째·두 번째 레이어만 교체됩니다.

---

## 🧪 테스트

```bash
cd backend
pytest
```

포함 테스트:

- `test_health.py` — TF/GPU 상태 노출
- `test_datasets.py`, `test_uploads.py` — CSV 업로드 검증(크기/확장자/필수 컬럼)
- `test_preprocessing.py` — 피처 엔지니어링, scaler 누수 방지, 역변환
- `test_training_flow.py` — 시뮬 데이터 + 소규모 epoch로 엔드투엔드
- `test_trainings_list.py` — 잡 목록 정렬
- `test_cancel.py` — 취소 플래그 전파

`conftest.py`는 TF import 이전에 `USE_GPU=0`, 임시 `MODEL_DIR`을 설정해 CI에서 결정적·경량 실행을 보장합니다.

프런트엔드 테스트:

```bash
cd frontend
npm test
```

---

## 📚 문서

- [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md) — 레이어 책임, 런타임 플로우, 환경 변수, 확장 지점
- [`docs/UML.md`](./docs/UML.md) — Mermaid 다이어그램 11종(클래스/시퀀스/상태/활동/ER)

---

## 📖 참고 자료

- [TensorFlow 공식 문서](https://www.tensorflow.org/)
- [Keras Recurrent Layers](https://keras.io/api/layers/recurrent_layers/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [TanStack Query](https://tanstack.com/query/latest)
- [Kaggle — Climate Change: Earth Surface Temperature Data](https://www.kaggle.com/datasets/berkeleyearth/climate-change-earth-surface-temperature-data)

---

## 📄 라이선스

MIT — 자세한 내용은 [LICENSE](./LICENSE) 참고.
