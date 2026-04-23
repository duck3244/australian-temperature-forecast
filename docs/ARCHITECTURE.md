# 아키텍처 문서 (Architecture)

> Australian Temperature Forecast — LSTM 기반 기온 예측 풀스택 애플리케이션
>
> 최종 갱신: 2026-04-23

---

## 1. 개요

호주(및 글로벌) 일일 기온 시계열을 LSTM / BiLSTM / GRU 모델로 학습하고, 향후 7일(기본) 예측을 제공하는 풀스택 애플리케이션입니다. CLI 실행과 웹 UI 두 가지 사용 방식을 지원하며, 두 경로 모두 동일한 파이프라인(`ForecastPipelineService`)을 공유합니다.

- **백엔드**: FastAPI + TensorFlow/Keras (Python)
- **프런트엔드**: React 18 + Vite 5 + TypeScript + Tailwind CSS v3 + shadcn/ui
- **상태/통신**: TanStack Query(서버 상태), axios(REST), EventSource(SSE 실시간 학습 이벤트)
- **차트**: Recharts
- **런타임 공유**: CLI와 FastAPI가 동일한 GPU/CPU 전환 스위치(`USE_GPU`) 사용

---

## 2. 레포지토리 구조

```
australian-temperature-forecast/
├── backend/
│   ├── app/                          # FastAPI 애플리케이션 레이어
│   │   ├── main.py                   # FastAPI 인스턴스 + lifespan(GPU, logging, seed)
│   │   ├── api/                      # REST 라우터
│   │   │   ├── health.py             # GET  /api/health
│   │   │   ├── datasets.py           # GET/POST /api/datasets(/upload|/preview)
│   │   │   ├── trainings.py          # POST/GET /api/trainings + SSE 스트림
│   │   │   └── models.py             # GET/DELETE/POST /api/models(/forecast)
│   │   ├── core/                     # 인프라 유틸
│   │   │   ├── settings.py           # 경로/CORS 설정
│   │   │   ├── gpu.py                # USE_GPU 환경변수 → TF device 구성
│   │   │   ├── logging.py            # 전역 로깅 초기화
│   │   │   ├── seed.py               # 결정성(determinism) 시드
│   │   │   └── state.py              # gpu_status 전역 딕셔너리
│   │   ├── jobs/
│   │   │   └── training.py           # TrainingJob / TrainingRegistry (인메모리 큐)
│   │   ├── schemas/                  # Pydantic 요청/응답 모델
│   │   │   ├── health.py
│   │   │   ├── datasets.py
│   │   │   ├── trainings.py
│   │   │   └── models.py
│   │   └── services/                 # 도메인 서비스
│   │       ├── pipeline.py           # ForecastPipelineService (학습 파이프라인)
│   │       └── forecast.py           # 저장된 모델 로드 + 추론
│   │
│   ├── cli.py                        # CLI 진입점 (동일 파이프라인 재사용)
│   ├── config.py                     # 레거시 상수(CLI 기본값 일부 사용)
│   ├── data_generator.py             # AustralianTemperatureGenerator (합성 데이터)
│   ├── data_preprocessor.py          # DataPreprocessor / DataLoader
│   ├── model_builder.py              # LSTMModelBuilder (LSTM/BiLSTM/GRU)
│   ├── evaluator.py                  # ModelEvaluator / ModelComparator
│   ├── visualizer.py                 # (레거시 matplotlib 시각화)
│   ├── kaggle_data_loader.py         # KaggleClimateDataLoader (외부 CSV 정제)
│   ├── trainer.py                    # (레거시, 현재 미사용)
│   ├── data/                         # CSV 저장 루트 (DATA_DIR)
│   ├── models/                       # 학습된 모델 아티팩트 (MODEL_DIR)
│   │   ├── model_<ts>.h5
│   │   ├── model_<ts>.preprocessor.pkl
│   │   └── model_<ts>.manifest.json
│   ├── tests/                        # pytest 단위/통합 테스트
│   └── requirements.txt
│
├── frontend/
│   ├── index.html
│   ├── src/
│   │   ├── main.tsx                  # ReactDOM + QueryClientProvider
│   │   ├── App.tsx                   # 탭 네비게이션 셸
│   │   ├── api/client.ts             # axios 인스턴스 + DTO 타입 + 함수 묶음
│   │   ├── hooks/
│   │   │   ├── useTrainingStream.ts  # SSE EventSource 훅
│   │   │   └── usePresets.ts         # localStorage 기반 학습 프리셋
│   │   ├── features/
│   │   │   ├── datasets/DatasetsPanel.tsx
│   │   │   ├── training/TrainPanel.tsx
│   │   │   └── models/ModelsPanel.tsx
│   │   ├── components/ui/            # shadcn/ui (button/card/input/label)
│   │   └── lib/utils.ts              # cn() tailwind merge
│   ├── package.json                  # Node 18 / Vite 5 / Tailwind v3
│   ├── tailwind.config.js
│   ├── postcss.config.js
│   ├── tsconfig.json
│   └── vite.config.ts
│
└── docs/                             # (본 문서 및 UML)
    ├── ARCHITECTURE.md
    └── UML.md
```

---

## 3. 상위 컴포넌트 다이어그램

```mermaid
flowchart LR
    subgraph Browser["브라우저 (React SPA)"]
        UI[App.tsx 탭 셸]
        DP[DatasetsPanel]
        TP[TrainPanel]
        MP[ModelsPanel]
        RQ[(TanStack Query Cache)]
        ES[[EventSource / SSE]]
        UI --> DP & TP & MP
        DP & TP & MP <--> RQ
        TP <-.실시간 epoch.-> ES
    end

    subgraph Backend["FastAPI (Uvicorn)"]
        direction TB
        API[api/* 라우터]
        JOBS[TrainingRegistry / TrainingJob]
        SVC1[ForecastPipelineService]
        SVC2[forecast.run_forecast]
        TF[(TensorFlow / Keras)]
        FS[(파일시스템\nDATA_DIR / MODEL_DIR)]
        API --> JOBS
        JOBS --> SVC1
        API --> SVC2
        SVC1 --> TF
        SVC2 --> TF
        SVC1 --> FS
        SVC2 --> FS
    end

    CLI[backend/cli.py] --> SVC1

    RQ -- axios REST /api/* --> API
    ES -- SSE /api/trainings/{id}/stream --> API
```

핵심 특징:

- **동일 파이프라인 공유**: `cli.py`와 `api/trainings.py`는 모두 `ForecastPipelineService.run()`을 호출합니다. 이벤트 콜백(`on_event`)과 취소 콜백(`should_cancel`)으로 런타임 환경에 적응합니다.
- **작업 큐**: 학습은 FastAPI 스레드 풀로 오프로드되며, `TrainingRegistry`(프로세스 내 dict)가 상태를 보관합니다. 영속 DB 없음(MVP).
- **실시간 관찰**: Keras `_EpochEventCallback`이 epoch마다 `TrainingJob.record()` 호출 → `asyncio.Event`가 SSE 스트림을 깨움 → 브라우저가 즉시 차트를 갱신.

---

## 4. 레이어별 책임

### 4.1 백엔드 레이어

| 레이어 | 위치 | 책임 |
|---|---|---|
| API | `app/api/*.py` | HTTP I/O, 검증, 라우터, SSE 스트림 변환 |
| Schemas | `app/schemas/*.py` | Pydantic 요청/응답 DTO |
| Jobs | `app/jobs/training.py` | 인메모리 `TrainingJob` 레지스트리, 이벤트 버퍼, 취소 플래그 |
| Services | `app/services/pipeline.py`, `forecast.py` | 도메인 로직(학습 파이프라인, 추론) |
| Core | `app/core/*.py` | 설정, GPU, 로깅, 결정성 시드, 전역 상태 |
| ML 모듈 | `backend/*.py` | 프레임워크 독립 ML 빌딩 블록 (data/model/evaluator) |

**핵심 원칙**
- `app/*`는 FastAPI에 의존하지만, ML 모듈(`backend/data_preprocessor.py` 등)은 순수 파이썬으로 유지 → CLI 재사용 가능.
- 훈련 중 TensorFlow는 **지연 import**(`forecast._load`, pipeline 내부)로 API 응답 지연 감소.
- 결정성: `PYTHONHASHSEED`, NumPy, Python `random`, TF seed + op determinism(TF ≥ 2.9).

### 4.2 프런트엔드 레이어

| 레이어 | 위치 | 책임 |
|---|---|---|
| App Shell | `src/App.tsx`, `main.tsx` | QueryClient 프로바이더, 탭 전환, 헬스 카드 |
| Features | `src/features/*/` | 데이터셋/학습/모델 3개 화면 단위 |
| Hooks | `src/hooks/*.ts` | SSE 스트림, 프리셋 저장소 |
| API Client | `src/api/client.ts` | axios 인스턴스 + TypeScript DTO + 엔드포인트 함수 |
| UI Kit | `src/components/ui/*` | shadcn/ui 기반 Button/Card/Input/Label |
| Lib | `src/lib/utils.ts` | `cn()` — clsx + tailwind-merge |

**원칙**
- 서버 상태는 모두 TanStack Query 키(`["datasets"]`, `["trainings"]`, `["models"]`, …)로 캐싱. 학습이 진행 중일 때는 2초 간격 refetch.
- 학습 진행은 polling이 아닌 SSE로 구독 → 실시간성 확보.
- 탭 패널은 `lazy()` 코드 스플릿으로 초기 번들 최소화.

---

## 5. 주요 런타임 플로우

### 5.1 학습 시퀀스

```mermaid
sequenceDiagram
    autonumber
    participant U as 사용자
    participant FE as TrainPanel (React)
    participant API as /api/trainings
    participant REG as TrainingRegistry
    participant SVC as ForecastPipelineService
    participant TF as Keras (fit)
    participant FS as 파일시스템

    U->>FE: 모델/에포크/데이터셋 선택 → 시작
    FE->>API: POST /api/trainings (TrainingRequest)
    API->>REG: create() → TrainingJob(uuid)
    API-->>FE: 202 {job_id}
    FE->>API: EventSource /api/trainings/{id}/stream
    API-->>FE: event: started

    par 비동기 스레드 풀
        API->>SVC: run(on_event=job.record, should_cancel)
        SVC->>SVC: _load_data / _preprocess / _build_model
        SVC-->>REG: stage 이벤트들
        REG-->>FE: (SSE) stage=preprocess, build_model …
        SVC->>TF: model.fit(..., _EpochEventCallback)
        loop 각 epoch 종료 시
            TF->>SVC: on_epoch_end(logs)
            SVC-->>REG: record({type: epoch, loss, val_loss, mae, val_mae})
            REG-->>FE: (SSE) epoch ...
        end
        SVC->>SVC: _evaluate / _forecast_future
        SVC->>FS: model.h5 / preprocessor.pkl / manifest.json 저장
        SVC-->>REG: record({type: done, metrics, forecast})
        REG-->>FE: (SSE) done → EventSource close
    end

    FE->>API: GET /api/trainings/{id} (최종 상태)
    API-->>FE: TrainingJobStatus(result)
```

### 5.2 추론 플로우

```mermaid
sequenceDiagram
    participant U as 사용자
    participant FE as ModelsPanel
    participant API as /api/models
    participant FC as forecast.run_forecast
    participant C as LRU 캐시 (모델 3개)
    participant FS as 파일시스템

    U->>FE: 모델 선택 + (선택) 데이터셋 오버라이드
    FE->>API: POST /api/models/{name}/forecast
    API->>FC: run_forecast(name, dataset_name?, history_points)
    FC->>C: _load(name)
    alt 캐시 미스
        C->>FS: .h5 / .preprocessor.pkl / .manifest.json 로드
    end
    FC->>FC: engineer_features → get_last_sequence → predict
    FC->>FC: inverse_transform (Temperature)
    FC-->>API: {history, forecast, model_name, source_dataset}
    API-->>FE: ForecastResponse
    FE->>U: ComposedChart (history + forecast)
```

### 5.3 데이터 파이프라인 (학습 내부)

```mermaid
flowchart LR
    A[CSV 또는 합성 데이터] --> B[engineer_features<br/>MA_7, MA_30, Std_7, 날짜 파생]
    B --> C[chronological split<br/>0.7 / 0.15 / 0.15]
    C --> D[MinMaxScaler<br/>train만 fit]
    D --> E[_build_sequences<br/>window=60, horizon=7]
    E --> F[LSTM/BiLSTM/GRU]
    F --> G[EarlyStopping + ReduceLROnPlateau + ModelCheckpoint]
    G --> H[ModelEvaluator<br/>MAE/RMSE/R²/MAPE/방향정확도]
    G --> I[get_last_sequence → 7일 미래 예측]
    H & I --> J[(manifest.json + .h5 + .pkl)]
```

---

## 6. 모델 아티팩트 규약

학습이 성공하면 아래 3종 파일이 **동일한 base name**으로 저장됩니다(예: `model_20260423-153357.*`).

| 파일 | 포맷 | 내용 |
|---|---|---|
| `*.h5` | Keras HDF5 | 모델 가중치 + 아키텍처 |
| `*.preprocessor.pkl` | pickle | `DataPreprocessor`(fit된 scaler, feature_columns, sequence_length 포함) |
| `*.manifest.json` | JSON | 이름, 설정(`ModelConfig`), `trained_at`, `last_date`, 평가 지표 |

`forecast._load`는 이 3종이 모두 존재할 때만 유효 모델로 간주하며, 삭제(`DELETE /api/models/{name}`) 시에도 트리플을 함께 제거합니다.

---

## 7. 설정 & 환경 변수

| 변수 | 기본값 | 영향 |
|---|---|---|
| `USE_GPU` | `1` (truthy) | `0/false/no/off`이면 `CUDA_VISIBLE_DEVICES=-1`로 CPU 강제 |
| `SEED` | `42` | 결정성 시드 (Python/NumPy/TF) |
| `DATA_DIR` | `backend/data` | CSV 저장 루트 |
| `MODEL_DIR` | `backend/models` | 모델 아티팩트 루트 |
| `CORS_ORIGINS` | `http://localhost:5173` | 개발용 Vite dev 서버 |

CLI와 FastAPI 모두 **동일한** `configure_gpu()` 경로를 사용하므로, 한 곳에서 GPU/CPU 전환 시 전체 시스템에 일관되게 반영됩니다.

---

## 8. 테스트 전략

`backend/tests/` — `pytest` + FastAPI `TestClient`:

- `test_health.py`: 헬스엔드포인트 및 TF 버전 노출
- `test_datasets.py`, `test_uploads.py`: CSV 업로드 검증(크기/확장자/필수 컬럼)
- `test_preprocessing.py`: feature engineering, scaler 누수 방지, 역변환
- `test_training_flow.py`: `/api/trainings` 엔드투엔드(시뮬 데이터 + 소규모 epoch)
- `test_trainings_list.py`: 잡 목록 정렬
- `test_cancel.py`: 취소 플래그 전파

`conftest.py`는 TF import 이전에 `USE_GPU=0`, 임시 `MODEL_DIR`을 세팅해 CI에서 결정적·경량 실행을 보장합니다.

---

## 9. 비기능 요구사항 / 설계 결정

- **비동기 학습**: 단일 프로세스, 스레드 풀 기반. 동시 학습은 메모리/GPU 제약 내에서만 안전. MVP이므로 큐/워커 분리 없음.
- **인메모리 레지스트리**: 재시작 시 진행 중 잡은 소실되지만, 저장된 모델 아티팩트는 유지.
- **실시간성**: `asyncio.Event`로 SSE 스트림 wakeup → 폴링 없이 epoch 단위 업데이트.
- **결정성**: TF op determinism 활성화 및 시드 고정으로 재현 가능성 확보.
- **지연 import**: TensorFlow는 FastAPI lifespan 시점 및 서비스 호출 시점에 로드 → 헬스 체크 지연 최소화.
- **프런트 번들**: `lazy()` + 탭 코드 스플릿. shadcn/ui는 소스 복사 방식이라 런타임 의존 추가 없음.
- **데이터 누수 방지**: scaler는 train split에서만 fit, 시간순 분할.

---

## 10. 확장 지점

| 항목 | 현재 | 확장 시 고려 |
|---|---|---|
| 작업 큐 | 스레드 풀 + dict | Redis/RQ, Celery, 혹은 외부 Task Queue |
| 모델 저장소 | 로컬 파일시스템 | S3/GCS + DB 메타데이터 |
| 인증 | 없음(MVP) | OAuth2, API Key |
| 모니터링 | stdout 로그 | OpenTelemetry, Prometheus |
| 데이터 소스 | CSV 파일 | DB 커넥터, Kaggle API 자동 다운로드 |
| 멀티 사용자 동시 학습 | 프로세스 전역 공유 | per-job 프로세스 격리 또는 워커 풀 |

---
