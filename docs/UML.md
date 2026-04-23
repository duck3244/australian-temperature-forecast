# UML 다이어그램

> Australian Temperature Forecast 프로젝트 UML 모음
> 모든 다이어그램은 [Mermaid](https://mermaid.js.org)로 작성되어 있어 GitHub/VS Code에서 바로 렌더링됩니다.
>
> 최종 갱신: 2026-04-23

---

## 1. 클래스 다이어그램 — 백엔드 도메인 & 파이프라인

```mermaid
classDiagram
    direction LR

    class AustralianTemperatureGenerator {
        +int start_year
        +int end_year
        +generate_temperature_data() DataFrame
        -_generate_seasonal_pattern(t, n_days)
        -_generate_trend(t)
        -_generate_noise(n_days)
        -_add_extreme_events(df)
        +add_location_data(df, location) DataFrame
        +save_data(df, filename) str
    }

    class DataLoader {
        <<static>>
        +load_csv(filepath) DataFrame
        +load_and_prepare(filepath, sequence_length, forecast_horizon) tuple
    }

    class DataPreprocessor {
        +int sequence_length
        +int forecast_horizon
        +MinMaxScaler scaler
        +list~str~ feature_columns
        +engineer_features(df) DataFrame
        +prepare_datasets(df, train_ratio, val_ratio) tuple
        -_build_sequences(scaled_data) tuple
        +inverse_transform(data) ndarray
        +get_last_sequence(df) ndarray
    }

    class LSTMModelBuilder {
        +int sequence_length
        +int forecast_horizon
        +list~int~ lstm_units
        +list~int~ dense_units
        +float dropout_rate
        +float learning_rate
        +build_lstm_model(input_shape) Sequential
        +build_bidirectional_lstm(input_shape) Sequential
        +build_gru_model(input_shape) Sequential
        +compile_model(model) Sequential
        +get_model(model_type, input_shape) Sequential
    }

    class ModelEvaluator {
        +dict metrics
        +calculate_metrics(y_true, y_pred) dict
        +calculate_horizon_metrics(y_true, y_pred) list~dict~
        +calculate_direction_accuracy(y_true, y_pred) float
        +evaluate_residuals(y_true, y_pred) dict
        +comprehensive_evaluation(y_true, y_pred, save_path) dict
        +print_results(results) void
    }

    class ModelComparator {
        +dict~str, dict~ model_results
        +add_model_results(model_name, y_true, y_pred) void
        +compare_models() void
        +save_comparison(filepath) void
    }

    class KaggleClimateDataLoader {
        +DataFrame df
        +str country_filter
        +load_csv(filepath) DataFrame
        +prepare_global_temperature_data(df, country, city) DataFrame
        -_process_year_month_format(df) DataFrame
        -_process_date_format(df) DataFrame
        +handle_missing_values(df, method) DataFrame
        +resample_to_daily(df) DataFrame
        +save_processed_data(df, filename) str
    }

    class TrainingConfig {
        <<dataclass>>
        +str model_type
        +int sequence_length
        +int forecast_horizon
        +list~int~ lstm_units
        +int epochs
        +int batch_size
        +str? dataset_name
        +str? kaggle_country
        +bool use_simulated
    }

    class ForecastPipelineService {
        +TrainingConfig config
        +DataFrame df
        +DataPreprocessor preprocessor
        +Model model
        +History history
        +run(on_event, should_cancel) dict
        -_load_data() DataFrame
        -_preprocess() tuple
        -_build_model(input_shape) Sequential
        -_train(X_train, y_train, X_val, y_val, on_event, should_cancel) History
        -_evaluate(X_test, y_test) dict
        -_forecast_future() dict
        -_save_model(metrics) str
    }

    class EpochEventCallback {
        <<Keras.Callback>>
        +Callable on_event
        +int total_epochs
        +Callable should_cancel
        +on_epoch_end(epoch, logs) void
    }

    ForecastPipelineService --> TrainingConfig : uses
    ForecastPipelineService --> DataPreprocessor : owns
    ForecastPipelineService --> LSTMModelBuilder : creates via
    ForecastPipelineService --> ModelEvaluator : evaluates with
    ForecastPipelineService --> AustralianTemperatureGenerator : optional source
    ForecastPipelineService --> KaggleClimateDataLoader : optional source
    ForecastPipelineService ..> EpochEventCallback : registers
    DataPreprocessor <.. DataLoader : helper
    ModelComparator ..> ModelEvaluator : aggregates
```

---

## 2. 클래스 다이어그램 — 잡 레지스트리 & API 스키마

```mermaid
classDiagram
    direction TB

    class TrainingJob {
        <<dataclass>>
        +str id
        +str status
        +list~dict~ events
        +dict? result
        +str? error
        +dict? config
        +str started_at
        +str? finished_at
        +AbstractEventLoop? loop
        +bool cancel_requested
        -Event _signal
        +record(event) void
        +stream() AsyncIterator~dict~
    }

    class TrainingRegistry {
        -dict~str, TrainingJob~ _jobs
        +create(config) TrainingJob
        +get(job_id) TrainingJob?
        +list_jobs() list~TrainingJob~
    }

    class TrainingRequest {
        <<Pydantic>>
        +Literal model_type
        +int epochs
        +int batch_size
        +int sequence_length
        +int forecast_horizon
        +list~int~ lstm_units
        +str? dataset_name
        +str? kaggle_country
        +bool use_simulated
    }

    class TrainingJobCreated {
        <<Pydantic>>
        +str job_id
    }

    class TrainingJobStatus {
        <<Pydantic>>
        +str job_id
        +str status
        +int events_recorded
        +str? error
        +dict? result
    }

    class TrainingJobSummary {
        <<Pydantic>>
        +str job_id
        +str status
        +str started_at
        +str? finished_at
        +dict? config
        +str? error
        +dict? metrics
    }

    class HealthResponse {
        <<Pydantic>>
        +str status
        +bool gpu_enabled
        +list~str~ devices
        +str tf_version
    }

    class DatasetInfo {
        <<Pydantic>>
        +str name
        +int size_bytes
        +list~str~ columns
        +int row_count
        +tuple~str,str~? date_range
    }

    class DatasetPreview {
        <<Pydantic>>
        +str name
        +int total_rows
        +int sampled
        +list~DatasetPreviewPoint~ points
    }

    class DatasetPreviewPoint {
        <<Pydantic>>
        +str date
        +float temperature
    }

    class ModelConfig {
        <<Pydantic>>
        +str model_type
        +int sequence_length
        +int forecast_horizon
        +list~int~ lstm_units
        +int epochs
        +int batch_size
        +str? dataset_name
        +str? kaggle_country
        +bool use_simulated
    }

    class ModelInfo {
        <<Pydantic>>
        +str name
        +str trained_at
        +ModelConfig config
        +dict metrics
        +str? last_date
    }

    class ForecastRequest {
        <<Pydantic>>
        +str? dataset_name
        +int history_points
    }

    class ForecastResponse {
        <<Pydantic>>
        +str model_name
        +str? source_dataset
        +list~ForecastPoint~ history
        +list~ForecastPoint~ forecast
    }

    class ForecastPoint {
        <<Pydantic>>
        +str date
        +float temperature
    }

    TrainingRegistry "1" o--> "*" TrainingJob : tracks
    TrainingJobStatus ..> TrainingJob : 뷰
    TrainingJobSummary ..> TrainingJob : 뷰
    ModelInfo --> ModelConfig
    ForecastResponse --> ForecastPoint
    DatasetPreview --> DatasetPreviewPoint
```

---

## 3. 클래스 다이어그램 — 프런트엔드 타입 & 훅

```mermaid
classDiagram
    direction LR

    class App {
        <<React.Component>>
        -tab string
        +render()
    }

    class DatasetsPanel {
        <<React.Component>>
        -selected string?
        -useQuery(datasets)
        -useQuery(dataset-preview)
        -useMutation(uploadDataset)
    }

    class TrainPanel {
        <<React.Component>>
        -form TrainingRequest
        -jobId string?
        -useTrainingStream(jobId)
        -usePresets()
        -useMutation(startTraining)
        -useMutation(cancelTraining)
    }

    class ModelsPanel {
        <<React.Component>>
        -selected ModelInfo?
        -overrideDataset string
        -comparing Set~string~
        -useMutation(runForecast)
        -useMutation(deleteModel)
    }

    class useTrainingStream {
        <<hook>>
        +jobId string?
        +return StreamState
    }

    class StreamState {
        <<interface>>
        +stage string?
        +epochs EpochPoint[]
        +events TrainingEvent[]
        +done boolean
        +cancelled boolean
        +error string?
    }

    class EpochPoint {
        <<interface>>
        +epoch number
        +loss number
        +val_loss number
        +mae number
        +val_mae number
    }

    class usePresets {
        <<hook>>
        +presets Preset[]
        +save(name, config)
        +remove(name)
    }

    class Preset {
        <<interface>>
        +name string
        +config TrainingRequest
        +savedAt string
    }

    class ApiClient {
        <<module>>
        +fetchHealth() HealthResponse
        +fetchDatasets() DatasetInfo[]
        +fetchDatasetPreview(name, max) DatasetPreview
        +uploadDataset(file) UploadResponse
        +startTraining(req) TrainingJobCreated
        +fetchTrainingStatus(id) TrainingJobStatus
        +fetchTrainings() TrainingJobSummary[]
        +cancelTraining(id) dict
        +fetchModels() ModelInfo[]
        +runForecast(name, req) ForecastResponse
        +deleteModel(name) number
    }

    App --> DatasetsPanel
    App --> TrainPanel
    App --> ModelsPanel

    DatasetsPanel ..> ApiClient
    TrainPanel ..> ApiClient
    TrainPanel ..> useTrainingStream
    TrainPanel ..> usePresets
    ModelsPanel ..> ApiClient

    useTrainingStream --> StreamState
    StreamState --> EpochPoint
    usePresets --> Preset
```

---

## 4. 시퀀스 다이어그램 — 학습 잡 생명주기

```mermaid
sequenceDiagram
    autonumber
    actor User as 사용자
    participant FE as TrainPanel
    participant AX as axios
    participant API as trainings_router
    participant REG as TrainingRegistry
    participant POOL as ThreadPoolExecutor
    participant SVC as ForecastPipelineService
    participant CB as _EpochEventCallback
    participant KER as Keras.Model
    participant FS as Filesystem

    User->>FE: Start Training
    FE->>AX: startTraining(req)
    AX->>API: POST /api/trainings
    API->>REG: create(config) → job
    API->>POOL: submit(_run_pipeline_sync, job)
    API-->>AX: 202 {job_id}
    AX-->>FE: job_id
    FE->>FE: setJobId → useTrainingStream 활성화
    FE->>API: EventSource /stream

    par 백그라운드 파이프라인
        POOL->>SVC: run(on_event=job.record, should_cancel)
        SVC->>REG: record(stage=data_load)
        REG-->>FE: SSE stage
        SVC->>SVC: _preprocess / _build_model
        SVC->>KER: fit(... callbacks=[CB])
        loop 각 epoch
            KER->>CB: on_epoch_end(logs)
            CB->>REG: record(epoch, loss, mae)
            REG-->>FE: SSE epoch
            CB->>CB: should_cancel()?
            alt 취소 요청
                CB->>KER: model.stop_training=True
            end
        end
        SVC->>SVC: _evaluate / _forecast_future
        SVC->>FS: save .h5 + .pkl + manifest.json
        SVC->>REG: record(done, result)
        REG-->>FE: SSE done
        REG->>REG: status=completed
    end

    FE->>API: GET /api/trainings/{id}
    API-->>FE: TrainingJobStatus(result)
    FE->>User: 최종 지표/예측 렌더
```

---

## 5. 시퀀스 다이어그램 — 추론(Forecast)

```mermaid
sequenceDiagram
    autonumber
    actor User as 사용자
    participant FE as ModelsPanel
    participant API as models_router
    participant SVC as forecast.run_forecast
    participant CACHE as LRU 캐시(최대 3)
    participant PP as DataPreprocessor
    participant M as Keras.Model
    participant FS as Filesystem

    User->>FE: 모델 선택 + Run Forecast
    FE->>API: POST /api/models/{name}/forecast
    API->>SVC: run_forecast(name, dataset_name?, history_points)
    SVC->>CACHE: _load(name)
    alt 캐시 미스
        CACHE->>FS: .h5 / .pkl / .manifest.json 로드
        CACHE-->>SVC: (model, preprocessor, manifest)
    else 캐시 적중
        CACHE-->>SVC: (model, preprocessor, manifest)
    end
    SVC->>SVC: _load_source_df(manifest, dataset_name?)
    SVC->>PP: engineer_features(df)
    SVC->>PP: get_last_sequence(df)
    SVC->>M: predict(last_seq)
    SVC->>PP: inverse_transform(pred)
    SVC-->>API: {history, forecast, model_name, source_dataset}
    API-->>FE: ForecastResponse
    FE->>User: ComposedChart 렌더
```

---

## 6. 상태 다이어그램 — TrainingJob

```mermaid
stateDiagram-v2
    [*] --> pending : create()
    pending --> running : 스레드풀 시작
    running --> running : record(epoch/stage)
    running --> completed : record(done)
    running --> failed : 예외 캐치
    running --> cancelled : cancel_requested + stop_training
    completed --> [*]
    failed --> [*]
    cancelled --> [*]
```

이벤트 타입:
- `started` — 스레드 시작 직후
- `stage` — `data_load`, `preprocess`, `build_model`, `train`, `evaluate`, `forecast`, `save`
- `epoch` — `{epoch, loss, val_loss, mae, val_mae}`
- `done` — 정상 종료, `result` 포함
- `error` — 예외 메시지 포함
- `cancelled` — 취소 확정

---

## 7. 활동 다이어그램 — 학습 파이프라인 내부

```mermaid
flowchart TD
    A[run 호출] --> B{취소?}
    B -- yes --> X[CancelledError]
    B -- no --> C[_load_data]
    C --> D{soruce?}
    D -- dataset_name --> D1[CSV 로드<br/>옵션: KaggleClimateDataLoader]
    D -- use_simulated --> D2[AustralianTemperatureGenerator]
    D1 --> E[_preprocess]
    D2 --> E
    E --> F[engineer_features<br/>MA_7/MA_30/Std_7/date]
    F --> G[chronological split 0.7/0.15/0.15]
    G --> H[fit MinMaxScaler on train only]
    H --> I[_build_sequences window=60]
    I --> J[_build_model<br/>LSTM/BiLSTM/GRU + Adam/MSE]
    J --> K[_train]
    K --> L[EarlyStopping<br/>ReduceLROnPlateau<br/>ModelCheckpoint<br/>EpochEventCallback]
    L --> M{취소 플래그?}
    M -- yes --> X
    M -- no --> N[_evaluate<br/>predict + inverse + ModelEvaluator]
    N --> O[_forecast_future<br/>get_last_sequence → predict 7d]
    O --> P[_save_model<br/>.h5 + .pkl + manifest.json]
    P --> Y[record done, metrics+forecast]
    Y --> Z[[완료]]
    X --> Z
```

---

## 8. 컴포넌트 다이어그램 — 배포 단위

```mermaid
flowchart TB
    subgraph Client["클라이언트"]
        BR[Browser<br/>Chrome/Firefox]
    end

    subgraph FEDeploy["Frontend (Vite dev / 정적 빌드)"]
        VITE[Vite Dev Server<br/>또는 정적 번들]
        REACT[React 18 + TanStack Query<br/>Recharts + Tailwind]
    end

    subgraph BEDeploy["Backend (Uvicorn)"]
        FASTAPI[FastAPI 앱]
        THREAD[ThreadPoolExecutor<br/>학습 워커]
        REG["TrainingRegistry<br/>(in-memory)"]
        CACHE[Forecast LRU Cache]
        TF[TensorFlow / Keras]
    end

    subgraph Storage["로컬 파일시스템"]
        DATA[("DATA_DIR<br/>*.csv")]
        MODELS[("MODEL_DIR<br/>*.h5 / *.pkl / *.manifest.json")]
    end

    CLI["CLI (backend/cli.py)"]

    BR <--> VITE
    VITE --> REACT
    REACT <-- REST/JSON --> FASTAPI
    REACT <-- SSE --> FASTAPI
    FASTAPI --> THREAD
    THREAD --> TF
    FASTAPI --> REG
    FASTAPI --> CACHE
    CACHE --> TF
    FASTAPI --> DATA
    FASTAPI --> MODELS
    TF --> MODELS

    CLI --> TF
    CLI --> DATA
    CLI --> MODELS
```

---

## 9. ER 다이어그램 — 모델 아티팩트 저장 규약

(DB는 사용하지 않지만, 저장 규약을 개체-관계로 표현합니다.)

```mermaid
erDiagram
    MODEL_TRIPLE ||--|| MANIFEST_JSON : describes
    MODEL_TRIPLE ||--|| KERAS_H5 : weights
    MODEL_TRIPLE ||--|| PREPROCESSOR_PKL : scaler_and_features
    MANIFEST_JSON ||--|{ METRIC : contains
    MANIFEST_JSON ||--|| MODEL_CONFIG : config

    MODEL_TRIPLE {
        string base_name "model_<timestamp>"
        datetime trained_at
    }
    MANIFEST_JSON {
        string name
        string trained_at
        string last_date
        json config
        json metrics
    }
    MODEL_CONFIG {
        string model_type
        int sequence_length
        int forecast_horizon
        intarray lstm_units
        int epochs
        int batch_size
        string dataset_name
        string kaggle_country
        bool use_simulated
    }
    METRIC {
        string key
        float value
    }
    KERAS_H5 {
        binary weights
        json architecture
    }
    PREPROCESSOR_PKL {
        binary scaler_minmax
        list feature_columns
        int sequence_length
        int forecast_horizon
    }
```

---

## 10. 패키지 의존성(백엔드)

```mermaid
flowchart LR
    subgraph app["app/"]
        main[main.py]
        apiR[api/*]
        schemas[schemas/*]
        jobs[jobs/training.py]
        services[services/*]
        core[core/*]
    end

    subgraph ml["backend/ ML 모듈"]
        dp[data_preprocessor.py]
        dg[data_generator.py]
        mb[model_builder.py]
        ev[evaluator.py]
        kg[kaggle_data_loader.py]
    end

    cli[cli.py]

    main --> apiR
    main --> core
    apiR --> schemas
    apiR --> jobs
    apiR --> services
    services --> dp
    services --> dg
    services --> mb
    services --> ev
    services --> kg
    services --> core
    jobs --> core
    cli --> services
    cli --> core
```

---

## 11. 범례

- `<<stereotype>>` 는 해당 클래스가 특정 카테고리(Pydantic DTO, dataclass, React hook 등)임을 의미합니다.
- `-->` 는 *사용(use)*, `o-->` 는 *집약(aggregation)*, `..>` 는 *의존(dependency)* 관계입니다.
- 시퀀스 다이어그램의 `par`/`alt` 블록은 병렬/분기 실행을 의미합니다.
- 상태/활동 다이어그램의 `[*]` 는 시작/종료 지점입니다.

---
