import axios from "axios";

export const api = axios.create({
  baseURL: "/api",
  timeout: 10_000,
});

export interface HealthResponse {
  status: string;
  gpu_enabled: boolean;
  devices: string[];
  tf_version: string;
}

export interface DatasetInfo {
  name: string;
  size_bytes: number;
  columns: string[];
  row_count: number;
  date_range: [string, string] | null;
}

export interface DatasetPreviewPoint {
  date: string;
  temperature: number;
}

export interface DatasetPreview {
  name: string;
  total_rows: number;
  sampled: number;
  points: DatasetPreviewPoint[];
}

export interface TrainingRequest {
  model_type: "lstm" | "bilstm" | "gru";
  epochs: number;
  batch_size: number;
  sequence_length: number;
  forecast_horizon: number;
  dataset_name: string | null;
  use_simulated: boolean;
  kaggle_country?: string | null;
}

export interface TrainingJobCreated {
  job_id: string;
}

export interface BasicMetrics {
  mae: number;
  mse: number;
  rmse: number;
  r2_score: number;
  mape: number;
  max_error: number;
  median_ae: number;
}

export interface TrainingForecast {
  dates: string[];
  temperatures: number[];
}

export interface TrainingResult {
  metrics: BasicMetrics;
  forecast: TrainingForecast;
  model_path: string;
}

export type TrainingStatus =
  | "pending"
  | "running"
  | "completed"
  | "failed"
  | "cancelled";

export interface TrainingJobStatus {
  job_id: string;
  status: TrainingStatus;
  events_recorded: number;
  error: string | null;
  result: TrainingResult | null;
}

export const fetchHealth = () =>
  api.get<HealthResponse>("/health").then((r) => r.data);

export const fetchDatasets = () =>
  api.get<DatasetInfo[]>("/datasets").then((r) => r.data);

export const fetchDatasetPreview = (name: string, maxPoints = 300) =>
  api
    .get<DatasetPreview>(
      `/datasets/${encodeURIComponent(name)}/preview`,
      { params: { max_points: maxPoints } },
    )
    .then((r) => r.data);

export const startTraining = (req: TrainingRequest) =>
  api.post<TrainingJobCreated>("/trainings", req).then((r) => r.data);

export const fetchTrainingStatus = (jobId: string) =>
  api.get<TrainingJobStatus>(`/trainings/${jobId}`).then((r) => r.data);

export interface TrainingJobSummary {
  job_id: string;
  status: TrainingStatus;
  started_at: string;
  finished_at: string | null;
  config: TrainingRequest | null;
  error: string | null;
  metrics: Record<string, number> | null;
}

export const fetchTrainings = () =>
  api.get<TrainingJobSummary[]>("/trainings").then((r) => r.data);

export const cancelTraining = (jobId: string) =>
  api.post(`/trainings/${jobId}/cancel`).then((r) => r.data);

export interface UploadResponse {
  name: string;
  row_count: number;
  size_bytes: number;
}

export const uploadDataset = (file: File) => {
  const form = new FormData();
  form.append("file", file);
  return api
    .post<UploadResponse>("/datasets/upload", form, {
      headers: { "Content-Type": "multipart/form-data" },
      timeout: 60_000,
    })
    .then((r) => r.data);
};

export interface ModelConfig {
  model_type: string;
  sequence_length: number;
  forecast_horizon: number;
  lstm_units: number[];
  epochs: number;
  batch_size: number;
  dataset_name: string | null;
  kaggle_country: string | null;
  use_simulated: boolean;
}

export interface ModelInfo {
  name: string;
  trained_at: string;
  config: ModelConfig;
  metrics: Record<string, number>;
  last_date: string | null;
}

export interface ForecastPoint {
  date: string;
  temperature: number;
}

export interface ForecastResponse {
  model_name: string;
  source_dataset: string | null;
  history: ForecastPoint[];
  forecast: ForecastPoint[];
}

export const fetchModels = () =>
  api.get<ModelInfo[]>("/models").then((r) => r.data);

export const runForecast = (name: string, params: { dataset_name?: string | null; history_points?: number }) =>
  api
    .post<ForecastResponse>(`/models/${encodeURIComponent(name)}/forecast`, params, {
      timeout: 120_000,
    })
    .then((r) => r.data);

export const deleteModel = (name: string) =>
  api.delete(`/models/${encodeURIComponent(name)}`).then((r) => r.status);
