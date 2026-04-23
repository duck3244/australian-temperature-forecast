import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from "recharts";
import {
  cancelTraining,
  fetchDatasets,
  fetchTrainingStatus,
  fetchTrainings,
  startTraining,
  type TrainingRequest,
} from "@/api/client";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { usePresets } from "@/hooks/usePresets";
import { useTrainingStream } from "@/hooks/useTrainingStream";

const MODEL_TYPES: TrainingRequest["model_type"][] = ["lstm", "bilstm", "gru"];

export function TrainPanel() {
  const qc = useQueryClient();
  const datasets = useQuery({ queryKey: ["datasets"], queryFn: fetchDatasets });
  const history = useQuery({
    queryKey: ["trainings"],
    queryFn: fetchTrainings,
    refetchInterval: (q) => {
      const hasActive = q.state.data?.some((j) => j.status === "running" || j.status === "pending");
      return hasActive ? 2000 : false;
    },
  });
  const [form, setForm] = useState<TrainingRequest>({
    model_type: "lstm",
    epochs: 5,
    batch_size: 64,
    sequence_length: 30,
    forecast_horizon: 7,
    dataset_name: null,
    use_simulated: true,
  });
  const [jobId, setJobId] = useState<string | null>(null);

  const stream = useTrainingStream(jobId);
  const status = useQuery({
    queryKey: ["training-status", jobId, stream.done, stream.error],
    queryFn: () => fetchTrainingStatus(jobId!),
    enabled: Boolean(jobId) && (stream.done || Boolean(stream.error)),
  });

  const startMut = useMutation({
    mutationFn: startTraining,
    onSuccess: (data) => {
      setJobId(data.job_id);
      qc.invalidateQueries({ queryKey: ["trainings"] });
    },
  });

  const cancelMut = useMutation({
    mutationFn: cancelTraining,
    onSuccess: () => qc.invalidateQueries({ queryKey: ["trainings"] }),
  });

  const jobActive = Boolean(
    jobId && !stream.done && !stream.cancelled && !stream.error,
  );

  const { presets, save: savePreset, remove: removePreset } = usePresets();

  const set = <K extends keyof TrainingRequest>(k: K, v: TrainingRequest[K]) =>
    setForm((prev) => ({ ...prev, [k]: v }));

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader>
          <CardTitle>Train a model</CardTitle>
          <CardDescription>epoch 이벤트는 SSE로 실시간 수신됩니다.</CardDescription>
        </CardHeader>
        <CardContent>
          <div className="mb-4 flex items-center gap-2 border-b pb-4">
            <Label htmlFor="preset" className="text-xs text-muted-foreground">
              Preset
            </Label>
            <select
              id="preset"
              className="flex h-8 rounded-md border border-input bg-transparent px-2 text-xs"
              value=""
              onChange={(e) => {
                const p = presets.find((x) => x.name === e.target.value);
                if (p) setForm(p.config);
                e.target.value = "";
              }}
            >
              <option value="" disabled>
                {presets.length === 0 ? "저장된 프리셋 없음" : "프리셋 선택"}
              </option>
              {presets.map((p) => (
                <option key={p.name} value={p.name}>
                  {p.name}
                </option>
              ))}
            </select>
            <Button
              size="sm"
              variant="outline"
              type="button"
              onClick={() => {
                const name = prompt("프리셋 이름을 입력하세요");
                if (name?.trim()) savePreset(name.trim(), form);
              }}
            >
              현재 설정 저장
            </Button>
            {presets.length > 0 && (
              <Button
                size="sm"
                variant="ghost"
                type="button"
                onClick={() => {
                  const name = prompt(
                    `삭제할 프리셋 이름 (${presets.map((p) => p.name).join(", ")})`,
                  );
                  if (name?.trim()) removePreset(name.trim());
                }}
              >
                삭제
              </Button>
            )}
          </div>
          <form
            className="grid grid-cols-2 gap-4"
            onSubmit={(e) => {
              e.preventDefault();
              startMut.mutate(form);
            }}
          >
            <div className="space-y-2">
              <Label htmlFor="dataset">Dataset</Label>
              <select
                id="dataset"
                className="flex h-9 w-full rounded-md border border-input bg-transparent px-3 text-sm"
                value={form.use_simulated ? "__simulated__" : form.dataset_name ?? ""}
                onChange={(e) => {
                  const v = e.target.value;
                  if (v === "__simulated__") {
                    set("use_simulated", true);
                    set("dataset_name", null);
                  } else {
                    set("use_simulated", false);
                    set("dataset_name", v);
                  }
                }}
              >
                <option value="__simulated__">Simulated (합성 데이터)</option>
                {datasets.data?.map((d) => (
                  <option key={d.name} value={d.name}>
                    {d.name}
                  </option>
                ))}
              </select>
            </div>

            <div className="space-y-2">
              <Label htmlFor="model_type">Model</Label>
              <select
                id="model_type"
                className="flex h-9 w-full rounded-md border border-input bg-transparent px-3 text-sm"
                value={form.model_type}
                onChange={(e) =>
                  set("model_type", e.target.value as TrainingRequest["model_type"])
                }
              >
                {MODEL_TYPES.map((m) => (
                  <option key={m} value={m}>
                    {m.toUpperCase()}
                  </option>
                ))}
              </select>
            </div>

            <div className="space-y-2">
              <Label htmlFor="epochs">Epochs</Label>
              <Input
                id="epochs"
                type="number"
                min={1}
                max={500}
                value={form.epochs}
                onChange={(e) => set("epochs", Number(e.target.value))}
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="batch_size">Batch size</Label>
              <Input
                id="batch_size"
                type="number"
                min={1}
                max={512}
                value={form.batch_size}
                onChange={(e) => set("batch_size", Number(e.target.value))}
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="sequence_length">Sequence length</Label>
              <Input
                id="sequence_length"
                type="number"
                min={5}
                max={365}
                value={form.sequence_length}
                onChange={(e) => set("sequence_length", Number(e.target.value))}
              />
            </div>
            <div className="space-y-2">
              <Label htmlFor="forecast_horizon">Forecast horizon</Label>
              <Input
                id="forecast_horizon"
                type="number"
                min={1}
                max={30}
                value={form.forecast_horizon}
                onChange={(e) => set("forecast_horizon", Number(e.target.value))}
              />
            </div>

            <div className="col-span-2 flex items-center justify-between">
              <p className="text-xs text-muted-foreground">
                {jobId ? `job ${jobId.slice(0, 8)}… · stage: ${stream.stage ?? "…"}` : "준비됨"}
              </p>
              <div className="flex gap-2">
                {jobActive && (
                  <Button
                    type="button"
                    variant="destructive"
                    disabled={cancelMut.isPending}
                    onClick={() => jobId && cancelMut.mutate(jobId)}
                  >
                    {cancelMut.isPending ? "중지 중..." : "Cancel"}
                  </Button>
                )}
                <Button type="submit" disabled={startMut.isPending || jobActive}>
                  {startMut.isPending ? "Starting..." : "Start training"}
                </Button>
              </div>
            </div>
          </form>
        </CardContent>
      </Card>

      {stream.epochs.length > 0 && (
        <Card>
          <CardHeader>
            <CardTitle>Training progress</CardTitle>
            <CardDescription>
              {stream.cancelled
                ? "취소됨"
                : stream.done
                ? "완료됨"
                : stream.error
                ? `오류: ${stream.error}`
                : "진행 중..."}
            </CardDescription>
          </CardHeader>
          <CardContent>
            <div className="h-80">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={stream.epochs}>
                  <CartesianGrid strokeDasharray="3 3" opacity={0.3} />
                  <XAxis dataKey="epoch" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend />
                  <Line
                    type="monotone"
                    dataKey="loss"
                    stroke="hsl(222 47% 40%)"
                    dot={false}
                    strokeWidth={2}
                  />
                  <Line
                    type="monotone"
                    dataKey="val_loss"
                    stroke="hsl(0 84% 50%)"
                    dot={false}
                    strokeWidth={2}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>
      )}

      {status.data?.result && (
        <Card>
          <CardHeader>
            <CardTitle>Result</CardTitle>
            <CardDescription className="font-mono break-all">
              {status.data.result.model_path}
            </CardDescription>
          </CardHeader>
          <CardContent>
            <dl className="grid grid-cols-2 gap-3 text-sm">
              {Object.entries(status.data.result.metrics).map(([k, v]) => (
                <div key={k} className="flex justify-between border-b py-1">
                  <dt className="text-muted-foreground uppercase text-xs">{k}</dt>
                  <dd className="font-mono">{v.toFixed(4)}</dd>
                </div>
              ))}
            </dl>
            <div className="mt-6">
              <h4 className="text-sm font-medium mb-2">Forecast</h4>
              <ul className="space-y-1 font-mono text-sm">
                {status.data.result.forecast.dates.map((date, i) => (
                  <li key={date} className="flex justify-between">
                    <span>{date}</span>
                    <span>
                      {status.data?.result?.forecast.temperatures[i].toFixed(2)}°C
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          </CardContent>
        </Card>
      )}

      <Card>
        <CardHeader>
          <CardTitle>Recent jobs</CardTitle>
          <CardDescription>프로세스 생애주기 동안 유지됩니다 (in-memory)</CardDescription>
        </CardHeader>
        <CardContent>
          {history.isLoading && <p className="text-sm">로딩 중...</p>}
          {history.data && history.data.length === 0 && (
            <p className="text-sm text-muted-foreground">아직 실행한 작업이 없습니다.</p>
          )}
          {history.data && history.data.length > 0 && (
            <ul className="divide-y border rounded-md">
              {history.data.slice(0, 8).map((j) => (
                <li key={j.job_id} className="px-4 py-2 text-xs">
                  <div className="flex justify-between gap-2">
                    <span className="font-mono">
                      {j.job_id.slice(0, 8)}… · {j.config?.model_type?.toUpperCase() ?? "?"}
                      {j.config?.epochs ? ` · ${j.config.epochs}ep` : ""}
                    </span>
                    <span
                      className={
                        j.status === "completed"
                          ? "text-green-600"
                          : j.status === "failed"
                          ? "text-destructive"
                          : "text-muted-foreground"
                      }
                    >
                      {j.status}
                    </span>
                  </div>
                  <div className="flex justify-between text-muted-foreground">
                    <span>{j.started_at}</span>
                    {j.metrics?.mae != null && (
                      <span>MAE {Number(j.metrics.mae).toFixed(2)}</span>
                    )}
                  </div>
                </li>
              ))}
            </ul>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
