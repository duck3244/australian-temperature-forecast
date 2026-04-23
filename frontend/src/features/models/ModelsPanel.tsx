import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import {
  ComposedChart,
  CartesianGrid,
  Line,
  Legend,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Trash2 } from "lucide-react";
import {
  deleteModel,
  fetchDatasets,
  fetchModels,
  runForecast,
  type ModelInfo,
} from "@/api/client";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Label } from "@/components/ui/label";

export function ModelsPanel() {
  const qc = useQueryClient();
  const models = useQuery({ queryKey: ["models"], queryFn: fetchModels });
  const datasets = useQuery({ queryKey: ["datasets"], queryFn: fetchDatasets });
  const [selected, setSelected] = useState<ModelInfo | null>(null);
  const [overrideDataset, setOverrideDataset] = useState<string>("__manifest__");
  const [comparing, setComparing] = useState<Set<string>>(new Set());
  const toggleCompare = (name: string) =>
    setComparing((prev) => {
      const next = new Set(prev);
      next.has(name) ? next.delete(name) : next.add(name);
      return next;
    });
  const comparedModels = useMemo(
    () => (models.data ?? []).filter((m) => comparing.has(m.name)),
    [models.data, comparing],
  );
  const comparisonMetrics = useMemo(() => {
    const set = new Set<string>();
    comparedModels.forEach((m) => Object.keys(m.metrics).forEach((k) => set.add(k)));
    return [...set].sort();
  }, [comparedModels]);
  // Lower is better for these
  const LOWER_BETTER = new Set(["mae", "mse", "rmse", "mape", "max_error", "median_ae"]);
  const bestValuePerMetric = useMemo(() => {
    const best: Record<string, { name: string; value: number } | undefined> = {};
    for (const metric of comparisonMetrics) {
      const lower = LOWER_BETTER.has(metric);
      for (const m of comparedModels) {
        const v = m.metrics[metric];
        if (v == null) continue;
        const cur = best[metric];
        if (!cur) best[metric] = { name: m.name, value: v };
        else if (lower ? v < cur.value : v > cur.value) best[metric] = { name: m.name, value: v };
      }
    }
    return best;
  }, [comparedModels, comparisonMetrics]);

  const forecastMut = useMutation({
    mutationFn: (input: { name: string; dataset_name: string | null }) =>
      runForecast(input.name, {
        dataset_name: input.dataset_name,
        history_points: 60,
      }),
  });

  const deleteMut = useMutation({
    mutationFn: deleteModel,
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["models"] });
      setSelected(null);
      forecastMut.reset();
    },
  });

  const chartData = useMemo(() => {
    const r = forecastMut.data;
    if (!r) return [];
    return [
      ...r.history.map((p) => ({ date: p.date, history: p.temperature })),
      ...r.forecast.map((p) => ({ date: p.date, forecast: p.temperature })),
    ];
  }, [forecastMut.data]);

  const forecastStart = forecastMut.data?.forecast[0]?.date;

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader>
          <CardTitle>Saved models</CardTitle>
          <CardDescription>매니페스트가 있는 모델만 표시</CardDescription>
        </CardHeader>
        <CardContent>
          {models.isLoading && <p className="text-sm">로딩 중...</p>}
          {models.isError && (
            <p className="text-sm text-destructive">목록을 불러오지 못했습니다.</p>
          )}
          {models.data && models.data.length === 0 && (
            <p className="text-sm text-muted-foreground">
              아직 저장된 모델이 없습니다. Train 탭에서 학습을 먼저 실행하세요.
            </p>
          )}
          {models.data && models.data.length > 0 && (
            <div className="divide-y border rounded-md">
              {models.data.map((m) => {
                const isSelected = selected?.name === m.name;
                return (
                  <div
                    key={m.name}
                    className="flex items-center justify-between gap-2 px-4 py-3"
                  >
                    <div className="min-w-0">
                      <p className="font-mono text-sm truncate">{m.name}</p>
                      <p className="text-xs text-muted-foreground">
                        {m.config.model_type.toUpperCase()} · seq{m.config.sequence_length} ·
                        horizon{m.config.forecast_horizon} · {m.trained_at}
                      </p>
                    </div>
                    <div className="flex gap-2 items-center">
                      <label className="flex items-center gap-1.5 text-xs text-muted-foreground cursor-pointer">
                        <input
                          type="checkbox"
                          className="h-3.5 w-3.5"
                          checked={comparing.has(m.name)}
                          onChange={() => toggleCompare(m.name)}
                        />
                        비교
                      </label>
                      <Button
                        size="sm"
                        variant={isSelected ? "default" : "outline"}
                        onClick={() => setSelected(m)}
                      >
                        선택
                      </Button>
                      <Button
                        size="icon"
                        variant="ghost"
                        onClick={() => {
                          if (confirm(`${m.name} 삭제할까요?`)) deleteMut.mutate(m.name);
                        }}
                        disabled={deleteMut.isPending}
                      >
                        <Trash2 className="h-4 w-4" />
                      </Button>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </CardContent>
      </Card>

      {selected && (
        <Card>
          <CardHeader>
            <CardTitle className="font-mono">{selected.name}</CardTitle>
            <CardDescription>
              이 모델로 예측을 실행합니다 (forecast_horizon={selected.config.forecast_horizon}일)
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="grid grid-cols-2 gap-4">
              <div className="space-y-2">
                <Label htmlFor="ds">Source dataset</Label>
                <select
                  id="ds"
                  className="flex h-9 w-full rounded-md border border-input bg-transparent px-3 text-sm"
                  value={overrideDataset}
                  onChange={(e) => setOverrideDataset(e.target.value)}
                >
                  <option value="__manifest__">
                    manifest: {selected.config.dataset_name ?? "simulated"}
                  </option>
                  {datasets.data?.map((d) => (
                    <option key={d.name} value={d.name}>
                      {d.name}
                    </option>
                  ))}
                </select>
              </div>
              <div className="flex items-end">
                <Button
                  onClick={() =>
                    forecastMut.mutate({
                      name: selected.name,
                      dataset_name:
                        overrideDataset === "__manifest__" ? null : overrideDataset,
                    })
                  }
                  disabled={forecastMut.isPending}
                >
                  {forecastMut.isPending ? "예측 중..." : "Run forecast"}
                </Button>
              </div>
            </div>

            <dl className="grid grid-cols-3 gap-x-4 gap-y-1 text-xs">
              {Object.entries(selected.metrics).map(([k, v]) => (
                <div key={k} className="flex justify-between">
                  <dt className="text-muted-foreground uppercase">{k}</dt>
                  <dd className="font-mono">{Number(v).toFixed(3)}</dd>
                </div>
              ))}
            </dl>
          </CardContent>
        </Card>
      )}

      {comparedModels.length >= 2 && (
        <Card>
          <CardHeader>
            <CardTitle>Comparison</CardTitle>
            <CardDescription>
              {comparedModels.length}개 모델 · 각 메트릭의 최고 값을 굵게 표시
            </CardDescription>
          </CardHeader>
          <CardContent className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b text-xs text-muted-foreground">
                  <th className="text-left py-2 pr-4 font-medium">metric</th>
                  {comparedModels.map((m) => (
                    <th key={m.name} className="text-right py-2 px-2 font-mono font-normal">
                      {m.name.replace(/^model_/, "").slice(0, 13)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {comparisonMetrics.map((metric) => (
                  <tr key={metric} className="border-b last:border-0">
                    <td className="py-1.5 pr-4 uppercase text-xs text-muted-foreground">
                      {metric}
                    </td>
                    {comparedModels.map((m) => {
                      const v = m.metrics[metric];
                      const isBest = bestValuePerMetric[metric]?.name === m.name;
                      return (
                        <td
                          key={m.name}
                          className={
                            "text-right py-1.5 px-2 font-mono tabular-nums " +
                            (isBest ? "font-bold text-primary" : "")
                          }
                        >
                          {v != null ? Number(v).toFixed(3) : "—"}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </CardContent>
        </Card>
      )}

      {forecastMut.data && (
        <Card>
          <CardHeader>
            <CardTitle>Forecast</CardTitle>
            <CardDescription>
              과거 {forecastMut.data.history.length}점 + 예측 {forecastMut.data.forecast.length}일
            </CardDescription>
          </CardHeader>
          <CardContent>
            <div className="h-80">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" opacity={0.3} />
                  <XAxis dataKey="date" tick={{ fontSize: 11 }} minTickGap={40} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend />
                  {forecastStart && (
                    <ReferenceLine
                      x={forecastStart}
                      stroke="hsl(var(--destructive))"
                      strokeDasharray="4 4"
                      label={{ value: "forecast", fontSize: 11 }}
                    />
                  )}
                  <Line
                    type="monotone"
                    dataKey="history"
                    stroke="hsl(222 47% 40%)"
                    dot={false}
                    strokeWidth={1.5}
                    connectNulls
                  />
                  <Line
                    type="monotone"
                    dataKey="forecast"
                    stroke="hsl(0 84% 50%)"
                    dot={{ r: 3 }}
                    strokeWidth={2}
                    connectNulls
                  />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
