import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from "recharts";
import { useRef, useState } from "react";
import { Upload } from "lucide-react";
import {
  fetchDatasetPreview,
  fetchDatasets,
  uploadDataset,
} from "@/api/client";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Button } from "@/components/ui/button";

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

export function DatasetsPanel() {
  const qc = useQueryClient();
  const [selected, setSelected] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const list = useQuery({ queryKey: ["datasets"], queryFn: fetchDatasets });
  const preview = useQuery({
    queryKey: ["dataset-preview", selected],
    queryFn: () => fetchDatasetPreview(selected!, 300),
    enabled: Boolean(selected),
  });
  const upload = useMutation({
    mutationFn: uploadDataset,
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["datasets"] });
      if (fileRef.current) fileRef.current.value = "";
    },
  });

  const uploadError = (() => {
    const err = upload.error as { response?: { data?: { detail?: string } } } | null;
    return err?.response?.data?.detail ?? (upload.error as Error | null)?.message;
  })();

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader>
          <CardTitle>Upload dataset</CardTitle>
          <CardDescription>
            Date + Temperature 컬럼이 포함된 CSV (최대 200MB)
          </CardDescription>
        </CardHeader>
        <CardContent className="space-y-3">
          <div className="flex items-center gap-3">
            <input
              ref={fileRef}
              type="file"
              accept=".csv,text/csv"
              className="text-sm file:mr-3 file:rounded-md file:border-0 file:bg-secondary file:px-3 file:py-1.5 file:text-secondary-foreground file:text-xs file:font-medium hover:file:bg-secondary/80"
              disabled={upload.isPending}
            />
            <Button
              size="sm"
              onClick={() => {
                const f = fileRef.current?.files?.[0];
                if (f) upload.mutate(f);
              }}
              disabled={upload.isPending}
            >
              <Upload className="h-4 w-4 mr-2" />
              {upload.isPending ? "업로드 중..." : "업로드"}
            </Button>
          </div>
          {upload.data && (
            <p className="text-xs text-muted-foreground">
              ✓ {upload.data.name} · {upload.data.row_count.toLocaleString()}행
            </p>
          )}
          {uploadError && (
            <p className="text-xs text-destructive">⚠ {uploadError}</p>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Datasets</CardTitle>
          <CardDescription>backend/data/ 아래의 CSV 목록</CardDescription>
        </CardHeader>
        <CardContent>
          {list.isLoading && <p className="text-sm">로딩 중...</p>}
          {list.isError && (
            <p className="text-sm text-destructive">목록을 불러오지 못했습니다.</p>
          )}
          {list.data && (
            <div className="divide-y border rounded-md">
              {list.data.map((d) => (
                <div
                  key={d.name}
                  className="flex items-center justify-between px-4 py-3"
                >
                  <div className="min-w-0">
                    <p className="font-mono text-sm truncate">{d.name}</p>
                    <p className="text-xs text-muted-foreground">
                      {d.row_count.toLocaleString()} rows · {formatBytes(d.size_bytes)}
                      {d.date_range && (
                        <>
                          {" · "}
                          {d.date_range[0]} → {d.date_range[1]}
                        </>
                      )}
                    </p>
                  </div>
                  <Button
                    variant={selected === d.name ? "default" : "outline"}
                    size="sm"
                    onClick={() => setSelected(d.name)}
                  >
                    미리보기
                  </Button>
                </div>
              ))}
            </div>
          )}
        </CardContent>
      </Card>

      {selected && (
        <Card>
          <CardHeader>
            <CardTitle className="font-mono text-lg">{selected}</CardTitle>
            {preview.data && (
              <CardDescription>
                {preview.data.total_rows.toLocaleString()}행 중 {preview.data.sampled}개 샘플링
              </CardDescription>
            )}
          </CardHeader>
          <CardContent>
            {preview.isLoading && <p className="text-sm">로딩 중...</p>}
            {preview.isError && (
              <p className="text-sm text-destructive">미리보기를 불러올 수 없습니다.</p>
            )}
            {preview.data && (
              <div className="h-80">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={preview.data.points}>
                    <CartesianGrid strokeDasharray="3 3" opacity={0.3} />
                    <XAxis
                      dataKey="date"
                      tick={{ fontSize: 11 }}
                      minTickGap={40}
                    />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Line
                      type="monotone"
                      dataKey="temperature"
                      stroke="hsl(var(--primary))"
                      dot={false}
                      strokeWidth={1.5}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            )}
          </CardContent>
        </Card>
      )}
    </div>
  );
}
