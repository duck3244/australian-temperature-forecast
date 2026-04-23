import { useQuery } from "@tanstack/react-query";
import { Cpu, Zap, AlertCircle } from "lucide-react";
import { lazy, Suspense, useState } from "react";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { fetchHealth } from "@/api/client";

const DatasetsPanel = lazy(() =>
  import("@/features/datasets/DatasetsPanel").then((m) => ({ default: m.DatasetsPanel })),
);
const TrainPanel = lazy(() =>
  import("@/features/training/TrainPanel").then((m) => ({ default: m.TrainPanel })),
);
const ModelsPanel = lazy(() =>
  import("@/features/models/ModelsPanel").then((m) => ({ default: m.ModelsPanel })),
);

function PanelFallback() {
  return (
    <div className="flex items-center justify-center py-12 text-sm text-muted-foreground">
      Loading…
    </div>
  );
}

type Tab = "datasets" | "train" | "models";

export default function App() {
  const [tab, setTab] = useState<Tab>("datasets");
  const health = useQuery({
    queryKey: ["health"],
    queryFn: fetchHealth,
    refetchOnWindowFocus: false,
  });

  return (
    <div className="min-h-screen bg-background p-8">
      <div className="container max-w-5xl">
        <header className="mb-6">
          <h1 className="text-3xl font-bold tracking-tight">
            Australian Temperature Forecast
          </h1>
          <p className="text-muted-foreground mt-2">MVP 대시보드</p>
        </header>

        <Card className="mb-6">
          <CardHeader>
            <CardTitle>Backend</CardTitle>
            <CardDescription>/api/health</CardDescription>
          </CardHeader>
          <CardContent>
            {health.isLoading && <p className="text-sm">연결 중...</p>}
            {health.isError && (
              <p className="flex items-center gap-2 text-sm text-destructive">
                <AlertCircle className="h-4 w-4" />
                백엔드에 연결할 수 없습니다.
              </p>
            )}
            {health.data && (
              <div className="flex gap-4 text-sm font-mono">
                <span>TF {health.data.tf_version}</span>
                <span className="flex items-center gap-1">
                  {health.data.gpu_enabled ? (
                    <>
                      <Zap className="h-4 w-4" /> GPU
                    </>
                  ) : (
                    <>
                      <Cpu className="h-4 w-4" /> CPU
                    </>
                  )}
                </span>
                <span className="text-muted-foreground">
                  {health.data.devices.join(", ") || "no GPU device"}
                </span>
              </div>
            )}
          </CardContent>
        </Card>

        <nav className="mb-6 flex gap-2 border-b">
          {(["datasets", "train", "models"] as const).map((k) => (
            <Button
              key={k}
              variant="ghost"
              size="sm"
              className={
                tab === k
                  ? "rounded-none border-b-2 border-primary"
                  : "rounded-none text-muted-foreground"
              }
              onClick={() => setTab(k)}
            >
              {k === "datasets" ? "Datasets" : k === "train" ? "Train" : "Models"}
            </Button>
          ))}
        </nav>

        <Suspense fallback={<PanelFallback />}>
          {tab === "datasets" && <DatasetsPanel />}
          {tab === "train" && <TrainPanel />}
          {tab === "models" && <ModelsPanel />}
        </Suspense>
      </div>
    </div>
  );
}
