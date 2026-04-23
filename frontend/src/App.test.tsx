import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@/api/client", () => ({
  fetchHealth: vi.fn(),
  fetchDatasets: vi.fn().mockResolvedValue([]),
  fetchDatasetPreview: vi.fn(),
  fetchTrainings: vi.fn().mockResolvedValue([]),
  fetchModels: vi.fn().mockResolvedValue([]),
  startTraining: vi.fn(),
  cancelTraining: vi.fn(),
  fetchTrainingStatus: vi.fn(),
  runForecast: vi.fn(),
  deleteModel: vi.fn(),
  uploadDataset: vi.fn(),
}));

import App from "./App";
import { fetchDatasets, fetchHealth } from "@/api/client";

function withClient(node: React.ReactNode) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return <QueryClientProvider client={qc}>{node}</QueryClientProvider>;
}

describe("App shell", () => {
  beforeEach(() => {
    // Only clear call history; preserve mock implementations from vi.mock()
    vi.clearAllMocks();
    // Re-apply default return values for side-panel queries
    vi.mocked(fetchDatasets).mockResolvedValue([]);
  });
  afterEach(() => vi.clearAllMocks());

  it("renders header and health info when backend responds", async () => {
    vi.mocked(fetchHealth).mockResolvedValue({
      status: "ok",
      gpu_enabled: false,
      devices: [],
      tf_version: "2.10.1",
    });
    render(withClient(<App />));
    expect(
      screen.getByRole("heading", { name: /australian temperature forecast/i }),
    ).toBeInTheDocument();
    await waitFor(() => expect(screen.getByText(/TF 2\.10\.1/)).toBeInTheDocument());
    expect(screen.getByText(/CPU/)).toBeInTheDocument();
  });

  it("shows error text when backend is unreachable", async () => {
    vi.mocked(fetchHealth).mockRejectedValue(new Error("nope"));
    render(withClient(<App />));
    await waitFor(() =>
      expect(screen.getByText(/백엔드에 연결할 수 없습니다/)).toBeInTheDocument(),
    );
  });
});
