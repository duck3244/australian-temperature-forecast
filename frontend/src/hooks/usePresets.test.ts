import { renderHook, act } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";
import { usePresets } from "./usePresets";
import type { TrainingRequest } from "@/api/client";

const SAMPLE: TrainingRequest = {
  model_type: "lstm",
  epochs: 5,
  batch_size: 32,
  sequence_length: 30,
  forecast_horizon: 7,
  dataset_name: null,
  use_simulated: true,
};

describe("usePresets", () => {
  beforeEach(() => localStorage.clear());

  it("starts empty and round-trips a saved preset", () => {
    const { result } = renderHook(() => usePresets());
    expect(result.current.presets).toEqual([]);

    act(() => result.current.save("quick", SAMPLE));
    expect(result.current.presets).toHaveLength(1);
    expect(result.current.presets[0].name).toBe("quick");
    expect(result.current.presets[0].config.epochs).toBe(5);
  });

  it("overwrites by name rather than duplicating", () => {
    const { result } = renderHook(() => usePresets());
    act(() => result.current.save("same", SAMPLE));
    act(() => result.current.save("same", { ...SAMPLE, epochs: 20 }));
    expect(result.current.presets).toHaveLength(1);
    expect(result.current.presets[0].config.epochs).toBe(20);
  });

  it("removes by name", () => {
    const { result } = renderHook(() => usePresets());
    act(() => result.current.save("a", SAMPLE));
    act(() => result.current.save("b", SAMPLE));
    act(() => result.current.remove("a"));
    expect(result.current.presets.map((p) => p.name)).toEqual(["b"]);
  });
});
