import { useCallback, useEffect, useState } from "react";
import type { TrainingRequest } from "@/api/client";

const STORAGE_KEY = "training-presets-v1";

export interface Preset {
  name: string;
  config: TrainingRequest;
  savedAt: string;
}

function readAll(): Preset[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function writeAll(presets: Preset[]) {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(presets));
}

export function usePresets() {
  const [presets, setPresets] = useState<Preset[]>(() => readAll());

  useEffect(() => {
    const onStorage = (e: StorageEvent) => {
      if (e.key === STORAGE_KEY) setPresets(readAll());
    };
    window.addEventListener("storage", onStorage);
    return () => window.removeEventListener("storage", onStorage);
  }, []);

  const save = useCallback((name: string, config: TrainingRequest) => {
    const next = [
      ...readAll().filter((p) => p.name !== name),
      { name, config, savedAt: new Date().toISOString() },
    ];
    writeAll(next);
    setPresets(next);
  }, []);

  const remove = useCallback((name: string) => {
    const next = readAll().filter((p) => p.name !== name);
    writeAll(next);
    setPresets(next);
  }, []);

  return { presets, save, remove };
}
