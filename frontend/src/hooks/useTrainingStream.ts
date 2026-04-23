import { useEffect, useRef, useState } from "react";

export interface TrainingEvent {
  type: string;
  [key: string]: unknown;
}

export interface EpochPoint {
  epoch: number;
  loss: number;
  val_loss: number;
  mae: number;
  val_mae: number;
}

export interface StreamState {
  stage: string | null;
  epochs: EpochPoint[];
  events: TrainingEvent[];
  done: boolean;
  cancelled: boolean;
  error: string | null;
}

const initial: StreamState = {
  stage: null,
  epochs: [],
  events: [],
  done: false,
  cancelled: false,
  error: null,
};

export function useTrainingStream(jobId: string | null): StreamState {
  const [state, setState] = useState<StreamState>(initial);
  const sourceRef = useRef<EventSource | null>(null);

  useEffect(() => {
    if (!jobId) {
      setState(initial);
      return;
    }
    const source = new EventSource(`/api/trainings/${jobId}/stream`);
    sourceRef.current = source;

    const handle = (raw: MessageEvent) => {
      let event: TrainingEvent;
      try {
        event = JSON.parse(raw.data) as TrainingEvent;
      } catch {
        return;
      }
      setState((prev) => {
        const next: StreamState = {
          ...prev,
          events: [...prev.events, event],
        };
        if (event.type === "stage") next.stage = event.stage as string;
        if (event.type === "epoch") {
          next.epochs = [
            ...prev.epochs,
            {
              epoch: event.epoch as number,
              loss: event.loss as number,
              val_loss: event.val_loss as number,
              mae: event.mae as number,
              val_mae: event.val_mae as number,
            },
          ];
        }
        if (event.type === "done") next.done = true;
        if (event.type === "cancelled") next.cancelled = true;
        if (event.type === "error") next.error = (event.message as string) ?? "unknown";
        return next;
      });
      if (
        event.type === "done" ||
        event.type === "error" ||
        event.type === "cancelled"
      ) {
        source.close();
      }
    };

    // sse-starlette emits named events; listen to each type we care about
    for (const name of ["started", "stage", "epoch", "done", "error", "cancelled", "message"]) {
      source.addEventListener(name, handle as EventListener);
    }
    source.onerror = () => {
      setState((prev) => ({ ...prev, error: prev.error ?? "stream connection lost" }));
      source.close();
    };

    return () => {
      source.close();
      sourceRef.current = null;
    };
  }, [jobId]);

  return state;
}
