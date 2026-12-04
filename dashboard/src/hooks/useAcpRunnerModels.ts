import { useCallback, useEffect, useMemo, useState } from "react";
import { acpApi, type AcpRunnerModel } from "../api/modules/acp";

export interface AcpRunnerModelsState {
  models: AcpRunnerModel[];
  current: string | null;
  ready: boolean;
  loading: boolean;
  error: boolean;
  reload: () => void;
}

const EMPTY: Omit<AcpRunnerModelsState, "reload"> = {
  models: [],
  current: null,
  ready: false,
  loading: false,
  error: false,
};

/** Models the selected runner publishes over ACP. Empty when it has no catalog. */
export function useAcpRunnerModels(
  runner: string | null | undefined,
): AcpRunnerModelsState {
  const [state, setState] = useState(EMPTY);
  const [attempt, setAttempt] = useState(0);
  const reload = useCallback(() => setAttempt((value) => value + 1), []);

  useEffect(() => {
    const name = (runner ?? "").trim();
    if (!name) {
      setState(EMPTY);
      return;
    }
    let cancelled = false;
    setState({ ...EMPTY, loading: true });
    acpApi
      .models(name)
      .then((data) => {
        if (cancelled) return;
        setState({
          models: data.models ?? [],
          current: data.current ?? null,
          ready: true,
          loading: false,
          error: false,
        });
      })
      .catch(() => {
        if (!cancelled) {
          setState({ ...EMPTY, ready: true, error: true });
        }
      });
    return () => {
      cancelled = true;
    };
  }, [runner, attempt]);

  return useMemo(() => ({ ...state, reload }), [state, reload]);
}
