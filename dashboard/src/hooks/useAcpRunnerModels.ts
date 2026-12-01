import { useEffect, useState } from "react";
import { acpApi, type AcpRunnerModel } from "../api/modules/acp";

interface AcpRunnerModelsState {
  models: AcpRunnerModel[];
  current: string | null;
  ready: boolean;
}

const EMPTY: AcpRunnerModelsState = { models: [], current: null, ready: false };

/** Models the selected runner publishes over ACP. Empty when it has no catalog. */
export function useAcpRunnerModels(
  runner: string | null | undefined,
): AcpRunnerModelsState {
  const [state, setState] = useState<AcpRunnerModelsState>(EMPTY);

  useEffect(() => {
    const name = (runner ?? "").trim();
    if (!name) {
      setState(EMPTY);
      return;
    }
    let cancelled = false;
    setState(EMPTY);
    acpApi
      .models(name)
      .then((data) => {
        if (cancelled) return;
        setState({
          models: data.models ?? [],
          current: data.current ?? null,
          ready: true,
        });
      })
      .catch(() => {
        if (!cancelled) setState({ models: [], current: null, ready: true });
      });
    return () => {
      cancelled = true;
    };
  }, [runner]);

  return state;
}
