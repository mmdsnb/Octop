import type { AcpRunnerModel } from "../api/modules/acp";
import type { ResolvedModel } from "../api/types/provider";

/** Picker value for a model id a managed runner publishes over ACP. */
export const ACP_MODEL_PROVIDER = "ACP";

export function acpPickerValue(raw: string | null | undefined): string {
  const value = (raw ?? "").trim();
  if (!value) return "";
  return value.includes("/") ? value : `${ACP_MODEL_PROVIDER}/${value}`;
}

/** Inverse of {@link acpPickerValue}; idempotent for raw runner ids. */
export function acpRawValue(optionValue: string | null | undefined): string {
  const value = (optionValue ?? "").trim();
  const prefix = `${ACP_MODEL_PROVIDER}/`;
  return value.startsWith(prefix) ? value.slice(prefix.length) : value;
}

/** Shape runner models like provider models so the composer picker can reuse them. */
export function acpModelOptions(
  models: readonly AcpRunnerModel[],
): ResolvedModel[] {
  return models.map((item) => {
    const value = acpPickerValue(item.value);
    const slash = value.indexOf("/");
    return {
      provider_id: -1,
      provider_name: value.slice(0, slash),
      provider_kind: "acp",
      model: value.slice(slash + 1),
      name: item.name || item.value,
    };
  });
}
