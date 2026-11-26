import type { DeviceChoice, GenerationResult, HistoryItem, ModelInfo, OutputFormat, SampleItem } from "./types";

async function parseJsonOrThrow<T>(response: Response): Promise<T> {
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const message = (data as { detail?: string }).detail || `Request failed (${response.status})`;
    throw new Error(message);
  }
  return data as T;
}

export async function fetchModelInfo(device: DeviceChoice = "Auto"): Promise<ModelInfo> {
  const res = await fetch(`/api/model?device=${encodeURIComponent(device)}`);
  return parseJsonOrThrow<ModelInfo>(res);
}

export async function generateSatelliteImage(
  file: File,
  device: DeviceChoice,
  outputFormat: OutputFormat
): Promise<GenerationResult> {
  const form = new FormData();
  form.append("file", file);
  form.append("device", device);
  form.append("output_format", outputFormat);

  const res = await fetch("/api/generate", {
    method: "POST",
    body: form,
  });
  return parseJsonOrThrow<GenerationResult>(res);
}

export async function fetchHistory(limit = 100): Promise<HistoryItem[]> {
  const res = await fetch(`/api/history?limit=${limit}`);
  const data = await parseJsonOrThrow<{ items: HistoryItem[] }>(res);
  return data.items;
}

export async function deleteHistoryRecord(id: number): Promise<void> {
  const res = await fetch(`/api/history/${id}`, { method: "DELETE" });
  await parseJsonOrThrow<{ deleted: number }>(res);
}

export async function clearHistoryRecords(): Promise<void> {
  const res = await fetch("/api/history", { method: "DELETE" });
  await parseJsonOrThrow<{ cleared: boolean }>(res);
}

export async function fetchSampleMaps(): Promise<SampleItem[]> {
  const res = await fetch("/api/samples");
  const data = await parseJsonOrThrow<{ items: SampleItem[] }>(res);
  return data.items;
}

export async function fetchSampleAsFile(sample: SampleItem): Promise<File> {
  const res = await fetch(sample.url);
  if (!res.ok) {
    throw new Error(`Could not load sample map ${sample.filename}`);
  }
  const blob = await res.blob();
  return new File([blob], sample.filename, { type: blob.type || "image/jpeg" });
}
