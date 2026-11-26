export type NavSection = "new" | "history" | "model";

export type DeviceChoice = "Auto" | "CUDA" | "CPU";
export type OutputFormat = "PNG" | "JPEG";

export interface ModelInfo {
  status: "ready" | "error";
  model: string;
  architecture: string;
  task: string;
  resolution: string;
  checkpoint_name: string;
  checkpoint_path: string;
  epoch: number | string;
  val_loss_l1: number | null;
  device_label: string;
  gpu_short: string;
  cuda_available: boolean;
  cuda_active: boolean;
  warning?: string | null;
  max_file_size_mb: number;
  allowed_formats: string[];
  history_count: number;
  detail?: string;
}

export interface GenerationResult {
  id: number;
  record_id: number;
  original_filename: string;
  input_width: number;
  input_height: number;
  output_width: number;
  output_height: number;
  output_format: OutputFormat;
  duration_sec: number;
  device_used: string;
  epoch: number | string;
  checkpoint_name: string;
  original_url: string;
  generated_url: string;
  download_url: string;
}

export interface HistoryItem {
  id: number;
  original_filename: string;
  original_path: string;
  generated_path: string;
  output_format: OutputFormat;
  input_width: number;
  input_height: number;
  output_width: number;
  output_height: number;
  timestamp: string;
  duration_sec: number;
  checkpoint_path: string;
  device_used: string;
  files_exist: boolean;
  original_url: string;
  generated_url: string;
  download_url: string;
}

export interface SampleItem {
  filename: string;
  url: string;
}

export interface AppSettings {
  device: DeviceChoice;
  outputFormat: OutputFormat;
}
