import React, { useState } from "react";
import { X, Trash2 } from "lucide-react";
import type { AppSettings, DeviceChoice, OutputFormat } from "../types";

interface SettingsModalProps {
  open: boolean;
  onClose: () => void;
  settings: AppSettings;
  cudaAvailable: boolean;
  historyCount: number;
  onUpdateSettings: (next: AppSettings) => void;
  onClearHistory: () => Promise<void>;
}

export const SettingsModal: React.FC<SettingsModalProps> = ({
  open,
  onClose,
  settings,
  cudaAvailable,
  historyCount,
  onUpdateSettings,
  onClearHistory,
}) => {
  const [clearing, setClearing] = useState(false);

  if (!open) return null;

  const devices: DeviceChoice[] = ["Auto", "CUDA", "CPU"];
  const formats: OutputFormat[] = ["PNG", "JPEG"];

  const handleClear = async () => {
    setClearing(true);
    try {
      await onClearHistory();
    } finally {
      setClearing(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-[#202124]/25 p-4 backdrop-blur-[2px]"
      onClick={onClose}
    >
      <div
        className="w-full max-w-[440px] rounded-3xl border border-[#E8EAED] bg-white p-6 shadow-[0_12px_40px_rgba(32,33,36,0.14)] animate-fade-in"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between pb-4 border-b border-[#E8EAED]">
          <h2 className="text-[18px] font-medium text-[#202124]">Settings</h2>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close settings"
            className="flex h-8 w-8 items-center justify-center rounded-full text-[#5F6368] hover:bg-[#F1F3F4] hover:text-[#202124]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-5 py-5">
          {/* Device selection */}
          <div>
            <label className="block text-[13px] font-medium text-[#202124] mb-2">
              Compute Device
            </label>
            <div className="grid grid-cols-3 gap-2">
              {devices.map((dev) => {
                const active = settings.device === dev;
                return (
                  <button
                    key={dev}
                    type="button"
                    onClick={() => onUpdateSettings({ ...settings, device: dev })}
                    className={`rounded-full border py-2 text-[13px] font-medium transition-colors ${
                      active
                        ? "border-[#4285F4] bg-[#E7F1FF] text-[#1967D2]"
                        : "border-[#E8EAED] bg-white text-[#5F6368] hover:bg-[#F8F9FA]"
                    }`}
                  >
                    {dev}
                  </button>
                );
              })}
            </div>
            <p className="mt-1.5 text-[12px] text-[#5F6368]">
              {cudaAvailable
                ? "Auto uses NVIDIA CUDA GPU when available."
                : "CUDA GPU not detected; CPU fallback is active."}
            </p>
          </div>

          {/* Output Format */}
          <div>
            <label className="block text-[13px] font-medium text-[#202124] mb-2">
              Download & Output Format
            </label>
            <div className="grid grid-cols-2 gap-2">
              {formats.map((fmt) => {
                const active = settings.outputFormat === fmt;
                return (
                  <button
                    key={fmt}
                    type="button"
                    onClick={() => onUpdateSettings({ ...settings, outputFormat: fmt })}
                    className={`rounded-full border py-2 text-[13px] font-medium transition-colors ${
                      active
                        ? "border-[#4285F4] bg-[#E7F1FF] text-[#1967D2]"
                        : "border-[#E8EAED] bg-white text-[#5F6368] hover:bg-[#F8F9FA]"
                    }`}
                  >
                    {fmt}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Clear History */}
          <div className="border-t border-[#E8EAED] pt-4 flex items-center justify-between">
            <div>
              <div className="text-[13px] font-medium text-[#202124]">
                Generation History
              </div>
              <div className="text-[12px] text-[#5F6368]">
                {historyCount} saved session{historyCount === 1 ? "" : "s"}
              </div>
            </div>
            <button
              type="button"
              disabled={clearing || historyCount === 0}
              onClick={handleClear}
              className="inline-flex items-center gap-1.5 rounded-full border border-[#E8EAED] px-4 py-1.5 text-[12.5px] font-medium text-[#C5221F] transition-colors hover:bg-[#FCE8E6] disabled:opacity-40"
            >
              <Trash2 className="h-3.5 w-3.5" />
              <span>{clearing ? "Clearing..." : "Clear All"}</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
