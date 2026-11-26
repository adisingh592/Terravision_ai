import React from "react";
import type { ModelInfo } from "../types";

interface ModelViewProps {
  modelInfo: ModelInfo | null;
}

export const ModelView: React.FC<ModelViewProps> = ({ modelInfo }) => {
  const rows = [
    { label: "Model", value: modelInfo?.model || "Pix2Pix" },
    {
      label: "Architecture",
      value: modelInfo?.architecture || "U-Net Generator + 70×70 PatchGAN Discriminator",
    },
    {
      label: "Task",
      value: modelInfo?.task || "Schematic-to-Satellite-Style Image Translation",
    },
    { label: "Resolution", value: modelInfo?.resolution || "256 × 256" },
    {
      label: "Device",
      value: modelInfo?.device_label || "Detecting backend device...",
    },
    {
      label: "Checkpoint",
      value: modelInfo
        ? `${modelInfo.checkpoint_name} (Epoch ${modelInfo.epoch}${
            modelInfo.val_loss_l1 !== null ? `, Val L1 ${modelInfo.val_loss_l1}` : ""
          })`
        : "Checking checkpoint...",
    },
  ];

  return (
    <div className="mx-auto w-full max-w-[640px] px-4 py-12 animate-fade-in">
      <div className="mb-8">
        <h1 className="text-[24px] font-medium tracking-tight text-[#202124]">
          Model
        </h1>
        <p className="mt-1 text-[14px] text-[#5F6368]">
          Active generative architecture and runtime hardware detected by the backend.
        </p>
      </div>

      <div className="divide-y divide-[#E8EAED] rounded-3xl border border-[#E8EAED] bg-white px-6 py-2 shadow-[0_2px_16px_rgba(32,33,36,0.03)]">
        {rows.map((row) => (
          <div
            key={row.label}
            className="flex flex-col gap-1 py-4 sm:flex-row sm:items-center sm:justify-between sm:gap-6"
          >
            <span className="text-[13.5px] text-[#5F6368]">{row.label}</span>
            <span className="text-[14px] font-medium text-[#202124] sm:text-right">
              {row.value}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
};
