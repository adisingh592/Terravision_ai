import React, { useRef, useState } from "react";
import { Upload, Image as ImageIcon } from "lucide-react";
import type { SampleItem } from "../types";

interface UploadZoneProps {
  onFileSelected: (file: File) => void;
  onError: (message: string) => void;
  maxFileSizeMb: number;
  samples: SampleItem[];
  onSelectSample: (sample: SampleItem) => void;
}

const ACCEPTED_MIME_OR_EXT = /\.(png|jpe?g|webp)$/i;

export const UploadZone: React.FC<UploadZoneProps> = ({
  onFileSelected,
  onError,
  maxFileSizeMb,
  samples,
  onSelectSample,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const validateAndEmit = (file: File | undefined | null) => {
    if (!file) return;
    if (file.size === 0) {
      onError(`"${file.name}" is empty (0 bytes).`);
      return;
    }
    if (!ACCEPTED_MIME_OR_EXT.test(file.name)) {
      onError(`Unsupported format for "${file.name}". Please upload PNG, JPG, JPEG, or WebP.`);
      return;
    }
    const maxBytes = maxFileSizeMb * 1024 * 1024;
    if (file.size > maxBytes) {
      onError(`"${file.name}" exceeds the ${maxFileSizeMb} MB file size limit.`);
      return;
    }
    onFileSelected(file);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    const dropped = e.dataTransfer.files?.[0];
    validateAndEmit(dropped);
  };

  return (
    <div className="w-full max-w-[600px] animate-fade-in">
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={(e) => {
          e.preventDefault();
          setIsDragging(false);
        }}
        onDrop={handleDrop}
        onClick={() => inputRef.current?.click()}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            inputRef.current?.click();
          }
        }}
        className={`group cursor-pointer rounded-[28px] border bg-white/90 px-8 py-9 text-center backdrop-blur-sm transition-all duration-200 ${
          isDragging
            ? "border-[#4285F4] ring-4 ring-[#DCECFF] shadow-[0_8px_32px_rgba(66,133,244,0.12)]"
            : "border-[#E8EAED] shadow-[0_4px_24px_rgba(32,33,36,0.06)] hover:border-[#AECBFA] hover:ring-4 hover:ring-[#E7F1FF]/70 hover:shadow-[0_6px_28px_rgba(66,133,244,0.10)]"
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".png,.jpg,.jpeg,.webp,image/png,image/jpeg,image/webp"
          className="hidden"
          onChange={(e) => {
            validateAndEmit(e.target.files?.[0]);
            e.target.value = "";
          }}
        />

        <div className="mx-auto mb-4 flex h-12 w-12 items-center justify-center rounded-2xl bg-[#E7F1FF] text-[#4285F4] transition-transform duration-200 group-hover:scale-105">
          <Upload className="h-5 w-5" />
        </div>

        <h2 className="text-[17px] font-medium text-[#202124]">
          Upload your schematic map
        </h2>
        <p className="mt-1.5 text-[14px] text-[#5F6368]">
          Drop your image here or browse files.
        </p>

        <div className="mt-5">
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              inputRef.current?.click();
            }}
            className="inline-flex items-center gap-2 rounded-full bg-[#4285F4] px-6 py-2.5 text-[14px] font-medium text-white shadow-[0_1px_3px_rgba(66,133,244,0.3)] transition-all duration-150 hover:bg-[#3367D6] hover:shadow-[0_2px_8px_rgba(66,133,244,0.35)] active:scale-[0.99]"
          >
            <ImageIcon className="h-4 w-4" />
            <span>Upload Map</span>
          </button>
        </div>

        <p className="mt-4 text-[12px] text-[#5F6368]/85">
          PNG, JPG, JPEG, WebP &middot; Up to {maxFileSizeMb} MB
        </p>
      </div>

      {/* Subtle optional test map chips for immediate exploration */}
      {samples.length > 0 && (
        <div className="mt-5 flex flex-wrap items-center justify-center gap-2 text-[12px] text-[#5F6368]">
          <span>Or try a test map:</span>
          {samples.slice(0, 4).map((sample) => (
            <button
              key={sample.filename}
              type="button"
              onClick={() => onSelectSample(sample)}
              className="rounded-full border border-[#E8EAED] bg-white/80 px-3 py-1 text-[12px] text-[#5F6368] transition-colors hover:border-[#AECBFA] hover:bg-[#E7F1FF]/50 hover:text-[#1967D2]"
            >
              {sample.filename}
            </button>
          ))}
        </div>
      )}
    </div>
  );
};
