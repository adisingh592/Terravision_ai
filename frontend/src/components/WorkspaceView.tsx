import React, { useEffect, useRef, useState } from "react";
import {
  Download,
  Columns2,
  Maximize2,
  RotateCcw,
  Plus,
  RefreshCw,
  Trash2,
  X,
  ArrowLeft,
} from "lucide-react";
import { UploadZone } from "./UploadZone";
import { ComparisonSlider } from "./ComparisonSlider";
import type { GenerationResult, OutputFormat, SampleItem } from "../types";

export type WorkspacePhase = "empty" | "uploaded" | "generating" | "result";

interface WorkspaceViewProps {
  phase: WorkspacePhase;
  selectedFile: File | null;
  previewUrl: string | null;
  imageDimensions: { width: number; height: number } | null;
  result: GenerationResult | null;
  errorMessage: string | null;
  maxFileSizeMb: number;
  outputFormat: OutputFormat;
  samples: SampleItem[];
  onFileSelected: (file: File) => void;
  onSelectSample: (sample: SampleItem) => void;
  onRemoveFile: () => void;
  onGenerate: () => void;
  onRegenerate: () => void;
  onNewGeneration: () => void;
  onError: (msg: string) => void;
}

const PROCESSING_STAGES = [
  "Preparing image",
  "Processing schematic",
  "Running Pix2Pix",
  "Preparing output",
];

export const WorkspaceView: React.FC<WorkspaceViewProps> = ({
  phase,
  selectedFile,
  previewUrl,
  imageDimensions,
  result,
  errorMessage,
  maxFileSizeMb,
  outputFormat,
  samples,
  onFileSelected,
  onSelectSample,
  onRemoveFile,
  onGenerate,
  onRegenerate,
  onNewGeneration,
  onError,
}) => {
  const replaceInputRef = useRef<HTMLInputElement | null>(null);
  const [stageIndex, setStageIndex] = useState(0);
  const [compareMode, setCompareMode] = useState(false);
  const [fullscreenOpen, setFullscreenOpen] = useState(false);

  // Cycle through realistic processing stages during active inference
  useEffect(() => {
    if (phase !== "generating") {
      setStageIndex(0);
      return;
    }
    const timer = window.setInterval(() => {
      setStageIndex((prev) => (prev < PROCESSING_STAGES.length - 1 ? prev + 1 : prev));
    }, 550);
    return () => window.clearInterval(timer);
  }, [phase]);

  // Reset compare view whenever a new result arrives
  useEffect(() => {
    setCompareMode(false);
    setFullscreenOpen(false);
  }, [result?.record_id]);

  const handleReplaceInput = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) onFileSelected(file);
    e.target.value = "";
  };

  return (
    <div
      className={`flex flex-1 flex-col items-center justify-center px-4 py-8 sm:px-8 ${
        phase === "empty" ? "gemini-ambient-bg" : "gemini-workspace-clean"
      }`}
    >
      {/* Hidden input for Replace Image action */}
      <input
        ref={replaceInputRef}
        type="file"
        accept=".png,.jpg,.jpeg,.webp,image/png,image/jpeg,image/webp"
        className="hidden"
        onChange={handleReplaceInput}
      />

      {/* Friendly Inline Error Banner */}
      {errorMessage && (
        <div className="mb-6 flex w-full max-w-[580px] items-start justify-between gap-3 rounded-2xl border border-[#F6AEA9] bg-[#FCE8E6] px-4 py-3 text-[13.5px] text-[#B31412] animate-fade-in">
          <span>{errorMessage}</span>
          <button
            type="button"
            onClick={() => onError("")}
            aria-label="Dismiss error"
            className="shrink-0 rounded-full p-0.5 hover:bg-[#F6AEA9]/40"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      )}

      {/* 1. EMPTY STATE — Gemini Welcome & Floating Upload Box */}
      {phase === "empty" && (
        <div className="flex w-full flex-col items-center justify-center animate-fade-in">
          <div className="mb-8 text-center">
            <h1 className="text-[32px] sm:text-[38px] font-normal tracking-tight text-[#202124]">
              TerraVision AI
            </h1>
            <p className="mt-2 text-[15px] sm:text-[16px] text-[#5F6368]">
              From schematic maps to satellite-style visuals
            </p>
          </div>

          <UploadZone
            onFileSelected={onFileSelected}
            onError={onError}
            maxFileSizeMb={maxFileSizeMb}
            samples={samples}
            onSelectSample={onSelectSample}
          />
        </div>
      )}

      {/* 2. UPLOADED STATE — Focused Schematic Preview & Single Generate CTA */}
      {phase === "uploaded" && selectedFile && previewUrl && (
        <div className="flex w-full max-w-[540px] flex-col items-center animate-fade-in">
          <div className="overflow-hidden rounded-2xl border border-[#E8EAED] bg-white p-2 shadow-[0_6px_28px_rgba(32,33,36,0.06)]">
            <img
              src={previewUrl}
              alt={selectedFile.name}
              className="max-h-[360px] w-auto rounded-xl object-contain"
            />
          </div>

          <div className="mt-4 flex flex-wrap items-center justify-center gap-x-3 gap-y-1 text-[13px] text-[#5F6368]">
            <span className="font-medium text-[#202124]">{selectedFile.name}</span>
            {imageDimensions && (
              <span>
                {imageDimensions.width} &times; {imageDimensions.height} px
              </span>
            )}
          </div>

          <div className="mt-3 flex items-center gap-2">
            <button
              type="button"
              onClick={() => replaceInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 rounded-full border border-[#E8EAED] bg-white px-4 py-1.5 text-[13px] text-[#5F6368] transition-colors hover:bg-[#F8F9FA] hover:text-[#202124]"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              <span>Replace</span>
            </button>
            <button
              type="button"
              onClick={onRemoveFile}
              className="inline-flex items-center gap-1.5 rounded-full border border-[#E8EAED] bg-white px-4 py-1.5 text-[13px] text-[#5F6368] transition-colors hover:border-[#F6AEA9] hover:bg-[#FCE8E6]/60 hover:text-[#C5221F]"
            >
              <Trash2 className="h-3.5 w-3.5" />
              <span>Remove</span>
            </button>
          </div>

          <div className="mt-7">
            <button
              type="button"
              onClick={onGenerate}
              className="rounded-full bg-[#4285F4] px-8 py-3 text-[14.5px] font-medium text-white shadow-[0_2px_10px_rgba(66,133,244,0.28)] transition-all duration-150 hover:bg-[#3367D6] hover:shadow-[0_4px_16px_rgba(66,133,244,0.34)] active:scale-[0.99]"
            >
              Generate Satellite Image
            </button>
          </div>
        </div>
      )}

      {/* 3. GENERATING STATE — Indeterminate Calm Processing Experience */}
      {phase === "generating" && (
        <div className="flex flex-col items-center justify-center py-14 text-center animate-fade-in">
          <div className="relative mb-6 flex h-20 w-20 items-center justify-center">
            <div className="absolute inset-0 rounded-full bg-[#DCECFF] animate-soft-pulse" />
            <div className="relative flex h-12 w-12 items-center justify-center rounded-full bg-white shadow-sm border border-[#E8EAED]">
              <div className="flex items-center gap-1">
                <span className="h-1.5 w-1.5 rounded-full bg-[#4285F4] animate-dot-1" />
                <span className="h-1.5 w-1.5 rounded-full bg-[#4285F4] animate-dot-2" />
                <span className="h-1.5 w-1.5 rounded-full bg-[#4285F4] animate-dot-3" />
              </div>
            </div>
          </div>

          <h2 className="text-[21px] font-normal text-[#202124]">
            Transforming your schematic
          </h2>
          <p className="mt-2 text-[14px] text-[#5F6368]">
            {PROCESSING_STAGES[stageIndex]}...
          </p>
        </div>
      )}

      {/* 4. RESULT STATE — Quiet Image-First Results & Toolbar */}
      {phase === "result" && result && (
        <div className="flex w-full max-w-[680px] flex-col items-center animate-fade-in">
          {compareMode ? (
            <div className="w-full flex flex-col items-center">
              <div className="mb-3 flex w-full max-w-[460px] items-center justify-between">
                <button
                  type="button"
                  onClick={() => setCompareMode(false)}
                  className="inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-[13px] text-[#5F6368] hover:bg-[#F1F3F4] hover:text-[#202124]"
                >
                  <ArrowLeft className="h-3.5 w-3.5" />
                  <span>Back to result</span>
                </button>
                <span className="text-[12.5px] text-[#5F6368]">{result.original_filename}</span>
              </div>
              <ComparisonSlider
                originalUrl={result.original_url}
                generatedUrl={result.generated_url}
                originalAlt={result.original_filename}
              />
            </div>
          ) : (
            <div className="flex flex-col items-center">
              <div className="overflow-hidden rounded-2xl border border-[#E8EAED] bg-white p-2 shadow-[0_8px_32px_rgba(32,33,36,0.08)]">
                <img
                  src={result.generated_url}
                  alt={`AI-generated satellite-style output for ${result.original_filename}`}
                  className="h-[320px] w-[320px] sm:h-[420px] sm:w-[420px] rounded-xl object-contain"
                />
              </div>
              <p className="mt-3 text-[12.5px] text-[#5F6368]">
                {result.original_filename} &middot; {result.output_width}&times;{result.output_height}
              </p>
            </div>
          )}

          {/* Quiet Minimal Action Toolbar */}
          <div className="mt-6 flex flex-wrap items-center justify-center gap-2 rounded-full border border-[#E8EAED] bg-white px-3 py-2 shadow-[0_2px_12px_rgba(32,33,36,0.05)]">
            <a
              href={`${result.download_url}?format=${outputFormat.toLowerCase()}`}
              download
              className="inline-flex items-center gap-1.5 rounded-full bg-[#4285F4] px-4 py-1.5 text-[13px] font-medium text-white transition-colors hover:bg-[#3367D6]"
            >
              <Download className="h-3.5 w-3.5" />
              <span>Download</span>
            </a>

            <button
              type="button"
              onClick={() => setCompareMode((v) => !v)}
              className={`inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-[13px] font-medium transition-colors ${
                compareMode
                  ? "bg-[#E7F1FF] text-[#1967D2]"
                  : "text-[#5F6368] hover:bg-[#F1F3F4] hover:text-[#202124]"
              }`}
            >
              <Columns2 className="h-3.5 w-3.5" />
              <span>Compare</span>
            </button>

            <button
              type="button"
              onClick={() => setFullscreenOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-[13px] font-medium text-[#5F6368] transition-colors hover:bg-[#F1F3F4] hover:text-[#202124]"
            >
              <Maximize2 className="h-3.5 w-3.5" />
              <span>Fullscreen</span>
            </button>

            {selectedFile && (
              <button
                type="button"
                onClick={onRegenerate}
                className="inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-[13px] font-medium text-[#5F6368] transition-colors hover:bg-[#F1F3F4] hover:text-[#202124]"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                <span>Regenerate</span>
              </button>
            )}

            <button
              type="button"
              onClick={onNewGeneration}
              className="inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-[13px] font-medium text-[#5F6368] transition-colors hover:bg-[#F1F3F4] hover:text-[#202124]"
            >
              <Plus className="h-3.5 w-3.5" />
              <span>New Generation</span>
            </button>
          </div>
        </div>
      )}

      {/* Fullscreen Lightbox Modal */}
      {fullscreenOpen && result && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-[#202124]/85 p-6 backdrop-blur-xs"
          onClick={() => setFullscreenOpen(false)}
        >
          <button
            type="button"
            onClick={() => setFullscreenOpen(false)}
            aria-label="Close fullscreen preview"
            className="absolute top-5 right-5 flex h-10 w-10 items-center justify-center rounded-full bg-white/15 text-white hover:bg-white/25"
          >
            <X className="h-5 w-5" />
          </button>

          <div
            className="flex flex-col items-center gap-4"
            onClick={(e) => e.stopPropagation()}
          >
            <img
              src={result.generated_url}
              alt={result.original_filename}
              className="max-h-[82vh] max-w-[90vw] rounded-2xl bg-white shadow-2xl object-contain"
            />
            <div className="flex items-center gap-3 text-[13px] text-white/90">
              <span>{result.original_filename}</span>
              <a
                href={`${result.download_url}?format=${outputFormat.toLowerCase()}`}
                download
                className="inline-flex items-center gap-1.5 rounded-full bg-[#4285F4] px-4 py-1.5 text-[13px] font-medium text-white hover:bg-[#3367D6]"
              >
                <Download className="h-3.5 w-3.5" />
                <span>Download {outputFormat}</span>
              </a>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
