import React, { useEffect, useState, useCallback } from "react";
import { HelpCircle, Settings, Menu } from "lucide-react";
import {
  clearHistoryRecords,
  deleteHistoryRecord,
  fetchHistory,
  fetchModelInfo,
  fetchSampleAsFile,
  fetchSampleMaps,
  generateSatelliteImage,
} from "./api";
import { Sidebar } from "./components/Sidebar";
import { WorkspaceView, type WorkspacePhase } from "./components/WorkspaceView";
import { HistoryView } from "./components/HistoryView";
import { ModelView } from "./components/ModelView";
import { SettingsModal } from "./components/SettingsModal";
import { HelpModal } from "./components/HelpModal";
import type {
  AppSettings,
  GenerationResult,
  HistoryItem,
  ModelInfo,
  NavSection,
  SampleItem,
} from "./types";

export const App: React.FC = () => {
  const [activeSection, setActiveSection] = useState<NavSection>("new");
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [helpOpen, setHelpOpen] = useState(false);

  const [settings, setSettings] = useState<AppSettings>({
    device: "Auto",
    outputFormat: "PNG",
  });

  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [samples, setSamples] = useState<SampleItem[]>([]);
  const [historyItems, setHistoryItems] = useState<HistoryItem[]>([]);
  const [historyLoading, setHistoryLoading] = useState(false);

  // Workspace states
  const [phase, setPhase] = useState<WorkspacePhase>("empty");
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [imageDimensions, setImageDimensions] = useState<{
    width: number;
    height: number;
  } | null>(null);
  const [result, setResult] = useState<GenerationResult | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const loadModelStatus = useCallback(async (device = settings.device) => {
    try {
      const info = await fetchModelInfo(device);
      setModelInfo(info);
    } catch (err) {
      setModelInfo({
        status: "error",
        model: "Pix2Pix",
        architecture: "U-Net Generator + 70x70 PatchGAN Discriminator",
        task: "Schematic-to-Satellite-Style Image Translation",
        resolution: "256 x 256",
        checkpoint_name: "Unavailable",
        checkpoint_path: "",
        epoch: "-",
        val_loss_l1: null,
        device_label: "Backend unreachable",
        gpu_short: "Offline",
        cuda_available: false,
        cuda_active: false,
        max_file_size_mb: 25,
        allowed_formats: ["PNG", "JPG", "JPEG", "WEBP"],
        history_count: 0,
        detail: err instanceof Error ? err.message : "Failed to reach backend",
      });
    }
  }, [settings.device]);

  const loadHistory = useCallback(async () => {
    setHistoryLoading(true);
    try {
      const items = await fetchHistory();
      setHistoryItems(items);
    } catch {
      // Keep UI quiet unless user opens history
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  useEffect(() => {
    loadModelStatus(settings.device);
  }, [settings.device, loadModelStatus]);

  useEffect(() => {
    loadHistory();
    fetchSampleMaps()
      .then(setSamples)
      .catch(() => setSamples([]));
  }, [loadHistory]);

  // Revoke object URL when preview changes
  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const handleFileSelected = (file: File) => {
    setErrorMessage(null);
    const url = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      setImageDimensions({ width: img.naturalWidth, height: img.naturalHeight });
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      setErrorMessage(`"${file.name}" could not be read as a valid image.`);
      return;
    };
    img.src = url;

    setSelectedFile(file);
    setPreviewUrl(url);
    setResult(null);
    setPhase("uploaded");
    setActiveSection("new");
  };

  const handleSelectSample = async (sample: SampleItem) => {
    try {
      const file = await fetchSampleAsFile(sample);
      handleFileSelected(file);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Failed to load sample map.");
    }
  };

  const handleRemoveFile = () => {
    setSelectedFile(null);
    setPreviewUrl(null);
    setImageDimensions(null);
    setResult(null);
    setErrorMessage(null);
    setPhase("empty");
  };

  const handleGenerate = async () => {
    if (!selectedFile) return;
    setErrorMessage(null);
    setPhase("generating");
    try {
      const generated = await generateSatelliteImage(
        selectedFile,
        settings.device,
        settings.outputFormat
      );
      setResult(generated);
      setPhase("result");
      loadHistory();
      loadModelStatus(settings.device);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Image generation failed.");
      setPhase("uploaded");
    }
  };

  const handleOpenHistoryItem = (item: HistoryItem) => {
    setErrorMessage(null);
    setSelectedFile(null);
    setPreviewUrl(null);
    setImageDimensions({ width: item.input_width, height: item.input_height });
    setResult({
      id: item.id,
      record_id: item.id,
      original_filename: item.original_filename,
      input_width: item.input_width,
      input_height: item.input_height,
      output_width: item.output_width,
      output_height: item.output_height,
      output_format: item.output_format,
      duration_sec: item.duration_sec,
      device_used: item.device_used,
      epoch: modelInfo?.epoch ?? 73,
      checkpoint_name: modelInfo?.checkpoint_name ?? "best_model.pth",
      original_url: item.original_url,
      generated_url: item.generated_url,
      download_url: item.download_url,
    });
    setPhase("result");
    setActiveSection("new");
  };

  const handleDeleteHistoryItem = async (id: number) => {
    try {
      await deleteHistoryRecord(id);
      setHistoryItems((prev) => prev.filter((item) => item.id !== id));
      if (result?.record_id === id) {
        handleRemoveFile();
      }
      loadModelStatus(settings.device);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Failed to delete history entry.");
    }
  };

  const handleClearHistory = async () => {
    await clearHistoryRecords();
    setHistoryItems([]);
    if (result) {
      handleRemoveFile();
    }
    loadModelStatus(settings.device);
  };

  return (
    <div className="flex h-screen w-screen overflow-hidden bg-white text-[#202124]">
      <Sidebar
        activeSection={activeSection}
        onSelectSection={setActiveSection}
        onNewGeneration={handleRemoveFile}
        collapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
        onOpenSettings={() => setSettingsOpen(true)}
        modelInfo={modelInfo}
      />

      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col overflow-y-auto bg-white">
        {/* Top Minimal Utility Bar */}
        <header className="flex items-center justify-between px-4 py-3 sm:px-6">
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              aria-label="Open navigation menu"
              className="flex h-9 w-9 items-center justify-center rounded-full text-[#5F6368] hover:bg-[#F1F3F4] hover:text-[#202124] md:hidden"
            >
              <Menu className="h-5 w-5" />
            </button>
            {activeSection !== "new" && (
              <span className="text-[14px] font-medium text-[#5F6368] md:hidden">
                TerraVision AI
              </span>
            )}
          </div>

          <div className="flex items-center gap-1">
            <button
              type="button"
              onClick={() => setHelpOpen(true)}
              aria-label="Help"
              title="Help"
              className="flex h-9 w-9 items-center justify-center rounded-full text-[#5F6368] transition-colors hover:bg-[#F1F3F4] hover:text-[#202124]"
            >
              <HelpCircle className="h-[18px] w-[18px]" />
            </button>
            <button
              type="button"
              onClick={() => setSettingsOpen(true)}
              aria-label="Settings"
              title="Settings"
              className="flex h-9 w-9 items-center justify-center rounded-full text-[#5F6368] transition-colors hover:bg-[#F1F3F4] hover:text-[#202124]"
            >
              <Settings className="h-[18px] w-[18px]" />
            </button>
          </div>
        </header>

        {/* Active View */}
        <main className="flex flex-1 flex-col">
          {activeSection === "new" && (
            <WorkspaceView
              phase={phase}
              selectedFile={selectedFile}
              previewUrl={previewUrl}
              imageDimensions={imageDimensions}
              result={result}
              errorMessage={errorMessage}
              maxFileSizeMb={modelInfo?.max_file_size_mb ?? 25}
              outputFormat={settings.outputFormat}
              samples={samples}
              onFileSelected={handleFileSelected}
              onSelectSample={handleSelectSample}
              onRemoveFile={handleRemoveFile}
              onGenerate={handleGenerate}
              onRegenerate={handleGenerate}
              onNewGeneration={() => {
                handleRemoveFile();
                setActiveSection("new");
              }}
              onError={(msg) => setErrorMessage(msg || null)}
            />
          )}

          {activeSection === "history" && (
            <HistoryView
              items={historyItems}
              loading={historyLoading}
              outputFormat={settings.outputFormat}
              onOpen={handleOpenHistoryItem}
              onDelete={handleDeleteHistoryItem}
              onNewGeneration={() => {
                handleRemoveFile();
                setActiveSection("new");
              }}
            />
          )}

          {activeSection === "model" && <ModelView modelInfo={modelInfo} />}
        </main>
      </div>

      <SettingsModal
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        settings={settings}
        cudaAvailable={modelInfo?.cuda_available ?? false}
        historyCount={historyItems.length}
        onUpdateSettings={(next) => setSettings(next)}
        onClearHistory={handleClearHistory}
      />

      <HelpModal open={helpOpen} onClose={() => setHelpOpen(false)} />
    </div>
  );
};
