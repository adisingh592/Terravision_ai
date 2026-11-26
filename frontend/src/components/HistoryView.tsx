import React from "react";
import { Download, ExternalLink, Trash2, Clock, SquarePen } from "lucide-react";
import type { HistoryItem, OutputFormat } from "../types";

interface HistoryViewProps {
  items: HistoryItem[];
  loading: boolean;
  outputFormat: OutputFormat;
  onOpen: (item: HistoryItem) => void;
  onDelete: (id: number) => void;
  onNewGeneration: () => void;
}

export const HistoryView: React.FC<HistoryViewProps> = ({
  items,
  loading,
  outputFormat,
  onOpen,
  onDelete,
  onNewGeneration,
}) => {
  return (
    <div className="mx-auto w-full max-w-[780px] px-4 py-10 animate-fade-in">
      <div className="mb-8 flex items-start justify-between gap-4">
        <div>
          <h1 className="text-[24px] font-medium tracking-tight text-[#202124]">
            History
          </h1>
          <p className="mt-1 text-[14px] text-[#5F6368]">
            Previous schematic-to-satellite generation sessions.
          </p>
        </div>
        <button
          type="button"
          onClick={onNewGeneration}
          className="flex shrink-0 items-center gap-2 rounded-full bg-[#4285F4] px-4 py-2 text-[13.5px] font-medium text-white shadow-sm transition-colors hover:bg-[#1967D2]"
        >
          <SquarePen className="h-4 w-4" />
          <span>New Generation</span>
        </button>
      </div>

      {loading ? (
        <div className="py-16 text-center text-[14px] text-[#5F6368]">
          Loading generation history...
        </div>
      ) : items.length === 0 ? (
        <div className="rounded-3xl border border-[#E8EAED] bg-[#F8F9FA]/60 py-16 text-center">
          <Clock className="mx-auto mb-3 h-6 w-6 text-[#5F6368]/70" />
          <p className="text-[15px] font-medium text-[#202124]">
            No generations yet
          </p>
          <p className="mt-1 text-[13.5px] text-[#5F6368]">
            Upload a schematic map to get started.
          </p>
          <button
            type="button"
            onClick={onNewGeneration}
            className="mt-5 inline-flex items-center gap-2 rounded-full bg-[#4285F4] px-5 py-2 text-[13.5px] font-medium text-white shadow-sm transition-colors hover:bg-[#1967D2]"
          >
            <SquarePen className="h-4 w-4" />
            New Generation
          </button>
        </div>
      ) : (
        <div className="space-y-2.5">
          {items.map((item) => (
            <div
              key={item.id}
              className="group flex items-center justify-between gap-4 rounded-2xl border border-[#E8EAED] bg-white p-3 transition-all duration-150 hover:border-[#D2E3FC] hover:bg-[#F8FAFF] hover:shadow-[0_2px_10px_rgba(32,33,36,0.04)]"
            >
              <div className="flex min-w-0 items-center gap-3.5">
                {item.files_exist ? (
                  <img
                    src={item.generated_url}
                    alt={item.original_filename}
                    className="h-14 w-14 shrink-0 rounded-xl border border-[#E8EAED] object-cover bg-[#F8F9FA]"
                  />
                ) : (
                  <div className="flex h-14 w-14 shrink-0 items-center justify-center rounded-xl border border-[#E8EAED] bg-[#F8F9FA] text-[11px] text-[#5F6368]">
                    Missing
                  </div>
                )}

                <div className="min-w-0">
                  <div className="truncate text-[14px] font-medium text-[#202124]">
                    {item.original_filename}
                  </div>
                  <div className="mt-0.5 text-[12px] text-[#5F6368]">
                    {item.timestamp} &middot; {item.duration_sec.toFixed(2)}s
                  </div>
                </div>
              </div>

              <div className="flex shrink-0 items-center gap-1.5 opacity-90 transition-opacity group-hover:opacity-100">
                {item.files_exist && (
                  <>
                    <button
                      type="button"
                      onClick={() => onOpen(item)}
                      className="inline-flex items-center gap-1.5 rounded-full border border-[#E8EAED] bg-white px-3.5 py-1.5 text-[12.5px] font-medium text-[#202124] transition-colors hover:border-[#AECBFA] hover:bg-[#E7F1FF] hover:text-[#1967D2]"
                    >
                      <ExternalLink className="h-3.5 w-3.5" />
                      <span>Open</span>
                    </button>

                    <a
                      href={`${item.download_url}?format=${outputFormat.toLowerCase()}`}
                      download
                      className="inline-flex items-center gap-1.5 rounded-full border border-[#E8EAED] bg-white px-3.5 py-1.5 text-[12.5px] font-medium text-[#202124] transition-colors hover:border-[#AECBFA] hover:bg-[#E7F1FF] hover:text-[#1967D2]"
                    >
                      <Download className="h-3.5 w-3.5" />
                      <span>Download</span>
                    </a>
                  </>
                )}

                <button
                  type="button"
                  onClick={() => onDelete(item.id)}
                  aria-label={`Delete ${item.original_filename}`}
                  title="Remove from history"
                  className="flex h-8 w-8 items-center justify-center rounded-full text-[#5F6368] transition-colors hover:bg-[#FCE8E6] hover:text-[#C5221F]"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
