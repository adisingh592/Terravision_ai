import React, { useRef, useState, useCallback } from "react";
import { MoveHorizontal } from "lucide-react";

interface ComparisonSliderProps {
  originalUrl: string;
  generatedUrl: string;
  originalAlt?: string;
}

export const ComparisonSlider: React.FC<ComparisonSliderProps> = ({
  originalUrl,
  generatedUrl,
  originalAlt = "Original schematic map",
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [position, setPosition] = useState<number>(50);
  const [dragging, setDragging] = useState<boolean>(false);

  const updateFromClientX = useCallback((clientX: number) => {
    const el = containerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setPosition(Math.max(0, Math.min(100, pct)));
  }, []);

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    setDragging(true);
    updateFromClientX(e.clientX);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragging) return;
    updateFromClientX(e.clientX);
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (dragging) {
      e.currentTarget.releasePointerCapture(e.pointerId);
      setDragging(false);
    }
  };

  return (
    <div className="flex flex-col items-center gap-3 w-full">
      <div
        ref={containerRef}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        role="slider"
        aria-label="Before and after schematic comparison slider"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(position)}
        tabIndex={0}
        onKeyDown={(e) => {
          if (e.key === "ArrowLeft") setPosition((p) => Math.max(0, p - 4));
          if (e.key === "ArrowRight") setPosition((p) => Math.min(100, p + 4));
        }}
        className="relative aspect-square w-full max-w-[460px] cursor-ew-resize touch-none select-none overflow-hidden rounded-2xl border border-[#E8EAED] bg-[#F8F9FA] shadow-[0_8px_30px_rgba(32,33,36,0.08)]"
      >
        {/* Base Layer: Generated Satellite Image */}
        <img
          src={generatedUrl}
          alt="AI-generated satellite-style output"
          draggable={false}
          className="absolute inset-0 h-full w-full object-cover"
        />

        {/* Top Clipped Layer: Original Schematic Map */}
        <div
          className="absolute inset-0 overflow-hidden"
          style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}
        >
          <img
            src={originalUrl}
            alt={originalAlt}
            draggable={false}
            className="h-full w-full object-cover"
          />
        </div>

        {/* Vertical Divider Line + Handle */}
        <div
          className="pointer-events-none absolute top-0 bottom-0 w-[2px] -translate-x-1/2 bg-white shadow-[0_0_8px_rgba(0,0,0,0.35)]"
          style={{ left: `${position}%` }}
        >
          <div className="absolute top-1/2 left-1/2 flex h-9 w-9 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border-2 border-white bg-[#4285F4] text-white shadow-md">
            <MoveHorizontal className="h-4 w-4" />
          </div>
        </div>

        {/* Floating Labels */}
        <span className="pointer-events-none absolute top-3 left-3 rounded-full bg-[#202124]/75 px-2.5 py-1 text-[11px] font-medium text-white backdrop-blur-xs">
          Original Schematic
        </span>
        <span className="pointer-events-none absolute top-3 right-3 rounded-full bg-[#4285F4]/90 px-2.5 py-1 text-[11px] font-medium text-white backdrop-blur-xs">
          Generated Image
        </span>
      </div>

      <p className="text-[12px] text-[#5F6368]">
        Drag the divider horizontally to compare input layout and generated imagery.
      </p>
    </div>
  );
};
