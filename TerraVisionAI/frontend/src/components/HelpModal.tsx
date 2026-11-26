import React from "react";
import { X } from "lucide-react";

interface HelpModalProps {
  open: boolean;
  onClose: () => void;
}

export const HelpModal: React.FC<HelpModalProps> = ({ open, onClose }) => {
  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-[#202124]/25 p-4 backdrop-blur-[2px]"
      onClick={onClose}
    >
      <div
        className="w-full max-w-[440px] rounded-3xl border border-[#E8EAED] bg-white p-6 shadow-[0_12px_40px_rgba(32,33,36,0.14)] animate-fade-in"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-[#E8EAED] pb-4">
          <h2 className="text-[18px] font-medium text-[#202124]">
            Using TerraVision AI
          </h2>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close help"
            className="flex h-8 w-8 items-center justify-center rounded-full text-[#5F6368] hover:bg-[#F1F3F4] hover:text-[#202124]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <ol className="mt-4 space-y-3 text-[13.5px] text-[#5F6368]">
          <li>
            <span className="font-medium text-[#202124]">1. Upload a schematic:</span>{" "}
            Drop or browse a PNG, JPG, JPEG, or WebP land-use map.
          </li>
          <li>
            <span className="font-medium text-[#202124]">2. Generate:</span> Click{" "}
            <span className="font-medium text-[#202124]">Generate Satellite Image</span> to
            run the trained Pix2Pix Generator.
          </li>
          <li>
            <span className="font-medium text-[#202124]">3. Compare &amp; Download:</span>{" "}
            Use the draggable before/after divider slider, inspect fullscreen, or download
            in PNG or JPEG format.
          </li>
          <li>
            <span className="font-medium text-[#202124]">4. History:</span> Revisit and
            re-open any past generation in the History view.
          </li>
        </ol>
      </div>
    </div>
  );
};
