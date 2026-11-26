import React from "react";
import {
  SquarePen,
  History,
  Cpu,
  Settings,
  PanelLeftClose,
  PanelLeftOpen,
  X,
} from "lucide-react";
import { LogoMark } from "./LogoMark";
import type { ModelInfo, NavSection } from "../types";

interface SidebarProps {
  activeSection: NavSection;
  onSelectSection: (section: NavSection) => void;
  onNewGeneration: () => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
  onOpenSettings: () => void;
  modelInfo: ModelInfo | null;
}

export const Sidebar: React.FC<SidebarProps> = ({
  activeSection,
  onSelectSection,
  onNewGeneration,
  collapsed,
  onToggleCollapse,
  mobileOpen,
  onCloseMobile,
  onOpenSettings,
  modelInfo,
}) => {
  const handleNav = (section: NavSection) => {
    if (section === "new") {
      onNewGeneration();
      onSelectSection("new");  // ← fix: always switch view to "new"
    } else {
      onSelectSection(section);
    }
    onCloseMobile();
  };

  const sidebarContent = (isMobileDrawer: boolean) => {
    const isExpanded = isMobileDrawer || !collapsed;

    return (
      <div className="flex h-full flex-col justify-between bg-[#F8F9FA] text-[#202124] select-none">
        {/* Top bar */}
        <div>
          <div
            className={`flex items-center px-3 pt-4 pb-3 ${
              isExpanded ? "justify-between" : "justify-center"
            }`}
          >
            {isExpanded && (
              <div className="flex items-center gap-2.5 pl-1.5">
                <LogoMark size={26} />
                <span className="text-[15px] font-medium tracking-tight text-[#202124]">
                  TerraVision AI
                </span>
              </div>
            )}

            {isMobileDrawer ? (
              <button
                type="button"
                onClick={onCloseMobile}
                aria-label="Close navigation menu"
                className="flex h-9 w-9 items-center justify-center rounded-full text-[#5F6368] transition-colors hover:bg-[#E8EAED] hover:text-[#202124]"
              >
                <X className="h-5 w-5" />
              </button>
            ) : (
              <button
                type="button"
                onClick={onToggleCollapse}
                aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
                title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
                className="flex h-9 w-9 items-center justify-center rounded-full text-[#5F6368] transition-colors hover:bg-[#E8EAED] hover:text-[#202124]"
              >
                {collapsed ? (
                  <PanelLeftOpen className="h-[18px] w-[18px]" />
                ) : (
                  <PanelLeftClose className="h-[18px] w-[18px]" />
                )}
              </button>
            )}
          </div>

          {/* Primary Action: New Generation (Gemini New Chat style) */}
          <div className="px-3 pt-2 pb-4">
            <button
              type="button"
              onClick={() => handleNav("new")}
              title="New Generation"
              className={`flex w-full items-center gap-3 rounded-full py-2.5 text-[14px] font-medium transition-all duration-200 ${
                isExpanded ? "px-4" : "justify-center px-0"
              } ${
                activeSection === "new"
                  ? "bg-[#E7F1FF] text-[#1967D2] shadow-[0_1px_2px_rgba(66,133,244,0.12)]"
                  : "bg-[#EFF1F3] text-[#202124] hover:bg-[#E4E7EB]"
              }`}
            >
              <SquarePen className="h-[18px] w-[18px] shrink-0" />
              {isExpanded && <span>New Generation</span>}
            </button>
          </div>

          {/* Navigation items */}
          <nav className="space-y-1 px-3" aria-label="Primary navigation">
            <button
              type="button"
              onClick={() => handleNav("history")}
              title="History"
              className={`flex w-full items-center gap-3 rounded-full py-2.5 text-[14px] transition-colors duration-150 ${
                isExpanded ? "px-4" : "justify-center px-0"
              } ${
                activeSection === "history"
                  ? "bg-[#E7F1FF] font-medium text-[#1967D2]"
                  : "text-[#5F6368] hover:bg-[#ECEEF1] hover:text-[#202124]"
              }`}
            >
              <History className="h-[18px] w-[18px] shrink-0" />
              {isExpanded && <span>History</span>}
            </button>

            <button
              type="button"
              onClick={() => handleNav("model")}
              title="Model"
              className={`flex w-full items-center gap-3 rounded-full py-2.5 text-[14px] transition-colors duration-150 ${
                isExpanded ? "px-4" : "justify-center px-0"
              } ${
                activeSection === "model"
                  ? "bg-[#E7F1FF] font-medium text-[#1967D2]"
                  : "text-[#5F6368] hover:bg-[#ECEEF1] hover:text-[#202124]"
              }`}
            >
              <Cpu className="h-[18px] w-[18px] shrink-0" />
              {isExpanded && <span>Model</span>}
            </button>
          </nav>
        </div>

        {/* Bottom: Settings + Compact Model Status */}
        <div className="px-3 pb-4 pt-2">
          <button
            type="button"
            onClick={() => {
              onOpenSettings();
              onCloseMobile();
            }}
            title="Settings"
            className={`mb-3 flex w-full items-center gap-3 rounded-full py-2.5 text-[14px] text-[#5F6368] transition-colors hover:bg-[#ECEEF1] hover:text-[#202124] ${
              isExpanded ? "px-4" : "justify-center px-0"
            }`}
          >
            <Settings className="h-[18px] w-[18px] shrink-0" />
            {isExpanded && <span>Settings</span>}
          </button>

          <div
            className={`border-t border-[#E8EAED] pt-3 ${
              isExpanded ? "px-3" : "flex justify-center px-0"
            }`}
          >
            {isExpanded ? (
              <div className="space-y-0.5 text-[12px] text-[#5F6368]">
                <div className="flex items-center gap-2 font-medium text-[#202124]">
                  <span
                    className={`inline-block h-2 w-2 rounded-full ${
                      modelInfo?.status === "ready" ? "bg-[#4285F4]" : "bg-[#D93025]"
                    }`}
                  />
                  <span>
                    {modelInfo?.status === "ready" ? "Pix2Pix Ready" : "Model Unavailable"}
                  </span>
                </div>
                <div className="pl-4 text-[11.5px] text-[#5F6368]">
                  {modelInfo
                    ? `${modelInfo.cuda_active ? "GPU" : "Device"}: ${modelInfo.gpu_short}`
                    : "Connecting..."}
                </div>
              </div>
            ) : (
              <span
                title={
                  modelInfo?.status === "ready"
                    ? `Pix2Pix Ready (${modelInfo.gpu_short})`
                    : "Model Unavailable"
                }
                className={`inline-block h-2.5 w-2.5 rounded-full ${
                  modelInfo?.status === "ready" ? "bg-[#4285F4]" : "bg-[#D93025]"
                }`}
              />
            )}
          </div>
        </div>
      </div>
    );
  };

  return (
    <>
      {/* Desktop / Tablet Collapsible Fixed Sidebar */}
      <aside
        className={`hidden md:block shrink-0 h-screen border-r border-[#E8EAED] bg-[#F8F9FA] transition-[width] duration-300 ease-in-out ${
          collapsed ? "w-[72px]" : "w-[308px]"
        }`}
      >
        {sidebarContent(false)}
      </aside>

      {/* Mobile Slide-Over Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex md:hidden">
          <div
            className="fixed inset-0 bg-[#202124]/25 backdrop-blur-[1px] transition-opacity"
            onClick={onCloseMobile}
          />
          <aside className="relative z-10 h-full w-[290px] max-w-[85vw] border-r border-[#E8EAED] bg-[#F8F9FA] shadow-xl">
            {sidebarContent(true)}
          </aside>
        </div>
      )}
    </>
  );
};
