"use client";

import React, { useState } from "react";
import {
  Activity,
  BarChart3,
  BookOpen,
  Camera,
  CheckCircle2,
  FolderKanban,
  Home,
  Layers,
  Menu,
  Moon,
  ScanLine,
  Sun,
  Upload,
  X,
} from "lucide-react";
import { useAnprTheme } from "@/hooks/useAnprTheme";
import type { HealthStatus } from "@/lib/types";

export type NavTab =
  | "home"
  | "detect"
  | "workspace"
  | "batch"
  | "analytics"
  | "about";

interface AppShellProps {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  health: HealthStatus | null;
  children: React.ReactNode;
}

const NAV_ITEMS: Array<{
  id: NavTab;
  label: string;
  subtitle: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  {
    id: "home",
    label: "Home Dashboard",
    subtitle: "Session overview & KPIs",
    icon: Home,
  },
  {
    id: "detect",
    label: "Plate Detection & OCR",
    subtitle: "Upload, localize & validate",
    icon: ScanLine,
  },
  {
    id: "workspace",
    label: "Processing Workspace",
    subtitle: "Compare OpenCV stages",
    icon: Layers,
  },
  {
    id: "batch",
    label: "Batch Processing",
    subtitle: "Multi-image CSV/JSON",
    icon: FolderKanban,
  },
  {
    id: "analytics",
    label: "Analytics & Evaluation",
    subtitle: "Telemetry & benchmarks",
    icon: BarChart3,
  },
  {
    id: "about",
    label: "About Project",
    subtitle: "Methodology & datasets",
    icon: BookOpen,
  },
];

export function AppShell({
  activeTab,
  onSelectTab,
  health,
  children,
}: AppShellProps) {
  const { theme, toggleTheme } = useAnprTheme();
  const [mobileOpen, setMobileOpen] = useState(false);

  const handleNav = (id: NavTab) => {
    onSelectTab(id);
    setMobileOpen(false);
  };

  const SidebarBody = () => (
    <div className="flex flex-col h-full justify-between p-4">
      <div className="space-y-6">
        {/* Brand */}
        <div className="flex items-center gap-3 px-2 pt-1">
          <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-emerald-500 to-sky-500 flex items-center justify-center shadow-lg shadow-emerald-950/50">
            <Camera className="w-5 h-5 text-slate-950" />
          </div>
          <div>
            <div className="font-bold text-base tracking-tight leading-tight">
              BharatANPR
            </div>
            <div className="text-[11px] text-muted">
              YOLO11n + OpenCV Studio
            </div>
          </div>
        </div>

        {/* Navigation Links */}
        <nav className="space-y-1.5" aria-label="Main navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleNav(item.id)}
                className={`w-full text-left flex items-center gap-3 px-3 py-2.5 rounded-xl transition ${
                  active
                    ? "bg-emerald-500/15 text-emerald-400 border border-emerald-500/30"
                    : "hover:bg-slate-800/40 text-[var(--text-primary)] border border-transparent"
                }`}
              >
                <Icon
                  className={`w-4 h-4 shrink-0 ${
                    active ? "text-emerald-400" : "text-muted"
                  }`}
                />
                <div className="min-w-0">
                  <div className="text-sm font-semibold truncate">
                    {item.label}
                  </div>
                  <div className="text-[11px] text-muted truncate">
                    {item.subtitle}
                  </div>
                </div>
              </button>
            );
          })}
        </nav>
      </div>

      {/* Engine Status Footer */}
      <div className="elevated-card rounded-xl p-3 space-y-2 text-xs">
        <div className="flex items-center justify-between">
          <span className="text-muted font-medium">Vision Engine</span>
          {health?.tesseract_available ? (
            <span className="inline-flex items-center gap-1 text-emerald-400 font-semibold">
              <CheckCircle2 className="w-3.5 h-3.5" />
              Online
            </span>
          ) : (
            <span className="inline-flex items-center gap-1 text-amber-400 font-semibold">
              <Activity className="w-3.5 h-3.5" />
              Checking
            </span>
          )}
        </div>
        <div className="text-[11px] text-muted font-mono space-y-0.5">
          <div>
            Detector:{" "}
            {health?.yolo_onnx_available ? "YOLO11n ONNX + OpenCV" : "OpenCV Contours"}
          </div>
          <div>
            OCR:{" "}
            {health?.tesseract_version
              ? `Tesseract ${health.tesseract_version.split(".")[0]}`
              : "Tesseract 5 LSTM"}
          </div>
        </div>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen flex flex-col lg:flex-row grid-backdrop">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:block w-72 shrink-0 surface-card border-r border-[var(--border-subtle)] sticky top-0 h-screen">
        <SidebarBody />
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-black/60 backdrop-blur-xs"
            onClick={() => setMobileOpen(false)}
          />
          <aside className="relative z-10 w-72 max-w-[85vw] surface-card h-full border-r border-[var(--border-subtle)]">
            <button
              type="button"
              aria-label="Close navigation menu"
              onClick={() => setMobileOpen(false)}
              className="absolute top-4 right-4 p-1.5 rounded-lg elevated-card"
            >
              <X className="w-4 h-4" />
            </button>
            <SidebarBody />
          </aside>
        </div>
      )}

      {/* Main Content Column */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Top Bar */}
        <header className="sticky top-0 z-30 surface-card border-b border-[var(--border-subtle)] px-4 sm:px-6 py-3 flex items-center justify-between gap-3 backdrop-blur-md">
          <div className="flex items-center gap-3">
            <button
              type="button"
              aria-label="Open navigation menu"
              onClick={() => setMobileOpen(true)}
              className="lg:hidden p-2 rounded-lg elevated-card"
            >
              <Menu className="w-4 h-4" />
            </button>
            <div>
              <h1 className="text-sm sm:text-base font-bold tracking-tight">
                {NAV_ITEMS.find((n) => n.id === activeTab)?.label}
              </h1>
              <p className="text-[11px] text-muted hidden sm:block">
                Automated Indian Number Plate Detection &amp; Recognition ·
                YOLO11n ONNX, OpenCV &amp; Tesseract 5 LSTM
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            {activeTab !== "detect" && (
              <button
                type="button"
                onClick={() => handleNav("detect")}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-bold transition shadow-md"
              >
                <Upload className="w-3.5 h-3.5" />
                Upload Image
              </button>
            )}
            <button
              type="button"
              aria-label="Toggle color theme"
              onClick={toggleTheme}
              className="p-2 rounded-xl elevated-card hover:border-sky-500/50 transition"
            >
              {theme === "dark" ? (
                <Sun className="w-4 h-4 text-amber-400" />
              ) : (
                <Moon className="w-4 h-4 text-sky-600" />
              )}
            </button>
          </div>
        </header>

        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-7xl w-full mx-auto">
          {children}
        </main>
      </div>
    </div>
  );
}
