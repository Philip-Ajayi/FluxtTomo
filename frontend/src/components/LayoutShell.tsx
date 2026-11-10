import React from "react";
import { motion } from "framer-motion";
import {
  Activity,
  Box,
  Compass,
  FlaskConical,
  GitBranch,
  Layers,
  Plus,
  ShieldCheck,
  Trash2,
} from "lucide-react";
import type { HealthStatus, JobRecord, PresetInfo } from "../types/fluxtomo";

export type WorkspaceTab =
  | "matrix"
  | "complex"
  | "structure"
  | "escapes"
  | "phylogeny"
  | "benchmarks";

interface LayoutShellProps {
  health: HealthStatus | null;
  jobs: JobRecord[];
  presets: PresetInfo[];
  selectedJobId: string | null;
  activeTab: WorkspaceTab;
  onSelectTab: (tab: WorkspaceTab) => void;
  onSelectJob: (jobId: string) => void;
  onDeleteJob: (jobId: string) => void;
  onOpenWizard: () => void;
  onLaunchPreset: (presetId: string) => void;
  launchingPreset: string | null;
  children: React.ReactNode;
}

const TAB_ITEMS: Array<{
  id: WorkspaceTab;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  { id: "matrix", label: "Flux Matrix", icon: Layers },
  { id: "complex", label: "C4 Curl Complex", icon: Compass },
  { id: "structure", label: "3D Structure", icon: Box },
  { id: "escapes", label: "Escape Kinetics", icon: Activity },
  { id: "phylogeny", label: "Phylogeny", icon: GitBranch },
  { id: "benchmarks", label: "Benchmarks & Controls", icon: ShieldCheck },
];

function StatusBadge({ status }: { status: JobRecord["status"] }) {
  const styles: Record<JobRecord["status"], string> = {
    completed: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
    running: "bg-cyan-500/15 text-cyan-300 border-cyan-500/30 animate-pulse",
    queued: "bg-amber-500/15 text-amber-300 border-amber-500/30",
    failed: "bg-rose-500/15 text-rose-300 border-rose-500/30",
  };
  return (
    <span
      className={`inline-flex items-center rounded px-1.5 py-0.5 text-[10px] font-mono uppercase tracking-wider border ${styles[status]}`}
    >
      {status}
    </span>
  );
}

export const LayoutShell: React.FC<LayoutShellProps> = ({
  health,
  jobs,
  presets,
  selectedJobId,
  activeTab,
  onSelectTab,
  onSelectJob,
  onDeleteJob,
  onOpenWizard,
  onLaunchPreset,
  launchingPreset,
  children,
}) => {
  return (
    <div className="min-h-screen flex bg-obsidian text-slate-100">
      {/* Left Laboratory Sidebar */}
      <aside className="w-80 shrink-0 border-r border-slate-800/80 bg-panel flex flex-col">
        <div className="px-5 py-4 border-b border-slate-800/80 flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-cyan-400/20 to-orange-500/20 border border-cyan-400/40 flex items-center justify-center">
              <FlaskConical className="w-4 h-4 text-cyan-300" />
            </div>
            <div>
              <h1 className="text-sm font-semibold tracking-tight text-white">
                FluxTomo
              </h1>
              <p className="text-[11px] font-mono text-slate-400">
                Non-Equilibrium Hodge Physics
              </p>
            </div>
          </div>
          {health && (
            <span className="text-[10px] font-mono text-emerald-400 bg-emerald-500/10 border border-emerald-500/25 px-2 py-0.5 rounded-full">
              v{health.version}
            </span>
          )}
        </div>

        <div className="p-4 border-b border-slate-800/70 space-y-2.5">
          <button
            onClick={onOpenWizard}
            className="w-full py-2.5 px-3 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-xs flex items-center justify-center gap-2 transition shadow-lg shadow-cyan-500/15"
          >
            <Plus className="w-4 h-4" />
            New Alignment / Tree Run
          </button>

          {presets.length > 0 && (
            <div className="pt-1">
              <div className="text-[10px] font-mono uppercase tracking-wider text-slate-400 mb-1.5">
                Quick Gillespie Presets
              </div>
              <div className="space-y-1.5">
                {presets.map((p) => {
                  const busy = launchingPreset === p.preset_id;
                  return (
                    <button
                      key={p.preset_id}
                      disabled={busy}
                      onClick={() => onLaunchPreset(p.preset_id)}
                      className="w-full text-left p-2 rounded-md bg-surface/80 hover:bg-slate-800/80 border border-slate-800 hover:border-cyan-500/40 transition group"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-[11px] font-medium text-slate-200 group-hover:text-cyan-200 truncate">
                          {p.title}
                        </span>
                        <span className="text-[10px] font-mono text-cyan-400 shrink-0">
                          {busy ? "..." : "Run"}
                        </span>
                      </div>
                      <div className="text-[10px] font-mono text-slate-500 mt-0.5">
                        {p.mode} · {p.n_tips} tips · {p.n_sites} sites
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </div>

        {/* Job History List */}
        <div className="flex-1 overflow-y-auto px-3 py-3">
          <div className="px-2 text-[10px] font-mono uppercase tracking-wider text-slate-400 mb-2">
            Tomography Runs ({jobs.length})
          </div>
          {jobs.length === 0 ? (
            <div className="px-3 py-6 text-center text-xs text-slate-500 border border-dashed border-slate-800 rounded-lg">
              Upload a FASTA alignment or launch a Gillespie preset above.
            </div>
          ) : (
            <div className="space-y-1.5">
              {jobs.map((job) => {
                const selected = job.job_id === selectedJobId;
                return (
                  <div
                    key={job.job_id}
                    onClick={() => onSelectJob(job.job_id)}
                    className={`cursor-pointer rounded-lg p-2.5 border transition relative group ${
                      selected
                        ? "bg-slate-800/80 border-cyan-500/50 shadow-sm shadow-cyan-500/10"
                        : "bg-surface/40 border-slate-800/70 hover:bg-surface/80 hover:border-slate-700"
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="text-xs font-medium text-slate-100 truncate pr-4">
                        {job.title}
                      </div>
                      <button
                        title="Delete run"
                        onClick={(e) => {
                          e.stopPropagation();
                          onDeleteJob(job.job_id);
                        }}
                        className="opacity-0 group-hover:opacity-100 text-slate-500 hover:text-rose-400 transition"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                    <div className="mt-1.5 flex items-center justify-between gap-2">
                      <StatusBadge status={job.status} />
                      <span className="text-[10px] font-mono text-slate-400">
                        {job.n_sites ? `${job.n_sites}L · ${job.n_tips}N` : job.stage}
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Optional Shared Lab API Key + External Tool Footer */}
        <div className="p-3 border-t border-slate-800/80 bg-obsidian/60 space-y-2.5">
          <div>
            <label className="block text-[10px] font-mono uppercase tracking-wider text-slate-500 mb-1">
              Lab Write Key (Optional)
            </label>
            <input
              type="password"
              defaultValue={localStorage.getItem("fluxtomo_api_key") ?? ""}
              placeholder="X-FluxTomo-Key"
              onChange={(e) => {
                const v = e.target.value.trim();
                if (v) localStorage.setItem("fluxtomo_api_key", v);
                else localStorage.removeItem("fluxtomo_api_key");
              }}
              className="w-full rounded bg-panel border border-slate-800 px-2 py-1 text-[11px] font-mono text-slate-200 placeholder:text-slate-600 focus:border-cyan-500 focus:outline-none"
            />
          </div>
          {health && (
            <div>
              <div className="text-[10px] font-mono uppercase tracking-wider text-slate-500 mb-1.5">
                External Binaries
              </div>
              <div className="flex flex-wrap gap-1.5">
                {Object.entries(health.tools).map(([name, ok]) => (
                  <span
                    key={name}
                    className={`text-[10px] font-mono px-1.5 py-0.5 rounded border ${
                      ok
                        ? "bg-emerald-500/10 text-emerald-300 border-emerald-500/25"
                        : "bg-slate-900 text-slate-500 border-slate-800"
                    }`}
                  >
                    {name}
                  </span>
                ))}
              </div>
            </div>
          )}
        </div>
      </aside>

      {/* Main Observatory Canvas */}
      <div className="flex-1 flex flex-col min-w-0 flux-grid-bg">
        <header className="h-14 border-b border-slate-800/80 bg-panel/75 backdrop-blur px-6 flex items-center justify-between gap-4">
          <nav className="flex items-center gap-1 overflow-x-auto">
            {TAB_ITEMS.map((tab) => {
              const Icon = tab.icon;
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  onClick={() => onSelectTab(tab.id)}
                  className={`relative px-3 py-1.5 rounded-md text-xs font-medium flex items-center gap-1.5 whitespace-nowrap transition ${
                    active ? "text-cyan-200" : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {active && (
                    <motion.span
                      layoutId="fluxtomo-active-tab"
                      className="absolute inset-0 rounded-md bg-cyan-500/15 border border-cyan-500/35"
                      transition={{ type: "spring", stiffness: 420, damping: 32 }}
                    />
                  )}
                  <Icon className="w-3.5 h-3.5 relative z-10" />
                  <span className="relative z-10">{tab.label}</span>
                </button>
              );
            })}
          </nav>

          <div className="hidden xl:flex items-center gap-4 text-[11px] font-mono text-slate-400 shrink-0">
            <span className="flex items-center gap-1.5">
              <span className="w-2 h-2 rounded-full bg-orange-400" />
              C4 Epistatic Curl
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-2 h-2 rounded-full bg-violet-400" />
              Single-Site Asymmetry
            </span>
            <span className="flex items-center gap-1.5">
              <span className="w-2 h-2 rounded-full bg-cyan-400" />
              Folding Potential Φ
            </span>
          </div>
        </header>

        <main className="flex-1 p-6 overflow-y-auto">{children}</main>
      </div>
    </div>
  );
};
