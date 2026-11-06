import React from "react";
import { motion } from "framer-motion";
import { AlertTriangle, Cpu } from "lucide-react";
import type { JobRecord, TelemetryMessage } from "../types/fluxtomo";
import type { TelemetryPoint } from "../hooks/useJobTelemetry";

interface TelemetryHUDProps {
  job: JobRecord;
  liveMsg: TelemetryMessage | null;
  history: TelemetryPoint[];
}

const PIPELINE_STEPS = [
  { key: "preparing_msa_and_tree", label: "Clonal Pruning & Backbone" },
  { key: "rao_teh_round1", label: "Round 1 Rao-Teh Paths" },
  { key: "pair_screening", label: "Directional + MI Screening" },
  { key: "em_round", label: "Global Kinetic PLM & Coupled Gibbs" },
  { key: "master_equation_and_hodge", label: "Master Equation & G-Hodge" },
  { key: "bootstrap_calibration", label: "Poisson CI Calibration" },
];

export const TelemetryHUD: React.FC<TelemetryHUDProps> = ({
  job,
  liveMsg,
  history,
}) => {
  const stage = liveMsg?.stage ?? job.stage;
  const pct = Math.round((liveMsg?.progress ?? job.progress) * 100);
  const status = liveMsg?.status ?? job.status;
  const err = liveMsg?.error ?? job.error_message;

  if (status === "failed") {
    return (
      <div className="max-w-2xl mx-auto mt-12 rounded-2xl border border-rose-500/40 bg-panel p-6">
        <div className="flex items-center gap-3 text-rose-300">
          <AlertTriangle className="w-5 h-5" />
          <h3 className="text-sm font-semibold">Run Failed: {job.title}</h3>
        </div>
        <pre className="mt-4 p-3 rounded-lg bg-obsidian border border-slate-800 text-xs font-mono text-rose-200 whitespace-pre-wrap">
          {err || "Unknown execution error"}
        </pre>
      </div>
    );
  }

  return (
    <div className="max-w-3xl mx-auto mt-8 rounded-2xl border border-slate-800 bg-panel p-6 space-y-6 shadow-xl">
      <div className="flex items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-xl bg-cyan-500/15 border border-cyan-500/40 flex items-center justify-center">
            <Cpu className="w-4 h-4 text-cyan-300 animate-spin" />
          </div>
          <div>
            <h3 className="text-sm font-semibold text-white">{job.title}</h3>
            <p className="text-xs font-mono text-cyan-300 mt-0.5">
              Stage: {stage}
            </p>
          </div>
        </div>
        <div className="text-2xl font-mono font-semibold text-cyan-300">
          {pct}%
        </div>
      </div>

      {/* Animated Progress Track */}
      <div className="h-2.5 w-full rounded-full bg-obsidian border border-slate-800 overflow-hidden">
        <motion.div
          className="h-full bg-gradient-to-r from-cyan-500 via-teal-400 to-orange-400"
          initial={{ width: 0 }}
          animate={{ width: `${Math.max(4, pct)}%` }}
          transition={{ duration: 0.35 }}
        />
      </div>

      {/* Pipeline Stage Checklist */}
      <div className="grid grid-cols-2 md:grid-cols-3 gap-2.5">
        {PIPELINE_STEPS.map((step, idx) => {
          const threshold = (idx + 1) / (PIPELINE_STEPS.length + 1);
          const done = (liveMsg?.progress ?? job.progress) >= threshold;
          const active = stage.startsWith(step.key);
          return (
            <div
              key={step.key}
              className={`rounded-lg p-2.5 border text-xs font-mono transition ${
                active
                  ? "bg-cyan-500/10 border-cyan-400/50 text-cyan-200"
                  : done
                  ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                  : "bg-obsidian/50 border-slate-800 text-slate-500"
              }`}
            >
              {step.label}
            </div>
          );
        })}
      </div>

      {/* Live Telemetry Trajectory */}
      {history.length > 1 && (
        <div className="rounded-xl bg-obsidian/70 border border-slate-800 p-4">
          <div className="text-[11px] font-mono uppercase tracking-wider text-slate-400 mb-2">
            Real-Time Execution Trace
          </div>
          <div className="max-h-36 overflow-y-auto space-y-1 font-mono text-[11px]">
            {history
              .slice()
              .reverse()
              .map((pt, i) => (
                <div
                  key={`${pt.ts}-${i}`}
                  className="flex items-center justify-between text-slate-300 border-b border-slate-900 pb-1"
                >
                  <span>{pt.stage}</span>
                  <span className="text-cyan-300">
                    {Math.round(pt.progress * 100)}%
                    {pt.meanJumps !== undefined
                      ? ` · mean jumps=${pt.meanJumps.toFixed(1)}`
                      : ""}
                  </span>
                </div>
              ))}
          </div>
        </div>
      )}
    </div>
  );
};
