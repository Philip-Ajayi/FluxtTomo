import React, { useState } from "react";
import { Play, ShieldCheck } from "lucide-react";
import { apiClient } from "../api/client";
import type { BenchmarkReport } from "../types/fluxtomo";

export const BenchmarkView: React.FC = () => {
  const [report, setReport] = useState<BenchmarkReport | null>(null);
  const [running, setRunning] = useState(false);
  const [nTips, setNTips] = useState(120);
  const [error, setError] = useState<string | null>(null);

  const handleRun = async () => {
    setRunning(true);
    setError(null);
    try {
      const rep = await apiClient.runBenchmarks(nTips, 42);
      setReport(rep);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Benchmark execution failed");
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-5">
      <div className="rounded-2xl border border-slate-800 bg-panel p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-sm font-semibold text-white flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-emerald-400" />
            Planted-Truth Gillespie, Chronological Escape, DMS & Negative Controls
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Executes live continuous-time Gillespie tree simulations across Equilibrium Potts, APOBEC3 hypermutation, Red-Queen C4 + 0-1-2 chains, chronological t≤t₀ splits, ProteinGym DMS, and column-shuffled nulls.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2 text-xs font-mono text-slate-300">
            <span>Tips:</span>
            <input
              type="number"
              min={60}
              max={300}
              step={20}
              value={nTips}
              onChange={(e) => setNTips(Number(e.target.value))}
              className="w-20 rounded bg-obsidian border border-slate-700 px-2 py-1 text-white"
            />
          </div>
          <button
            disabled={running}
            onClick={() => void handleRun()}
            className="px-4 py-2 rounded-lg bg-emerald-500 hover:bg-emerald-400 disabled:opacity-50 text-slate-950 font-semibold text-xs flex items-center gap-1.5 transition"
          >
            <Play className="w-3.5 h-3.5" />
            {running ? "Simulating & Inverting..." : "Run Live Suite"}
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl bg-rose-500/15 border border-rose-500/40 p-4 text-xs text-rose-200">
          {error}
        </div>
      )}

      {report && (
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
          <div className="rounded-xl border border-slate-800 bg-panel p-4">
            <div className="text-[11px] font-mono uppercase text-slate-400">
              Red-Queen Cycle Recovery (AUROC)
            </div>
            <div className="mt-2 flex items-baseline justify-between">
              <span className="text-2xl font-mono font-bold text-orange-300">
                {report.red_queen_auroc.toFixed(3)}
              </span>
              <span className="text-xs font-mono text-slate-400">
                Potts Baseline: {report.potts_blindness_auroc.toFixed(3)}
              </span>
            </div>
            <div className="mt-2 text-xs font-mono text-slate-400">
              Planted C4 EPR={report.red_queen_planted_mean_c4_epr.toFixed(4)} vs bg=
              {report.red_queen_background_mean_c4_epr.toFixed(4)}
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-panel p-4">
            <div className="text-[11px] font-mono uppercase text-slate-400">
              APOBEC3 Leakage Isolation
            </div>
            <div className="mt-2 flex items-baseline justify-between">
              <span className="text-2xl font-mono font-bold text-violet-300">
                {report.apobec3_mean_single_epr.toFixed(4)}
              </span>
              <span className="text-xs font-mono text-emerald-300">
                C4 Leak: {report.apobec3_mean_c4_epr.toFixed(4)}
              </span>
            </div>
            <div className="mt-2 text-xs font-mono text-slate-400">
              Leakage ratio C4 / Single = {(report.apobec3_false_positive_ratio * 100).toFixed(2)}%
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-panel p-4">
            <div className="text-[11px] font-mono uppercase text-slate-400">
              Indirect Chain Suppression & Stability
            </div>
            <div className="mt-2 flex items-baseline justify-between">
              <span className="text-2xl font-mono font-bold text-cyan-300">
                {report.chain_indirect_suppression_ratio.toFixed(2)}×
              </span>
              <span className="text-xs font-mono text-slate-300">
                Φ Spearman ρ={report.folding_potential_spearman.toFixed(3)}
              </span>
            </div>
            <div className="mt-2 text-xs font-mono text-slate-400">
              Eq Potts C4={report.equilibrium_mean_c4_epr.toFixed(4)} · Shuffled=
              {report.shuffled_null_mean_c4_epr.toFixed(4)}
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-panel p-4">
            <div className="text-[11px] font-mono uppercase text-slate-400">
              Chronological Escape Split (t ≤ t₀ → t &gt; t₀)
            </div>
            <div className="mt-2 flex items-baseline justify-between">
              <span className="text-2xl font-mono font-bold text-amber-300">
                {report.chronological_fluxtomo_auroc.toFixed(3)}
              </span>
              <span className="text-xs font-mono text-slate-400">
                Potts Baseline: {report.chronological_potts_auroc.toFixed(3)}
              </span>
            </div>
            <div className="mt-2 text-xs font-mono text-slate-400">
              Early-subtree hazard forecasting of late emerging swaps
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-panel p-4">
            <div className="text-[11px] font-mono uppercase text-slate-400">
              DMS Mutant Fitness Calibration (Φ)
            </div>
            <div className="mt-2 flex items-baseline justify-between">
              <span className="text-2xl font-mono font-bold text-emerald-300">
                ρ = {report.dms_phi_spearman.toFixed(3)}
              </span>
              <span className="text-xs font-mono text-slate-400">
                1- &amp; 2-site variants
              </span>
            </div>
            <div className="mt-2 text-xs font-mono text-slate-400">
              Conservative folding potential Φ vs mutant DMS fitness
            </div>
          </div>

          <div className="rounded-xl border border-slate-800 bg-obsidian/80 p-4 flex flex-col justify-between text-xs font-mono">
            <span className="text-slate-300">
              Overall Verification Verdict:
            </span>
            <span
              className={`mt-3 text-center px-3 py-1.5 rounded-full font-semibold ${
                report.all_checks_passed
                  ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                  : "bg-rose-500/20 text-rose-300 border border-rose-500/40"
              }`}
            >
              {report.all_checks_passed ? "ALL CHECKS PASSED" : "VERIFICATION FAILED"}
            </span>
          </div>
        </div>
      )}
    </div>
  );
};
