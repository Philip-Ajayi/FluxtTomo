import React, { useEffect, useMemo, useRef, useState } from "react";
import { Filter, ZoomIn, ZoomOut } from "lucide-react";
import type { PairSummary, RunResults } from "../types/fluxtomo";

type MatrixLayer =
  | "c4_epr"
  | "direct_plm"
  | "potts_baseline"
  | "mi_baseline"
  | "flux_residual"
  | "valley";

interface FluxHeatmapCanvasProps {
  results: RunResults;
  selectedPair: [number, number] | null;
  onSelectPair: (siteI: number, siteJ: number) => void;
}

function colorRamp(t: number, layer: MatrixLayer): string {
  const x = Math.max(0, Math.min(1, t));
  if (layer === "potts_baseline") {
    // Cool slate-to-blue ramp for equilibrium Potts
    const r = Math.round(13 + x * 45);
    const g = Math.round(19 + x * 165);
    const b = Math.round(31 + x * 215);
    return `rgb(${r},${g},${b})`;
  }
  if (layer === "direct_plm") {
    const r = Math.round(13 + x * 39);
    const g = Math.round(19 + x * 195);
    const b = Math.round(31 + x * 125);
    return `rgb(${r},${g},${b})`;
  }
  if (layer === "valley") {
    const r = Math.round(13 + x * 160);
    const g = Math.round(19 + x * 65);
    const b = Math.round(31 + x * 220);
    return `rgb(${r},${g},${b})`;
  }
  // Thermal biophysical ramp: obsidian -> cyan-teal -> amber -> coral-orange
  if (x < 0.35) {
    const u = x / 0.35;
    return `rgb(${Math.round(13 + u * 18)}, ${Math.round(19 + u * 95)}, ${Math.round(
      31 + u * 115
    )})`;
  }
  if (x < 0.7) {
    const u = (x - 0.35) / 0.35;
    return `rgb(${Math.round(31 + u * 210)}, ${Math.round(114 + u * 45)}, ${Math.round(
      146 - u * 100
    )})`;
  }
  const u = (x - 0.7) / 0.3;
  return `rgb(${Math.round(241 + u * 14)}, ${Math.round(159 - u * 95)}, ${Math.round(
    46 + u * 40
  )})`;
}

export const FluxHeatmapCanvas: React.FC<FluxHeatmapCanvasProps> = ({
  results,
  selectedPair,
  onSelectPair,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [layer, setLayer] = useState<MatrixLayer>("c4_epr");
  const [directOnly, setDirectOnly] = useState<boolean>(false);
  const [zoom, setZoom] = useState<number>(1.0);
  const [hoverInfo, setHoverInfo] = useState<{
    i: number;
    j: number;
    val: number;
    rec?: PairSummary;
  } | null>(null);

  const L = results.job.n_sites ?? results.alphabets.length;

  const { matrix, maxVal, pairMap } = useMemo(() => {
    const mat: number[][] = Array.from({ length: L }, () =>
      new Array<number>(L).fill(0)
    );
    const map = new Map<string, PairSummary>();

    for (const p of results.pair_summary) {
      map.set(`${p.site_i}_${p.site_j}`, p);
      map.set(`${p.site_j}_${p.site_i}`, p);
      if (directOnly && !p.is_direct) continue;

      let v = 0;
      if (layer === "c4_epr") v = p.schnakenberg_C4_G;
      else if (layer === "direct_plm") v = p.direct_plm_score;
      else if (layer === "valley") v = p.valley_bottleneck_score;
      else if (layer === "flux_residual") {
        const pottsV = results.potts_apc_matrix?.[p.site_i]?.[p.site_j] ?? 0;
        v = Math.max(0, p.schnakenberg_C4_G - 0.25 * pottsV);
      }
      mat[p.site_i][p.site_j] = v;
      mat[p.site_j][p.site_i] = v;
    }

    if (layer === "potts_baseline" && results.potts_apc_matrix) {
      for (let i = 0; i < L; i++) {
        for (let j = 0; j < L; j++) {
          mat[i][j] = results.potts_apc_matrix[i]?.[j] ?? 0;
        }
      }
    } else if (layer === "mi_baseline" && results.mi_apc_matrix) {
      for (let i = 0; i < L; i++) {
        for (let j = 0; j < L; j++) {
          mat[i][j] = results.mi_apc_matrix[i]?.[j] ?? 0;
        }
      }
    } else if (layer === "direct_plm" && !directOnly && results.direct_score_matrix) {
      for (let i = 0; i < L; i++) {
        for (let j = 0; j < L; j++) {
          mat[i][j] = results.direct_score_matrix[i]?.[j] ?? mat[i][j];
        }
      }
    }

    let mv = 1e-9;
    for (let i = 0; i < L; i++) {
      for (let j = 0; j < L; j++) {
        if (mat[i][j] > mv) mv = mat[i][j];
      }
    }
    return { matrix: mat, maxVal: mv, pairMap: map };
  }, [results, L, layer, directOnly]);

  const baseSize = 480;
  const displayPx = Math.round(baseSize * zoom);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || L === 0) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = displayPx * dpr;
    canvas.height = displayPx * dpr;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.scale(dpr, dpr);
    ctx.fillStyle = "#070b12";
    ctx.fillRect(0, 0, displayPx, displayPx);

    const cell = displayPx / L;
    for (let i = 0; i < L; i++) {
      for (let j = 0; j < L; j++) {
        if (i === j) {
          ctx.fillStyle = "#0f172a";
        } else {
          const val = matrix[i][j];
          ctx.fillStyle = val > 0 ? colorRamp(val / maxVal, layer) : "#0a101b";
        }
        ctx.fillRect(
          j * cell,
          i * cell,
          Math.ceil(cell),
          Math.ceil(cell)
        );
      }
    }

    if (selectedPair) {
      const [si, sj] = selectedPair;
      ctx.strokeStyle = "#22d3ee";
      ctx.lineWidth = 2;
      ctx.strokeRect(sj * cell, si * cell, cell, cell);
      ctx.strokeRect(si * cell, sj * cell, cell, cell);
    }
  }, [matrix, maxVal, L, displayPx, layer, selectedPair]);

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const j = Math.floor((x / rect.width) * L);
    const i = Math.floor((y / rect.height) * L);
    if (i >= 0 && i < L && j >= 0 && j < L && i !== j) {
      const a = Math.min(i, j);
      const b = Math.max(i, j);
      setHoverInfo({
        i: a,
        j: b,
        val: matrix[i][j],
        rec: pairMap.get(`${a}_${b}`),
      });
    } else {
      setHoverInfo(null);
    }
  };

  const handleClick = () => {
    if (hoverInfo && hoverInfo.rec) {
      onSelectPair(hoverInfo.i, hoverInfo.j);
    }
  };

  const topDirectPairs = results.pair_summary
    .filter((p) => !directOnly || p.is_direct)
    .slice(0, 12);

  return (
    <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
      {/* Matrix Canvas Panel */}
      <div className="xl:col-span-7 rounded-2xl border border-slate-800 bg-panel p-5 flex flex-col">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div>
            <h2 className="text-sm font-semibold text-white">
              Pairwise Non-Equilibrium Flux Tomography ({L} × {L})
            </h2>
            <p className="text-xs text-slate-400">
              Click any cell to inspect its K_qi ◻ K_qj state complex & C4 epistatic curls.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={() => setDirectOnly((v) => !v)}
              className={`px-2.5 py-1.5 rounded-lg border text-xs font-mono flex items-center gap-1.5 transition ${
                directOnly
                  ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-300"
                  : "bg-obsidian border-slate-700 text-slate-300"
              }`}
            >
              <Filter className="w-3.5 h-3.5" />
              Direct PLM Only
            </button>
            <button
              onClick={() => setZoom((z) => Math.max(0.8, z - 0.25))}
              className="p-1.5 rounded-lg bg-obsidian border border-slate-700 text-slate-300 hover:text-white"
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>
            <button
              onClick={() => setZoom((z) => Math.min(2.5, z + 0.25))}
              className="p-1.5 rounded-lg bg-obsidian border border-slate-700 text-slate-300 hover:text-white"
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* Metric Layer Selector */}
        <div className="flex flex-wrap gap-1.5 mb-4">
          {(
            [
              ["c4_epr", "C4 Epistatic EPR (G)"],
              ["direct_plm", "Direct Kinetic PLM"],
              ["potts_baseline", "Equilibrium Potts Baseline"],
              ["mi_baseline", "Undirected MI Baseline"],
              ["flux_residual", "Non-Eq Residual (Flux − Potts)"],
              ["valley", "Valley Bottleneck"],
            ] as Array<[MatrixLayer, string]>
          ).map(([id, label]) => (
            <button
              key={id}
              onClick={() => setLayer(id)}
              className={`px-2.5 py-1 rounded-md text-[11px] font-mono border transition ${
                layer === id
                  ? "bg-cyan-500/20 border-cyan-400/50 text-cyan-200"
                  : "bg-obsidian/70 border-slate-800 text-slate-400 hover:text-slate-200"
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="overflow-auto rounded-xl border border-slate-800 bg-obsidian p-3 flex justify-center">
          <canvas
            ref={canvasRef}
            onMouseMove={handleMouseMove}
            onMouseLeave={() => setHoverInfo(null)}
            onClick={handleClick}
            style={{ width: displayPx, height: displayPx }}
            className="cursor-crosshair rounded"
          />
        </div>

        <div className="mt-3 min-h-[28px] flex items-center justify-between text-xs font-mono text-slate-300">
          {hoverInfo ? (
            <span>
              Pair ({hoverInfo.i}, {hoverInfo.j}) · Value:{" "}
              <strong className="text-orange-300">{hoverInfo.val.toFixed(5)}</strong>
              {hoverInfo.rec
                ? ` · Direct=${hoverInfo.rec.is_direct ? "YES" : "no"} · β1=${hoverInfo.rec.viable_betti_1}`
                : " · not screened"}
            </span>
          ) : (
            <span className="text-slate-500">Hover over matrix coordinates to inspect pair telemetry</span>
          )}
          <span className="text-slate-500">max={maxVal.toFixed(4)}</span>
        </div>
      </div>

      {/* Right Column: Top Red-Queen Pairs + 1D Site Profile Strip */}
      <div className="xl:col-span-5 space-y-5">
        <div className="rounded-2xl border border-slate-800 bg-panel p-5">
          <h3 className="text-sm font-semibold text-white mb-1">
            Top Epistatic Red-Queen Pairs
          </h3>
          <p className="text-xs text-slate-400 mb-3">
            Ranked by strictly non-negative Onsager G-metric C4 entropy production.
          </p>
          <div className="space-y-2 max-h-[340px] overflow-y-auto pr-1">
            {topDirectPairs.map((rec) => {
              const isSel =
                selectedPair?.[0] === rec.site_i && selectedPair?.[1] === rec.site_j;
              const pctWidth = Math.min(100, (rec.schnakenberg_C4_G / maxVal) * 100);
              return (
                <button
                  key={`${rec.site_i}-${rec.site_j}`}
                  onClick={() => onSelectPair(rec.site_i, rec.site_j)}
                  className={`w-full text-left rounded-xl p-3 border transition ${
                    isSel
                      ? "bg-cyan-500/10 border-cyan-400/50"
                      : "bg-obsidian/60 border-slate-800 hover:border-slate-700"
                  }`}
                >
                  <div className="flex items-center justify-between text-xs font-mono">
                    <span className="text-white font-semibold">
                      Sites ({rec.site_i}, {rec.site_j})
                    </span>
                    <div className="flex items-center gap-2">
                      {rec.is_direct ? (
                        <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 text-[10px]">
                          DIRECT
                        </span>
                      ) : (
                        <span className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-400 text-[10px]">
                          CHAIN
                        </span>
                      )}
                      <span className="text-orange-300">
                        {rec.schnakenberg_C4_G.toFixed(4)}
                      </span>
                    </div>
                  </div>
                  <div className="mt-2 h-1.5 rounded-full bg-slate-900 overflow-hidden">
                    <div
                      className="h-full bg-gradient-to-r from-cyan-400 to-orange-400"
                      style={{ width: `${Math.max(4, pctWidth)}%` }}
                    />
                  </div>
                  <div className="mt-1.5 flex items-center justify-between text-[10px] font-mono text-slate-400">
                    <span>
                      90% CI [{rec.c4_epr_ci_low.toFixed(4)}, {rec.c4_epr_ci_high.toFixed(4)}]
                    </span>
                    <span>
                      Single={rec.schnakenberg_single_G.toFixed(4)} · Dir=
                      {(rec.flux_directionality * 100).toFixed(0)}%
                    </span>
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        {/* 1D Orthogonal Decomposition Track */}
        <div className="rounded-2xl border border-slate-800 bg-panel p-5">
          <h3 className="text-sm font-semibold text-white mb-1">
            Site Stability vs. Conflict Spectrum
          </h3>
          <p className="text-xs text-slate-400 mb-3">
            Decouples equilibrium folding potential Φ (cyan) from cumulative C4 conflict (orange).
          </p>
          <div className="space-y-2">
            {(results.site_profiles.site_c4_epr || []).slice(0, 16).map((c4v, sIdx) => {
              const c4Max = Math.max(...(results.site_profiles.site_c4_epr || [1]), 1e-6);
              const phiV = results.site_profiles.site_fitness_potential?.[sIdx] ?? 0;
              return (
                <div key={sIdx} className="flex items-center gap-2 text-[11px] font-mono">
                  <span className="w-8 text-slate-400">S{sIdx}</span>
                  <div className="flex-1 h-2 rounded bg-obsidian overflow-hidden">
                    <div
                      className="h-full bg-orange-400"
                      style={{ width: `${Math.min(100, (c4v / c4Max) * 100)}%` }}
                    />
                  </div>
                  <span className="w-14 text-right text-orange-300">
                    {c4v.toFixed(3)}
                  </span>
                  <span className="w-16 text-right text-cyan-300">
                    Φ={phiV.toFixed(2)}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
};
