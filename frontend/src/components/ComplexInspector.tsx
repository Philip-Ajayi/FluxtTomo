import React, { useMemo, useState } from "react";
import { motion } from "framer-motion";
import { ArrowRight, Compass, Flame } from "lucide-react";
import type { PairComplexDetail } from "../types/fluxtomo";

interface ComplexInspectorProps {
  detail: PairComplexDetail | null;
  loading: boolean;
}

type ForceComponent = "total" | "c4" | "grad" | "h1";

interface EdgeCoord {
  eId: number;
  u: number;
  v: number;
  au: number;
  cu: number;
  av: number;
  cv: number;
}

/**
 * Reconstruct exact edge list matching fluxtomo/core/complex_topology.py ordering:
 *   1) site i transitions ordered (c, a, b) with a < b
 *   2) site j transitions ordered (a, c, d) with c < d
 */
function buildEdgeIndexMap(qi: number, qj: number): EdgeCoord[] {
  const edges: EdgeCoord[] = [];
  for (let c = 0; c < qj; c++) {
    for (let a = 0; a < qi; a++) {
      for (let b = a + 1; b < qi; b++) {
        const u = a * qj + c;
        const v = b * qj + c;
        edges.push({ eId: edges.length, u, v, au: a, cu: c, av: b, cv: c });
      }
    }
  }
  for (let a = 0; a < qi; a++) {
    for (let c = 0; c < qj; c++) {
      for (let d = c + 1; d < qj; d++) {
        const u = a * qj + c;
        const v = a * qj + d;
        edges.push({ eId: edges.length, u, v, au: a, cu: c, av: a, cv: d });
      }
    }
  }
  return edges;
}

export const ComplexInspector: React.FC<ComplexInspectorProps> = ({
  detail,
  loading,
}) => {
  const [layer, setLayer] = useState<ForceComponent>("c4");
  const [hoveredEdge, setHoveredEdge] = useState<EdgeCoord | null>(null);

  const qi = detail?.labels_i.length ?? 0;
  const qj = detail?.labels_j.length ?? 0;

  const edges = useMemo(() => {
    if (!detail) return [];
    return buildEdgeIndexMap(qi, qj);
  }, [detail, qi, qj]);

  const c4Squares = useMemo(() => {
    if (!detail) return [];
    const list: Array<{ a: number; b: number; c: number; d: number; curl: number }> = [];
    let idx = 0;
    for (let a = 0; a < qi; a++) {
      for (let b = a + 1; b < qi; b++) {
        for (let c = 0; c < qj; c++) {
          for (let d = c + 1; d < qj; d++) {
            list.push({
              a,
              b,
              c,
              d,
              curl: detail.c4_circulations[idx] ?? 0,
            });
            idx++;
          }
        }
      }
    }
    return list.sort((x, y) => Math.abs(y.curl) - Math.abs(x.curl));
  }, [detail, qi, qj]);

  const { visIdxI, visIdxJ } = useMemo(() => {
    if (!detail) return { visIdxI: [] as number[], visIdxJ: [] as number[] };
    const margI = new Array<number>(qi).fill(0);
    const margJ = new Array<number>(qj).fill(0);
    for (let a = 0; a < qi; a++) for (let c = 0; c < qj; c++) {
      const p = detail.stationary_pi[a * qj + c] ?? 0;
      margI[a] += p; margJ[c] += p;
    }
    const topI = Array.from({ length: qi }, (_, idx) => idx).sort((x, y) => margI[y] - margI[x]).slice(0, Math.min(qi, 8)).sort((x, y) => x - y);
    const topJ = Array.from({ length: qj }, (_, idx) => idx).sort((x, y) => margJ[y] - margJ[x]).slice(0, Math.min(qj, 8)).sort((x, y) => x - y);
    return { visIdxI: topI, visIdxJ: topJ };
  }, [detail, qi, qj]);
  const visI = visIdxI.length;
  const visJ = visIdxJ.length;

  if (loading) {
    return (
      <div className="rounded-2xl border border-slate-800 bg-panel p-12 text-center text-xs font-mono text-cyan-300">
        Loading state-space Hodge complex...
      </div>
    );
  }

  if (!detail) {
    return (
      <div className="rounded-2xl border border-dashed border-slate-700 bg-panel/50 p-12 text-center text-xs text-slate-400">
        Select a residue pair from the Flux Matrix to inspect its K_qi ◻ K_qj complex and C4 probability currents.
      </div>
    );
  }

  const svgW = 540;
  const svgH = 440;
  const padX = 72;
  const padY = 58;
  const stepX = (svgW - 2 * padX) / Math.max(visJ - 1, 1);
  const stepY = (svgH - 2 * padY) / Math.max(visI - 1, 1);

  const nodeCoord = (a: number, c: number) => ({
    x: padX + c * stepX,
    y: padY + a * stepY,
  });

  const activeVector =
    layer === "c4"
      ? detail.omega_C4
      : layer === "grad"
      ? detail.omega_grad
      : layer === "h1"
      ? detail.omega_H1_single
      : detail.J_ness;

  const maxVec = Math.max(...activeVector.map((x) => Math.abs(x)), 1e-6);
  const maxPi = Math.max(...detail.stationary_pi, 1e-6);
  const minPhi = Math.min(...detail.Phi_fitness);
  const maxPhi = Math.max(...detail.Phi_fitness);
  const phiSpan = Math.max(maxPhi - minPhi, 1e-6);

  return (
    <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
      {/* State Complex SVG with Animated Probability Currents */}
      <div className="xl:col-span-7 rounded-2xl border border-slate-800 bg-panel p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div className="flex items-center gap-2">
            <Compass className="w-4 h-4 text-orange-400" />
            <h2 className="text-sm font-semibold text-white">
              State Complex K_{qi} ◻ K_{qj} — Sites ({detail.site_i}, {detail.site_j})
            </h2>
          </div>

          <div className="flex flex-wrap gap-1.5">
            {(
              [
                ["c4", "Epistatic ω_C4"],
                ["h1", "Single-Site ω_H1"],
                ["grad", "Potential ∇Φ"],
                ["total", "Net Flux J_ness"],
              ] as Array<[ForceComponent, string]>
            ).map(([k, label]) => (
              <button
                key={k}
                onClick={() => setLayer(k)}
                className={`px-2.5 py-1 rounded text-[11px] font-mono border transition ${
                  layer === k
                    ? "bg-orange-500/20 border-orange-400/50 text-orange-200"
                    : "bg-obsidian border-slate-800 text-slate-400 hover:text-slate-200"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="rounded-xl bg-obsidian border border-slate-800 p-2 overflow-hidden">
          <svg viewBox={`0 0 ${svgW} ${svgH}`} className="w-full h-auto select-none">
            <defs>
              <marker
                id="flux-arrow-orange"
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="5"
                markerHeight="5"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#fb923c" />
              </marker>
              <marker
                id="flux-arrow-cyan"
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="5"
                markerHeight="5"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#22d3ee" />
              </marker>
              <marker
                id="flux-arrow-violet"
                viewBox="0 0 10 10"
                refX="8"
                refY="5"
                markerWidth="5"
                markerHeight="5"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#a78bfa" />
              </marker>
            </defs>

            {/* Column labels (Site j) */}
            {visIdxJ.map((stateC, c) => (
              <text
                key={`j-${c}`}
                x={nodeCoord(0, c).x}
                y={26}
                textAnchor="middle"
                className="fill-slate-400 text-[11px] font-mono"
              >
                S{detail.site_j}:{detail.labels_j[stateC]}
              </text>
            ))}

            {/* Row labels (Site i) */}
            {visIdxI.map((stateA, a) => (
              <text
                key={`i-${a}`}
                x={28}
                y={nodeCoord(a, 0).y + 4}
                textAnchor="middle"
                className="fill-slate-400 text-[11px] font-mono"
              >
                S{detail.site_i}:{detail.labels_i[stateA]}
              </text>
            ))}

            {/* Directed Flux Edges */}
            {edges
              .map((edge) => ({ edge, au: visIdxI.indexOf(edge.au), av: visIdxI.indexOf(edge.av), cu: visIdxJ.indexOf(edge.cu), cv: visIdxJ.indexOf(edge.cv) }))
              .filter(({ au, av, cu, cv }) => au >= 0 && av >= 0 && cu >= 0 && cv >= 0)
              .map(({ edge, au, av, cu, cv }) => {
                const rawVal = activeVector[edge.eId] ?? 0;
                const mag = Math.abs(rawVal) / maxVec;
                if (mag < 0.05) return null;

                const forward = rawVal >= 0;
                const pStart = forward
                  ? nodeCoord(au, cu)
                  : nodeCoord(av, cv);
                const pEnd = forward
                  ? nodeCoord(av, cv)
                  : nodeCoord(au, cu);

                // Curve non-nearest-neighbor Hamming-1 hops slightly so they don't overlap grid lines
                const hopDist =
                  Math.abs(au - av) + Math.abs(cu - cv);
                const mx = (pStart.x + pEnd.x) / 2;
                const my = (pStart.y + pEnd.y) / 2;
                const dx = pEnd.x - pStart.x;
                const dy = pEnd.y - pStart.y;
                const curve = hopDist > 1 ? 26 : 6;
                const norm = Math.hypot(dx, dy) || 1;
                const cx = mx - (dy / norm) * curve;
                const cy = my + (dx / norm) * curve;

                const dPath = `M ${pStart.x} ${pStart.y} Q ${cx} ${cy} ${pEnd.x} ${pEnd.y}`;
                const strokeColor =
                  layer === "c4"
                    ? "#fb923c"
                    : layer === "h1"
                    ? "#a78bfa"
                    : "#22d3ee";
                const markerId =
                  layer === "c4"
                    ? "url(#flux-arrow-orange)"
                    : layer === "h1"
                    ? "url(#flux-arrow-violet)"
                    : "url(#flux-arrow-cyan)";

                return (
                  <g
                    key={edge.eId}
                    onMouseEnter={() => setHoveredEdge(edge)}
                    onMouseLeave={() => setHoveredEdge(null)}
                    className="cursor-pointer"
                  >
                    <path
                      d={dPath}
                      fill="none"
                      stroke={strokeColor}
                      strokeOpacity={0.25 + 0.7 * mag}
                      strokeWidth={1 + 3.2 * mag}
                      markerEnd={markerId}
                    />
                    {mag > 0.22 && (
                      <motion.circle
                        r={2.5 + mag * 1.5}
                        fill="#fff"
                        initial={{ offsetDistance: "0%" }}
                        animate={{ offsetDistance: "100%" }}
                        transition={{
                          repeat: Infinity,
                          duration: Math.max(0.7, 2.2 - mag * 1.4),
                          ease: "linear",
                        }}
                        style={{ offsetPath: `path("${dPath}")` }}
                      />
                    )}
                  </g>
                );
              })}

            {/* Genotype Nodes colored by Phi_fitness and sized by stationary pi */}
            {visIdxI.map((stateA, a) =>
              visIdxJ.map((stateC, c) => {
                const vIdx = stateA * qj + stateC;
                const pos = nodeCoord(a, c);
                const piVal = detail.stationary_pi[vIdx] ?? 0;
                const phiNorm = ((detail.Phi_fitness[vIdx] ?? 0) - minPhi) / phiSpan;
                const r = 10 + 11 * Math.sqrt(piVal / maxPi);
                const fill = `rgb(${Math.round(30 + (1 - phiNorm) * 140)}, ${Math.round(
                  70 + phiNorm * 150
                )}, ${Math.round(120 + phiNorm * 125)})`;
                return (
                  <g key={`${a}-${c}`}>
                    <circle
                      cx={pos.x}
                      cy={pos.y}
                      r={r}
                      fill={fill}
                      stroke="#0f172a"
                      strokeWidth={2}
                    />
                    <text
                      x={pos.x}
                      y={pos.y + 3.5}
                      textAnchor="middle"
                      className="fill-white text-[10px] font-mono font-semibold pointer-events-none"
                    >
                      {detail.labels_i[stateA]}
                      {detail.labels_j[stateC]}
                    </text>
                  </g>
                );
              })
            )}
          </svg>
        </div>

        <div className="mt-3 flex items-center justify-between text-xs font-mono text-slate-300 min-h-[20px]">
          {hoveredEdge ? (
            <span>
              Edge {detail.labels_i[hoveredEdge.au]}
              {detail.labels_j[hoveredEdge.cu]} ↔ {detail.labels_i[hoveredEdge.av]}
              {detail.labels_j[hoveredEdge.cv]} · ω=
              {(detail.omega[hoveredEdge.eId] ?? 0).toFixed(3)} · ω_C4=
              {(detail.omega_C4[hoveredEdge.eId] ?? 0).toFixed(3)} · J_ness=
              {(detail.J_ness[hoveredEdge.eId] ?? 0).toFixed(4)}
            </span>
          ) : (
            <span className="text-slate-500">
              Node radius ~ stationary π; fill ~ folding fitness Φ; flowing particles ~ probability current
            </span>
          )}
        </div>
      </div>

      {/* Right Column: Top C4 Epistatic 4-Cycles & Permissive/Compensatory Steps */}
      <div className="xl:col-span-5 space-y-5">
        <div className="rounded-2xl border border-slate-800 bg-panel p-5">
          <div className="flex items-center gap-2 mb-3">
            <Flame className="w-4 h-4 text-orange-400" />
            <h3 className="text-sm font-semibold text-white">
              Gauge-Invariant C4 Cycle Circulations
            </h3>
          </div>
          <div className="space-y-2 max-h-[210px] overflow-y-auto pr-1">
            {c4Squares.slice(0, 8).map((sq, idx) => {
              const li = detail.labels_i;
              const lj = detail.labels_j;
              const cycleStr =
                sq.curl >= 0
                  ? `${li[sq.a]}${lj[sq.c]}→${li[sq.b]}${lj[sq.c]}→${li[sq.b]}${lj[sq.d]}→${li[sq.a]}${lj[sq.d]}`
                  : `${li[sq.a]}${lj[sq.c]}→${li[sq.a]}${lj[sq.d]}→${li[sq.b]}${lj[sq.d]}→${li[sq.b]}${lj[sq.c]}`;
              return (
                <div
                  key={idx}
                  className="rounded-lg bg-obsidian/70 border border-slate-800 px-3 py-2 flex items-center justify-between text-xs font-mono"
                >
                  <span className="text-slate-200">{cycleStr}</span>
                  <span className="text-orange-300 font-semibold">
                    |curl| = {Math.abs(sq.curl).toFixed(3)}
                  </span>
                </div>
              );
            })}
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-panel p-5">
          <h3 className="text-sm font-semibold text-white mb-3">
            Directional Escape Ordering
          </h3>
          <div className="space-y-2 max-h-[240px] overflow-y-auto pr-1">
            {detail.escape_edges.map((edge, idx) => (
              <div
                key={idx}
                className="rounded-lg bg-obsidian/70 border border-slate-800 p-2.5 text-xs font-mono"
              >
                <div className="flex items-center justify-between">
                  <span className="flex items-center gap-1.5 text-white font-semibold">
                    {edge.from_state}
                    <ArrowRight className="w-3 h-3 text-cyan-400" />
                    {edge.to_state}
                  </span>
                  <span
                    className={`px-1.5 py-0.5 rounded text-[10px] border ${
                      edge.causal_role === "permissive_step"
                        ? "bg-amber-500/15 border-amber-500/35 text-amber-300"
                        : edge.causal_role === "compensatory_lock"
                        ? "bg-emerald-500/15 border-emerald-500/35 text-emerald-300"
                        : "bg-orange-500/15 border-orange-500/35 text-orange-300"
                    }`}
                  >
                    {edge.causal_role}
                  </span>
                </div>
                <div className="mt-1 flex justify-between text-[11px] text-slate-400">
                  <span>hazard={edge.outgoing_hazard.toFixed(4)}</span>
                  <span>J_ness={edge.net_flux_ness.toFixed(4)}</span>
                  <span>ω_C4={edge.epistatic_curl_share.toFixed(3)}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};
