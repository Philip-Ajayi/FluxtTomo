import React, { useEffect, useRef, useState } from "react";
import * as $3Dmol from "3dmol";
import { Download, RotateCcw, RotateCw } from "lucide-react";
import { apiClient } from "../api/client";
import type { PairSummary, StructurePayload } from "../types/fluxtomo";

interface StructureViewer3DProps {
  jobId: string;
  structure: StructurePayload | null;
  topPairs: PairSummary[];
  selectedPair: [number, number] | null;
}

type ColorField = "c4_epr" | "folding_energy";

function toHexColor(t: number, mode: ColorField): string {
  const x = Math.max(0, Math.min(1, t));
  if (mode === "c4_epr") {
    const r = Math.round(35 + x * 215);
    const g = Math.round(65 + (x < 0.5 ? x * 210 : (1 - x) * 210));
    const b = Math.round(180 * (1 - x) + 38);
    return `#${r.toString(16).padStart(2, "0")}${g.toString(16).padStart(2, "0")}${b
      .toString(16)
      .padStart(2, "0")}`;
  }
  const r = Math.round(34 + x * 145);
  const g = Math.round(211 * (1 - x) + 65 * x);
  const b = Math.round(238 * (1 - x) + 245 * x);
  return `#${r.toString(16).padStart(2, "0")}${g.toString(16).padStart(2, "0")}${b
    .toString(16)
    .padStart(2, "0")}`;
}

export const StructureViewer3D: React.FC<StructureViewer3DProps> = ({
  jobId,
  structure,
  topPairs,
  selectedPair,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const viewerRef = useRef<$3Dmol.GLViewer | null>(null);
  const [colorField, setColorField] = useState<ColorField>("c4_epr");
  const [spinning, setSpinning] = useState<boolean>(false);
  const [webglError, setWebglError] = useState<string | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || !structure) return;

    try {
      setWebglError(null);
      el.innerHTML = "";
      const mol =
        ($3Dmol as unknown as { default?: typeof $3Dmol }).default ?? $3Dmol;
      const viewer = mol.createViewer(el, {
        backgroundColor: "#070b12",
        antialias: true,
      });
      viewerRef.current = viewer;
  
      viewer.addModel(structure.pdb_text, "pdb");
      viewer.setStyle({}, { cartoon: { color: "#1e293b", opacity: 0.9 } });
  
      const arr =
        colorField === "c4_epr"
          ? structure.site_c4_epr
          : structure.site_folding_energy;
      const minV = Math.min(...arr, 0);
      const maxV = Math.max(...arr, 1e-6);
      const span = Math.max(maxV - minV, 1e-6);
  
      Object.entries(structure.msa_to_resnum).forEach(([msaStr, rnum]) => {
        const msaIdx = Number(msaStr);
        const val = arr[msaIdx] ?? 0;
        const t = (val - minV) / span;
        viewer.setStyle(
          { chain: structure.chain_id, resi: rnum },
          { cartoon: { color: toHexColor(t, colorField) } }
        );
      });
  
      topPairs.slice(0, 8).forEach((pair) => {
        const r1 = structure.msa_to_resnum[String(pair.site_i)];
        const r2 = structure.msa_to_resnum[String(pair.site_j)];
        if (r1 === undefined || r2 === undefined) return;
        const c1 = structure.res_coords_ca[String(r1)];
        const c2 = structure.res_coords_ca[String(r2)];
        if (!c1 || !c2) return;
  
        const isSel =
          selectedPair &&
          ((selectedPair[0] === pair.site_i && selectedPair[1] === pair.site_j) ||
            (selectedPair[0] === pair.site_j && selectedPair[1] === pair.site_i));
  
        viewer.addCylinder({
          start: { x: c1[0], y: c1[1], z: c1[2] },
          end: { x: c2[0], y: c2[1], z: c2[2] },
          radius: isSel ? 0.42 : 0.2,
          color: isSel ? "#22d3ee" : "#fb923c",
          dashed: !isSel,
          dashLength: 0.7,
          gapLength: 0.45,
          opacity: isSel ? 0.98 : 0.8,
        });
  
        if (isSel) {
          viewer.setStyle(
            { chain: structure.chain_id, resi: [r1, r2] },
            {
              cartoon: { color: "#22d3ee" },
              stick: { color: "#22d3ee", radius: 0.22 },
            }
          );
        }
      });
  
      viewer.zoomTo();
      viewer.spin(spinning ? "y" : false, 0.5);
      viewer.render();
  
      const ro = new ResizeObserver(() => {
        viewer.resize();
        viewer.render();
      });
      ro.observe(el);
  
      return () => {
        ro.disconnect();
        viewer.clear();
        viewerRef.current = null;
      };
    } catch (err) {
      setWebglError(err instanceof Error ? err.message : "WebGL unavailable");
      viewerRef.current = null;
    }
  }, [structure, colorField, topPairs, selectedPair, spinning]);

  if (!structure) {
    return (
      <div className="rounded-2xl border border-dashed border-slate-700 bg-panel/60 p-12 text-center text-xs text-slate-400">
        No PDB or mmCIF structure was attached to this run. Upload a structure in a new run or launch a curated Gillespie preset to paint C4 Red-Queen conflict onto 3D coordinates.
      </div>
    );
  }

  return (
    <div className="rounded-2xl border border-slate-800 bg-panel p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-white">
            3D Structural Flux Mapping — Chain {structure.chain_id}
          </h2>
          <p className="text-xs text-slate-400">
            Residues colored by Hodge field; dashed orange arcs mark top C4 Red-Queen epistatic bridges.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {structure.stability_spearman_rho !== null && (
            <span className="px-2.5 py-1 rounded bg-cyan-500/10 border border-cyan-500/30 text-[11px] font-mono text-cyan-200">
              MJ96 ΔΔG ρ={structure.stability_spearman_rho.toFixed(3)}
            </span>
          )}
          {structure.openmm_native_energy_kj !== null && (
            <span className="px-2.5 py-1 rounded bg-emerald-500/10 border border-emerald-500/30 text-[11px] font-mono text-emerald-200">
              OpenMM={structure.openmm_native_energy_kj.toFixed(0)} kJ/mol
            </span>
          )}
          <button
            onClick={() => setColorField("c4_epr")}
            className={`px-2.5 py-1 rounded text-[11px] font-mono border transition ${
              colorField === "c4_epr"
                ? "bg-orange-500/20 border-orange-400/50 text-orange-200"
                : "bg-obsidian border-slate-700 text-slate-300"
            }`}
          >
            Paint C4 Entropy Rate
          </button>
          <button
            onClick={() => setColorField("folding_energy")}
            className={`px-2.5 py-1 rounded text-[11px] font-mono border transition ${
              colorField === "folding_energy"
                ? "bg-cyan-500/20 border-cyan-400/50 text-cyan-200"
                : "bg-obsidian border-slate-700 text-slate-300"
            }`}
          >
            Paint Folding Energy E
          </button>
          <button
            onClick={() => setSpinning((s) => !s)}
            className={`px-2.5 py-1 rounded text-[11px] font-mono border flex items-center gap-1 transition ${
              spinning
                ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-300"
                : "bg-obsidian border-slate-700 text-slate-300"
            }`}
          >
            <RotateCw className="w-3.5 h-3.5" />
            Spin
          </button>
          <button
            onClick={() => viewerRef.current?.zoomTo(undefined, 300)}
            className="px-2.5 py-1 rounded text-[11px] font-mono bg-obsidian border border-slate-700 text-slate-300 hover:text-white flex items-center gap-1"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset View
          </button>
        </div>
      </div>

      {webglError && (
        <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
          3D viewer unavailable: {webglError}
        </div>
      )}

      <div
        ref={containerRef}
        className="relative w-full h-[460px] rounded-xl border border-slate-800 bg-obsidian overflow-hidden"
      />

      <div className="flex flex-wrap items-center justify-between gap-3 text-xs font-mono">
        <span className="text-slate-400">
          Mapped {Object.keys(structure.msa_to_resnum).length} MSA columns to PDB coordinates.
        </span>
        <div className="flex flex-wrap gap-2">
          <a
            href={apiClient.downloadUrl(jobId, "annotated_pdb")}
            className="px-2.5 py-1 rounded bg-surface hover:bg-slate-800 border border-slate-700 text-slate-200 flex items-center gap-1.5"
          >
            <Download className="w-3 h-3" />
            Annotated .PDB
          </a>
          <a
            href={apiClient.downloadUrl(jobId, "pymol_pml")}
            className="px-2.5 py-1 rounded bg-surface hover:bg-slate-800 border border-slate-700 text-orange-300 flex items-center gap-1.5"
          >
            <Download className="w-3 h-3" />
            PyMOL .PML
          </a>
          <a
            href={apiClient.downloadUrl(jobId, "chimerax_cxc")}
            className="px-2.5 py-1 rounded bg-surface hover:bg-slate-800 border border-slate-700 text-cyan-300 flex items-center gap-1.5"
          >
            <Download className="w-3 h-3" />
            ChimeraX .CXC
          </a>
        </div>
      </div>
    </div>
  );
};
