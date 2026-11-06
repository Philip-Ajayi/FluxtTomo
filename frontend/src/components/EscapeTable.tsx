import React, { useMemo, useState } from "react";
import { Download, Search } from "lucide-react";
import { apiClient } from "../api/client";
import type { PairSummary } from "../types/fluxtomo";

interface EscapeTableProps {
  jobId: string;
  pairs: PairSummary[];
  onInspectPair: (siteI: number, siteJ: number) => void;
}

export const EscapeTable: React.FC<EscapeTableProps> = ({
  jobId,
  pairs,
  onInspectPair,
}) => {
  const [query, setQuery] = useState("");
  const [onlyDirect, setOnlyDirect] = useState(false);

  const filtered = useMemo(() => {
    const q = query.trim();
    return pairs.filter((p) => {
      if (onlyDirect && !p.is_direct) return false;
      if (!q) return true;
      return `${p.site_i},${p.site_j}`.includes(q) || `${p.site_i} ${p.site_j}`.includes(q);
    });
  }, [pairs, query, onlyDirect]);

  return (
    <div className="rounded-2xl border border-slate-800 bg-panel p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-white">
            Full Tomography Table ({filtered.length} / {pairs.length} pairs)
          </h2>
          <p className="text-xs text-slate-400">
            Click any row to open its K_qi ◻ K_qj flux complex and directional escape cascade.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-slate-500 absolute left-2.5 top-2.5" />
            <input
              type="text"
              placeholder="Filter site index..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              className="pl-8 pr-3 py-1.5 rounded-lg bg-obsidian border border-slate-700 text-xs font-mono text-white focus:border-cyan-400 focus:outline-none"
            />
          </div>

          <label className="flex items-center gap-1.5 text-xs font-mono text-slate-300 px-2.5 py-1.5 rounded-lg bg-obsidian border border-slate-700 cursor-pointer">
            <input
              type="checkbox"
              checked={onlyDirect}
              onChange={(e) => setOnlyDirect(e.target.checked)}
              className="rounded border-slate-600"
            />
            Direct PLM Only
          </label>

          <a
            href={apiClient.downloadUrl(jobId, "pairs_tsv")}
            className="px-2.5 py-1.5 rounded-lg bg-surface hover:bg-slate-800 border border-slate-700 text-xs font-mono text-slate-200 flex items-center gap-1.5"
          >
            <Download className="w-3.5 h-3.5" />
            Pairs .TSV
          </a>
          <a
            href={apiClient.downloadUrl(jobId, "h5")}
            className="px-2.5 py-1.5 rounded-lg bg-surface hover:bg-slate-800 border border-slate-700 text-xs font-mono text-cyan-300 flex items-center gap-1.5"
          >
            <Download className="w-3.5 h-3.5" />
            Archive .H5
          </a>
        </div>
      </div>

      <div className="overflow-x-auto rounded-xl border border-slate-800">
        <table className="w-full text-left border-collapse text-xs font-mono">
          <thead>
            <tr className="bg-obsidian text-slate-400 border-b border-slate-800">
              <th className="py-2.5 px-3">Pair</th>
              <th className="py-2.5 px-3">Coupling</th>
              <th className="py-2.5 px-3 text-right">C4 EPR (G)</th>
              <th className="py-2.5 px-3 text-right">90% Poisson CI</th>
              <th className="py-2.5 px-3 text-right">Single EPR (H1)</th>
              <th className="py-2.5 px-3 text-right">Direct PLM</th>
              <th className="py-2.5 px-3 text-right">Valley</th>
              <th className="py-2.5 px-3 text-right">β1</th>
              <th className="py-2.5 px-3 text-right">Directionality</th>
            </tr>
          </thead>
          <tbody>
            {filtered.slice(0, 150).map((row) => (
              <tr
                key={`${row.site_i}-${row.site_j}`}
                onClick={() => onInspectPair(row.site_i, row.site_j)}
                className="border-b border-slate-800/60 hover:bg-cyan-500/10 cursor-pointer transition"
              >
                <td className="py-2 px-3 text-white font-semibold">
                  ({row.site_i}, {row.site_j})
                </td>
                <td className="py-2 px-3">
                  {row.is_direct ? (
                    <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30 text-[10px]">
                      DIRECT
                    </span>
                  ) : (
                    <span className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-400 text-[10px]">
                      CHAIN
                    </span>
                  )}
                </td>
                <td className="py-2 px-3 text-right text-orange-300 font-semibold">
                  {row.schnakenberg_C4_G.toFixed(5)}
                </td>
                <td className="py-2 px-3 text-right text-slate-400">
                  [{row.c4_epr_ci_low.toFixed(4)}, {row.c4_epr_ci_high.toFixed(4)}]
                </td>
                <td className="py-2 px-3 text-right text-violet-300">
                  {row.schnakenberg_single_G.toFixed(5)}
                </td>
                <td className="py-2 px-3 text-right text-emerald-300">
                  {row.direct_plm_score.toFixed(4)}
                </td>
                <td className="py-2 px-3 text-right text-cyan-300">
                  {row.valley_bottleneck_score.toFixed(2)}
                </td>
                <td className="py-2 px-3 text-right text-slate-300">
                  {row.viable_betti_1}
                </td>
                <td className="py-2 px-3 text-right text-slate-200">
                  {(row.flux_directionality * 100).toFixed(1)}%
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
