import React, { useMemo } from "react";
import { Download, GitBranch } from "lucide-react";
import { apiClient } from "../api/client";

interface TreeNode {
  name: string;
  length: number;
  children: TreeNode[];
}

interface LayoutNode {
  node: TreeNode;
  x: number;
  y: number;
  children: LayoutNode[];
}

function parseNewick(nwk: string): TreeNode | null {
  const s = nwk.trim();
  if (!s) return null;
  let pos = 0;

  function parseSubtree(): TreeNode {
    const children: TreeNode[] = [];
    if (s[pos] === "(") {
      pos++;
      children.push(parseSubtree());
      while (s[pos] === ",") {
        pos++;
        children.push(parseSubtree());
      }
      if (s[pos] === ")") pos++;
    }
    let name = "";
    while (pos < s.length && ![",", ")", ":", ";"].includes(s[pos])) {
      name += s[pos++];
    }
    let length = 0.01;
    if (s[pos] === ":") {
      pos++;
      let numStr = "";
      while (pos < s.length && ![",", ")", ";"].includes(s[pos])) {
        numStr += s[pos++];
      }
      const parsed = Number.parseFloat(numStr);
      if (Number.isFinite(parsed)) length = Math.max(parsed, 1e-5);
    }
    return { name: name.trim(), length, children };
  }

  return parseSubtree();
}

function countTips(node: TreeNode): number {
  if (node.children.length === 0) return 1;
  return node.children.reduce((acc, c) => acc + countTips(c), 0);
}

function maxBranchSum(node: TreeNode): number {
  if (node.children.length === 0) return node.length;
  return node.length + Math.max(...node.children.map(maxBranchSum));
}

export const TreeExplorer: React.FC<{
  jobId: string;
  newickStr: string | null;
}> = ({ jobId, newickStr }) => {
  const layout = useMemo(() => {
    if (!newickStr) return null;
    const root = parseNewick(newickStr);
    if (!root) return null;

    const totalTips = countTips(root);
    const maxLen = Math.max(maxBranchSum(root), 1e-4);
    const width = 820;
    const height = Math.min(2600, Math.max(360, totalTips * 11));
    const padX = 28;
    const padRight = 130;
    const padY = 20;
    const drawW = width - padX - padRight;
    const drawH = height - 2 * padY;

    let tipCounter = 0;
    function assign(n: TreeNode, depthLen: number): LayoutNode {
      const x = padX + (depthLen / maxLen) * drawW;
      if (n.children.length === 0) {
        const y =
          padY +
          (totalTips > 1 ? (tipCounter / (totalTips - 1)) * drawH : drawH / 2);
        tipCounter++;
        return { node: n, x, y, children: [] };
      }
      const kids = n.children.map((c) => assign(c, depthLen + c.length));
      const y = (kids[0].y + kids[kids.length - 1].y) / 2;
      return { node: n, x, y, children: kids };
    }

    const laidRoot = assign(root, 0);
    return { laidRoot, width, height, totalTips, maxLen };
  }, [newickStr]);

  if (!layout) {
    return (
      <div className="rounded-2xl border border-dashed border-slate-700 bg-panel/60 p-12 text-center text-xs text-slate-400">
        Resolved Newick phylogeny unavailable for this run.
      </div>
    );
  }

  const lines: Array<{ x1: number; y1: number; x2: number; y2: number; key: string }> = [];
  const tips: Array<{ x: number; y: number; name: string }> = [];

  function collect(cur: LayoutNode, prefix: string) {
    if (cur.children.length === 0) {
      tips.push({ x: cur.x, y: cur.y, name: cur.node.name });
      return;
    }
    const yTop = cur.children[0].y;
    const yBot = cur.children[cur.children.length - 1].y;
    lines.push({ x1: cur.x, y1: yTop, x2: cur.x, y2: yBot, key: `v-${prefix}` });
    cur.children.forEach((ch, idx) => {
      lines.push({
        x1: cur.x,
        y1: ch.y,
        x2: ch.x,
        y2: ch.y,
        key: `h-${prefix}-${idx}`,
      });
      collect(ch, `${prefix}-${idx}`);
    });
  }
  collect(layout.laidRoot, "r");

  const showLabels = layout.totalTips <= 160;

  return (
    <div className="rounded-2xl border border-slate-800 bg-panel p-5 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <GitBranch className="w-4 h-4 text-cyan-400" />
          <div>
            <h2 className="text-sm font-semibold text-white">
              Rooted Phylogenetic Backbone ({layout.totalTips} tips)
            </h2>
            <p className="text-xs font-mono text-slate-400">
              Max root-to-tip distance: {layout.maxLen.toFixed(4)} substitutions/site
            </p>
          </div>
        </div>
        <a
          href={apiClient.downloadUrl(jobId, "resolved_nwk")}
          className="px-3 py-1.5 rounded-lg bg-surface hover:bg-slate-800 border border-slate-700 text-xs font-mono text-cyan-300 flex items-center gap-1.5"
        >
          <Download className="w-3.5 h-3.5" />
          Download .NWK
        </a>
      </div>

      <div className="max-h-[560px] overflow-auto rounded-xl bg-obsidian border border-slate-800 p-3">
        <svg
          viewBox={`0 0 ${layout.width} ${layout.height}`}
          className="w-full h-auto"
        >
          {lines.map((ln) => (
            <line
              key={ln.key}
              x1={ln.x1}
              y1={ln.y1}
              x2={ln.x2}
              y2={ln.y2}
              stroke="#334155"
              strokeWidth={1.25}
            />
          ))}
          {tips.map((t, idx) => (
            <g key={idx}>
              <circle cx={t.x} cy={t.y} r={2.2} fill="#22d3ee" />
              {showLabels && (
                <text
                  x={t.x + 6}
                  y={t.y + 3}
                  className="fill-slate-400 text-[9px] font-mono"
                >
                  {t.name}
                </text>
              )}
            </g>
          ))}
        </svg>
      </div>
    </div>
  );
};
