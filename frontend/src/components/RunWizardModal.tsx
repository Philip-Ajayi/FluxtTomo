import React, { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { FileUp, Sliders, X } from "lucide-react";
import type { JobCreateForm, ModelMode } from "../types/fluxtomo";

interface RunWizardModalProps {
  open: boolean;
  onClose: () => void;
  onSubmit: (
    fasta: File,
    params: JobCreateForm,
    treeFile: File | null,
    pdbFile: File | null
  ) => Promise<void>;
}

export const RunWizardModal: React.FC<RunWizardModalProps> = ({
  open,
  onClose,
  onSubmit,
}) => {
  const [title, setTitle] = useState("Viral Spike Epistatic Scan");
  const [mode, setMode] = useState<ModelMode>("viral_codon_nt");
  const [fastaFile, setFastaFile] = useState<File | null>(null);
  const [treeFile, setTreeFile] = useState<File | null>(null);
  const [pdbFile, setPdbFile] = useState<File | null>(null);
  const [fastaPreview, setFastaPreview] = useState<string>("");

  const [maxStates, setMaxStates] = useState(12);
  const [pairsPerSite, setPairsPerSite] = useState(15);
  const [emRounds, setEmRounds] = useState(3);
  const [raoSamples, setRaoSamples] = useState(8);
  const [bootstrapReps, setBootstrapReps] = useState(40);
  const [kappa, setKappa] = useState(3.5);
  const [apobecBias, setApobecBias] = useState(2.0);
  const [usePlm, setUsePlm] = useState(true);
  const [runPotts, setRunPotts] = useState(true);
  const [runExternal, setRunExternal] = useState(false);
  const [runOpenMM, setRunOpenMM] = useState(false);
  const [chainId, setChainId] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleFastaPick = async (file: File | null) => {
    setFastaFile(file);
    setError(null);
    if (!file) {
      setFastaPreview("");
      return;
    }
    const slice = await file.slice(0, 1200).text();
    const seqCountGuess = (slice.match(/^>/gm) || []).length;
    setFastaPreview(
      `${file.name} (${(file.size / 1024).toFixed(1)} KB, >=${seqCountGuess} headers in preview)`
    );
    if (title === "Viral Spike Epistatic Scan") {
      setTitle(file.name.replace(/\.(fasta|fa|fna|faa|aln)$/i, ""));
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!fastaFile) {
      setError("Please attach a FASTA alignment or unaligned sequence set.");
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      await onSubmit(
        fastaFile,
        {
          title: title.trim() || fastaFile.name,
          mode,
          max_active_states: maxStates,
          max_screened_pairs_per_site: pairsPerSite,
          em_rounds: emRounds,
          rao_teh_samples_per_round: raoSamples,
          use_global_kinetic_plm: usePlm,
          bootstrap_reps: bootstrapReps,
          transition_transversion_ratio: kappa,
          apobec_ct_bias: apobecBias,
          run_potts_baseline: runPotts,
          run_external_baselines: runExternal,
          openmm_relax_structure: runOpenMM,
          chain_id: chainId.trim() ? chainId.trim() : undefined,
        },
        treeFile,
        pdbFile
      );
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to launch FluxTomo job");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4"
        >
          <motion.div
            initial={{ scale: 0.96, y: 12, opacity: 0 }}
            animate={{ scale: 1, y: 0, opacity: 1 }}
            exit={{ scale: 0.96, y: 12, opacity: 0 }}
            className="w-full max-w-2xl bg-panel border border-slate-700/80 rounded-2xl shadow-2xl overflow-hidden"
          >
            <div className="px-6 py-4 border-b border-slate-800 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Sliders className="w-4 h-4 text-cyan-400" />
                <h2 className="text-sm font-semibold text-white">
                  Configure Non-Equilibrium Flux Tomography
                </h2>
              </div>
              <button
                onClick={onClose}
                className="text-slate-400 hover:text-white transition"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <form onSubmit={handleSubmit} className="p-6 space-y-5 max-h-[82vh] overflow-y-auto">
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div>
                  <label className="block text-xs font-medium text-slate-300 mb-1">
                    Run Name
                  </label>
                  <input
                    type="text"
                    value={title}
                    onChange={(e) => setTitle(e.target.value)}
                    className="w-full rounded-lg bg-obsidian border border-slate-700 px-3 py-2 text-xs text-white focus:border-cyan-400 focus:outline-none"
                  />
                </div>

                <div>
                  <label className="block text-xs font-medium text-slate-300 mb-1">
                    Evolutionary Graph Regime
                  </label>
                  <select
                    value={mode}
                    onChange={(e) => {
                      const nextMode = e.target.value as ModelMode;
                      setMode(nextMode);
                      setMaxStates(nextMode === "viral_codon_nt" ? 12 : 20);
                    }}
                    className="w-full rounded-lg bg-obsidian border border-slate-700 px-3 py-2 text-xs text-white focus:border-cyan-400 focus:outline-none"
                  >
                    <option value="viral_codon_nt">
                      Viral Codon 1-nt Graph (SARS-CoV-2 / H3N2 / HIV-1)
                    </option>
                    <option value="protein_aa">
                      Protein Amino-Acid Complex (LG Prior / DMS)
                    </option>
                  </select>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                <label className="cursor-pointer rounded-xl border border-dashed border-cyan-500/40 bg-obsidian/70 hover:bg-surface/60 p-3 flex flex-col gap-1 transition">
                  <div className="flex items-center gap-1.5 text-xs font-medium text-cyan-300">
                    <FileUp className="w-3.5 h-3.5" />
                    FASTA (Required)
                  </div>
                  <span className="text-[11px] font-mono text-slate-400 truncate">
                    {fastaPreview || "AA or in-frame coding DNA .fasta"}
                  </span>
                  <input
                    type="file"
                    accept=".fasta,.fa,.fna,.faa,.aln,.txt"
                    className="hidden"
                    onChange={(e) => void handleFastaPick(e.target.files?.[0] ?? null)}
                  />
                </label>

                <label className="cursor-pointer rounded-xl border border-dashed border-slate-700 hover:border-slate-500 bg-obsidian/70 p-3 flex flex-col gap-1 transition">
                  <div className="flex items-center gap-1.5 text-xs font-medium text-slate-200">
                    <FileUp className="w-3.5 h-3.5 text-slate-400" />
                    Newick Tree (Optional)
                  </div>
                  <span className="text-[11px] font-mono text-slate-400 truncate">
                    {treeFile ? treeFile.name : "Auto IQ-TREE2 / TreeTime / NJ"}
                  </span>
                  <input
                    type="file"
                    accept=".nwk,.newick,.tree,.treefile,.tre"
                    className="hidden"
                    onChange={(e) => setTreeFile(e.target.files?.[0] ?? null)}
                  />
                </label>

                <label className="cursor-pointer rounded-xl border border-dashed border-slate-700 hover:border-slate-500 bg-obsidian/70 p-3 flex flex-col gap-1 transition">
                  <div className="flex items-center gap-1.5 text-xs font-medium text-slate-200">
                    <FileUp className="w-3.5 h-3.5 text-slate-400" />
                    PDB / mmCIF (Optional)
                  </div>
                  <span className="text-[11px] font-mono text-slate-400 truncate">
                    {pdbFile ? pdbFile.name : "Maps Φ, C4 EPR & MJ96 ΔΔG"}
                  </span>
                  <input
                    type="file"
                    accept=".pdb,.cif,.mmcif"
                    className="hidden"
                    onChange={(e) => setPdbFile(e.target.files?.[0] ?? null)}
                  />
                </label>
              </div>

              <div className="rounded-xl bg-obsidian/60 border border-slate-800 p-4 grid grid-cols-2 md:grid-cols-3 gap-4">
                <div>
                  <label className="block text-[11px] font-mono text-slate-400 mb-1">
                    Max Active States (q_eff)
                  </label>
                  <input
                    type="number"
                    min={2}
                    max={20}
                    value={maxStates}
                    onChange={(e) => setMaxStates(Number(e.target.value))}
                    className="w-full rounded bg-surface border border-slate-700 px-2.5 py-1.5 text-xs font-mono text-white"
                  />
                </div>
                <div>
                  <label className="block text-[11px] font-mono text-slate-400 mb-1">
                    Screened Pairs / Site
                  </label>
                  <input
                    type="number"
                    min={2}
                    max={60}
                    value={pairsPerSite}
                    onChange={(e) => setPairsPerSite(Number(e.target.value))}
                    className="w-full rounded bg-surface border border-slate-700 px-2.5 py-1.5 text-xs font-mono text-white"
                  />
                </div>
                <div>
                  <label className="block text-[11px] font-mono text-slate-400 mb-1">
                    Coupled EM Rounds
                  </label>
                  <input
                    type="number"
                    min={1}
                    max={8}
                    value={emRounds}
                    onChange={(e) => setEmRounds(Number(e.target.value))}
                    className="w-full rounded bg-surface border border-slate-700 px-2.5 py-1.5 text-xs font-mono text-white"
                  />
                </div>
                <div>
                  <label className="block text-[11px] font-mono text-slate-400 mb-1">
                    Rao-Teh Draws / Round
                  </label>
                  <input
                    type="number"
                    min={2}
                    max={32}
                    value={raoSamples}
                    onChange={(e) => setRaoSamples(Number(e.target.value))}
                    className="w-full rounded bg-surface border border-slate-700 px-2.5 py-1.5 text-xs font-mono text-white"
                  />
                </div>
                <div>
                  <label className="block text-[11px] font-mono text-slate-400 mb-1">
                    Bootstrap CI Reps
                  </label>
                  <input
                    type="number"
                    min={0}
                    max={200}
                    step={10}
                    value={bootstrapReps}
                    onChange={(e) => setBootstrapReps(Number(e.target.value))}
                    className="w-full rounded bg-surface border border-slate-700 px-2.5 py-1.5 text-xs font-mono text-white"
                  />
                </div>
                <div>
                  <label className="block text-[11px] font-mono text-slate-400 mb-1">
                    PDB Chain ID (Auto)
                  </label>
                  <input
                    type="text"
                    maxLength={4}
                    placeholder="Auto"
                    value={chainId}
                    onChange={(e) => setChainId(e.target.value)}
                    className="w-full rounded bg-surface border border-slate-700 px-2.5 py-1.5 text-xs font-mono text-white"
                  />
                </div>
              </div>

              {mode === "viral_codon_nt" && (
                <div className="rounded-xl bg-obsidian/60 border border-slate-800 p-4 grid grid-cols-2 gap-4">
                  <div>
                    <label className="block text-[11px] font-mono text-slate-400 mb-1">
                      Ts/Tv Ratio κ ({kappa.toFixed(1)})
                    </label>
                    <input
                      type="range"
                      min={0.5}
                      max={10}
                      step={0.5}
                      value={kappa}
                      onChange={(e) => setKappa(Number(e.target.value))}
                      className="w-full accent-cyan-400"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] font-mono text-slate-400 mb-1">
                      APOBEC3 C→T Bias ({apobecBias.toFixed(1)})
                    </label>
                    <input
                      type="range"
                      min={1.0}
                      max={8.0}
                      step={0.5}
                      value={apobecBias}
                      onChange={(e) => setApobecBias(Number(e.target.value))}
                      className="w-full accent-violet-400"
                    />
                  </div>
                </div>
              )}

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs text-slate-300">
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={usePlm}
                    onChange={(e) => setUsePlm(e.target.checked)}
                    className="rounded border-slate-600 bg-obsidian text-cyan-400"
                  />
                  Global Kinetic PLM (suppress chains)
                </label>
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={runPotts}
                    onChange={(e) => setRunPotts(e.target.checked)}
                    className="rounded border-slate-600 bg-obsidian text-cyan-400"
                  />
                  Equilibrium Potts Baseline
                </label>
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={runExternal}
                    onChange={(e) => setRunExternal(e.target.checked)}
                    className="rounded border border-slate-600 bg-obsidian text-cyan-400"
                  />
                  Undirected MI + HyPhy + IQ-TREE2 NONREV
                </label>
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={runOpenMM}
                    onChange={(e) => setRunOpenMM(e.target.checked)}
                    className="rounded border border-slate-600 bg-obsidian text-cyan-400"
                  />
                  OpenMM AMBER14 CPU Energy (if installed)
                </label>
              </div>

              {error && (
                <div className="rounded-lg bg-rose-500/15 border border-rose-500/40 px-3 py-2 text-xs text-rose-200">
                  {error}
                </div>
              )}

              <div className="flex justify-end gap-3 pt-2 border-t border-slate-800">
                <button
                  type="button"
                  onClick={onClose}
                  className="px-4 py-2 rounded-lg text-xs text-slate-300 hover:bg-slate-800 transition"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={submitting}
                  className="px-5 py-2 rounded-lg bg-cyan-500 hover:bg-cyan-400 disabled:opacity-50 text-slate-950 font-semibold text-xs transition"
                >
                  {submitting ? "Submitting..." : "Launch Tomography"}
                </button>
              </div>
            </form>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
};
