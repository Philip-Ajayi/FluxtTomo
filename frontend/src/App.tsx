import React, { useCallback, useEffect, useState } from "react";
import { apiClient } from "./api/client";
import { BenchmarkView } from "./components/BenchmarkView";
import { ComplexInspector } from "./components/ComplexInspector";
import { EscapeTable } from "./components/EscapeTable";
import { FluxHeatmapCanvas } from "./components/FluxHeatmapCanvas";
import { LayoutShell, type WorkspaceTab } from "./components/LayoutShell";
import { RunWizardModal } from "./components/RunWizardModal";
import { StructureViewer3D } from "./components/StructureViewer3D";
import { TelemetryHUD } from "./components/TelemetryHUD";
import { TreeExplorer } from "./components/TreeExplorer";
import { useJobTelemetry } from "./hooks/useJobTelemetry";
import type {
  HealthStatus,
  JobCreateForm,
  JobRecord,
  PairComplexDetail,
  PresetInfo,
  RunResults,
  StructurePayload,
} from "./types/fluxtomo";

export const App: React.FC = () => {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [presets, setPresets] = useState<PresetInfo[]>([]);
  const [jobs, setJobs] = useState<JobRecord[]>([]);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<WorkspaceTab>("matrix");
  const [wizardOpen, setWizardOpen] = useState(false);
  const [launchingPreset, setLaunchingPreset] = useState<string | null>(null);

  const [results, setResults] = useState<RunResults | null>(null);
  const [structure, setStructure] = useState<StructurePayload | null>(null);
  const [selectedPair, setSelectedPair] = useState<[number, number] | null>(null);
  const [pairDetail, setPairDetail] = useState<PairComplexDetail | null>(null);
  const [loadingPair, setLoadingPair] = useState(false);

  const refreshAll = useCallback(async () => {
    try {
      const [h, p, j] = await Promise.all([
        apiClient.getHealth(),
        apiClient.listPresets(),
        apiClient.listJobs(),
      ]);
      setHealth(h);
      setPresets(p);
      setJobs(j);
      if (j.length > 0 && !selectedJobId) {
        setSelectedJobId(j[0].job_id);
      }
    } catch {
      // Backend unavailable on initial boot
    }
  }, [selectedJobId]);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  const activeJob = jobs.find((j) => j.job_id === selectedJobId) ?? null;

  const loadCompletedArtifacts = useCallback(async (jobId: string) => {
    try {
      const res = await apiClient.getJobResults(jobId);
      setResults(res);
      if (res.pair_summary.length > 0) {
        const top = res.pair_summary[0];
        setSelectedPair([top.site_i, top.site_j]);
      } else {
        setSelectedPair(null);
        setPairDetail(null);
      }
      if (res.job.has_structure) {
        const struct = await apiClient.getStructure(jobId);
        setStructure(struct);
      } else {
        setStructure(null);
      }
    } catch {
      setResults(null);
      setStructure(null);
    }
  }, []);

  const handleJobDone = useCallback(
    async (jobId: string) => {
      const updatedJobs = await apiClient.listJobs();
      setJobs(updatedJobs);
      const doneJob = updatedJobs.find((j) => j.job_id === jobId);
      if (doneJob && doneJob.status === "completed") {
        await loadCompletedArtifacts(jobId);
      }
    },
    [loadCompletedArtifacts]
  );

  const { liveMsg, history } = useJobTelemetry(activeJob, handleJobDone);

  useEffect(() => {
    if (!activeJob) {
      setResults(null);
      setStructure(null);
      setPairDetail(null);
      return;
    }
    if (activeJob.status === "completed") {
      void loadCompletedArtifacts(activeJob.job_id);
    } else {
      setResults(null);
      setStructure(null);
      setPairDetail(null);
    }
  }, [activeJob?.job_id, activeJob?.status, loadCompletedArtifacts]);

  useEffect(() => {
    if (!selectedJobId || !selectedPair || activeJob?.status !== "completed") {
      return;
    }
    let cancelled = false;
    setLoadingPair(true);
    apiClient
      .getPairDetail(selectedJobId, selectedPair[0], selectedPair[1])
      .then((d) => {
        if (!cancelled) setPairDetail(d);
      })
      .catch(() => {
        if (!cancelled) setPairDetail(null);
      })
      .finally(() => {
        if (!cancelled) setLoadingPair(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedJobId, selectedPair, activeJob?.status]);

  const handleCreateJob = async (
    fasta: File,
    params: JobCreateForm,
    treeFile: File | null,
    pdbFile: File | null
  ) => {
    const job = await apiClient.createJob(fasta, params, treeFile, pdbFile);
    setJobs((prev) => [job, ...prev]);
    setSelectedJobId(job.job_id);
    setActiveTab("matrix");
  };

  const handleLaunchPreset = async (presetId: string) => {
    setLaunchingPreset(presetId);
    try {
      const job = await apiClient.runPreset(presetId);
      setJobs((prev) => [job, ...prev]);
      setSelectedJobId(job.job_id);
      setActiveTab("matrix");
    } finally {
      setLaunchingPreset(null);
    }
  };

  const handleDeleteJob = async (jobId: string) => {
    await apiClient.deleteJob(jobId);
    const next = jobs.filter((j) => j.job_id !== jobId);
    setJobs(next);
    if (selectedJobId === jobId) {
      setSelectedJobId(next[0]?.job_id ?? null);
    }
  };

  const handleSelectPairFromMatrix = (si: number, sj: number) => {
    setSelectedPair([si, sj]);
    setActiveTab("complex");
  };

  const topC4 = results?.pair_summary[0]?.schnakenberg_C4_G ?? 0;
  const maxSingle = results
    ? Math.max(...results.pair_summary.map((p) => p.schnakenberg_single_G), 0)
    : 0;
  const directCount = results
    ? results.pair_summary.filter((p) => p.is_direct).length
    : 0;

  return (
    <LayoutShell
      health={health}
      jobs={jobs}
      presets={presets}
      selectedJobId={selectedJobId}
      activeTab={activeTab}
      onSelectTab={setActiveTab}
      onSelectJob={setSelectedJobId}
      onDeleteJob={(id) => void handleDeleteJob(id)}
      onOpenWizard={() => setWizardOpen(true)}
      onLaunchPreset={(id) => void handleLaunchPreset(id)}
      launchingPreset={launchingPreset}
    >
      {activeTab === "benchmarks" ? (
        <BenchmarkView />
      ) : !activeJob ? (
        <div className="max-w-3xl mx-auto mt-16 rounded-2xl border border-slate-800 bg-panel/90 p-8 text-center space-y-4">
          <h2 className="text-xl font-semibold text-white">
            Non-Equilibrium Evolutionary Flux Tomography
          </h2>
          <p className="text-sm text-slate-400 leading-relaxed max-w-xl mx-auto">
            Upload a protein or viral coding FASTA alignment (with optional rooted Newick tree and PDB structure) or launch one of the continuous-time Gillespie presets in the left sidebar to separate conservative folding stability Φ from irreversible Red-Queen C4 epistatic arms races.
          </p>
          <div className="pt-2 flex justify-center gap-3">
            <button
              onClick={() => setWizardOpen(true)}
              className="px-5 py-2.5 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-semibold text-xs transition"
            >
              Upload Alignment & Structure
            </button>
            {presets[0] && (
              <button
                onClick={() => void handleLaunchPreset(presets[0].preset_id)}
                className="px-5 py-2.5 rounded-lg bg-surface hover:bg-slate-800 border border-slate-700 text-slate-200 font-semibold text-xs transition"
              >
                Launch SARS-CoV-2 Gillespie Demo
              </button>
            )}
          </div>
        </div>
      ) : activeJob.status !== "completed" || !results ? (
        <TelemetryHUD job={activeJob} liveMsg={liveMsg} history={history} />
      ) : (
        <div className="space-y-5">
          {/* Top Diagnostic Telemetry Strip */}
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <div className="rounded-xl border border-slate-800 bg-panel px-4 py-3">
              <div className="text-[10px] font-mono uppercase text-slate-400">
                Alignment & Tree
              </div>
              <div className="text-lg font-mono font-semibold text-white mt-0.5">
                {results.job.n_tips} tips · {results.job.n_sites} sites
              </div>
            </div>
            <div className="rounded-xl border border-slate-800 bg-panel px-4 py-3">
              <div className="text-[10px] font-mono uppercase text-slate-400">
                Peak C4 Epistatic EPR
              </div>
              <div className="text-lg font-mono font-semibold text-orange-300 mt-0.5">
                {topC4.toFixed(5)}
              </div>
            </div>
            <div className="rounded-xl border border-slate-800 bg-panel px-4 py-3">
              <div className="text-[10px] font-mono uppercase text-slate-400">
                Peak Single-Site EPR
              </div>
              <div className="text-lg font-mono font-semibold text-violet-300 mt-0.5">
                {maxSingle.toFixed(5)}
              </div>
            </div>
            <div className="rounded-xl border border-slate-800 bg-panel px-4 py-3">
              <div className="text-[10px] font-mono uppercase text-slate-400">
                Direct Kinetic Pairs
              </div>
              <div className="text-lg font-mono font-semibold text-emerald-300 mt-0.5">
                {directCount} / {results.pair_summary.length}
              </div>
            </div>
          </div>

          {(results.iqtree_nonrev_ll !== null ||
            results.hyphy_fel_pvals !== null ||
            results.hyphy_meme_pvals !== null) && (
            <div className="rounded-xl border border-slate-800 bg-panel/70 px-4 py-2.5 flex flex-wrap gap-4 text-xs font-mono text-slate-300">
              {results.iqtree_nonrev_ll !== null && (
                <span>
                  IQ-TREE2 NONREV/UNREST logL:{" "}
                  <strong className="text-cyan-300">
                    {results.iqtree_nonrev_ll.toFixed(2)}
                  </strong>
                </span>
              )}
              {results.hyphy_fel_pvals && (
                <span>
                  HyPhy FEL (p&lt;0.05):{" "}
                  <strong className="text-violet-300">
                    {results.hyphy_fel_pvals.filter((p) => p < 0.05).length} sites
                  </strong>
                </span>
              )}
              {results.hyphy_meme_pvals && (
                <span>
                  HyPhy MEME episodic (p&lt;0.05):{" "}
                  <strong className="text-orange-300">
                    {results.hyphy_meme_pvals.filter((p) => p < 0.05).length} sites
                  </strong>
                </span>
              )}
            </div>
          )}

          {activeTab === "matrix" && (
            <FluxHeatmapCanvas
              results={results}
              selectedPair={selectedPair}
              onSelectPair={handleSelectPairFromMatrix}
            />
          )}

          {activeTab === "complex" && (
            <ComplexInspector detail={pairDetail} loading={loadingPair} />
          )}

          {activeTab === "structure" && (
            <StructureViewer3D
              jobId={results.job.job_id}
              structure={structure}
              topPairs={results.pair_summary}
              selectedPair={selectedPair}
            />
          )}

          {activeTab === "escapes" && (
            <EscapeTable
              jobId={results.job.job_id}
              pairs={results.pair_summary}
              onInspectPair={handleSelectPairFromMatrix}
            />
          )}

          {activeTab === "phylogeny" && (
            <TreeExplorer
              jobId={results.job.job_id}
              newickStr={results.newick_str}
            />
          )}
        </div>
      )}

      <RunWizardModal
        open={wizardOpen}
        onClose={() => setWizardOpen(false)}
        onSubmit={handleCreateJob}
      />
    </LayoutShell>
  );
};

export default App;
