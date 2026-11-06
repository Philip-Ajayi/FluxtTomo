import type {
  BenchmarkReport,
  HealthStatus,
  JobCreateForm,
  JobRecord,
  PairComplexDetail,
  PresetInfo,
  RunResults,
  StructurePayload,
} from "../types/fluxtomo";

const API_BASE = "";

function authHeaders(): Record<string, string> {
  const key = localStorage.getItem("fluxtomo_api_key");
  return key ? { "X-FluxTomo-Key": key } : {};
}

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      msg = body.detail || JSON.stringify(body);
    } catch {
      msg = await res.text();
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const apiClient = {
  async getHealth(): Promise<HealthStatus> {
    const res = await fetch(`${API_BASE}/api/health`);
    return handleJson<HealthStatus>(res);
  },

  async listPresets(): Promise<PresetInfo[]> {
    const res = await fetch(`${API_BASE}/api/presets`);
    return handleJson<PresetInfo[]>(res);
  },

  async listJobs(): Promise<JobRecord[]> {
    const res = await fetch(`${API_BASE}/api/jobs`);
    return handleJson<JobRecord[]>(res);
  },

  async getJob(jobId: string): Promise<JobRecord> {
    const res = await fetch(`${API_BASE}/api/jobs/${encodeURIComponent(jobId)}`);
    return handleJson<JobRecord>(res);
  },

  async runPreset(presetId: string): Promise<JobRecord> {
    const res = await fetch(
      `${API_BASE}/api/jobs/preset/${encodeURIComponent(presetId)}`,
      {
        method: "POST",
        headers: authHeaders(),
      }
    );
    return handleJson<JobRecord>(res);
  },

  async createJob(
    fastaFile: File,
    params: JobCreateForm,
    treeFile?: File | null,
    pdbFile?: File | null
  ): Promise<JobRecord> {
    const fd = new FormData();
    fd.append("fasta_file", fastaFile);
    if (treeFile) fd.append("tree_file", treeFile);
    if (pdbFile) fd.append("pdb_file", pdbFile);
    fd.append("params_json", JSON.stringify(params));

    const res = await fetch(`${API_BASE}/api/jobs`, {
      method: "POST",
      headers: authHeaders(),
      body: fd,
    });
    return handleJson<JobRecord>(res);
  },

  async deleteJob(jobId: string): Promise<void> {
    const res = await fetch(`${API_BASE}/api/jobs/${encodeURIComponent(jobId)}`, {
      method: "DELETE",
      headers: authHeaders(),
    });
    await handleJson<{ deleted: boolean }>(res);
  },

  async getJobResults(jobId: string): Promise<RunResults> {
    const res = await fetch(`${API_BASE}/api/jobs/${encodeURIComponent(jobId)}/results`);
    return handleJson<RunResults>(res);
  },

  async getPairDetail(
    jobId: string,
    siteI: number,
    siteJ: number
  ): Promise<PairComplexDetail> {
    const res = await fetch(
      `${API_BASE}/api/jobs/${encodeURIComponent(jobId)}/pairs/${siteI}/${siteJ}`
    );
    return handleJson<PairComplexDetail>(res);
  },

  async getStructure(jobId: string): Promise<StructurePayload> {
    const res = await fetch(`${API_BASE}/api/jobs/${encodeURIComponent(jobId)}/structure`);
    return handleJson<StructurePayload>(res);
  },

  async runBenchmarks(nTips = 120, seed = 42): Promise<BenchmarkReport> {
    const res = await fetch(
      `${API_BASE}/api/benchmarks/run?n_tips=${nTips}&seed=${seed}`,
      { method: "POST" }
    );
    return handleJson<BenchmarkReport>(res);
  },

  downloadUrl(jobId: string, artifact: string): string {
    return `${API_BASE}/api/jobs/${encodeURIComponent(jobId)}/download/${encodeURIComponent(
      artifact
    )}`;
  },
};
