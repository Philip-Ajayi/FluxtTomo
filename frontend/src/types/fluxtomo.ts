export type ModelMode = "viral_codon_nt" | "protein_aa";
export type JobStatus = "queued" | "running" | "completed" | "failed";

export interface HealthStatus {
  status: string;
  version: string;
  tools: Record<string, boolean>;
  active_jobs: number;
  total_jobs: number;
}

export interface PresetInfo {
  preset_id: string;
  title: string;
  mode: string;
  n_tips: number;
  n_sites: number;
  description: string;
}

export interface JobRecord {
  job_id: string;
  title: string;
  status: JobStatus;
  stage: string;
  progress: number;
  created_at: string;
  updated_at: string;
  n_tips: number | null;
  n_sites: number | null;
  n_pairs: number | null;
  has_structure: boolean;
  error_message: string | null;
  config: Record<string, unknown>;
}

export interface PairSummary {
  site_i: number;
  site_j: number;
  screen_score: number;
  direct_plm_score: number;
  is_direct: boolean;
  schnakenberg_total: number;
  schnakenberg_C4_G: number;
  schnakenberg_single_G: number;
  c4_epr_ci_low: number;
  c4_epr_ci_high: number;
  epistatic_curl_L2: number;
  single_site_curl_L2: number;
  valley_bottleneck_score: number;
  viable_betti_1: number;
  flux_directionality: number;
}

export interface EscapeEdge {
  from_state: string;
  to_state: string;
  mutating_site: number;
  outgoing_hazard: number;
  net_flux_ness: number;
  log_force: number;
  epistatic_curl_share: number;
  causal_role: "permissive_step" | "compensatory_lock" | "cycling_arm";
}

export interface SiteAlphabetMeta {
  site_idx: number;
  labels: string[];
  active_aa20: number[];
  empirical_freq: number[];
}

export interface RunResults {
  job: JobRecord;
  em_history: Array<Record<string, number>>;
  alphabets: SiteAlphabetMeta[];
  site_profiles: Record<string, number[]>;
  direct_score_matrix: number[][] | null;
  potts_apc_matrix: number[][] | null;
  mi_apc_matrix: number[][] | null;
  hyphy_fel_pvals: number[] | null;
  hyphy_meme_pvals: number[] | null;
  iqtree_nonrev_ll: number | null;
  newick_str: string | null;
  pair_summary: PairSummary[];
}

export interface PairComplexDetail {
  site_i: number;
  site_j: number;
  labels_i: string[];
  labels_j: string[];
  tau: number[];
  N_fwd: number[];
  N_rev: number[];
  Phi_fitness: number[];
  E_folding: number[];
  omega: number[];
  omega_grad: number[];
  omega_H1_single: number[];
  omega_C4: number[];
  c4_circulations: number[];
  J_ness: number[];
  W_fwd: number[];
  W_rev: number[];
  stationary_pi: number[];
  escape_edges: EscapeEdge[];
}

export interface StructurePayload {
  chain_id: string;
  pdb_text: string;
  msa_to_resnum: Record<string, number>;
  res_coords_ca: Record<string, number[]>;
  site_c4_epr: number[];
  site_folding_energy: number[];
  site_mean_ddg: number[] | null;
  site_burial_contacts: number[] | null;
  stability_spearman_rho: number | null;
  stability_spearman_pval: number | null;
  openmm_native_energy_kj: number | null;
}

export interface BenchmarkReport {
  equilibrium_mean_c4_epr: number;
  equilibrium_max_c4_epr: number;
  apobec3_mean_c4_epr: number;
  apobec3_mean_single_epr: number;
  apobec3_false_positive_ratio: number;
  red_queen_planted_mean_c4_epr: number;
  red_queen_background_mean_c4_epr: number;
  red_queen_recall_at_k: number;
  red_queen_auroc: number;
  potts_blindness_auroc: number;
  chain_indirect_suppression_ratio: number;
  folding_potential_spearman: number;
  shuffled_null_mean_c4_epr: number;
  chronological_fluxtomo_auroc: number;
  chronological_potts_auroc: number;
  dms_phi_spearman: number;
  all_checks_passed: boolean;
}

export interface TelemetryMessage {
  job_id: string;
  status: JobStatus;
  stage: string;
  progress: number;
  metrics?: Record<string, number>;
  error?: string | null;
}

export interface JobCreateForm {
  title: string;
  mode: ModelMode;
  max_active_states: number;
  max_screened_pairs_per_site: number;
  em_rounds: number;
  rao_teh_samples_per_round: number;
  use_global_kinetic_plm: boolean;
  bootstrap_reps: number;
  transition_transversion_ratio: number;
  apobec_ct_bias: number;
  run_potts_baseline: boolean;
  run_external_baselines: boolean;
  openmm_relax_structure: boolean;
  chain_id?: string;
}
