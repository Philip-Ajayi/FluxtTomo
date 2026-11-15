from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from fluxtomo.config import ModelMode


JobStatus = Literal["queued", "running", "completed", "failed"]


class JobCreateParams(BaseModel):
    title: str = Field(default="Untitled Tomography Run", max_length=160)
    mode: ModelMode = "viral_codon_nt"
    max_active_states: int = Field(default=12, ge=2, le=20)
    max_screened_pairs_per_site: float = Field(default=15.0, ge=1.0, le=100.0)
    em_rounds: int = Field(default=3, ge=1, le=10)
    rao_teh_samples_per_round: int = Field(default=8, ge=1, le=32)
    use_global_kinetic_plm: bool = True
    bootstrap_reps: int = Field(default=40, ge=0, le=200)
    transition_transversion_ratio: float = Field(default=3.5, gt=0.1, le=50.0)
    apobec_ct_bias: float = Field(default=2.0, gt=0.1, le=50.0)
    run_potts_baseline: bool = True
    run_external_baselines: bool = False
    openmm_relax_structure: bool = False
    chain_id: str | None = None


class JobRecordOut(BaseModel):
    job_id: str
    title: str
    status: JobStatus
    stage: str
    progress: float
    created_at: datetime
    updated_at: datetime
    n_tips: int | None = None
    n_sites: int | None = None
    n_pairs: int | None = None
    has_structure: bool = False
    error_message: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)


class HealthStatusOut(BaseModel):
    status: str
    version: str
    tools: dict[str, bool]
    active_jobs: int
    total_jobs: int


class PresetOut(BaseModel):
    preset_id: str
    title: str
    mode: str
    n_tips: int
    n_sites: int
    description: str


class PairSummaryOut(BaseModel):
    site_i: int
    site_j: int
    screen_score: float
    direct_plm_score: float
    is_direct: bool
    schnakenberg_total: float
    schnakenberg_C4_G: float
    schnakenberg_single_G: float
    c4_epr_ci_low: float
    c4_epr_ci_high: float
    epistatic_curl_L2: float
    single_site_curl_L2: float
    valley_bottleneck_score: float
    viable_betti_1: int
    flux_directionality: float


class EscapeEdgeOut(BaseModel):
    from_state: str
    to_state: str
    mutating_site: int
    outgoing_hazard: float
    net_flux_ness: float
    log_force: float
    epistatic_curl_share: float
    causal_role: str


class PairComplexDetailOut(BaseModel):
    site_i: int
    site_j: int
    labels_i: list[str]
    labels_j: list[str]
    tau: list[float]
    N_fwd: list[float]
    N_rev: list[float]
    Phi_fitness: list[float]
    E_folding: list[float]
    omega: list[float]
    omega_grad: list[float]
    omega_H1_single: list[float]
    omega_C4: list[float]
    c4_circulations: list[float]
    J_ness: list[float]
    W_fwd: list[float]
    W_rev: list[float]
    stationary_pi: list[float]
    escape_edges: list[EscapeEdgeOut]


class RunResultsOut(BaseModel):
    job: JobRecordOut
    em_history: list[dict[str, float]]
    alphabets: list[dict[str, Any]]
    site_profiles: dict[str, list[float]]
    direct_score_matrix: list[list[float]] | None
    potts_apc_matrix: list[list[float]] | None
    mi_apc_matrix: list[list[float]] | None = None
    hyphy_fel_pvals: list[float] | None = None
    hyphy_meme_pvals: list[float] | None = None
    iqtree_nonrev_ll: float | None = None
    newick_str: str | None
    pair_summary: list[PairSummaryOut]


class StructurePayloadOut(BaseModel):
    chain_id: str
    pdb_text: str
    msa_to_resnum: dict[str, int]
    res_coords_ca: dict[str, list[float]]
    site_c4_epr: list[float]
    site_folding_energy: list[float]
    site_mean_ddg: list[float] | None = None
    site_burial_contacts: list[float] | None = None
    stability_spearman_rho: float | None = None
    stability_spearman_pval: float | None = None
    openmm_native_energy_kj: float | None = None


class BenchmarkReportOut(BaseModel):
    equilibrium_mean_c4_epr: float
    equilibrium_max_c4_epr: float
    apobec3_mean_c4_epr: float
    apobec3_mean_single_epr: float
    apobec3_false_positive_ratio: float
    red_queen_planted_mean_c4_epr: float
    red_queen_background_mean_c4_epr: float
    red_queen_recall_at_k: float
    red_queen_auroc: float
    potts_blindness_auroc: float
    chain_indirect_suppression_ratio: float
    folding_potential_spearman: float
    shuffled_null_mean_c4_epr: float
    chronological_fluxtomo_auroc: float
    chronological_potts_auroc: float
    dms_phi_spearman: float
    all_checks_passed: bool
