from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


ModelMode = Literal["viral_codon_nt", "protein_aa"]


class PipelineConfig(BaseModel):
    """Configuration controlling evolutionary graph geometry, Rao-Teh EM, and Hodge inversion."""

    mode: ModelMode = Field(
        default="viral_codon_nt",
        description=(
            "viral_codon_nt restricts Hamming-1 edges to 1-nt accessible swaps with viral priors; "
            "protein_aa uses complete K_q graphs with LG exchangeability priors."
        ),
    )
    max_active_states: int = Field(default=12, ge=2, le=20)
    min_state_freq: float = Field(default=0.002, ge=0.0, lt=0.5)
    max_screened_pairs_per_site: float = Field(default=15.0, ge=1.0, le=200.0)
    em_rounds: int = Field(default=3, ge=1, le=12)
    rao_teh_samples_per_round: int = Field(default=8, ge=1, le=64)

    # Global L-site kinetic pseudolikelihood to strip transitive 1-2-3 chains
    use_global_kinetic_plm: bool = True
    plm_l1_reg: float = Field(default=0.025, ge=0.0)
    plm_l2_reg: float = Field(default=0.01, ge=1e-6)
    plm_max_neighbors: int = Field(default=32, ge=2, le=128)

    # Conductance-parameterized master equation penalties
    reg_s: float = Field(default=0.05, ge=1e-6)
    reg_J: float = Field(default=0.01, ge=1e-6)
    reg_K: float = Field(default=0.08, ge=1e-6)
    reg_K_l1: float = Field(default=0.28, ge=0.0)
    exp_smooth_bound: float = Field(default=18.0, ge=8.0, le=30.0)

    # Viable complex topology and statistical calibration
    tau_viable_min: float = Field(default=1e-3, ge=0.0)
    min_edge_count_viable: float = Field(default=0.5, ge=0.0)
    bootstrap_reps: int = Field(default=40, ge=0, le=500)

    # Viral nucleotide mutational spectrum parameters (used when mode == viral_codon_nt)
    transition_transversion_ratio: float = Field(default=3.5, gt=0.1, le=50.0)
    apobec_ct_bias: float = Field(default=2.0, gt=0.1, le=50.0)

    # Bioinformatics pre-processing and external cross-checks
    max_representative_tips: int = Field(default=8000, ge=20, le=50000)
    mmseqs_min_seq_id: float = Field(default=0.995, ge=0.5, le=1.0)
    run_external_baselines: bool = False
    openmm_relax_structure: bool = False
    n_workers: int = Field(default=0, ge=0, le=128)
    seed: int = Field(default=42, ge=0)

    @field_validator("n_workers")
    @classmethod
    def resolve_workers(cls, value: int) -> int:
        if value <= 0:
            return max(1, min(8, os.cpu_count() or 1))
        return value

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        with open(path, "r", encoding="utf-8") as file_handle:
            raw = yaml.safe_load(file_handle) or {}
        return cls(**raw)

    def to_yaml(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as file_handle:
            yaml.safe_dump(self.model_dump(), file_handle, sort_keys=False)


class ServerConfig(BaseSettings):
    """Runtime settings for the FastAPI REST/WebSocket server and local worker pool."""

    model_config = SettingsConfigDict(
        env_prefix="FLUXTOMO_",
        env_file=".env",
        extra="ignore",
    )

    env: str = "production"
    host: str = "0.0.0.0"
    port: int = 8000
    data_dir: Path = Path("./data")
    db_url: str = "sqlite:///./data/fluxtomo.db"
    frontend_dist: Path | None = None
    max_concurrent_jobs: int = 2
    workers: int = 4
    max_upload_mb: int = 250
    cors_origins: str = "http://localhost:5173,http://localhost:8000"
    api_key: str = ""

    mafft_bin: str = "mafft"
    mmseqs_bin: str = "mmseqs"
    iqtree_bin: str = "iqtree2"
    treetime_bin: str = "treetime"
    hyphy_bin: str = "hyphy"

    def cors_origin_list(self) -> list[str]:
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        (self.data_dir / "uploads").mkdir(parents=True, exist_ok=True)
        (self.data_dir / "runs").mkdir(parents=True, exist_ok=True)
        (self.data_dir / "benchmarks_out").mkdir(parents=True, exist_ok=True)
