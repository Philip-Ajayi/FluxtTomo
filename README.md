# FluxTomo — Conductance-Parameterized Non-Equilibrium Evolutionary Flux Tomography

[![Version DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25417509.svg)](https://doi.org/10.5281/zenodo.25417509)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![CI](https://github.com/Philip-Ajayi/FluxtTomo/actions/workflows/ci.yml/badge.svg)](https://github.com/Philip-Ajayi/FluxtTomo/actions/workflows/ci.yml)

**DOI**
- **Version DOI (v1.01):** [10.5281/zenodo.25417509](https://doi.org/10.5281/zenodo.25417509)
- **Concept DOI (all versions):** [10.5281/zenodo.25417508](https://doi.org/10.5281/zenodo.25417508)

> ### Abstract
> Classical phylogenetic substitution models and co-evolutionary Potts landscapes enforce detailed balance, collapsing directional arms races, permissive-compensatory cascades, and asymmetric host-editing pressures into static equilibrium energies. Here we present **FluxTomo**, a conductance-parameterized non-equilibrium statistical physics engine for sequence alignments on rooted phylogenies. Using a linear-time Felsenstein and piecewise-constant Rao-Teh uniformization sampler coupled to a sparse L-site kinetic pseudolikelihood, FluxTomo removes indirect transitive chains and inverts a globally convex master equation through Grassmann-Taksar-Heyman elimination. Exact Künneth Hodge decomposition and Onsager logarithmic-mean G-metric partitioning isolate conservative folding stability from pure epistatic C4 cycle entropy production, with non-negative cycle entropy production.

**FluxTomo** removes the 60-year time-reversibility (detailed-balance) constraint from phylogenetic and co-evolutionary sequence analysis. Starting from a sequence alignment (`FASTA`), an optional rooted tree (`Newick`), and an optional 3D structure (`PDB`/`mmCIF`), FluxTomo infers continuous-time non-equilibrium evolutionary probability currents along the phylogeny and applies **Exact Orthogonal & Onsager $G$-Metric Discrete Hodge-Helmholtz Decomposition** on $K_{q_i} \\square K_{q_j}$ complexes.

It strictly decouples:
1. **Conservative Folding Stability Potential ($\\Phi_{\\text{fitness}} = -E_{\\text{folding}}$)** — thermodynamic selection toward stable folds.
2. **Single-Site Mutational Asymmetries ($\\alpha_i, \\omega_{\\mathcal{H}_1}$)** — context-independent polymerase or `APOBEC3` hypermutation cycles.
3. **Pure Epistatic Red-Queen $C_4$ Curls ($\\omega_{C_4}, \\dot{\\sigma}_{C_4}^{(G)} \\ge 0$)** — strictly non-negative epistatic cycle entropy production and directional permissive $\\to$ compensatory adaptation order.

---

## Research Abstract

> Classical phylogenetic substitution models (`LG`, `GTR`) and co-evolutionary Potts landscapes (`EVmutation`/DCA) enforce detailed balance, collapsing directional arms races, permissive-compensatory cascades, and asymmetric host-editing pressures into static equilibrium energies. Here we present **FluxTomo**, a conductance-parameterized non-equilibrium statistical physics engine for sequence alignments on rooted phylogenies. Using a linear-time $O(N \\cdot q)$ Felsenstein and piecewise-constant Rao-Teh continuous-time uniformization EM sampler coupled to a sparse $L$-site kinetic pseudolikelihood (`GlobalKineticPLM`), FluxTomo strips indirect transitive chains (`1-2-3`) and inverts a $C^2$-smooth globally convex master equation ($W_{uv}W_{vu} = e^{2s_e}$) solved to machine precision via Grassmann-Taksar-Heyman elimination. Exact Künneth Hodge decomposition and Onsager logarithmic-mean $G$-metric partitioning strictly isolate conservative folding stability ($-\\Phi$), single-site mutational rotation ($\\dot{\\sigma}_{\\text{single}}^{(G)}$), and pure epistatic $C_4$ cycle entropy production ($\\dot{\\sigma}_{C_4}^{(G)} \\ge 0$) with mathematically zero leakage under extreme `APOBEC3` hypermutation. Across planted-truth continuous-time Gillespie viral tree simulations and calibrated negative controls, FluxTomo recovers active Red-Queen cycles where equilibrium Potts models remain blind while isolating single-site mutational bias and indirect chains.

---

## End-to-End Scientific Workflow

1. **Clonal Pruning & Phylogenetic Backbone:** Clusters redundant outbreak tips (`MMseqs2`), aligns unaligned sequences (`MAFFT`), and constructs/roots a tree (`IQ-TREE2` DNA `GTR+G4` or protein `LG+G4`, or Numba Tajima-Nei Neighbor-Joining fallback).
2. **Round 1 Streaming Rao-Teh & Blind-Spot-Free Screening:** Samples continuous-time branch paths and ranks candidate pairs $(i,j)$ using `StaticTipMI + PhylogeneticCoTransitionMI`, capturing symmetric $C_4$ cycles even when stationary tip mutual information is zero.
3. **Coupled Kinetic EM (`GlobalKineticPLM` + Coupled Gibbs):** Fits an $L$-site sparse conditional kinetic pseudolikelihood (`Huber-L1 + L2 + APC`) to suppress transitive $1-2-3$ chains and drives piecewise-constant coupled Rao-Teh branch sweeps.
4. **Master-Equation Inversion & $G$-Metric Hodge Tomography:** Inverts the conductance-parameterized CTMC via `L-BFGS-B` + GTH stationary solver, computes closed-form $O(E)$ Hodge decomposition, strictly non-negative $\\dot{\\sigma}_{C_4}^{(G)}$, gauge-invariant $C_4$ circulations, valley bottlenecks, and sparse `eigsh` Betti-1.
5. **3D Structure, Escape Kinetics & Export:** Maps $\\dot{\\sigma}_{C_4}^{(G)}$ and $E_{\\text{folding}}$ onto PDB/mmCIF structures (`Biopython`, `PyMOL`, `ChimeraX`, interactive `3Dmol.js`) and exports `.h5` and `.tsv` archives.

---

## Quick Start (Cloning & Running Locally)

### 1. Clone the Repository
```bash
git clone https://github.com/Philip-Ajayi/FluxtTomo.git fluxtomo
cd fluxtomo
cp .env.example .env
```

### 2. Single-Docker Full-Stack Deployment (Recommended)
Runs the **entire stack** in one unified container (`MAFFT`, `IQ-TREE`, `MMseqs2`, `HyPhy`, `TreeTime`, Python/Numba backend, FastAPI WebSocket server, and compiled React/`3Dmol` UI):
```bash
docker compose up --build
```
Open **`http://localhost:8000`** in your browser.

### 3. Local Development Mode (CLI + Backend + Live Vite UI)
```bash
# Backend + CLI
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,workflow]"

# Run full mathematical & integration test suite
pytest

# Launch FastAPI server
fluxtomo serve --host 0.0.0.0 --port 8000

# In a second terminal: launch React frontend
cd frontend
npm install
npm run dev
```
Frontend dev server runs at `http://localhost:5173` (proxying `/api` and `/ws` to `:8000`).

---

## CLI Usage

```bash
# Generate a curated Gillespie viral arms-race dataset (FASTA + Newick + PDB)
fluxtomo preset spike_rbd_arms_race --out ./demo_data

# Run full tomography from the command line
fluxtomo run \\
  --fasta ./demo_data/spike_rbd_arms_race.fasta \\
  --tree ./demo_data/spike_rbd_arms_race.nwk \\
  --pdb ./demo_data/spike_rbd_arms_race.pdb \\
  --mode viral_codon_nt \\
  --out ./demo_out

# Run computational benchmarks & calibrated negative controls
fluxtomo benchmark --tips 160 --json ./benchmark_report.json
```

### Snakemake Workflow
```bash
snakemake --cores 4 --config input_fasta=data/spike.fasta input_tree=data/spike.nwk input_pdb=data/spike.pdb out_dir=results
```

---

## Required Secrets & Environment Variables

FluxTomo requires **no paid API keys or cloud credentials** and runs 100% offline/on-premise.
Optional configuration in `.env` (see `.env.example`):

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `FLUXTOMO_API_KEY` | *(empty)* | Optional shared secret required in `X-FluxTomo-Key` header for write endpoints (`POST`/`DELETE`) in shared lab deployments. Leave empty for local single-user mode. |
| `FLUXTOMO_DATA_DIR` | `./data` | Directory for uploaded FASTA/Newick/PDB files, HDF5 archives, and SQLite DB. |
| `FLUXTOMO_DB_URL` | `sqlite:///./data/fluxtomo.db` | SQLAlchemy job registry database URL (SQLite or PostgreSQL). |
| `FLUXTOMO_WORKERS` | `4` | Thread pool parallelism for pair inversion and bootstrap CIs. |
| `FLUXTOMO_MAX_CONCURRENT_JOBS` | `2` | Maximum parallel pipeline runs in the server worker pool. |
