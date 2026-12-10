# Contributing to FluxTomo

FluxTomo is a computational engine for non-equilibrium evolutionary flux tomography on phylogenetic trees. It couples continuous-time Markov chains (CTMC), Grassmann-Taksar-Heyman (GTH) stationary solvers, sparse L-site pseudolikelihoods, and exact Onsager G-metric Hodge decompositions. Contributions must preserve the mathematical identities and physical invariants described below.

## Core Scientific & Mathematical Standards

1. **Non-negativity of entropy production:** Changes to Hodge decomposition or master-equation inversion (hodge_tomography.py) must preserve the non-negative G-metric epistatic entropy production rate, sigma_C4(G) >= 0, including controls for single-site rotational asymmetries such as APOBEC3 hypermutation.
2. **GTH stationary residuals:** Changes to solve_stationary_gth must maintain ||pi Q||_infinity < 1e-13 across extreme evolutionary-rate dynamic ranges.
3. **Exact gradient verification:** Custom objectives in the conductance-parameterized master-equation fitter (master_equation.py) must pass scipy.optimize.check_grad with relative error within 1e-6.
4. **Acceleration and memory discipline:** Rao-Teh uniformization (rao_teh_numba.py) and sparse incidence operators must retain Numba njit caching, bounded allocations, and reproducible numerical behavior.

## Development Workflow

1. Clone the repository and create an isolated Python environment:
   git clone https://github.com/Philip-Ajayi/FluxtTomo.git
   cd FluxtTomo
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev]"
2. Run the complete mathematical and integration test suite:
   pytest -v
3. Verify the frontend build and Playwright end-to-end suite:
   cd frontend && npm install && npm run build && cd ..
   pytest tests/test_e2e_playwright.py -v

## Pull Request Expectations

- State the scientific or numerical invariant affected by the change.
- Include regression tests for altered inference, optimization, or decomposition behavior.
- Report solver tolerances, random seeds, and relevant benchmark conditions.
- Do not describe simulated or synthetic validation as empirical biological evidence.
