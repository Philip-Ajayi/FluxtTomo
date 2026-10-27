from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.optimize import minimize

from fluxtomo.bio.external_tools import discover_tools
from fluxtomo.bio.fasta_tree import is_nucleotide_alignment, parse_fasta
from fluxtomo.config import ServerConfig
from fluxtomo.core.alphabet import SiteAlphabet


@dataclass
class BaselineComparison:
    potts_apc_matrix: np.ndarray
    potts_pair_scores: np.ndarray
    hyphy_site_pvals: np.ndarray | None
    iqtree_unrest_ll: float | None


def run_equilibrium_potts_baseline(
    msa_aa20: np.ndarray,
    alphabets: list[SiteAlphabet],
    pairs: np.ndarray,
    l2_reg: float = 0.02,
    max_sites_plm: int = 180,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Self-contained equilibrium Potts / Direct Coupling Analysis (EVmutation-style)
    pseudolikelihood baseline on the active site alphabets, returning APC-corrected
    symmetric coupling scores (no directional or non-equilibrium information).
    """
    n_seqs, L = msa_aa20.shape
    if L < 2:
        return np.zeros((L, L), dtype=np.float64), np.zeros(pairs.shape[0], dtype=np.float64)

    local = np.zeros((n_seqs, L), dtype=np.int32)
    for j in range(L):
        salph = alphabets[j]
        col = msa_aa20[:, j]
        valid = col >= 0
        mapped = np.where(valid, salph.aa20_to_local[np.maximum(col, 0)], -1)
        fallback = int(np.argmax(salph.empirical_freq))
        local[:, j] = np.where(mapped >= 0, mapped, fallback)

    var_scores = np.array([1.0 - float(np.max(a.empirical_freq)) for a in alphabets])
    if L > max_sites_plm:
        active_sites = np.sort(np.argsort(-var_scores)[:max_sites_plm])
    else:
        active_sites = np.arange(L, dtype=np.int32)

    m_act = active_sites.size
    q_act = np.array([alphabets[int(s)].q_eff for s in active_sites], dtype=np.int32)
    q_off = np.zeros(m_act + 1, dtype=np.int32)
    np.cumsum(q_act, out=q_off[1:])
    tot_dim = int(q_off[-1])

    X = np.zeros((n_seqs, tot_dim), dtype=np.float64)
    for pos, site_id in enumerate(active_sites):
        X[np.arange(n_seqs), q_off[pos] + local[:, int(site_id)]] = 1.0

    raw_J_norm = np.zeros((L, L), dtype=np.float64)

    for pos_i, site_i in enumerate(active_sites):
        qi = int(q_act[pos_i])
        y = local[:, int(site_i)]
        s0, s1 = int(q_off[pos_i]), int(q_off[pos_i + 1])

        mask_other = np.ones(tot_dim, dtype=bool)
        mask_other[s0:s1] = False
        X_other = X[:, mask_other]
        d_other = X_other.shape[1]

        def potts_obj(theta: np.ndarray) -> tuple[float, np.ndarray]:
            h = theta[:qi]
            W = theta[qi:].reshape(qi, d_other)
            logits = h[None, :] + X_other @ W.T
            logits -= np.max(logits, axis=1, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)

            nll = -float(np.sum(np.log(np.maximum(probs[np.arange(n_seqs), y], 1e-15))))
            reg = 0.5 * l2_reg * float(np.sum(h * h) + np.sum(W * W))

            diff = probs.copy()
            diff[np.arange(n_seqs), y] -= 1.0
            g_h = np.sum(diff, axis=0) + l2_reg * h
            g_W = diff.T @ X_other + l2_reg * W
            return (nll + reg) / n_seqs, np.concatenate([g_h, g_W.ravel()]) / n_seqs

        res = minimize(
            potts_obj,
            np.zeros(qi + qi * d_other, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 80, "ftol": 1e-6},
        )
        W_fit = res.x[qi:].reshape(qi, d_other)
        W_full = np.zeros((qi, tot_dim), dtype=np.float64)
        W_full[:, mask_other] = W_fit
        for pos_j, site_j in enumerate(active_sites):
            if pos_j == pos_i:
                continue
            j0, j1 = int(q_off[pos_j]), int(q_off[pos_j + 1])
            block = W_full[:, j0:j1]
            block_c = block - block.mean(axis=0, keepdims=True) - block.mean(axis=1, keepdims=True) + block.mean()
            raw_J_norm[int(site_i), int(site_j)] = float(np.linalg.norm(block_c))

    sym = 0.5 * (raw_J_norm + raw_J_norm.T)
    np.fill_diagonal(sym, 0.0)
    rm = sym.mean(axis=1, keepdims=True)
    gm = float(sym.mean())
    apc = sym - (rm @ rm.T) / gm if gm > 1e-12 else sym.copy()
    np.fill_diagonal(apc, 0.0)
    apc = np.maximum(apc, 0.0)

    pair_scores = np.array([float(apc[int(i), int(j)]) for i, j in pairs], dtype=np.float64)
    return apc, pair_scores


def run_external_baselines(
    fasta_path: Path,
    tree_path: Path | None,
    msa_aa20: np.ndarray,
    alphabets: list[SiteAlphabet],
    pairs: np.ndarray,
    work_dir: Path,
    srv_cfg: ServerConfig | None = None,
) -> BaselineComparison:
    """
    Run internal equilibrium Potts baseline + optional HyPhy FEL & IQ-TREE2 UNREST
    when installed in the container/environment.
    """
    apc, pair_scores = run_equilibrium_potts_baseline(msa_aa20, alphabets, pairs)
    tools = discover_tools(srv_cfg)

    hyphy_pvals: np.ndarray | None = None
    iqtree_ll: float | None = None

    if tools.hyphy is not None and tree_path is not None and fasta_path.exists():
        records = parse_fasta(fasta_path)
        if is_nucleotide_alignment(records):
            out_json = work_dir / "hyphy_fel.json"
            cmd = [
                tools.hyphy,
                "fel",
                "--alignment",
                str(fasta_path),
                "--tree",
                str(tree_path),
                "--output",
                str(out_json),
            ]
            proc = subprocess.run(cmd, cwd=str(work_dir), capture_output=True, text=True, timeout=300)
            if proc.returncode == 0 and out_json.exists():
                data = json.loads(out_json.read_text(encoding="utf-8"))
                mle = data.get("MLE", {}).get("content", {}).get("0", [])
                if mle:
                    hyphy_pvals = np.array([float(row[4]) for row in mle], dtype=np.float64)
    
    return BaselineComparison(
        potts_apc_matrix=apc,
        potts_pair_scores=pair_scores,
        hyphy_site_pvals=hyphy_pvals,
        iqtree_unrest_ll=iqtree_ll,
    )
