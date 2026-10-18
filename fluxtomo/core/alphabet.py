from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from fluxtomo.config import ModelMode


AA_ALPHABET: str = "ARNDCQEGHILKMFPSTWYV"
AA_INDEX: dict[str, int] = {aa: idx for idx, aa in enumerate(AA_ALPHABET)}
GAP_AND_AMBIGUOUS: set[str] = {"-", ".", "X", "?", "*", "B", "Z", "J", "O", "U"}

LG_FREQ: np.ndarray = np.array(
    [
        0.079066, 0.055941, 0.041977, 0.053052, 0.012937,
        0.040767, 0.071586, 0.057337, 0.022355, 0.062157,
        0.099081, 0.064600, 0.022951, 0.042302, 0.044040,
        0.061197, 0.053287, 0.012066, 0.034155, 0.069147,
    ],
    dtype=np.float64,
)
LG_FREQ /= LG_FREQ.sum()

_LG_LOWER_TRI: tuple[float, ...] = (
    0.425093, 0.276818, 0.751878, 0.395144, 0.123954, 5.076149, 2.489084, 0.534551, 0.528768, 0.062556,
    0.969894, 2.807908, 1.695752, 0.523386, 0.084808, 1.038545, 0.363970, 0.541712, 5.243870, 0.003499,
    4.128591, 2.066040, 0.390192, 1.437645, 0.844926, 0.569265, 0.267959, 0.348847, 0.358858, 2.426601,
    4.509238, 0.927114, 0.640543, 4.813505, 0.423881, 0.311484, 0.149830, 0.126991, 0.191503, 0.010690,
    0.320627, 0.072854, 0.044265, 0.008705, 0.108882, 0.395337, 0.301848, 0.068427, 0.015076, 0.594007,
    0.582457, 0.069673, 0.044261, 0.366317, 4.145067, 0.536518, 6.326067, 2.145078, 0.282959, 0.013266,
    3.234294, 1.807177, 0.296636, 0.697264, 0.159069, 0.137500, 1.124035, 0.484133, 0.371004, 0.025548,
    0.893680, 1.672569, 0.173735, 0.139538, 0.442472, 4.273607, 6.312358, 0.656604, 0.253701, 0.052722,
    0.089525, 0.017416, 1.105251, 0.035855, 0.018811, 0.089586, 0.682139, 1.112727, 2.592692, 0.023918,
    1.798853, 1.177651, 0.332533, 0.161787, 0.394456, 0.075382, 0.624294, 0.419409, 0.196961, 0.508851,
    0.078281, 0.249060, 0.390322, 0.099849, 0.094464, 4.727182, 0.858151, 4.008358, 1.240275, 2.784478,
    1.223828, 0.611973, 1.739990, 0.990012, 0.064105, 0.182287, 0.748683, 0.346960, 0.361819, 1.338132,
    2.139501, 0.578987, 2.000679, 0.425860, 1.143480, 1.080136, 0.604545, 0.129836, 0.584262, 1.033739,
    0.302936, 1.136863, 2.020366, 0.165001, 0.571468, 6.472279, 0.180717, 0.593607, 0.045376, 0.029890,
    0.670128, 0.236199, 0.077852, 0.268491, 0.597054, 0.111660, 0.619632, 0.049906, 0.696175, 2.457121,
    0.095131, 0.248862, 0.140825, 0.218959, 0.314440, 0.612025, 0.135107, 1.165532, 0.257336, 0.120037,
    0.054679, 5.306834, 0.232523, 0.299648, 0.131932, 0.481306, 7.803902, 0.089613, 0.400547, 0.245841,
    3.151815, 2.547870, 0.170887, 0.083688, 0.037967, 1.959291, 0.210332, 0.245034, 0.076701, 0.119013,
    10.649107, 1.702745, 0.185202, 1.898718, 0.654683, 0.296501, 0.098369, 2.188158, 0.189510, 0.249313,
)


def _build_lg_exchangeability() -> np.ndarray:
    mat = np.zeros((20, 20), dtype=np.float64)
    k = 0
    for i in range(1, 20):
        for j in range(i):
            val = _LG_LOWER_TRI[k]
            mat[i, j] = val
            mat[j, i] = val
            k += 1
    total_rate = float(np.sum((LG_FREQ[:, None] * LG_FREQ[None, :]) * mat))
    mat /= total_rate
    return mat


LG_EXCHANGEABILITY: np.ndarray = _build_lg_exchangeability()

CODON_TABLE: dict[str, str] = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}


def _build_genetic_code_matrices() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    adj = np.zeros((20, 20), dtype=bool)
    min_dist = np.full((20, 20), 3, dtype=np.int32)
    np.fill_diagonal(min_dist, 0)
    pathways = np.zeros((20, 20), dtype=np.float64)
    codons = list(CODON_TABLE)
    for c1 in codons:
        a1 = AA_INDEX[CODON_TABLE[c1]]
        for c2 in codons:
            if c1 == c2:
                continue
            a2 = AA_INDEX[CODON_TABLE[c2]]
            if a1 == a2:
                continue
            diff = sum(x != y for x, y in zip(c1, c2))
            if diff < min_dist[a1, a2]:
                min_dist[a1, a2] = diff
            if diff == 1:
                adj[a1, a2] = True
                pathways[a1, a2] += 1.0
    return adj, min_dist, pathways


AA_SINGLE_NT_ADJ, AA_CODON_MIN_DIST, AA_CODON_PATHWAYS = _build_genetic_code_matrices()

_PURINES = {"A", "G"}
_PYRIMIDINES = {"C", "T"}


def build_viral_aa_conductance_matrix(
    kappa_ts_tv: float = 3.5,
    apobec_ct_bias: float = 2.0,
) -> np.ndarray:
    directed = np.zeros((20, 20), dtype=np.float64)
    aa_codon_counts = np.zeros(20, dtype=np.float64)
    for codon, aa in CODON_TABLE.items():
        aa_codon_counts[AA_INDEX[aa]] += 1.0

    for codon, aa1 in CODON_TABLE.items():
        i = AA_INDEX[aa1]
        for pos in range(3):
            base1 = codon[pos]
            for base2 in ("A", "C", "G", "T"):
                if base1 == base2:
                    continue
                neighbor = codon[:pos] + base2 + codon[pos + 1:]
                aa2 = CODON_TABLE.get(neighbor)
                if aa2 is None or aa2 == aa1:
                    continue
                j = AA_INDEX[aa2]
                is_transition = (
                    base1 in _PURINES and base2 in _PURINES
                ) or (
                    base1 in _PYRIMIDINES and base2 in _PYRIMIDINES
                )
                rate = kappa_ts_tv if is_transition else 1.0
                if base1 == "C" and base2 == "T":
                    rate *= apobec_ct_bias
                directed[i, j] += rate / aa_codon_counts[i]

    conductance = np.zeros((20, 20), dtype=np.float64)
    for i in range(20):
        for j in range(i + 1, 20):
            if directed[i, j] > 0.0 and directed[j, i] > 0.0:
                value = np.sqrt(directed[i, j] * directed[j, i])
            else:
                value = 1e-6
            conductance[i, j] = value
            conductance[j, i] = value

    nonzero = conductance[conductance > 1e-5]
    if nonzero.size:
        conductance /= float(np.mean(nonzero))
    return conductance


@dataclass(frozen=True)
class SiteAlphabet:
    """Active amino acid subspace for one alignment column without chimeric lumping."""

    site_idx: int
    active_aa20: np.ndarray
    aa20_to_local: np.ndarray
    empirical_freq: np.ndarray
    q_eff: int

    @property
    def labels(self) -> list[str]:
        return [AA_ALPHABET[idx] for idx in self.active_aa20]


def build_site_alphabets(
    msa_aa20: np.ndarray,
    max_active_states: int = 20,
    min_state_freq: float = 0.002,
) -> list[SiteAlphabet]:
    _, n_sites = msa_aa20.shape
    alphabets: list[SiteAlphabet] = []
    for site_idx in range(n_sites):
        col = msa_aa20[:, site_idx]
        valid = col[col >= 0]
        if valid.size == 0:
            active = np.array([0, 1], dtype=np.int32)
            freq = np.array([0.5, 0.5], dtype=np.float64)
        else:
            counts = np.bincount(valid, minlength=20).astype(np.float64)
            frequencies = counts / float(valid.size)
            observed = np.where(counts > 0)[0]
            order = observed[np.argsort(-counts[observed], kind="stable")]
            selected = [int(aa) for aa in order if frequencies[aa] >= min_state_freq]
            if len(selected) < 2:
                selected = [int(aa) for aa in order[:min(2, len(order))]]
            if len(selected) == 1:
                selected.append(1 if selected[0] != 1 else 0)
            selected = selected[:max_active_states]
            active = np.array(sorted(selected), dtype=np.int32)
            raw_counts = counts[active] + 0.5
            freq = raw_counts / raw_counts.sum()

        mapping = np.full(20, -1, dtype=np.int32)
        for local_idx, aa_idx in enumerate(active):
            mapping[aa_idx] = local_idx
        alphabets.append(
            SiteAlphabet(
                site_idx=site_idx,
                active_aa20=active,
                aa20_to_local=mapping,
                empirical_freq=freq,
                q_eff=int(active.size),
            )
        )
    return alphabets


def encode_msa_to_aa20(sequences: Sequence[str]) -> np.ndarray:
    if not sequences:
        raise ValueError("Alignment contains zero sequences.")
    length = len(sequences[0])
    encoded = np.full((len(sequences), length), -1, dtype=np.int32)
    for row_idx, sequence in enumerate(sequences):
        if len(sequence) != length:
            raise ValueError(
                f"Inconsistent aligned sequence length at row {row_idx}: "
                f"{len(sequence)} != {length}"
            )
        for col_idx, residue in enumerate(sequence.upper()):
            encoded[row_idx, col_idx] = AA_INDEX.get(residue, -1)
    return encoded


def compute_edge_conductance_prior(
    site_i: SiteAlphabet,
    site_j: SiteAlphabet,
    u_arr: np.ndarray,
    v_arr: np.ndarray,
    s1_arr: np.ndarray,
    s2_arr: np.ndarray,
    kind_arr: np.ndarray,
    mode: ModelMode,
    kappa_ts_tv: float = 3.5,
    apobec_ct_bias: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    n_edges = len(u_arr)
    prior = np.zeros(n_edges, dtype=np.float64)
    active_mask = np.ones(n_edges, dtype=bool)
    if mode == "viral_codon_nt":
        exchangeability = np.maximum(
            build_viral_aa_conductance_matrix(kappa_ts_tv, apobec_ct_bias),
            1e-6,
        )
        adjacency = AA_SINGLE_NT_ADJ
    else:
        exchangeability = np.maximum(LG_EXCHANGEABILITY, 1e-8)
        adjacency = np.ones((20, 20), dtype=bool)

    for edge_id in range(n_edges):
        if kind_arr[edge_id] == 0:
            aa_a = int(site_i.active_aa20[s1_arr[edge_id]])
            aa_b = int(site_i.active_aa20[s2_arr[edge_id]])
            pi_product = (
                site_i.empirical_freq[s1_arr[edge_id]]
                * site_i.empirical_freq[s2_arr[edge_id]]
            )
        else:
            aa_a = int(site_j.active_aa20[s1_arr[edge_id]])
            aa_b = int(site_j.active_aa20[s2_arr[edge_id]])
            pi_product = (
                site_j.empirical_freq[s1_arr[edge_id]]
                * site_j.empirical_freq[s2_arr[edge_id]]
            )

        exchangeability_value = float(exchangeability[aa_a, aa_b])
        if mode == "viral_codon_nt" and not adjacency[aa_a, aa_b]:
            active_mask[edge_id] = False
        prior[edge_id] = np.log(
            max(exchangeability_value * np.sqrt(max(pi_product, 1e-12)), 1e-10)
        )
    return prior, active_mask
