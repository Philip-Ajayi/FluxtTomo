from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.sparse import csc_matrix, lil_matrix


@dataclass(frozen=True)
class HammingComplex:
    """
    2-dimensional CW / simplicial complex on K_qi [] K_qj with O(E) sparse
    incidence operators and closed-form Kunneth Hodge projection.
    Memory remains below 2 MB at q_i = q_j = 20 (E = 7,600).
    """

    q_i: int
    q_j: int
    V: int
    E: int
    u_arr: np.ndarray
    v_arr: np.ndarray
    s1_arr: np.ndarray
    s2_arr: np.ndarray
    kind_arr: np.ndarray
    n_edges_i: int
    n_edges_j: int
    n_pairs_i: int
    n_pairs_j: int
    edge_alpha_idx: np.ndarray
    n_alpha: int
    alpha_masks: tuple[np.ndarray, ...]
    B1: csc_matrix
    B_single: csc_matrix
    c4_edges: np.ndarray
    c4_signs: np.ndarray
    c3_edges: np.ndarray


def build_hamming_complex(q_i: int, q_j: int) -> HammingComplex:
    """Construct the product complex without dense O(E^2) or O(E * F_C4) arrays."""
    if q_i < 2 or q_j < 2:
        raise ValueError(
            f"Alphabet sizes must satisfy q_i, q_j >= 2, got ({q_i}, {q_j})"
        )

    V = q_i * q_j
    u_list: list[int] = []
    v_list: list[int] = []
    s1_list: list[int] = []
    s2_list: list[int] = []
    kind_list: list[int] = []
    edge_idx: dict[tuple[int, int], int] = {}

    for c in range(q_j):
        for a in range(q_i):
            for b in range(a + 1, q_i):
                u, v = a * q_j + c, b * q_j + c
                edge_idx[(u, v)] = len(u_list)
                u_list.append(u)
                v_list.append(v)
                s1_list.append(a)
                s2_list.append(b)
                kind_list.append(0)
    n_edges_i = len(u_list)

    for a in range(q_i):
        for c in range(q_j):
            for d in range(c + 1, q_j):
                u, v = a * q_j + c, a * q_j + d
                edge_idx[(u, v)] = len(u_list)
                u_list.append(u)
                v_list.append(v)
                s1_list.append(c)
                s2_list.append(d)
                kind_list.append(1)

    E = len(u_list)
    n_edges_j = E - n_edges_i
    n_pairs_i = q_i * (q_i - 1) // 2
    n_pairs_j = q_j * (q_j - 1) // 2

    u_arr = np.asarray(u_list, dtype=np.int32)
    v_arr = np.asarray(v_list, dtype=np.int32)
    s1_arr = np.asarray(s1_list, dtype=np.int32)
    s2_arr = np.asarray(s2_list, dtype=np.int32)
    kind_arr = np.asarray(kind_list, dtype=np.int32)

    pair_i = {
        (a, b): idx
        for idx, (a, b) in enumerate(
            (x, y) for x in range(q_i) for y in range(x + 1, q_i)
        )
    }
    pair_j = {
        (c, d): idx
        for idx, (c, d) in enumerate(
            (x, y) for x in range(q_j) for y in range(x + 1, q_j)
        )
    }
    edge_alpha_idx = np.array(
        [
            pair_i[(int(s1_arr[e]), int(s2_arr[e]))]
            if kind_arr[e] == 0
            else n_pairs_i + pair_j[(int(s1_arr[e]), int(s2_arr[e]))]
            for e in range(E)
        ],
        dtype=np.int32,
    )
    n_alpha = n_pairs_i + n_pairs_j
    alpha_masks = tuple(edge_alpha_idx == idx for idx in range(n_alpha))

    B1_lil = lil_matrix((V, E), dtype=np.float64)
    B1_lil[u_arr, np.arange(E)] = -1.0
    B1_lil[v_arr, np.arange(E)] = 1.0
    B1 = B1_lil.tocsc()

    n_h1_i = max(0, (q_i - 1) * (q_i - 2) // 2)
    n_h1_j = max(0, (q_j - 1) * (q_j - 2) // 2)
    r_single = (V - 1) + n_h1_i + n_h1_j
    B_single_lil = lil_matrix((E, r_single), dtype=np.float64)
    B_single_lil[:, : V - 1] = B1.T[:, 1:]

    col = V - 1
    for a in range(1, q_i):
        for b in range(a + 1, q_i):
            for c in range(q_j):
                e0a = edge_idx[(c, a * q_j + c)]
                eab = edge_idx[(a * q_j + c, b * q_j + c)]
                e0b = edge_idx[(c, b * q_j + c)]
                B_single_lil[e0a, col] = 1.0
                B_single_lil[eab, col] = 1.0
                B_single_lil[e0b, col] = -1.0
            col += 1

    for c in range(1, q_j):
        for d in range(c + 1, q_j):
            for a in range(q_i):
                e0c = edge_idx[(a * q_j, a * q_j + c)]
                ecd = edge_idx[(a * q_j + c, a * q_j + d)]
                e0d = edge_idx[(a * q_j, a * q_j + d)]
                B_single_lil[e0c, col] = 1.0
                B_single_lil[ecd, col] = 1.0
                B_single_lil[e0d, col] = -1.0
            col += 1
    B_single = B_single_lil.tocsc()

    c4_e_rows: list[list[int]] = []
    c4_s_rows: list[list[float]] = []
    for a in range(q_i):
        for b in range(a + 1, q_i):
            for c in range(q_j):
                for d in range(c + 1, q_j):
                    ac = a * q_j + c
                    bc = b * q_j + c
                    bd = b * q_j + d
                    ad = a * q_j + d
                    c4_e_rows.append(
                        [
                            edge_idx[(ac, bc)],
                            edge_idx[(bc, bd)],
                            edge_idx[(ad, bd)],
                            edge_idx[(ac, ad)],
                        ]
                    )
                    c4_s_rows.append([1.0, 1.0, -1.0, -1.0])
    c4_edges = np.asarray(c4_e_rows, dtype=np.int32)
    c4_signs = np.asarray(c4_s_rows, dtype=np.float64)

    c3_e_rows: list[list[int]] = []
    for c in range(q_j):
        for a in range(q_i):
            for b in range(a + 1, q_i):
                for x in range(b + 1, q_i):
                    u, v, w = a * q_j + c, b * q_j + c, x * q_j + c
                    c3_e_rows.append(
                        [edge_idx[(u, v)], edge_idx[(v, w)], edge_idx[(u, w)]]
                    )
    for a in range(q_i):
        for c in range(q_j):
            for d in range(c + 1, q_j):
                for y in range(d + 1, q_j):
                    u, v, w = a * q_j + c, a * q_j + d, a * q_j + y
                    c3_e_rows.append(
                        [edge_idx[(u, v)], edge_idx[(v, w)], edge_idx[(u, w)]]
                    )
    c3_edges = (
        np.asarray(c3_e_rows, dtype=np.int32)
        if c3_e_rows
        else np.zeros((0, 3), dtype=np.int32)
    )

    return HammingComplex(
        q_i=q_i,
        q_j=q_j,
        V=V,
        E=E,
        u_arr=u_arr,
        v_arr=v_arr,
        s1_arr=s1_arr,
        s2_arr=s2_arr,
        kind_arr=kind_arr,
        n_edges_i=n_edges_i,
        n_edges_j=n_edges_j,
        n_pairs_i=n_pairs_i,
        n_pairs_j=n_pairs_j,
        edge_alpha_idx=edge_alpha_idx,
        n_alpha=n_alpha,
        alpha_masks=alpha_masks,
        B1=B1,
        B_single=B_single,
        c4_edges=c4_edges,
        c4_signs=c4_signs,
        c3_edges=c3_edges,
    )


@lru_cache(maxsize=256)
def get_cached_complex(q_i: int, q_j: int) -> HammingComplex:
    return build_hamming_complex(q_i, q_j)
