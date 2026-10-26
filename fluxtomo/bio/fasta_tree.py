from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from pathlib import Path
import re

from Bio import Phylo
import numpy as np

from fluxtomo.core.alphabet import CODON_TABLE, encode_msa_to_aa20
from fluxtomo.core.rao_teh_numba import BinaryTreeArrays, resolve_binary_tree


@dataclass(frozen=True)
class FastaRecord:
    seq_id: str
    description: str
    sequence: str


@dataclass
class ParsedAlignmentAndTree:
    seq_ids: list[str]
    sequences_aa: list[str]
    msa_aa20: np.ndarray
    tree: BinaryTreeArrays
    newick_str: str


_NT_CHARS = set("ACGTUN-")


def parse_fasta(source: str | Path) -> list[FastaRecord]:
    """Parse FASTA file or raw FASTA text into normalized uppercase records."""
    if isinstance(source, Path) or (isinstance(source, str) and "\n" not in source and Path(source).exists()):
        text = Path(source).read_text(encoding="utf-8")
    else:
        text = str(source)

    records: list[FastaRecord] = []
    cur_id: str | None = None
    cur_desc = ""
    buf: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur_id is not None:
                records.append(FastaRecord(cur_id, cur_desc, "".join(buf).upper()))
            header = line[1:].strip()
            parts = header.split(None, 1)
            cur_id = parts[0] if parts else f"seq_{len(records)}"
            cur_desc = parts[1] if len(parts) > 1 else ""
            buf = []
        else:
            buf.append(re.sub(r"\s+", "", line))

    if cur_id is not None:
        records.append(FastaRecord(cur_id, cur_desc, "".join(buf).upper()))

    if not records:
        raise ValueError("No FASTA sequences found in input.")
    return records


def maybe_translate_codon_msa(records: list[FastaRecord]) -> list[str]:
    """
    Detect if an aligned FASTA is coding nucleotides (multiple of 3 composed of ACGTUN-)
    and translate to protein alignment; otherwise return amino acid sequences directly.
    """
    seqs = [r.sequence for r in records]
    lengths = {len(s) for s in seqs}
    if len(lengths) != 1:
        raise ValueError(f"Unaligned FASTA detected (lengths: {sorted(lengths)[:5]}). Run MAFFT first.")

    L = len(seqs[0])
    sample_chars = set("".join(seqs[: min(20, len(seqs))]).replace("U", "T"))
    if sample_chars.issubset(_NT_CHARS) and L >= 9 and L % 3 == 0:
        nt_count = sum(s.count("A") + s.count("C") + s.count("G") + s.count("T") + s.count("U") for s in seqs[:5])
        tot_chars = sum(len(s.replace("-", "")) for s in seqs[:5])
        if tot_chars > 0 and nt_count / tot_chars > 0.92:
            aa_seqs: list[str] = []
            for s in seqs:
                s_dna = s.replace("U", "T")
                aa_chars = []
                for pos in range(0, L, 3):
                    cod = s_dna[pos : pos + 3]
                    if cod == "---":
                        aa_chars.append("-")
                    else:
                        aa_chars.append(CODON_TABLE.get(cod, "X"))
                aa_seqs.append("".join(aa_chars))
            return aa_seqs
    return seqs


def parse_newick_to_binary_tree(
    newick_source: str | Path, seq_ids: list[str]
) -> tuple[BinaryTreeArrays, str]:
    """
    Parse a rooted (or unrooted -> midpoint rooted) Newick tree via Biopython Phylo
    and align leaves to seq_ids.
    """
    if isinstance(newick_source, Path) or (
        isinstance(newick_source, str) and "(" not in newick_source and Path(newick_source).exists()
    ):
        nwk_text = Path(newick_source).read_text(encoding="utf-8").strip()
    else:
        nwk_text = str(newick_source).strip()

    tree_obj = Phylo.read(StringIO(nwk_text), "newick")
    if not tree_obj.rooted:
        tree_obj.root_at_midpoint()

    id_to_row = {sid: idx for idx, sid in enumerate(seq_ids)}

    node_children: dict[int, list[int]] = {}
    node_branch_len: dict[int, float] = {}
    node_names: dict[int, str] = {}
    leaf_to_msa_row: dict[int, int] = {}

    clade_to_id: dict[object, int] = {}
    counter = 0

    def _visit(clade, is_root: bool = False) -> int:
        nonlocal counter
        cid = counter
        counter += 1
        clade_to_id[clade] = cid
        bl = float(clade.branch_length) if clade.branch_length is not None else (0.0 if is_root else 0.01)
        node_branch_len[cid] = max(bl, 0.0) if not is_root else 0.0
        cname = str(clade.name) if clade.name else f"node_{cid}"
        node_names[cid] = cname

        if clade.is_terminal():
            node_children[cid] = []
            if cname in id_to_row:
                leaf_to_msa_row[cid] = id_to_row[cname]
            else:
                clean = cname.split()[0]
                leaf_to_msa_row[cid] = id_to_row.get(clean, -1)
        else:
            kids = [_visit(child, is_root=False) for child in clade.clades]
            node_children[cid] = kids
        return cid

    root_id = _visit(tree_obj.root, is_root=True)
    bin_tree = resolve_binary_tree(
        node_children=node_children,
        node_branch_len=node_branch_len,
        node_names=node_names,
        root_id=root_id,
        leaf_to_msa_row=leaf_to_msa_row,
    )

    out_io = StringIO()
    Phylo.write(tree_obj, out_io, "newick")
    return bin_tree, out_io.getvalue().strip()


def build_nj_tree_from_msa(msa_aa20: np.ndarray, seq_ids: list[str]) -> tuple[BinaryTreeArrays, str]:
    """
    Fast pure-NumPy Jukes-Cantor-corrected Neighbor-Joining + midpoint rooting fallback
    when no pre-built Newick tree is supplied and IQ-TREE2 is skipped.
    """
    n = msa_aa20.shape[0]
    if n < 2:
        raise ValueError("Need at least 2 sequences to construct a phylogenetic tree.")

    dist = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        row_i = msa_aa20[i]
        for j in range(i + 1, n):
            valid = (row_i >= 0) & (msa_aa20[j] >= 0)
            nv = int(np.sum(valid))
            if nv > 0:
                p_diff = float(np.sum(row_i[valid] != msa_aa20[j, valid])) / float(nv)
                p_diff = min(p_diff, 0.90)
                d_val = -0.95 * np.log(max(1.0 - p_diff / 0.95, 1e-4))
            else:
                d_val = 0.25
            dist[i, j] = d_val
            dist[j, i] = d_val

    if n == 2:
        half_d = max(dist[0, 1] * 0.5, 1e-4)
        nwk = f"({seq_ids[0]}:{half_d:.6f},{seq_ids[1]}:{half_d:.6f});"
        return parse_newick_to_binary_tree(nwk, seq_ids)

    active = list(range(n))
    cur_dist = dist.copy()
    subtrees = {i: seq_ids[i] for i in range(n)}
    next_id = n

    while len(active) > 2:
        m = len(active)
        sub_d = cur_dist[np.ix_(active, active)]
        row_sums = np.sum(sub_d, axis=1)
        q_mat = (m - 2) * sub_d - row_sums[:, None] - row_sums[None, :]
        np.fill_diagonal(q_mat, np.inf)
        flat_idx = int(np.argmin(q_mat))
        a_pos, b_pos = divmod(flat_idx, m)
        if a_pos > b_pos:
            a_pos, b_pos = b_pos, a_pos

        u_id = active[a_pos]
        v_id = active[b_pos]
        d_uv = float(sub_d[a_pos, b_pos])
        delta = float(row_sums[a_pos] - row_sums[b_pos]) / float(max(m - 2, 1))
        len_u = max(0.5 * d_uv + 0.5 * delta, 1e-5)
        len_v = max(d_uv - len_u, 1e-5)

        subtrees[next_id] = f"({subtrees[u_id]}:{len_u:.6f},{subtrees[v_id]}:{len_v:.6f})"

        new_row = np.zeros(cur_dist.shape[0] + 1, dtype=np.float64)
        for k_pos, k_id in enumerate(active):
            if k_pos != a_pos and k_pos != b_pos:
                new_d = 0.5 * (cur_dist[u_id, k_id] + cur_dist[v_id, k_id] - d_uv)
                new_row[k_id] = max(new_d, 0.0)
        expanded = np.zeros((cur_dist.shape[0] + 1, cur_dist.shape[0] + 1), dtype=np.float64)
        expanded[:-1, :-1] = cur_dist
        expanded[-1, :] = new_row
        expanded[:, -1] = new_row
        cur_dist = expanded

        active = [x for idx, x in enumerate(active) if idx not in (a_pos, b_pos)]
        active.append(next_id)
        next_id += 1

    u_last, v_last = active[0], active[1]
    d_last = max(float(cur_dist[u_last, v_last]), 2e-5)
    nwk = f"({subtrees[u_last]}:{d_last * 0.5:.6f},{subtrees[v_last]}:{d_last * 0.5:.6f});"
    return parse_newick_to_binary_tree(nwk, seq_ids)


def align_sequences_to_tree(
    fasta_source: str | Path,
    newick_source: str | Path | None = None,
) -> ParsedAlignmentAndTree:
    """Load FASTA + optional Newick tree, validate matching tips, and encode to aa20."""
    records = parse_fasta(fasta_source)
    seq_ids = [r.seq_id for r in records]
    aa_seqs = maybe_translate_codon_msa(records)
    msa_aa20 = encode_msa_to_aa20(aa_seqs)

    if newick_source is not None:
        tree, nwk_str = parse_newick_to_binary_tree(newick_source, seq_ids)
        matched = int(np.sum(tree.leaf_seq_idx[tree.is_leaf] >= 0))
        if matched < 2:
            raise ValueError(
                f"Only {matched} tree tip labels matched FASTA sequence IDs. Check sequence headers."
            )
    else:
        tree, nwk_str = build_nj_tree_from_msa(msa_aa20, seq_ids)

    return ParsedAlignmentAndTree(
        seq_ids=seq_ids,
        sequences_aa=aa_seqs,
        msa_aa20=msa_aa20,
        tree=tree,
        newick_str=nwk_str,
    )
