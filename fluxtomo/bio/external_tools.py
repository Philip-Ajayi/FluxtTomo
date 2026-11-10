from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess

from fluxtomo.bio.fasta_tree import (
    ParsedAlignmentAndTree,
    align_sequences_to_tree,
    is_nucleotide_alignment,
    parse_fasta,
)
from fluxtomo.config import PipelineConfig, ServerConfig


@dataclass(frozen=True)
class ToolPaths:
    mafft: str | None
    mmseqs: str | None
    iqtree: str | None
    treetime: str | None
    hyphy: str | None


def discover_tools(srv_cfg: ServerConfig | None = None) -> ToolPaths:
    cfg = srv_cfg or ServerConfig()
    return ToolPaths(
        mafft=shutil.which(cfg.mafft_bin),
        mmseqs=shutil.which(cfg.mmseqs_bin),
        iqtree=shutil.which(cfg.iqtree_bin) or shutil.which("iqtree"),
        treetime=shutil.which(cfg.treetime_bin),
        hyphy=(
            shutil.which(cfg.hyphy_bin)
            or shutil.which("hyphymp")
            or shutil.which("HYPHYMP")
        ),
    )


def _run_cmd(cmd: list[str], cwd: Path, timeout_sec: int = 1800) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"External tool failed ({' '.join(cmd)}):\nSTDOUT:\n{proc.stdout[-800:]}\nSTDERR:\n{proc.stderr[-800:]}"
        )
    return proc


def run_mmseqs_clonal_prune(
    fasta_path: Path,
    work_dir: Path,
    mmseqs_bin: str,
    min_seq_id: float = 0.995,
    max_tips: int = 8000,
) -> Path:
    """
    Cluster ultra-redundant identical/near-identical tips via MMseqs2 easy-linclust,
    preserving cluster-representative sequences while caps stay <= max_tips.
    """
    records = parse_fasta(fasta_path)
    if len(records) <= max_tips:
        return fasta_path

    out_prefix = work_dir / "mmseqs_clust"
    tmp_dir = work_dir / "mmseqs_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    _run_cmd(
        [
            mmseqs_bin,
            "easy-linclust",
            str(fasta_path),
            str(out_prefix),
            str(tmp_dir),
            "--min-seq-id",
            f"{min_seq_id:.4f}",
            "-c",
            "0.9",
        ],
        cwd=work_dir,
    )
    rep_fasta = Path(f"{out_prefix}_rep_seq.fasta")
    if not rep_fasta.exists():
        raise FileNotFoundError(f"MMseqs2 expected representative FASTA missing: {rep_fasta}")

    reps = parse_fasta(rep_fasta)
    if len(reps) > max_tips:
        step = len(reps) / float(max_tips)
        picked = [reps[int(i * step)] for i in range(max_tips)]
        capped = work_dir / "mmseqs_capped.fasta"
        capped.write_text(
            "\n".join(f">{r.seq_id} {r.description}\n{r.sequence}" for r in picked) + "\n",
            encoding="utf-8",
        )
        return capped
    return rep_fasta


def run_mafft_align(fasta_path: Path, work_dir: Path, mafft_bin: str, threads: int = 2) -> Path:
    records = parse_fasta(fasta_path)
    lengths = {len(r.sequence) for r in records}
    if len(lengths) == 1 and len(records) > 0:
        return fasta_path

    aligned_path = work_dir / "aligned.fasta"
    proc = _run_cmd(
        [mafft_bin, "--auto", "--thread", str(max(1, threads)), str(fasta_path)],
        cwd=work_dir,
    )
    aligned_path.write_text(proc.stdout, encoding="utf-8")
    return aligned_path


def run_iqtree_backbone(
    aligned_fasta: Path,
    work_dir: Path,
    iqtree_bin: str,
    mode: str,
    threads: int = 2,
) -> Path:
    records = parse_fasta(aligned_fasta)
    is_dna = is_nucleotide_alignment(records)
    prefix = work_dir / "iqtree_backbone"
    cmd = [
        iqtree_bin,
        "-s",
        str(aligned_fasta),
        "-st",
        "DNA" if is_dna else "AA",
        "-m",
        "GTR+G4" if is_dna else ("LG+G4" if mode == "protein_aa" else "LG+FO"),
        "-T",
        str(max(1, threads)),
        "-pre",
        str(prefix),
        "-redo",
    ]
    _run_cmd(cmd, cwd=work_dir)
    treefile = Path(f"{prefix}.treefile")
    if not treefile.exists():
        raise FileNotFoundError(f"IQ-TREE2 treefile missing at {treefile}")
    return treefile


def prepare_msa_and_tree(
    fasta_path: Path,
    newick_path: Path | None,
    work_dir: Path,
    config: PipelineConfig,
    srv_cfg: ServerConfig | None = None,
) -> ParsedAlignmentAndTree:
    """
    Full preprocessing workflow:
      1. Clonal deduplication / cap via MMseqs2 if N > max_representative_tips
      2. Alignment via MAFFT if input sequences vary in length
      3. ML tree construction via IQ-TREE2 (if external binary exists and no tree supplied),
         otherwise fast internal Tajima-Nei Neighbor-Joining + midpoint rooting.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    tools = discover_tools(srv_cfg)

    cur_fasta = fasta_path
    if newick_path is None and tools.mmseqs is not None:
        cur_fasta = run_mmseqs_clonal_prune(
            cur_fasta,
            work_dir,
            mmseqs_bin=tools.mmseqs,
            min_seq_id=config.mmseqs_min_seq_id,
            max_tips=config.max_representative_tips,
        )
    else:
        records = parse_fasta(cur_fasta)
        if newick_path is None and len(records) > config.max_representative_tips:
            step = len(records) / float(config.max_representative_tips)
            picked = [records[int(i * step)] for i in range(config.max_representative_tips)]
            capped = work_dir / "subsampled.fasta"
            capped.write_text(
                "\n".join(f">{r.seq_id} {r.description}\n{r.sequence}" for r in picked) + "\n",
                encoding="utf-8",
            )
            cur_fasta = capped

    records_check = parse_fasta(cur_fasta)
    lengths = {len(r.sequence) for r in records_check}
    if len(lengths) > 1:
        if tools.mafft is None:
            raise ValueError(
                "Input sequences are unaligned and MAFFT binary was not found on PATH."
            )
        cur_fasta = run_mafft_align(cur_fasta, work_dir, tools.mafft, threads=config.n_workers)

    cur_tree = newick_path
    if cur_tree is None and tools.iqtree is not None:
        cur_tree = run_iqtree_backbone(
            cur_fasta,
            work_dir,
            iqtree_bin=tools.iqtree,
            mode=config.mode,
            threads=config.n_workers,
        )

    return align_sequences_to_tree(cur_fasta, cur_tree)
