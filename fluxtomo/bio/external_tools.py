from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import re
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



_ISO_DATE_RE = re.compile(r"(?:^|[|_/\s])(\d{4})-(\d{2})-(\d{2})(?:$|[|_/\s])")
_DEC_YEAR_RE = re.compile(r"(?:^|[|_/\s])((?:19|20)\d{2}(?:\.\d+)?)(?:$|[|_/\s])")


def extract_tip_dates_from_headers(records) -> dict[str, float]:
    dates: dict[str, float] = {}
    for rec in records:
        header = f"{rec.seq_id} {rec.description}"
        match = _ISO_DATE_RE.search(header)
        if match:
            try:
                dt = datetime(int(match.group(1)), int(match.group(2)), int(match.group(3)))
                start, end = datetime(dt.year, 1, 1), datetime(dt.year + 1, 1, 1)
                dates[rec.seq_id] = dt.year + (dt - start).total_seconds() / (end - start).total_seconds()
                continue
            except ValueError:
                pass
        match = _DEC_YEAR_RE.search(header)
        if match:
            dates[rec.seq_id] = float(match.group(1))
    return dates


def _parse_dates_tsv(dates_tsv: Path) -> dict[str, float]:
    dates: dict[str, float] = {}
    for raw_line in dates_tsv.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t") if "\t" in line else line.split()
        if len(parts) < 2:
            continue
        name, val = parts[0].strip(), parts[1].strip()
        match = _ISO_DATE_RE.search(val)
        if match:
            try:
                dt = datetime(int(match.group(1)), int(match.group(2)), int(match.group(3)))
                start, end = datetime(dt.year, 1, 1), datetime(dt.year + 1, 1, 1)
                dates[name] = dt.year + (dt - start).total_seconds() / (end - start).total_seconds()
                continue
            except ValueError:
                pass
        try:
            dates[name] = float(val)
        except ValueError:
            continue
    return dates


def run_treetime_rooting(aligned_fasta: Path, tree_path: Path, tip_dates: dict[str, float],
                         work_dir: Path, treetime_bin: str) -> Path:
    out_dir = work_dir / "treetime_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    dates_path = work_dir / "treetime_dates.tsv"
    dates_path.write_text("name\tdate\n" + "".join(
        f"{name}\t{year:.6f}\n" for name, year in tip_dates.items()
    ), encoding="utf-8")
    _run_cmd([treetime_bin, "--tree", str(tree_path), "--aln", str(aligned_fasta),
              "--dates", str(dates_path), "--outdir", str(out_dir)], cwd=work_dir, timeout_sec=900)
    nexus = next((p for p in (out_dir / "divergence_tree.nexus", out_dir / "timetree.nexus") if p.exists()), None)
    if nexus is None:
        return tree_path
    from Bio import Phylo
    trees = list(Phylo.parse(str(nexus), "nexus"))
    if not trees:
        return tree_path
    rooted = work_dir / "treetime_rooted.nwk"
    Phylo.write(trees[0], str(rooted), "newick")
    return rooted


def check_codon_alignment_frame(records) -> None:
    """Validate that aligned coding nucleotide sequences preserve triplet frame."""
    if not records or len({len(record.sequence) for record in records}) != 1:
        return
    seqs = [record.sequence.upper() for record in records]
    length = len(seqs[0])
    chars = set("".join(seqs[:min(20, len(seqs))]).replace("U", "T"))
    nt_only = set("ACGTN-")
    nt_count = sum(sum(seq.count(base) for base in "ACGTU") for seq in seqs[:5])
    total = sum(len(seq.replace("-", "")) for seq in seqs[:5])
    if chars.issubset(nt_only) and total and nt_count / total > 0.92 and length % 3:
        raise ValueError(
            f"Aligned nucleotide coding sequence length ({length}) is not divisible by 3. "
            "Align coding sequences in codon frame or supply protein FASTA."
        )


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
    dates_tsv: Path | None = None,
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
        records_check = parse_fasta(cur_fasta)

    if records_check and len({len(r.sequence) for r in records_check}) == 1:
        seqs = [r.sequence.upper() for r in records_check]
        chars = set("".join(seqs[:20]).replace("U", "T"))
        nt_count = sum(sum(s.count(x) for x in "ACGTU") for s in seqs[:5])
        total = sum(len(s.replace("-", "")) for s in seqs[:5])
        if chars.issubset(set("ACGTN-")) and total and nt_count / total > 0.92 and len(seqs[0]) % 3:
            raise ValueError(f"Aligned nucleotide coding sequence length ({len(seqs[0])}) is not divisible by 3; provide a codon-frame alignment.")

    cur_tree = newick_path
    if cur_tree is None and tools.iqtree is not None and len(records_check) >= 4:
        cur_tree = run_iqtree_backbone(
            cur_fasta,
            work_dir,
            iqtree_bin=tools.iqtree,
            mode=config.mode,
            threads=config.n_workers,
        )

    if cur_tree is not None and tools.treetime is not None and len(records_check) >= 6 and is_nucleotide_alignment(records_check):
        dates = extract_tip_dates_from_headers(records_check)
        if dates_tsv is not None and dates_tsv.exists():
            dates.update(_parse_dates_tsv(dates_tsv))
        if len(dates) >= max(4, len(records_check) // 2):
            try:
                cur_tree = run_treetime_rooting(cur_fasta, cur_tree, dates, work_dir, tools.treetime)
            except Exception:
                pass
    return align_sequences_to_tree(cur_fasta, cur_tree)
