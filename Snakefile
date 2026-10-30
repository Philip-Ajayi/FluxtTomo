configfile: "config/default_viral.yaml"

INPUT_FASTA = config.get("input_fasta", "data/input.fasta")
INPUT_TREE = config.get("input_tree", "")
INPUT_PDB = config.get("input_pdb", "")
OUT_DIR = config.get("out_dir", "results")

rule all:
    input:
        f"{OUT_DIR}/fluxtomo_results.h5",
        f"{OUT_DIR}/fluxtomo_pairs.tsv",
        f"{OUT_DIR}/fluxtomo_sites.tsv"

rule run_fluxtomo:
    input:
        fasta=INPUT_FASTA
    output:
        h5=f"{OUT_DIR}/fluxtomo_results.h5",
        pairs=f"{OUT_DIR}/fluxtomo_pairs.tsv",
        sites=f"{OUT_DIR}/fluxtomo_sites.tsv"
    params:
        tree_flag=f"--tree {INPUT_TREE}" if INPUT_TREE else "",
        pdb_flag=f"--pdb {INPUT_PDB}" if INPUT_PDB else "",
        mode=config.get("mode", "viral_codon_nt"),
        em_rounds=config.get("em_rounds", 3),
        bootstrap=config.get("bootstrap_reps", 40)
    shell:
        """
        fluxtomo run \
          --fasta {input.fasta} \
          {params.tree_flag} \
          {params.pdb_flag} \
          --out {OUT_DIR} \
          --mode {params.mode} \
          --em-rounds {params.em_rounds} \
          --bootstrap {params.bootstrap}
        """
