# AF3_MMseqs: ultra-fast AF3-based software which supports custom database or partial AF3DB MSA search.

**AF3_MMseqs** is a modified AlphaFold 3 data pipeline that replaces the original protein MSA search (JackHMMer) with **MMseqs2-GPU**, delivering large speedups while keeping the overall AlphaFold 3 workflow unchanged (data pipeline → inference).

Key ideas:
- **MMseqs2-GPU for protein MSAs** (instead of JackHMMer).
- **Batch MSA search** when you submit multiple inputs (amortizes MMseqs overhead and significantly accelerates the speed).
- Inspired by **AF3Complex**: **unpaired-only MSAs** (no paired MSAs), often improving complex predictions.
- Flexible database control:
  - Use **any subset** of the default AF3 protein MSA databases (`sm`, `ur`, `up`, `mg`).
  - Add one or multiple **custom user MSA databases** (useful for viral / specialized datasets).
  - Optional **custom template database** (FASTA + mmCIF repository).

This repository **does not ship AlphaFold 3 model weights**. You must obtain them separately under the official terms.

---

## Installation

### Route A: Recommended, a very simple way but requiring that you already have an AF3 (v3.0.1) conda env that can successfully work

**Goal:** create a new env `af3_mmseqs`, then replace only `alphafold3` inside that new env.

1) Clone your working AF3 environment:

```bash
conda create -n af3_mmseqs --clone <YOUR_AF3_ENV_NAME>
conda activate af3_mmseqs
```

2) Find where `site-packages/alphafold3` lives:

```bash
python - <<'PY'
import pathlib, alphafold3
print(pathlib.Path(alphafold3.__file__).parent)
PY
```

3) Backup the original `alphafold3` directory, then replace it with this repo’s version:

```bash
git clone https://github.com/jianzhang-lu/AF3_MMseqs.git
cd ./AF3_MMseqs
```

```bash
# Example only: replace <SITE_PKGS_ALPHAFOLD3_DIR> with the printed path above.
mv <SITE_PKGS_ALPHAFOLD3_DIR> <SITE_PKGS_ALPHAFOLD3_DIR>.bak
rsync -a ./src/alphafold3/ <SITE_PKGS_ALPHAFOLD3_DIR>/
```

### Route B: For those who do not have AF3 conda env preinstalled (fresh setup)

1) Follow the official AlphaFold 3 installation instructions first (GPU, CUDA, JAX, RDKit, etc.).  
2) Then follow **Route A** steps on top of that environment.
3) Build the C++ extension (`alphafold3.cpp`) in the target environment:

```bash
# From the repo root (AF3_MMseqs/), inside the af3_mmseqs conda env:
python -m pip install -e . --no-deps --no-build-isolation
```

4) Generate required converter pickle files:

```bash
build_data
```

---

## Required Assets (weights, inputs, outputs)

- **Model weights**: must be obtained separately per the official AlphaFold 3 terms.
- **Input/Output JSON formats**: see the official AlphaFold 3 repository/documentation for schema and examples.

---

## MMseqs2 Installation (GPU)

MMseqs2 GPU support requires a sufficiently recent version. We recommend **`17-b804f` or newer**.

MMseqs2 can be **I/O- and memory-heavy**. For best speed, use:
- A GPU node with **fast local SSD** for MMseqs temporary files
- Sufficient RAM to cache large databases

### Build from source (You can also refer to the [MMseqs2 documentation](https://github.com/soedinglab/MMseqs2/))

```bash
git clone https://github.com/soedinglab/MMseqs2.git
cd MMseqs2
git checkout 17-b804f

mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=1 ..
cmake --build . -j

# The binary is typically:
./src/mmseqs
```

Then point `--mmseqs2_binary_path` to your built `mmseqs`.

---

## Database Setup

### Directory layout (`--db_dir`)

For databases you want to use, the following must be accessible under the `--db_dir` path:

- The original FASTA file: `/<db_name>.fasta` (or `.fa` depending on your AF3 database files)
- The MMseqs2 database directory: `/<db_name>_mmseqs2/`
- The mmCIF repository directory for templates: typically `/<db_dir>/mmcif_files`

### Build MMseqs2 databases

Scripts:
- `database_pipeline/MMseqs_createDB_normal.sh`
- `database_pipeline/MMseqs_createDB_fast.sh`

Before running them, edit the script variables:
- `BASE_DIR` (where your `*.fasta` lives and where `<db>_mmseqs2/` will be created)
- `DBNAME`, `FASTA_NAME`
- `TMP_DIR` (ideally on local SSD)

**When to use which:**
- `--mode normal` (full/ColabFold-like pipeline): **you must use** `MMseqs_createDB_normal.sh`
- `--mode fast` (simplified pipeline): **either script works**, but `MMseqs_createDB_fast.sh` is much faster to build

**Pipeline meaning:**
- `normal`: `createdb → search → (mvdb/lndb/expandaln/align/filterresult) → result2msa → unpackdb`
- `fast`: `createdb → search → result2msa → unpackdb` (no expansion/filtering stages)

---

## GPU Selection (data pipeline vs inference)

When running **both** data pipeline and inference, it is requested to assign **two GPUs**:

```bash
export CUDA_VISIBLE_DEVICES=0,1
```

- GPU `0` is used for the **data pipeline** (MMseqs2-GPU)
- GPU `1` is used for **inference**

If you only have one GPU, you can force both stages onto the same device:

```bash
export CUDA_VISIBLE_DEVICES=4,4
```

If you run only one stage, specify a single GPU:

```bash
export CUDA_VISIBLE_DEVICES=4
```
---

## Parameters

### Inputs / Outputs

- `--json_path`: a single AlphaFold3 JSON
- `--input_dir`: directory containing `*.json` inputs (batch submit)
- `--output_dir`: output root directory; each job writes into `output_dir/<job_name>/`

### Stage control

- `--run_data_pipeline`: run MSA/template search (default: `true`)
- `--run_inference`: run structure prediction (default: `true`)
- `--num_diffusion_samples`: number of diffusion samples per seed (default: `5`)
- `--ligand`: if set, inputs containing ligands are run **twice** (with ligands and without ligands), producing two output folders: `*_with_ligands` and `*_without_ligands`. If not set, each input produces a single output (default).

### Model / databases / tools

- `--model_dir`: AlphaFold3 weights directory (obtain separately)
- `--db_dir`: directory containing AF3 databases (FASTA + mmseqs2 DB folders + mmcif repo)
- `--mmseqs2_binary_path`: path to `mmseqs`
- `--mmseqs2_n_cpu`: CPU threads for MMseqs2

### Template search

- `--template_search`: enable/disable template search (default: `true`)
- `--custom_template_fasta_path`: custom template FASTA (HMMsearch DB)
- `--custom_template_cif_dir`: mmCIF repository matching the custom template FASTA  
  Both custom template flags must be provided together.

### MSA databases selection

- `--default_msa_database`: comma-separated list of which default protein MSA DBs to use:
  - `sm`: small_bfd
  - `ur`: uniref90
  - `up`: uniprot
  - `mg`: mgnify
  - `na`: use none of the default DBs (requires `--custom_msa_database_path`)

### MMseqs2 pipeline mode

- `--mode normal`: full MMseqs2 pipeline (more steps; requires `MMseqs_createDB_normal.sh`)
- `--mode fast`: simplified MMseqs2 pipeline (fewer steps; compatible with either DB build script)

### Custom MSA databases

- `--custom_msa_database_path`: user-provided FASTA database path for additional MSA searches  
  - This flag can be passed **multiple times** to use multiple custom databases (both in `run_af3_mmseqs.py` and `run_intermediate.py`):

```bash
python run_af3_mmseqs.py \
  --json_path /path/to/input.json \
  --output_dir /path/to/out \
  --model_dir /path/to/af3_model_dir \
  --db_dir /path/to/af3_db_dir \
  --mmseqs2_binary_path /path/to/mmseqs \
  --custom_msa_database_path /path/to/custom1.fasta \
  --custom_msa_database_path /path/to/custom2.fasta
```

### Custom template databases

- `--custom_template_fasta_path`: FASTA used by HMMsearch for template candidates
- `--custom_template_cif_dir`: directory containing mmCIF structure files for those templates  

Both must be provided together.

---

## Examples

See `example_scripts/` for runnable command templates.

---

## Acknowledgements

- [AlphaFold 3](https://github.com/google-deepmind/alphafold3): For main architecture
- [MMseqs2](https://github.com/soedinglab/MMseqs2): For powerful MSA search tool
- [ColabFold](https://github.com/sokrypton/ColabFold): For MSA search pipeline
- [AF3Complex](https://github.com/Jfeldman34/AF3Complex): For complex prediction improvement
- [AlphaFast](https://github.com/RomeroLab/alphafast): For some code reference
- [AF3_mmseqs2 from biocheming](https://github.com/biocheming/AF3_mmseqs2): For inital idea

---
