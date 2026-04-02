import json
import re
import subprocess
import tempfile
import fcntl
import os
import shutil
import argparse
import sys

def parse_arguments():
    def str2bool(v):
        if isinstance(v, bool):
            return v
        if v.lower() in ('yes', 'true', 't', 'y', '1'):
            return True
        elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        
            return False
        else:
            raise argparse.ArgumentTypeError('Boolean value expected.')
    
    parser = argparse.ArgumentParser(description="Run AF3Complex.")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        "--json_path",
        help="Path to the JSON file containing input data (single job or a list of jobs).",
    )
    input_group.add_argument(
        "--input_dir",
        help="Path to a directory containing JSON input files (batch submit).",
    )
    parser.add_argument("--model_dir", required=True, help="Path to the model directory.")
    parser.add_argument("--db_dir", required=True, help="Path to the database directory.")
    parser.add_argument("--output_dir", required=True, help="Path to the output directory.")
    parser.add_argument("--run_inference", type=str2bool, default=True, help="Whether to run inference process.")
    parser.add_argument("--run_data_pipeline", type=str2bool, default=True, help="Whether to run MSA search process.")
    parser.add_argument(
        "--ligand",
        action="store_true",
        help=(
            "Enable ligand mode for inputs containing ligands: run inference twice "
            "(with ligands, then without ligands) and produce two output folders "
            "(*_with_ligands and *_without_ligands). If not set, each input produces "
            "a single output (default behavior)."
        ),
    )
    parser.add_argument("--mmseqs2_binary_path", required=True, help="MMseqs2 binary path, used for protein MSA search.")
    parser.add_argument("--mmseqs2_n_cpu", default=16, type=int, help="Number of CPUs to use for MMseqs2. Default to 16.")
    parser.add_argument(
        "--mode",
        "-m",
        choices=["normal", "fast"],
        default="normal",
        help=(
            "MMseqs2 pipeline mode. 'normal' uses the original full pipeline; "
            "'fast' uses a simplified pipeline (createdb+search+result2msa+unpackdb). "
            "Note: If you use 'normal' mode, you MUST build databases with "
            "AF3_MMseqs/database_pipeline/MMseqs_createDB_normal.sh. "
            "If you use 'fast' mode, both normal/fast DB build scripts are compatible, "
            "and MMseqs_createDB_fast.sh is much faster to build."
        ),
    )
    parser.add_argument("--template_search", type=str2bool, default=True, help="Whether to use template search or not. Default is True.")
    # Define the user-custom database path for MSA search.
    parser.add_argument(
        "--custom_msa_database_path",
        action="append",
        default=None,
        help=(
            "User-custom database path (.fasta/.fa), used for additional MSA search. "
            "This flag can be passed multiple times to use multiple custom databases."
        ),
    )
    
    # Define the user-custom database path (.fasta file) for template search.
    parser.add_argument("--custom_template_fasta_path", default=None, help="User-custom database path (.fasta file), used for template search.")
    # Define the user-custom database structure repository (including .cif files) for template search.
    parser.add_argument("--custom_template_cif_dir", default=None, help="User-custom database structure repository (including all .cif files), used for template search.")
    # A new flag to represent which database will be used for MSA search.
    parser.add_argument("--default_msa_database", default=["sm", "ur", "up", "mg"], 
                        help='Comma-separated (no space allowed) list of default databases to use for MSA search.'
                             'sm: small_bfd, ur: uniref90, up: uniprot, mg: mgnify.'
                             'Default is "sm,ur,up,mg", which means all databases will be used.'
                             'If you set "sm,ur", it means only small_bfd and uniref90 will be used.'
                             'If you do not want to use any default databases, set this parameter as "na.'
                             'In that case, custom_msa_database_path must be set to guarantee MSA generation.')
    

    parser.add_argument("--num_diffusion_samples", default=5, type=int, help="The number of the output structures")
    return parser.parse_args()

def get_processing_file_path(json_file_path):
    """loads the processing file path"""
    json_dir = os.path.dirname(json_file_path)
    return os.path.join(json_dir, "processing_file.txt")

def add_to_processing(processing_file, object_name):
    """adds a protein to the processing file and locks the file temporarily"""
    with open(processing_file, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        current_objects = f.read().splitlines()
        if object_name not in current_objects:
            f.write(object_name + "\n")
        fcntl.flock(f, fcntl.LOCK_UN)  
        print(f"Processing {object_name}")

def remove_from_processing(processing_file, object_name):
    """removes a protein from the processing file once processing is complete"""
    try:
        with open(processing_file, "r+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)  
            current_objects = f.read().splitlines()
            f.seek(0)
            f.truncate()  
            for obj in current_objects:
                if obj != object_name:
                    f.write(obj + "\n")
            fcntl.flock(f, fcntl.LOCK_UN) 
    except FileNotFoundError:
        pass  

def is_in_processing(processing_file, object_name):
    """checks if a protein is currently being processed, which is useful
    for parallel processing"""
    try:
        with open(processing_file, "r") as f:
            fcntl.flock(f, fcntl.LOCK_SH) 
            current_objects = f.read().splitlines()
            fcntl.flock(f, fcntl.LOCK_UN) 
            if object_name in current_objects:
                print(f"{object_name} already in processing. Skipping...")
            return object_name in current_objects
    except FileNotFoundError:
        return False  

def load_json_objects(file_path):
    """loads a json file"""
    with open(file_path, 'r') as file:
        data = json.load(file)
    return data if isinstance(data, list) else [data]

def sanitise_name(name: str) -> str:
    """Matches alphafold3.common.folding_input.Input.sanitised_name()."""
    lower_spaceless_name = str(name).lower().replace(" ", "_")
    allowed = set("abcdefghijklmnopqrstuvwxyz0123456789_-." )
    return "".join([c for c in lower_spaceless_name if c in allowed])

def iter_input_json_files(input_dir: str) -> list[str]:
    """Returns sorted JSON files under input_dir, excluding *_data.json."""
    all_files = []
    for name in os.listdir(input_dir):
        if not name.endswith(".json"):
            continue
        # Avoid accidentally re-feeding data pipeline outputs.
        if name.endswith("_data.json"):
            continue
        path = os.path.join(input_dir, name)
        if os.path.isfile(path):
            all_files.append(path)
    return sorted(all_files)

def build_intermediate_command(
    *,
    intermediate_script: str,
    json_path: str | None,
    input_dir: str | None,
    model_dir: str,
    db_dir: str,
    output_dir: str,
    run_data_pipeline: bool,
    run_inference: bool,
    mmseqs2_binary_path: str,
    mmseqs2_n_cpu: int,
    template_search: bool,
    custom_msa_database_path: list[str] | None,
    custom_template_fasta_path: str | None,
    custom_template_cif_dir: str | None,
    default_msa_database,
    num_diffusion_samples: int,
    mode: str,
) -> list[str]:
    if (json_path is None) == (input_dir is None):
        raise ValueError("Exactly one of json_path or input_dir must be specified.")

    def _append_absl_bool_flag(cmd_list: list[str], flag_name: str, flag_value: bool) -> None:
        # absl.flags boolean style: --flag / --noflag (no equals form needed).
        prefix = "" if flag_value else "no"
        cmd_list.append(f"--{prefix}{flag_name}")

    cmd = [sys.executable, intermediate_script]
    if json_path is not None:
        cmd += ["--json_path", json_path]
    else:
        cmd += ["--input_dir", input_dir]

    cmd += [
        "--model_dir", model_dir,
        "--db_dir", db_dir,
        "--output_dir", output_dir,
        "--mmseqs2_binary_path", mmseqs2_binary_path,
        "--mmseqs2_n_cpu", str(mmseqs2_n_cpu),
        "--default_msa_database",
        ",".join(default_msa_database) if isinstance(default_msa_database, list) else str(default_msa_database),
        "--num_diffusion_samples", str(num_diffusion_samples),
        "--mode", mode,
    ]

    _append_absl_bool_flag(cmd, "run_data_pipeline", run_data_pipeline)
    _append_absl_bool_flag(cmd, "run_inference", run_inference)
    _append_absl_bool_flag(cmd, "template_search", template_search)

    if custom_msa_database_path is not None:
        for db_path in custom_msa_database_path:
            if db_path:
                cmd += ["--custom_msa_database_path", db_path]
    if custom_template_fasta_path is not None:
        cmd += ["--custom_template_fasta_path", custom_template_fasta_path]
    if custom_template_cif_dir is not None:
        cmd += ["--custom_template_cif_dir", custom_template_cif_dir]
    return cmd

def main():
    args = parse_arguments()

    json_path = args.json_path
    input_dir = args.input_dir
    model_dir = args.model_dir
    db_dir = args.db_dir
    output_dir = args.output_dir
    run_data_pipeline = args.run_data_pipeline
    run_inference = args.run_inference
    ligand_mode = args.ligand
    mmseqs2_binary_path = args.mmseqs2_binary_path
    mmseqs2_n_cpu = args.mmseqs2_n_cpu
    mode = args.mode
    template_search = args.template_search
    custom_msa_database_path = args.custom_msa_database_path
    custom_template_fasta_path = args.custom_template_fasta_path
    custom_template_cif_dir = args.custom_template_cif_dir
    default_msa_database = args.default_msa_database    
    new_temp_file_path = None
    num_diffusion_samples = args.num_diffusion_samples
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    intermediate_script = os.path.join(script_dir, 'run_intermediate.py')
    child_env = os.environ.copy()
    child_env['PYTHONPATH'] = script_dir + os.pathsep + child_env.get('PYTHONPATH', '')
    
    processed_count = 0

    # Determine input objects.
    if json_path is not None:
        input_json_files = [json_path]
        processing_file = get_processing_file_path(json_path)
    else:
        input_json_files = iter_input_json_files(input_dir)
        processing_file = os.path.join(input_dir, "processing_file.txt")

    # Flatten potential list-of-jobs JSON into per-job dicts (af3-only).
    jobs: list[dict] = []
    for fp in input_json_files:
        for obj in load_json_objects(fp):
            if not isinstance(obj, dict) or "name" not in obj:
                raise ValueError(f"Invalid AF3 input JSON object in {fp}")
            jobs.append(obj)

    # Filter already-generated outputs.
    runnable_jobs: list[dict] = []
    ligand_jobs: list[dict] = []
    for job in jobs:
        name = job["name"]
        base_name = sanitise_name(name)
        output_legacy_dir_check = os.path.join(output_dir, name)
        output_legacy_lower_dir_check = os.path.join(output_dir, str(name).lower())
        output_base_dir_check = os.path.join(output_dir, base_name)
        output_with_ligands_dir_check = os.path.join(output_dir, f"{base_name}_with_ligands")
        output_without_ligands_dir_check = os.path.join(output_dir, f"{base_name}_without_ligands")

        already_done = (
            os.path.isdir(output_base_dir_check)
            or os.path.isdir(output_with_ligands_dir_check)
            or os.path.isdir(output_without_ligands_dir_check)
            or os.path.isdir(output_legacy_dir_check)
            or os.path.isdir(output_legacy_lower_dir_check)
        )
        if already_done or is_in_processing(processing_file, name):
            print(f"A model has already been generated for {name}")
            continue
        sequences = job.get("sequences", [])
        contains_ligand = any("ligand" in seq for seq in sequences)
        if ligand_mode and contains_ligand:
            ligand_jobs.append(job)
        runnable_jobs.append(job)

    if not runnable_jobs:
        print("No runnable jobs found.")
        print("Finish folding 0 proteins.")
        return

    # For batch submit, write a temporary input_dir and call run_intermediate once.
    with tempfile.TemporaryDirectory(prefix="af3_inputs_") as tmp_input_dir:
        for idx, job in enumerate(runnable_jobs):
            # Keep filenames stable & unique.
            safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(job["name"]).strip()) or f"job_{idx}"
            out_path = os.path.join(tmp_input_dir, f"{idx:06d}_{safe_name}.json")
            with open(out_path, "w") as f:
                json.dump(job, f)

        cmd = build_intermediate_command(
            intermediate_script=intermediate_script,
            json_path=None,
            input_dir=tmp_input_dir,
            model_dir=model_dir,
            db_dir=db_dir,
            output_dir=output_dir,
            run_data_pipeline=run_data_pipeline,
            run_inference=run_inference,
            mmseqs2_binary_path=mmseqs2_binary_path,
            mmseqs2_n_cpu=mmseqs2_n_cpu,
            template_search=template_search,
            custom_msa_database_path=custom_msa_database_path,
            custom_template_fasta_path=custom_template_fasta_path,
            custom_template_cif_dir=custom_template_cif_dir,
            default_msa_database=default_msa_database,
            num_diffusion_samples=num_diffusion_samples,
            mode=mode,
        )
        if ligand_mode:
            cmd.append("--ligand")

        try:
            for job in runnable_jobs:
                add_to_processing(processing_file, job["name"])
            subprocess.run(cmd, check=True, cwd=script_dir, env=child_env)
            processed_count += len(runnable_jobs)
            print(f"Batch run successfully generated {len(runnable_jobs)} models.")
        except subprocess.CalledProcessError as e:
            print(f"Error running the AlphaFold intermediary script in batch mode: {e}")
            raise
        finally:
            for job in runnable_jobs:
                remove_from_processing(processing_file, job["name"])

    # Secondary runs for ligand jobs (per-protein), to generate *_without_ligands.
    for individual_json in ligand_jobs:
        new_temp_file_path = None
        protein_id = individual_json["name"]
        base_name = sanitise_name(protein_id)
        without_base_name = sanitise_name(f"{protein_id}_without_ligands")
        sequences = individual_json.get("sequences", [])
        contains_ligand = any("ligand" in seq for seq in sequences)
        if not contains_ligand:
            continue
        if not run_inference:
            continue

        try:
            protein_folder = os.path.join(output_dir, base_name)
            data_json_path = os.path.join(protein_folder, f"{base_name}_data.json")
            if not os.path.exists(data_json_path):
                continue

            with open(data_json_path, "r") as data_file:
                new_json = json.load(data_file)

            new_json["name"] = f"{new_json['name']}_without_ligands"
            without_base_name = sanitise_name(new_json["name"]) or without_base_name
            new_sequences = [seq for seq in new_json.get("sequences", []) if "ligand" not in seq]
            new_json["sequences"] = new_sequences

            with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as new_temp_file:
                json.dump(new_json, new_temp_file)
                new_temp_file_path = new_temp_file.name

            print(f"Generating a secondary model for {protein_id}")
            second_cmd = build_intermediate_command(
                intermediate_script=intermediate_script,
                json_path=new_temp_file_path,
                input_dir=None,
                model_dir=model_dir,
                db_dir=db_dir,
                output_dir=output_dir,
                # The secondary run starts from the already-generated *_data.json
                # (data pipeline outputs). Do not re-run the data pipeline.
                run_data_pipeline=False,
                run_inference=run_inference,
                mmseqs2_binary_path=mmseqs2_binary_path,
                mmseqs2_n_cpu=mmseqs2_n_cpu,
                template_search=template_search,
                custom_msa_database_path=custom_msa_database_path,
                custom_template_fasta_path=custom_template_fasta_path,
                custom_template_cif_dir=custom_template_cif_dir,
                default_msa_database=default_msa_database,
                num_diffusion_samples=num_diffusion_samples,
                mode=mode,
            )
            second_cmd.append("--ligand")
            subprocess.run(second_cmd, check=True, cwd=script_dir, env=child_env)
            os.remove(new_temp_file_path)

        except subprocess.CalledProcessError as e:
            print(f"Error running the secondary (without ligands) job for {protein_id}: {e}")
        finally:
            if new_temp_file_path and os.path.exists(new_temp_file_path):
                os.remove(new_temp_file_path)

        # Compare ranking scores and rename/copy folders (same behavior as original).
        try:
            protein_folder = os.path.join(output_dir, base_name)
            protein_summary_path = os.path.join(protein_folder, f"{base_name}_summary_confidences.json")
            without_ligand_folder = os.path.join(output_dir, without_base_name)
            without_ligand_summary_path = os.path.join(
                without_ligand_folder,
                f"{without_base_name}_summary_confidences.json",
            )

            with open(protein_summary_path, "r") as f:
                protein_summary = json.load(f)
            protein_ranking_score = protein_summary.get("ranking_score", -1)
            print(f"With ligands score: {protein_ranking_score}")

            with open(without_ligand_summary_path, "r") as f:
                without_ligand_summary = json.load(f)
            without_ligand_ranking_score = without_ligand_summary.get("ranking_score", -1)
            print(f"Without ligands score: {without_ligand_ranking_score}")

            with_ligand_folder = os.path.join(output_dir, f"{base_name}_with_ligands")
            os.makedirs(with_ligand_folder, exist_ok=True)

            for file in os.listdir(protein_folder):
                old_path = os.path.join(protein_folder, file)
                if os.path.isfile(old_path):
                    if base_name in file:
                        new_file = file.replace(base_name, f"{base_name}_with_ligands")
                    else:
                        new_file = file
                    new_path = os.path.join(with_ligand_folder, new_file)
                    shutil.copy2(old_path, new_path)
                elif os.path.isdir(old_path):
                    shutil.copytree(old_path, os.path.join(with_ligand_folder, os.path.basename(old_path)))
            shutil.rmtree(protein_folder)

        except (FileNotFoundError, json.JSONDecodeError, KeyError) as e:
            print(f"Error comparing ranking scores: {e}")

    print(f"Finish folding {processed_count} proteins.")

if __name__ == "__main__":
    main()
