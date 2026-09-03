import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def expand_path(value, project_dir):
    expanded = os.path.expandvars(os.path.expanduser(value))
    path = Path(expanded)
    return path if path.is_absolute() else project_dir / path


def required_file(path, description):
    if not path.is_file():
        raise FileNotFoundError(f"{description} does not exist: {path}")


def main():
    parser = argparse.ArgumentParser(
        description="Run one alignment stage followed by its matching evaluation stage."
    )
    parser.add_argument("config", help="JSON pipeline configuration")
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent.parent
    config_path = expand_path(args.config, project_dir)
    with config_path.open() as config_file:
        config = json.load(config_file)

    method = config["method"].lower()
    if method not in {"cfa", "dfa"}:
        raise ValueError("method must be either 'cfa' or 'dfa'")

    paths = config["paths"]
    alignment = config["alignment"]
    language = alignment["language"]
    negative_mining = alignment["negative_mining"].lower()
    if negative_mining not in {"no", "all", "semantic"}:
        raise ValueError("negative_mining must be 'no', 'all', or 'semantic'")

    input_dataset = expand_path(paths["input_dataset"], project_dir)
    input_representation = expand_path(paths["input_representation"], project_dir)
    input_vocab = expand_path(paths["input_vocab"], project_dir)
    required_file(input_dataset, "input_dataset")
    required_file(input_representation, "input_representation")
    required_file(input_vocab, "input_vocab")

    alignment_script = expand_path(paths["alignment_script"], project_dir)
    evaluation_script = expand_path(paths["evaluation_script"], project_dir)
    required_file(alignment_script, "alignment_script")
    required_file(evaluation_script, "evaluation_script")

    results_dir = expand_path(paths["results_dir"], project_dir)
    mode_dir = results_dir / (
        f"{alignment['mode']}_{input_representation.stem}"
    )
    evaluation_dir = expand_path(paths["evaluation_dir"], project_dir)
    negative_for_evaluation = "true" if negative_mining != "no" else "false"

    alignment_command = [
        sys.executable,
        str(alignment_script),
        str(input_dataset),
        str(input_representation),
        str(input_vocab),
        alignment["mode"],
        language,
        negative_mining,
        str(results_dir),
    ]
    subprocess.run(alignment_command, cwd=project_dir, check=True)

    if not mode_dir.is_dir():
        raise FileNotFoundError(f"Alignment output directory was not created: {mode_dir}")

    evaluation_command = [
        sys.executable,
        str(evaluation_script),
        str(input_dataset),
        str(mode_dir),
        str(input_vocab),
        language,
        negative_for_evaluation,
        str(evaluation_dir),
    ]
    subprocess.run(evaluation_command, cwd=project_dir, check=True)


if __name__ == "__main__":
    main()