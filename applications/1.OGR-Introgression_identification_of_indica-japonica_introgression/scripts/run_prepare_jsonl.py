#!/usr/bin/env python3
"""Decompress genome FASTA files and write sliding-window JSONL datasets."""
import argparse
import gzip
import json
import shutil
import tarfile
from pathlib import Path

import yaml


FASTA_SUFFIXES = (".fa", ".fasta", ".fna")
GFF_MARKERS = (".gff", ".gff3", ".gtf")
VALID_SPLITS = ("train", "eval", "test")
REPO_ROOT = Path(__file__).resolve().parent.parent


def source_path_for_jsonl(fasta_file):
    path = Path(fasta_file).expanduser().resolve()
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def is_gff_name(name):
    lower = name.lower()
    return any(marker in lower for marker in GFF_MARKERS)


def is_compressed_fasta_name(name):
    lower = name.lower()
    if is_gff_name(lower):
        return False
    return lower.endswith((".fa.gz", ".fasta.gz", ".fna.gz"))


def is_tar_archive_name(name):
    lower = name.lower()
    return lower.endswith(".tar.gz") or lower.endswith(".tgz")


def looks_like_fasta_text(sample_text):
    for line in sample_text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped.startswith(">")
    return False


def peek_text(path, n_bytes=256):
    with open(path, "rb") as handle:
        raw = handle.read(n_bytes)
    return raw.decode("utf-8", errors="replace")


def is_fasta_file(path):
    path = Path(path)
    if not path.is_file() or is_gff_name(path.name):
        return False
    lower = path.name.lower()
    if lower.endswith(".gz") or lower.endswith(".tgz"):
        return False
    if lower.endswith(FASTA_SUFFIXES):
        return True
    return looks_like_fasta_text(peek_text(path))


def decompress_gzip_to(src_path, dest_path):
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(src_path, "rb") as src, open(dest_path, "wb") as dest:
        shutil.copyfileobj(src, dest)


def extract_tar_members(archive_path, dest_dir):
    extracted = []
    with tarfile.open(archive_path, "r:*") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            member_name = Path(member.name).name
            if is_gff_name(member_name):
                continue
            dest_path = dest_dir / member_name
            if dest_path.exists():
                print(f"Skip extract, already exists: {dest_path}")
                extracted.append(dest_path)
                continue
            source = tar.extractfile(member)
            if source is None:
                continue
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            with source, open(dest_path, "wb") as dest:
                shutil.copyfileobj(source, dest)
            print(f"Extracted {archive_path.name} -> {dest_path}")
            extracted.append(dest_path)
    return extracted


def decompress_in_dir(sample_dir):
    sample_dir = Path(sample_dir)
    for path in sorted(sample_dir.iterdir()):
        if not path.is_file() or is_gff_name(path.name):
            continue
        if is_compressed_fasta_name(path.name):
            dest_path = sample_dir / path.name[:-3]
            if dest_path.exists():
                print(f"Skip decompress, already exists: {dest_path}")
            else:
                print(f"Decompress {path} -> {dest_path}")
                decompress_gzip_to(path, dest_path)
            continue
        if is_tar_archive_name(path.name) and "genome" in path.name.lower():
            extract_tar_members(path, sample_dir)


def collect_fasta_files(sample_dir):
    sample_dir = Path(sample_dir)
    decompress_in_dir(sample_dir)
    fasta_files = [
        path for path in sorted(sample_dir.iterdir())
        if path.is_file() and is_fasta_file(path)
    ]
    if not fasta_files:
        raise FileNotFoundError(f"No FASTA file found in {sample_dir}")
    return fasta_files


def prepare_fasta_file(file_path):
    file_path = Path(file_path)
    if is_gff_name(file_path.name):
        raise ValueError(f"GFF file is not a FASTA input: {file_path}")
    if is_compressed_fasta_name(file_path.name):
        dest_path = file_path.with_name(file_path.name[:-3])
        if dest_path.exists():
            print(f"Skip decompress, already exists: {dest_path}")
        else:
            print(f"Decompress {file_path} -> {dest_path}")
            decompress_gzip_to(file_path, dest_path)
        file_path = dest_path
    elif is_tar_archive_name(file_path.name) and "genome" in file_path.name.lower():
        extracted = extract_tar_members(file_path, file_path.parent)
        fasta_files = [path for path in extracted if is_fasta_file(path)]
        if not fasta_files:
            raise FileNotFoundError(f"No FASTA file extracted from {file_path}")
        return fasta_files
    if not is_fasta_file(file_path):
        raise ValueError(f"Not a FASTA file: {file_path}")
    return [file_path]


def dir_has_fasta_or_archive(path):
    path = Path(path)
    for child in path.iterdir():
        if not child.is_file() or is_gff_name(child.name):
            continue
        if is_fasta_file(child) or is_compressed_fasta_name(child.name):
            return True
        if is_tar_archive_name(child.name) and "genome" in child.name.lower():
            return True
    return False


def resolve_input_groups(fasta_paths):
    """Return list of (sample_name, fasta_files).

    Each input path may be:
    - a FASTA file or compressed FASTA/genome archive
    - a sample directory that contains FASTA files
    - a parent directory whose subdirectories are samples
    """
    groups = []
    for raw_path in fasta_paths:
        path = Path(raw_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Input path not found: {path}")
        if path.is_file():
            sample = path.parent.name
            groups.append((sample, prepare_fasta_file(path)))
            continue
        if dir_has_fasta_or_archive(path):
            groups.append((path.name, collect_fasta_files(path)))
            continue
        sample_dirs = [
            child for child in sorted(path.iterdir())
            if child.is_dir() and dir_has_fasta_or_archive(child)
        ]
        if not sample_dirs:
            raise FileNotFoundError(f"No FASTA files or sample directories found in {path}")
        for sample_dir in sample_dirs:
            groups.append((sample_dir.name, collect_fasta_files(sample_dir)))
    return groups


def read_fasta(file_path):
    sequences = {}
    current_id = None
    current_seq = []
    with open(file_path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id is not None:
                    sequences[current_id] = "".join(current_seq)
                current_id = line[1:]
                current_seq = []
            else:
                current_seq.append(line)
        if current_id is not None:
            sequences[current_id] = "".join(current_seq)
    return sequences


def trim_n(sequence):
    sequence = sequence.upper()
    start = 0
    end = len(sequence)
    while start < end and sequence[start] == "N":
        start += 1
    while end > start and sequence[end - 1] == "N":
        end -= 1
    return sequence[start:end], [start, end]


def sliding_window_all(sequence, window_size, step):
    windows = []
    seq_len = len(sequence)
    if seq_len == 0:
        return windows
    for start in range(0, seq_len, step):
        end = min(start + window_size, seq_len)
        window = sequence[start:end]
        if window:
            windows.append({"window": window, "seq_start_end": [start, end]})
        if end == seq_len:
            break
    return windows


def size_tag(value):
    return f"{value // 1000}k" if value % 1000 == 0 else str(value)


def dataset_name_for(sample, window_size, step_size):
    return f"{sample}_{size_tag(window_size)}_{size_tag(step_size)}"


def parse_label(label_text):
    parts = [item.strip() for item in label_text.replace(" ", ",").split(",") if item.strip()]
    if not parts:
        raise ValueError(f"Invalid --label: {label_text}")
    values = []
    for item in parts:
        number = float(item)
        values.append(int(number) if number.is_integer() else number)
    return values


def normalize_sample_info(loaded, source):
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"{source} must be a mapping of sample name to variety/label")
    sample_info = {}
    for sample, info in loaded.items():
        if not isinstance(info, dict):
            raise ValueError(f"{source} entry for {sample!r} must be a dict")
        item = dict(info)
        if "label" in item and isinstance(item["label"], str):
            item["label"] = parse_label(item["label"])
        sample_info[str(sample)] = item
    return sample_info


def load_sample_info(sample_labels_text, sample_info_path):
    sample_info = {}
    if sample_labels_text:
        sample_info.update(
            normalize_sample_info(json.loads(sample_labels_text), "--sample-labels")
        )
    if sample_info_path:
        with open(sample_info_path, "r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        sample_info.update(normalize_sample_info(loaded, sample_info_path))
    return sample_info


def resolve_label_info(sample, sample_info, cli_label, cli_variety):
    if sample in sample_info:
        info = dict(sample_info[sample])
        if cli_label is not None:
            info["label"] = cli_label
        if cli_variety is not None:
            info["variety"] = cli_variety
        if "label" not in info:
            raise ValueError(f"Sample {sample!r} is missing label in sample info")
        info.setdefault("variety", sample)
        return info
    if cli_label is None:
        raise ValueError(
            f"Unknown sample {sample!r}. Provide --label/--variety, --sample-labels, or --sample-info."
        )
    return {"variety": cli_variety or sample, "label": cli_label}


def write_sample_jsonl(
    sample,
    fasta_files,
    output_path,
    window_size,
    step_size,
    label_info,
    append=False,
    start_id=0,
):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_records = 0
    n_short = 0
    min_len = None
    max_len = 0
    mode = "a" if append else "w"
    with open(output_path, mode, encoding="utf-8") as out:
        for fasta_file in fasta_files:
            sequences = read_fasta(fasta_file)
            print(f"Processing {fasta_file}, n_seq={len(sequences)}")
            for seq_id, sequence in sequences.items():
                trimmed_seq, span = trim_n(sequence)
                windows = sliding_window_all(
                    trimmed_seq, window_size=window_size, step=step_size
                )
                for window in windows:
                    start, end = window["seq_start_end"]
                    seq = window["window"]
                    seq_len = len(seq)
                    if seq_len < window_size:
                        n_short += 1
                    min_len = seq_len if min_len is None else min(min_len, seq_len)
                    max_len = max(max_len, seq_len)
                    item = {
                        "id": start_id + n_records,
                        "sequence": seq,
                        "label": label_info["label"],
                        "variety": label_info["variety"],
                        "sample": sample,
                        "source": source_path_for_jsonl(fasta_file),
                        "seq_id": seq_id,
                        "start": span[0] + start,
                        "end": span[0] + end,
                    }
                    out.write(json.dumps(item, ensure_ascii=False) + "\n")
                    n_records += 1
    return {
        "n_records": n_records,
        "n_short": n_short,
        "min_length": min_len or 0,
        "max_length": max_len,
    }


def existing_splits(dataset_dir):
    splits = []
    for split in VALID_SPLITS:
        if (Path(dataset_dir) / f"{split}.jsonl").is_file():
            splits.append(split)
    return splits


def jsonl_stats(jsonl_path):
    n_records = 0
    min_len = None
    max_len = 0
    with open(jsonl_path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            seq_len = len(rec.get("sequence", ""))
            min_len = seq_len if min_len is None else min(min_len, seq_len)
            max_len = max(max_len, seq_len)
            n_records += 1
    return {
        "n_records": n_records,
        "min_length": min_len or 0,
        "max_length": max_len,
    }


def write_datasets_info(output_dir, dataset_names, max_length):
    output_dir = Path(output_dir)
    info_path = output_dir / "datasets_info.yaml"
    if info_path.exists():
        with open(info_path, "r", encoding="utf-8") as handle:
            info = yaml.safe_load(handle) or {}
    else:
        info = {}
    info.setdefault("support_dataset", [])
    info.setdefault("dataset_feature", {})
    for dataset_name in dataset_names:
        dataset_dir = output_dir / dataset_name
        splits = existing_splits(dataset_dir)
        stats_list = [jsonl_stats(dataset_dir / f"{split}.jsonl") for split in splits]
        sample_num = sum(item["n_records"] for item in stats_list)
        min_length = min((item["min_length"] for item in stats_list), default=0)
        if dataset_name not in info["support_dataset"]:
            info["support_dataset"].append(dataset_name)
        info["dataset_feature"][dataset_name] = {
            "seq_for_item": 1,
            "seq_key": "sequence",
            "label_key": "label",
            "eval_task": "labels",
            "data_split": splits,
            "split_name": {"train": "train", "eval": "eval", "test": "test"},
            "sample_num": sample_num,
            "min_length": min_length,
            "max_length": max_length,
        }
    info["default_dataset"] = info["support_dataset"][:1] or ["none"]
    with open(info_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(info, handle, allow_unicode=True, sort_keys=False)
    print(f"Wrote {info_path}")


def parse_args():
    repo_root = REPO_ROOT
    parser = argparse.ArgumentParser(
        description="Decompress FASTA genomes and write sliding-window JSONL files for train/eval/test."
    )
    parser.add_argument(
        "--fasta-path",
        "--fasta-dir",
        dest="fasta_path",
        nargs="+",
        default=[str(repo_root / "data_root" / "fasta_data")],
        help=(
            "One or more input paths. Each path can be a FASTA file, a sample directory, "
            "or a parent directory that contains sample subdirectories."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(repo_root / "data_root" / "jsonl_data"),
        help="Directory for datasets_info.yaml and dataset JSONL folders.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="",
        help="If set, write all inputs into this dataset folder. Otherwise use one folder per sample.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=VALID_SPLITS,
        help="Which split file to write: train, eval, or test.",
    )
    parser.add_argument("--window-size", type=int, required=True)
    parser.add_argument("--step-size", type=int, required=True)
    parser.add_argument(
        "--max-length",
        type=int,
        default=8000,
        help="Tokenizer max_length recorded in datasets_info.yaml.",
    )
    parser.add_argument(
        "--label",
        type=str,
        default="",
        help="Optional label override, e.g. 1,0 or 0,1.",
    )
    parser.add_argument(
        "--variety",
        type=str,
        default="",
        help="Optional variety override, e.g. jap or ind.",
    )
    parser.add_argument(
        "--sample-labels",
        type=str,
        default="",
        help='JSON mapping sample name to variety/label, e.g. {"YF47":{"variety":"jap","label":[1,0]}}.',
    )
    parser.add_argument(
        "--sample-info",
        type=str,
        default="",
        help="Optional YAML mapping sample name to variety/label.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    if args.window_size <= 0 or args.step_size <= 0:
        raise ValueError("window-size and step-size must be positive")

    cli_label = parse_label(args.label) if args.label.strip() else None
    cli_variety = args.variety.strip() or None
    sample_info = load_sample_info(args.sample_labels.strip(), args.sample_info or None)
    groups = resolve_input_groups(args.fasta_path)
    if not groups:
        raise FileNotFoundError("No FASTA inputs resolved from --fasta-path")

    output_dir.mkdir(parents=True, exist_ok=True)
    written_datasets = []
    combined_name = args.dataset_name.strip()
    combined_path = None
    combined_records = 0
    if combined_name:
        combined_path = output_dir / combined_name / f"{args.split}.jsonl"
        if combined_path.exists():
            combined_path.unlink()

    for index, (sample, fasta_files) in enumerate(groups):
        label_info = resolve_label_info(sample, sample_info, cli_label, cli_variety)
        if combined_name:
            stats = write_sample_jsonl(
                sample=sample,
                fasta_files=fasta_files,
                output_path=combined_path,
                window_size=args.window_size,
                step_size=args.step_size,
                label_info=label_info,
                append=index > 0,
                start_id=combined_records,
            )
            combined_records += stats["n_records"]
            dataset_name = combined_name
            jsonl_path = combined_path
        else:
            dataset_name = dataset_name_for(sample, args.window_size, args.step_size)
            jsonl_path = output_dir / dataset_name / f"{args.split}.jsonl"
            stats = write_sample_jsonl(
                sample=sample,
                fasta_files=fasta_files,
                output_path=jsonl_path,
                window_size=args.window_size,
                step_size=args.step_size,
                label_info=label_info,
            )
        if dataset_name not in written_datasets:
            written_datasets.append(dataset_name)
        print(
            f"Wrote {jsonl_path}: sample={sample}, records={stats['n_records']}, "
            f"short_windows={stats['n_short']}, "
            f"min_length={stats['min_length']}, max_length={stats['max_length']}"
        )

    write_datasets_info(output_dir, written_datasets, args.max_length)


if __name__ == "__main__":
    main()
