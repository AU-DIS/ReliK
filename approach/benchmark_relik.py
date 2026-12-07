#!/usr/bin/env python3
"""Compare the untouched original CLI with the standalone parallel runner."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

import relik_parallel as parallel


ROOT = Path(__file__).resolve().parents[1]


def artifact_paths(dataset, embedding, subgraph_size):
    fold_dir = ROOT / "approach" / "KFold" / f"{dataset}_5_fold"
    paths = [fold_dir / f"subgraphs_{subgraph_size}.csv"]
    for i in range(5):
        paths += [
            fold_dir / f"{i}_th_fold.csv",
            fold_dir / f"{i}th_neg.csv",
            ROOT / "approach" / "trainedEmbeddings" /
            f"{dataset}_{embedding}_5_fold" / f"{dataset}_{i}th" / "trained_model.pkl",
        ]
    return paths


def preflight(args):
    """Require prepared artifacts so the original CLI cannot start training."""
    for dataset in args.datasets:
        if dataset == "Yago2":
            raise ValueError("Yago2 is not supported by this benchmark")
        for embedding in args.embeddings:
            missing = [path for path in artifact_paths(dataset, embedding, args.subgraphs) if not path.is_file()]
            if missing:
                raise FileNotFoundError(
                    "Prepare models, KFold splits, negatives and subgraphs with the original workflow first:\n"
                    + "\n".join(str(path) for path in missing)
                )
        path = ROOT / "approach" / "KFold" / f"{dataset}_5_fold" / f"subgraphs_{args.subgraphs}.csv"
        with path.open(newline="") as handle:
            count = sum(1 for _ in csv.reader(handle))
        if count < args.n_subgraphs:
            raise ValueError(f"{dataset}: only {count} saved subgraphs; requested {args.n_subgraphs}")


def preparation_needed(args, dataset, embedding):
    if any(not path.is_file() for path in artifact_paths(dataset, embedding, args.subgraphs)):
        return True
    path = ROOT / "approach" / "KFold" / f"{dataset}_5_fold" / f"subgraphs_{args.subgraphs}.csv"
    with path.open(newline="") as handle:
        return sum(1 for _ in csv.reader(handle)) < args.n_subgraphs


def ensure_prepared(args, output):
    """Prepare artifacts once, outside every measured benchmark subprocess."""
    if args.skip_preprocessing:
        return
    for dataset in args.datasets:
        for embedding in args.embeddings:
            if not preparation_needed(args, dataset, embedding):
                continue
            run_dir = output / "preprocessing" / dataset / embedding
            run_dir.mkdir(parents=True)
            command = [
                sys.executable, str(ROOT / "approach" / "prepare_relik_benchmark.py"),
                "-d", dataset, "-e", embedding, "-s", str(args.subgraphs),
                "-n", str(args.n_subgraphs), "--seed", str(args.seed),
            ]
            with (run_dir / "command.json").open("x") as handle:
                json.dump(command, handle, indent=2)
            log_path = run_dir / "run.log"
            print(f"Preparing {dataset} / {embedding} (not timed; may train models). Log: {log_path}", flush=True)
            start = time.perf_counter()
            with log_path.open("x") as log:
                process = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            with (run_dir / "measurement.json").open("x") as handle:
                json.dump({"wall_seconds": time.perf_counter() - start,
                           "returncode": process.returncode, "included_in_summary": False}, handle, indent=2)
            if process.returncode:
                raise RuntimeError(f"Preprocessing failed ({process.returncode}); see {log_path}")


def original_workspace(run_dir, dataset, embedding):
    """Keep the original CLI's score/timing writes away from existing outputs."""
    approach = run_dir / "approach"
    approach.mkdir(parents=True)
    for name in ("KFold", "trainedEmbeddings"):
        (approach / name).symlink_to(ROOT / "approach" / name, target_is_directory=True)
    (approach / "scoreData" / f"{dataset}_5" / embedding).mkdir(parents=True)


def command_for(args, dataset, embedding, workers, run_dir):
    common = [
        "-d", dataset, "-e", embedding,
        "-s", str(args.subgraphs), "-n", str(args.n_subgraphs),
        "-r", str(args.ratio), "-heur", args.heuristic,
    ]
    if workers is None:
        # The original CLI checks for the capitalized task name, not 'relik'.
        return [sys.executable, str(ROOT / "approach" / "experiment_controller.py"),
                *common, "-t", "ReliK"]
    return [sys.executable, str(ROOT / "approach" / "relik_parallel.py"),
            *common, "--workers", str(workers), "--seed", str(args.seed),
            "--chunksize", str(args.chunksize), "--torch-threads", str(args.torch_threads),
            "--output", str(run_dir / "scores.csv")]


def run_one(args, dataset, embedding, workers, run_dir):
    if workers is None:
        original_workspace(run_dir, dataset, embedding)
    else:
        run_dir.mkdir(parents=True)
    command = command_for(args, dataset, embedding, workers, run_dir)
    with (run_dir / "command.json").open("x") as handle:
        json.dump(command, handle, indent=2)
    start = time.perf_counter()
    with (run_dir / "run.log").open("x") as log:
        process = subprocess.run(command, cwd=run_dir, stdout=log, stderr=subprocess.STDOUT)
    seconds = time.perf_counter() - start
    record = {"dataset": dataset, "embedding": embedding, "workers": workers,
              "wall_seconds": seconds, "returncode": process.returncode}
    with (run_dir / "measurement.json").open("x") as handle:
        json.dump(record, handle, indent=2)
    if process.returncode:
        raise RuntimeError(f"Benchmark process failed ({process.returncode}); see {run_dir / 'run.log'}")
    return seconds


def column_name(workers):
    return "original_seconds" if workers is None else f"parallel_workers_{workers}_seconds"


def write_summary(path, versions, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["embedding", *(column_name(workers) for workers in versions)])
        writer.writerows(rows)
    temporary.replace(path)


def safe_name(value):
    if not value or value in (".", "..") or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in value):
        raise argparse.ArgumentTypeError("use only letters, digits, hyphens and underscores")
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-d", "--datasets", nargs="+", type=safe_name, required=True)
    parser.add_argument("-e", "--embeddings", nargs="+", type=safe_name, required=True)
    parser.add_argument("--workers", nargs="+", type=parallel.positive_int, default=[1, 2, 4])
    parser.add_argument("--repeats", type=parallel.positive_int, default=3)
    parser.add_argument("-s", "--subgraphs", type=parallel.positive_int, default=60)
    parser.add_argument("-n", "--n-subgraphs", type=parallel.positive_int, default=100)
    # Other original scorers return scalars, incompatible with its CLI reducer.
    parser.add_argument("-heur", "--heuristic", choices=["binomial", "RR"], default="binomial")
    parser.add_argument("-r", "--ratio", type=parallel.sample_ratio, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunksize", type=parallel.positive_int, default=8)
    parser.add_argument("--torch-threads", type=parallel.positive_int, default=1)
    parser.add_argument("--output-dir", type=Path, help="new directory, must not already exist")
    parser.add_argument("--skip-preprocessing", action="store_true", help="require existing artifacts instead of creating missing ones")
    args = parser.parse_args(argv)
    args.datasets = list(dict.fromkeys(args.datasets))
    args.embeddings = list(dict.fromkeys(args.embeddings))
    args.workers = list(dict.fromkeys(args.workers))
    return args


def main(argv=None):
    args = parse_args(argv)
    output = args.output_dir.resolve() if args.output_dir else (
        ROOT / "approach" / "scoreData" / "runtime_comparisons" /
        datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    if "Yago2" in args.datasets:
        raise ValueError("Yago2 is not supported by this benchmark")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "configuration.json").open("x") as handle:
        json.dump({**vars(args), "output_dir": str(output), "python": sys.executable,
                   "metric": "median end-to-end subprocess wall time in seconds"}, handle, indent=2)
    ensure_prepared(args, output)
    preflight(args)
    versions = [None, *args.workers]
    for dataset in args.datasets:
        rows = []
        summary = output / f"{dataset}.csv"
        write_summary(summary, versions, rows)
        for embedding in args.embeddings:
            measurements = {version: [] for version in versions}
            for repeat in range(args.repeats):
                # Rotate execution order to reduce systematic first-run/cache bias.
                offset = repeat % len(versions)
                order = versions[offset:] + versions[:offset]
                for workers in order:
                    label = "original" if workers is None else f"parallel_workers_{workers}"
                    print(f"{dataset} / {embedding} / {label} / repeat {repeat + 1}", flush=True)
                    run_dir = output / "runs" / dataset / embedding / label / f"repeat_{repeat + 1}"
                    elapsed = run_one(args, dataset, embedding, workers, run_dir)
                    measurements[workers].append(elapsed)
                    print(f"  {elapsed:.3f}s", flush=True)
            rows.append([embedding, *(statistics.median(measurements[v]) for v in versions)])
            write_summary(summary, versions, rows)
        print(f"Summary: {summary}", flush=True)


if __name__ == "__main__":
    main()
