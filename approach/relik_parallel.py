"""Standalone CPU benchmark using the unmodified ReliK scoring functions.

Run from any directory; see relik_parallel_README.md for examples. Existing
models and subgraphs are required: this runner never trains or creates them.
"""

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor


ROOT = Path(__file__).resolve().parents[1]
SCORERS = {
    "binomial": "binomial",
    "exact": "getReliKScore",
    "lower": "lower_bound",
    "RR": "RR",
}
_CONTEXT = None
_SCORER = None


def initialize_worker(context, heuristic, torch_threads):
    """Install read-only inputs once per process, including the serial process."""
    import torch
    import experiment_controller as original

    global _CONTEXT, _SCORER
    torch.set_num_threads(torch_threads)
    _CONTEXT = context
    _SCORER = getattr(original, SCORERS[heuristic])


def score_task(task):
    import numpy as np
    import torch

    task_id, subgraph_id, u, v, seed = task
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed % (2**63))
    c = _CONTEXT
    try:
        value = _SCORER(
            u, v, c["graph"], c["models"], c["entity_to_id"],
            c["relation_to_id"], c["known_triples"], c["triples_factory"],
            c["sample"], c["dataset"],
        )
        # Return only small Python values, never tensors/autograd graphs.
        value = tuple(float(x) for x in value) if isinstance(value, tuple) else float(value)
        return task_id, subgraph_id, value
    except Exception as exc:
        raise RuntimeError(
            f"Scoring task {task_id}, subgraph {subgraph_id}, pair {(u, v)!r} failed"
        ) from exc


def build_tasks(graph, subgraphs, seed):
    """Keep every occurrence, even when subgraphs overlap.

    Explicit graph insertion order avoids hash-dependent subgraph traversal
    changing the task seeds between separate benchmark invocations.
    """
    tasks = []
    nodes_in_order = list(graph.nodes())
    for subgraph_id, nodes in enumerate(subgraphs):
        for u in nodes_in_order:
            if u not in nodes:
                continue
            for v in graph.neighbors(u):
                if v in nodes:
                    task_id = len(tasks)
                    tasks.append((task_id, subgraph_id, u, v, seed + task_id))
    return tasks


def scoring_context(context):
    """Exclude TriplesFactory's unpicklable label-vectorization caches.

    The original scoring functions only read these two factory attributes.
    Do not mutate the caller's context or the original factory.
    """
    factory = context["triples_factory"]
    return {
        **context,
        "triples_factory": SimpleNamespace(
            num_entities=int(factory.num_entities),
            num_relations=int(factory.num_relations),
        ),
    }


def run_tasks(tasks, context, heuristic, workers=1, chunksize=8, torch_threads=1):
    if min(workers, chunksize, torch_threads) < 1:
        raise ValueError("workers, chunksize and torch_threads must be positive")
    context = scoring_context(context)
    if workers == 1:
        initialize_worker(context, heuristic, torch_threads)
        return [score_task(task) for task in tasks]
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=initialize_worker,
        initargs=(context, heuristic, torch_threads),
    ) as pool:
        return list(pool.map(score_task, tasks, chunksize=chunksize))


def aggregate_results(results, number_of_subgraphs):
    """Reduce in task order using the original sum/count arithmetic."""
    sums = [None] * number_of_subgraphs
    counts = [0] * number_of_subgraphs
    for _, subgraph_id, value in sorted(results, key=lambda row: row[0]):
        values = value if isinstance(value, tuple) else (value,)
        if sums[subgraph_id] is None:
            sums[subgraph_id] = [0.0] * len(values)
        if len(values) != len(sums[subgraph_id]):
            raise ValueError("Inconsistent scorer result dimensions")
        for i, component in enumerate(values):
            sums[subgraph_id][i] += component
        counts[subgraph_id] += 1
    return [
        tuple(value / count for value in total) if count else None
        for total, count in zip(sums, counts)
    ]


def load_context(args):
    import embedding as emb
    import datahandler as dh
    import networkx as nx
    import torch
    from pykeen.triples import TriplesFactory

    if args.dataset == "Yago2":
        raise ValueError("Yago2 uses a different original loading path and is not supported")
    fold_dir = ROOT / "approach" / "KFold" / f"{args.dataset}_{args.folds}_fold"
    subgraph_file = fold_dir / f"subgraphs_{args.subgraphs}.csv"
    if not subgraph_file.is_file():
        raise FileNotFoundError(f"Create subgraphs with the original setup first: {subgraph_file}")
    model_names = [
        f"{args.dataset}_{args.embedding}_{args.folds}_fold/{args.dataset}_{i}th"
        for i in range(args.folds)
    ]
    for name in model_names:
        path = ROOT / "approach" / "trainedEmbeddings" / name / "trained_model.pkl"
        if not path.is_file():
            raise FileNotFoundError(f"Train models with the original setup first: {path}")

    subgraphs = dh.loadSubGraphs(str(fold_dir), args.subgraphs)
    if len(subgraphs) < args.n_subgraphs:
        raise ValueError(
            f"Requested {args.n_subgraphs} subgraphs, but only {len(subgraphs)} are saved"
        )
    subgraphs = subgraphs[:args.n_subgraphs]
    training, known, entity_map, relation_map, testing, validation = emb.getDataFromPykeen(args.dataset)
    full_dataset = torch.cat((training, testing.mapped_triples, validation.mapped_triples))
    factory = TriplesFactory(full_dataset, entity_to_id=entity_map, relation_to_id=relation_map)
    graph = nx.MultiDiGraph()
    for h, r, t in factory.triples:
        graph.add_edge(h, t, label=r)
    models = [emb.loadModel(name, device="cpu") for name in model_names]
    return {
        "graph": graph, "models": models, "entity_to_id": entity_map,
        "relation_to_id": relation_map, "known_triples": known,
        "triples_factory": factory, "sample": args.ratio, "dataset": args.dataset,
    }, subgraphs


def validate_candidates(tasks, context, heuristic):
    """Reject cases where the original rejection sampler could loop forever."""
    if heuristic == "RR":
        return
    factory = context["triples_factory"]
    population = factory.num_entities * factory.num_relations
    head_counts, tail_counts = {}, {}
    for h, _, t in context["known_triples"]:
        head_counts[h] = head_counts.get(h, 0) + 1
        tail_counts[t] = tail_counts.get(t, 0) + 1
    for _, _, u, v, _ in tasks:
        for entity, counts in ((u, head_counts), (v, tail_counts)):
            available = population - counts.get(context["entity_to_id"][entity], 0)
            if available <= 0:
                raise ValueError(f"Original scorer cannot handle no negative candidates for {entity!r}")
            if heuristic == "binomial" and context["sample"] <= 0.4:
                target = math.ceil(min(population * context["sample"], 1000))
                if target > available:
                    raise ValueError(f"Sample target exceeds available negatives for {entity!r}; reduce --ratio")


def positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def sample_ratio(value):
    parsed = float(value)
    if not 0 < parsed <= 1:
        raise argparse.ArgumentTypeError("must be in (0, 1]")
    return parsed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-d", "--dataset", "--datasetname", required=True)
    parser.add_argument("-e", "--embedding", required=True)
    parser.add_argument("-s", "--subgraphs", type=positive_int, default=60, help="saved subgraph size")
    parser.add_argument("-n", "--n-subgraphs", type=positive_int, default=100)
    parser.add_argument("--folds", type=positive_int, default=5)
    parser.add_argument("-heur", "--heuristic", choices=SCORERS, default="binomial")
    parser.add_argument("-r", "--ratio", type=sample_ratio, default=0.1)
    parser.add_argument("--workers", type=positive_int, default=1)
    parser.add_argument("--chunksize", type=positive_int, default=8)
    parser.add_argument("--torch-threads", type=positive_int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="new CSV path; existing files are never overwritten")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    # Resolve user output before changing cwd for the original hard-coded paths.
    output = args.output.resolve() if args.output else (
        ROOT / "approach" / "scoreData" / "parallel_benchmarks" /
        f"{args.dataset}_{args.embedding}_{args.heuristic}_{time.time_ns()}_w{args.workers}.csv"
    )
    metadata_path = output.with_suffix(output.suffix + ".json")
    if output.exists() or metadata_path.exists():
        raise FileExistsError(f"Choose an unused --output path: {output}")
    os.chdir(ROOT)
    total_start = time.perf_counter()
    context, subgraphs = load_context(args)
    tasks = build_tasks(context["graph"], subgraphs, args.seed)
    validate_candidates(tasks, context, args.heuristic)
    setup_seconds = time.perf_counter() - total_start
    print(f"Scoring {len(tasks)} pair occurrences with {args.workers} worker(s)", flush=True)
    scoring_start = time.perf_counter()
    results = run_tasks(tasks, context, args.heuristic, args.workers, args.chunksize, args.torch_threads)
    scoring_seconds = time.perf_counter() - scoring_start
    aggregation_start = time.perf_counter()
    scores = aggregate_results(results, len(subgraphs))
    aggregation_seconds = time.perf_counter() - aggregation_start
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = ["subgraph", "ReliK"]
    if args.heuristic in ("binomial", "RR"):
        columns += ["sib h", "sib t"]
    with output.open("x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for i, score in enumerate(scores):
            writer.writerow([i, *(score if score is not None else [""] * (len(columns) - 1))])
    import torch
    metadata = {
        "configuration": {**vars(args), "output": str(output)},
        "setup_seconds": setup_seconds,
        "scoring_seconds": scoring_seconds,
        "aggregation_seconds": aggregation_seconds,
        "total_seconds": time.perf_counter() - total_start,
        "pair_occurrences": len(tasks),
        "empty_subgraphs": sum(score is None for score in scores),
        "pairs_per_second": len(tasks) / scoring_seconds if scoring_seconds else None,
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "cpu_count": os.cpu_count(),
        "start_method": "spawn" if args.workers > 1 else "serial",
    }
    with metadata_path.open("x") as handle:
        json.dump(metadata, handle, indent=2)
    print(f"Scoring: {scoring_seconds:.3f}s; total: {metadata['total_seconds']:.3f}s")
    print(f"Scores: {output}\nTimings: {metadata_path}")


if __name__ == "__main__":
    main()
