"""Create missing benchmark artifacts using the original preprocessing helpers.

Normally launched by benchmark_relik.py, outside its timed runs. Existing
models/splits/negatives are reused and saved subgraphs are only appended to.
"""

import argparse
import gc
import os
from pathlib import Path
import random

from relik_parallel import positive_int


ROOT = Path(__file__).resolve().parents[1]


def check_splits(fold_dir, dataset):
    """Never regenerate split indices behind already-trained models."""
    paths = [fold_dir / f"{i}_th_fold.csv" for i in range(5)]
    present = [path.is_file() for path in paths]
    if all(present):
        return True
    dependent_models = list((ROOT / "approach" / "trainedEmbeddings").glob(
        f"{dataset}_*_5_fold/{dataset}_*th/trained_model.pkl"
    ))
    if any(present) or dependent_models or list(fold_dir.glob("*th_neg.csv")):
        raise ValueError(
            f"Missing or incomplete KFold splits in {fold_dir}, but related artifacts already exist. "
            "Restore the original split files before continuing; generating different splits "
            "would invalidate existing models/negatives. No existing files were replaced."
        )
    return False


def prepare(args):
    # Keep imports local so orchestration and CLI help do not need ML packages.
    import numpy as np
    import torch
    import embedding as emb
    import datahandler as dh
    from pykeen.triples import TriplesFactory

    os.chdir(ROOT)  # Original helpers use repository-relative paths.
    random.seed(args.seed)
    np.random.seed(args.seed % (2**32))
    torch.manual_seed(args.seed % (2**63))
    fold_dir = ROOT / "approach" / "KFold" / f"{args.dataset}_5_fold"
    have_splits = check_splits(fold_dir, args.dataset)
    training, known, entity_map, relation_map, testing, validation = emb.getDataFromPykeen(args.dataset)
    full_dataset = torch.cat((training, testing.mapped_triples, validation.mapped_triples))
    if not have_splits:
        print("Creating five KFold splits", flush=True)
        dh.generateKFoldSplit(full_dataset, args.dataset, random_seed=args.seed, n_split=5)

    subgraph_path = fold_dir / f"subgraphs_{args.subgraphs}.csv"
    subgraphs = dh.loadSubGraphs(str(fold_dir), args.subgraphs) if subgraph_path.is_file() else []
    missing_count = max(0, args.n_subgraphs - len(subgraphs))
    if missing_count:
        # The original random walk cannot terminate if the requested size is
        # larger than the number of entities appearing in the training graph.
        if args.subgraphs > len(set(training[:, [0, 2]].reshape(-1).tolist())):
            raise ValueError("Requested subgraph size exceeds entities in the training graph")
        print(f"Creating {missing_count} additional subgraphs", flush=True)
        new_subgraphs = dh.createSubGraphs(
            training, entity_map, relation_map,
            size_of_graphs=args.subgraphs, number_of_graphs=missing_count,
        )
        dh.storeSubGraphs(str(fold_dir), new_subgraphs)

    for i in range(5):
        model_name = f"{args.dataset}_{args.embedding}_5_fold/{args.dataset}_{i}th"
        model_path = ROOT / "approach" / "trainedEmbeddings" / model_name / "trained_model.pkl"
        negative_path = fold_dir / f"{i}th_neg.csv"
        if model_path.is_file() and negative_path.is_file():
            print(f"Reusing fold {i}: model and negatives", flush=True)
            continue
        train_ids, test_ids = dh.loadKFoldSplit(i, args.dataset, n_split=5)
        factory_kwargs = dict(entity_to_id=entity_map, relation_to_id=relation_map)
        if args.embedding == "CompGCN":
            factory_kwargs["create_inverse_triples"] = True
        train_factory = TriplesFactory(full_dataset[train_ids], **factory_kwargs)
        test_factory = TriplesFactory(full_dataset[test_ids], **factory_kwargs)
        if not negative_path.is_file():
            print(f"Creating negatives for fold {i}", flush=True)
            negatives, _ = dh.createNegTripleHT(known, full_dataset[test_ids].tolist(), train_factory)
            dh.storeTriples(str(negative_path.with_suffix("")), negatives)
        if not model_path.is_file():
            print(f"Training {args.embedding}, fold {i} (50 dimensions, 50 epochs)", flush=True)
            # Match experiment_controller.getOrTrainModels() without its globals
            # or its eager loading of every previously trained model.
            model, triples = emb.trainEmbedding(
                train_factory, test_factory, random_seed=42, saveModel=True,
                savename=model_name, embedd=args.embedding, dimension=50, epoch_nmb=50,
            )
            del model, triples
        del train_factory, test_factory
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print("Preprocessing complete", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-d", "--dataset", required=True)
    parser.add_argument("-e", "--embedding", required=True)
    parser.add_argument("-s", "--subgraphs", type=positive_int, default=60)
    parser.add_argument("-n", "--n-subgraphs", type=positive_int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.dataset == "Yago2":
        parser.error("Yago2 is not supported")
    prepare(args)


if __name__ == "__main__":
    main()
