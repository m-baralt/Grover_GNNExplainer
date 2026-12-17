"""Generate and evaluate GROVER explanations for a saved GEA split."""

import argparse
import pickle
from pathlib import Path
import torch
from gnnexplainer_smarts_motifs import run_pipeline
from gnnexplainer_repeat_analysis import run_repeats

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-path", required=True, type=Path, help="GEA graph-level NPZ.")
    parser.add_argument("--data-path", required=True, type=Path, help="GROVER data CSV.")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Trained GROVER checkpoint.")
    parser.add_argument("--model-dir", required=True, type=Path, help="GROVER model directory.")
    parser.add_argument("--splits", required=True, type=Path, help="Portable GEA split file.")
    parser.add_argument("--split", default="test", help="Split key to run (default: test).")
    parser.add_argument("--motifs", required=True, type=Path, help="Trusted SMARTS dictionary pickle.")
    parser.add_argument("--output-dir", type=Path, default=Path("grover_results"))
    parser.add_argument("--epochs", type=int, default=100, help="GNNExplainer epochs.")
    parser.add_argument("--lr", type=float, default=0.01, help="GNNExplainer learning rate.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Atom and bond score cutoff.")
    parser.add_argument("--min-atom-fraction", type=float, default=0.5, help="SMARTS match coverage cutoff.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--wandb-entity", help="Enable W&B logging for this entity.")
    parser.add_argument("--repeats", type=int, help="Number of fresh mask runs, e.g. 100.")
    parser.add_argument("--seed", type=int, default=0, help="First seed for repeated mask runs.")
    return parser.parse_args(argv)


def build_grover_args(options):
    checkpoint = str(options.checkpoint.resolve())
    model_dir = str(options.model_dir.resolve())
    return argparse.Namespace(
        data_path=str(options.data_path.resolve()),
        save_dir=model_dir,
        checkpoint_dir=model_dir,
        checkpoint_paths=[checkpoint],
        dataset_type="classification",
        split_type="scaffold_balanced",
        split_sizes=[0.7, 0.15, 0.15],
        metric="accuracy",
        ensemble_size=1,
        num_folds=1,
        ffn_hidden_size=200,
        batch_size=1,
        epochs=60,
        init_lr=0.00015,
        self_attention=True,
        save_smiles_splits=True,
        use_wandb=options.wandb_entity is not None,
        wandb_entity=options.wandb_entity,
        num_workers=0,
        dropout=0.1,
        ffn_num_layers=1,
        features_path=None,
        max_data_size=None,
        use_compound_names=None,
        seed=0,
        separate_test_path=None,
        separate_val_path=None,
        features_scaling=False,
        bond_drop_rate=0,
        no_cache=True,
        cuda=options.device == "cuda",
        folds_file=None,
        val_fold_index=None,
        test_fold_index=None,
        features_only=False,
        embedding_output_type="both",
    )


def main(argv=None):
    options = parse_args(argv)
    
    splits = torch.load(options.splits, map_location="cpu", weights_only=True)
    if options.split not in splits:
        raise SystemExit(f"Unknown split {options.split!r}. Available keys: {', '.join(map(str, splits))}")

    indices = splits[options.split]
    if torch.is_tensor(indices):
        indices = indices.tolist()
    if not isinstance(indices, (list, tuple)) or not indices or any(
        type(index) is not int for index in indices
    ):
        raise SystemExit(f"Split {options.split!r} must contain a nonempty sequence of integer indices.")
    if len(set(indices)) != len(indices):
        raise SystemExit(f"Split {options.split!r} contains duplicate indices.")

    with options.motifs.open("rb") as file:
        motif_smarts = pickle.load(file)

    output_dir = options.output_dir.resolve()
    if options.repeats is not None:

        output = run_repeats(
            archive_path=output_dir / "repeated_motif_counts.npz",
            npz_path=options.npz_path.resolve(),
            args=build_grover_args(options),
            ckpt_path=str(options.checkpoint.resolve()),
            motif_smarts=motif_smarts,
            indices=indices,
            repeats=options.repeats,
            seed=options.seed,
            epochs=options.epochs,
            lr=options.lr,
            threshold=options.threshold,
            min_atom_fraction=options.min_atom_fraction,
        )
        print(f"Repeated motif counts: {output}")
        return

    run_pipeline(
        npz_path=options.npz_path.resolve(),
        args=build_grover_args(options),
        ckpt_path=str(options.checkpoint.resolve()),
        motif_smarts=motif_smarts,
        output_dir=output_dir,
        epochs=options.epochs,
        lr=options.lr,
        threshold=options.threshold,
        min_atom_fraction=options.min_atom_fraction,
        indices=indices,
    )
    evaluation_dir = output_dir / (
        f"smarts_threshold_{options.threshold}_fraction_{options.min_atom_fraction}"
    )
    print(f"Raw explanations: {output_dir / 'gnnexplainer_unique_entities.pt'}")
    print(f"Evaluation tables: {evaluation_dir}")


if __name__ == "__main__":
    main()
