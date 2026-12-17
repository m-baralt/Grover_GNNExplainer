import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
import textwrap

import numpy as np


EXPLANATIONS = ("node", "edge")
GROUPS = (
    "correct_soluble",
    "correct_insoluble",
    "misclassified_soluble",
    "misclassified_insoluble",
)


def run_repeats(
    archive_path, npz_path, args, ckpt_path, motif_smarts, indices,
    repeats=100, seed=0, epochs=100, lr=0.01, threshold=0.5,
    min_atom_fraction=0.5,
):
    """Run fresh masks on the same molecules and save one count slice per run."""
    from grover_adapter import model_preparation
    from gnnexplainer_smarts_motifs import (
        Chem,
        assign_evaluation_groups,
        compile_motif_queries,
        count_motif_coverage,
        find_motif_matches,
        generate_explanations,
        get_group_name,
        get_selected_atoms_from_bonds,
        load_dataset,
        threshold_edge_mask,
        threshold_node_mask,
    )

    if repeats < 1 or seed < 0:
        raise ValueError("repeats must be positive and seed must be nonnegative.")
    if not 0 <= threshold <= 1 or not 0 <= min_atom_fraction <= 1:
        raise ValueError("Use threshold in [0, 1] and min_atom_fraction in [0, 1].")
    if not motif_smarts:
        raise ValueError("Provide at least one motif.")
    if epochs < 1 or not np.isfinite(lr) or lr <= 0:
        raise ValueError("epochs and lr must be positive.")

    dataset = load_dataset(npz_path)
    indices = list(indices)
    if (
        not indices or len(set(indices)) != len(indices)
        or any(not 0 <= idx < len(dataset["entities"]) for idx in indices)
    ):
        raise ValueError("Select distinct, in-range molecule indices.")
    masks = assign_evaluation_groups(dataset["target"], dataset["prediction"])
    group_numbers = [GROUPS.index(get_group_name(masks, idx)) for idx in indices]
    group_sizes = np.bincount(group_numbers, minlength=len(GROUPS))

    motifs = sorted(motif_smarts)
    motif_numbers = {name: position for position, name in enumerate(motifs)}
    smiles = [dataset["entities"][idx] for idx in indices]
    checkpoint = Path(ckpt_path).resolve()
    checkpoint_stat = checkpoint.stat()
    settings = json.dumps({
        "version": 1,
        "checkpoint": str(checkpoint),
        "checkpoint_size": checkpoint_stat.st_size,
        "checkpoint_mtime_ns": checkpoint_stat.st_mtime_ns,
        "grover_args": vars(args),
        "seed": seed,
        "epochs": epochs,
        "lr": lr,
        "threshold": threshold,
        "min_atom_fraction": min_atom_fraction,
        "motif_smarts": motif_smarts,
    }, sort_keys=True, default=str)
    metadata = {
        "settings": np.asarray(settings),
        "motifs": np.asarray(motifs),
        "groups": np.asarray(GROUPS),
        "explanation_types": np.asarray(EXPLANATIONS),
        "group_sizes": group_sizes,
        "molecule_indices": np.asarray(indices),
        "smiles": np.asarray(smiles),
        "target": dataset["target"][indices],
        "prediction": dataset["prediction"][indices],
    }
    archive_path = Path(archive_path)
    shape = (repeats, len(EXPLANATIONS), len(GROUPS), len(motifs))
    occurrences = np.zeros(shape, dtype=np.int64)
    molecules = np.zeros_like(occurrences)
    # Older archives can be resumed, but they have no recorded durations.
    elapsed_seconds = np.full(repeats, np.nan)
    completed = 0
    if archive_path.exists():
        with np.load(archive_path, allow_pickle=False) as previous:
            if any(not np.array_equal(previous[key], value) for key, value in metadata.items()):
                raise ValueError("Existing counts use different run settings or molecules. Use a new output directory.")
            completed = len(previous["seeds"])
            if completed >= repeats:
                return archive_path
            occurrences[:completed] = previous["occurrence_counts"]
            molecules[:completed] = previous["molecules_with_motif"]
            if "elapsed_seconds" in previous:
                elapsed_seconds[:completed] = previous["elapsed_seconds"]

    queries = compile_motif_queries({name: motif_smarts[name] for name in motifs})
    prepared = []
    for idx, molecule_smiles, group_number in zip(indices, smiles, group_numbers):
        mol = Chem.MolFromSmiles(molecule_smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {molecule_smiles}")
        present = {
            name: match for name, match in find_motif_matches(mol, queries).items()
            if match[0]
        }
        prepared.append((idx, mol, group_number, present))
    model = model_preparation(current_args=args, checkpoint_path=str(checkpoint))
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    for run in range(completed, repeats):
        run_seed = seed + run
        print(f"Running iteration {run + 1}/{repeats} (seed {run_seed})", flush=True)
        started = perf_counter()
        scores = generate_explanations(
            dataset=dataset, output_path=None, args=args, ckpt_path=str(checkpoint),
            epochs=epochs, lr=lr, indices=indices, model=model, seed=run_seed,
        )
        for idx, mol, group_number, present in prepared:
            node_atoms = threshold_node_mask(scores["node"][idx], threshold)
            bonds = threshold_edge_mask(scores["edge"][idx], threshold)
            edge_atoms = get_selected_atoms_from_bonds(mol, bonds)
            for explanation, selected_atoms in enumerate((node_atoms, edge_atoms)):
                for name, coverage in count_motif_coverage(
                    present, selected_atoms, min_atom_fraction
                ).items():
                    cell = (run, explanation, group_number, motif_numbers[name])
                    count = coverage["count"]
                    occurrences[cell] += count
                    molecules[cell] += count > 0
        elapsed_seconds[run] = perf_counter() - started
        save_counts(
            archive_path, metadata, np.arange(run + 1) + seed,
            occurrences[:run + 1], molecules[:run + 1], elapsed_seconds[:run + 1],
        )
        print(f"Iteration {run + 1}/{repeats} took {elapsed_seconds[run]:.3f} s", flush=True)
    return archive_path


def save_counts(path, metadata, seeds, occurrences, molecules, elapsed_seconds):
    """Replace the archive only after a complete run has been written."""
    file = NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False)
    temporary_path = Path(file.name)
    try:
        with file:
            np.savez_compressed(
                file, **metadata, seeds=seeds, occurrence_counts=occurrences,
                molecules_with_motif=molecules, elapsed_seconds=elapsed_seconds,
            )
        temporary_path.replace(path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def load_prevalence(archive_path):
    with np.load(archive_path, allow_pickle=False) as archive:
        motifs = archive["motifs"].tolist()
        explanation_types = archive["explanation_types"].tolist()
        groups = archive["groups"].tolist()
        group_sizes = archive["group_sizes"]
        counts = archive["molecules_with_motif"]

    denominators = group_sizes[None, None, :, None]
    prevalence = np.divide(
        counts, denominators, out=np.full(counts.shape, np.nan),
        where=denominators > 0,
    )
    return motifs, explanation_types, groups, prevalence


def select_top_motifs(motifs, prevalence, groups, explanation_types, top_k, rank_by):
    """Rank by the absolute difference in mean prevalence between correct groups."""
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    explanation = explanation_types.index(rank_by)
    soluble = groups.index("correct_soluble")
    insoluble = groups.index("correct_insoluble")
    a = prevalence[:, explanation, soluble, :]
    b = prevalence[:, explanation, insoluble, :]
    if np.isnan(a).all() or np.isnan(b).all():
        raise ValueError("Ranking requires at least one molecule in each correctly classified group.")
    differences = a.mean(axis=0) - b.mean(axis=0)
    order = sorted(range(len(motifs)), key=lambda idx: (-abs(differences[idx]), motifs[idx]))
    return [(idx, float(differences[idx])) for idx in order[:top_k]]


def plot_top_motifs(archive_path, output_path, top_k=10, rank_by="node"):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    motifs, types, groups, prevalence = load_prevalence(archive_path)
    selected = select_top_motifs(motifs, prevalence, groups, types, top_k, rank_by)
    
    plot_order = [
        "correct_soluble",
        "misclassified_soluble",
        "correct_insoluble",
        "misclassified_insoluble",
    ]

    group_indices = [groups.index(group) for group in plot_order]
    prevalence = prevalence[:, :, group_indices, :]
    groups = plot_order

    colours = ("#CEAFE1", "#CEAFE1", "#BADBC6", "#BADBC6")
    hatches = ("", "//", "", "//")
    ncols = min(3, len(selected))
    nrows = (len(selected) + ncols - 1) // ncols
    fig, grid = plt.subplots(
        nrows, ncols, squeeze=False, figsize=(4.1 * ncols, 3.1 * nrows + 0.6),
        sharey=True,
    )
    width = 0.19
    x = np.arange(len(types))
    lower, upper = 0, 1
    for ax, (idx, difference) in zip(grid.flat, selected):
        for g, group in enumerate(groups):
            values = prevalence[:, :, g, idx]
            if np.isnan(values).all():
                continue
            mean = values.mean(axis=0)
            deviation = values.std(axis=0, ddof=1) if len(values) > 1 else np.zeros(len(types))
            lower = min(lower, float((mean - deviation).min()))
            upper = max(upper, float((mean + deviation).max()))
            ax.bar(
                x + (g - 1.5) * width, mean, width, yerr=deviation,
                capsize=2, color=colours[g], hatch=hatches[g],
                edgecolor="grey", linewidth=0.8,
            )

        ax.set_title(
            f"{textwrap.fill(motifs[idx], 36)}\n"
            f"{rank_by.capitalize()} difference {difference * 100:+.1f} pp"
        )
        ax.set_xticks(x)
        ax.set_xticklabels([name.capitalize() for name in types])
        ax.set_yticks(np.arange(0, 1.01, 0.25))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)

    grid.flat[0].set_ylim(lower - 0.02, upper + 0.05)
    for ax in list(grid.flat)[len(selected):]:
        ax.set_visible(False)
    handles = [
        Patch(facecolor=colour, hatch=hatch, edgecolor="grey", label=group.replace("_", " ").capitalize())
        for group, colour, hatch in zip(groups, colours, hatches)
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False)
    fig.text(0.018, 0.5, "Fraction of molecules with a qualifying occurrence",
             rotation=90, ha="center", va="center")
    fig.tight_layout(rect=(0.045, 0, 1, 1 - 0.65 / fig.get_figheight()))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return [(motifs[idx], difference) for idx, difference in selected]


def main():
    parser = argparse.ArgumentParser(description="Plot the top motifs from a completed repeat archive.")
    parser.add_argument("archive", type=Path)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--rank-by", choices=EXPLANATIONS, default="node")
    parser.add_argument("--output", type=Path, default=Path("top_motifs.pdf"))
    args = parser.parse_args()
    selected = plot_top_motifs(args.archive, args.output, args.top_k, args.rank_by)
    for name, difference in selected:
        print(f"{difference * 100:+.2f} pp  {name}")
    print(f"Plot: {args.output.resolve()}")


if __name__ == "__main__":
    main()
