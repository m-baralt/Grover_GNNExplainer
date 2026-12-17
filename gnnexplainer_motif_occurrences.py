import argparse
from pathlib import Path
import numpy as np
import json
import pandas as pd
import torch
from rdkit import Chem
import os
os.chdir("/home/mabarr/gnnexplainer/")
from grover_adapter import model_preparation, data_preparation, GROVERExplainer
from torch.utils.data import DataLoader


# ---------------------------------------------------------------------
# Classification groups
# ---------------------------------------------------------------------

def assign_evaluation_groups(target, prediction, threshold=0.5):

    target = np.asarray(target).reshape(-1)
    prediction = np.asarray(prediction).reshape(-1)

    if len(target) != len(prediction):
        raise ValueError(
            "target and prediction must contain the same number of molecules."
        )

    predicted_class = (prediction >= threshold).astype(int)

    return {
        "correct_soluble": (
            (target == 1) & (predicted_class == 1)
        ),
        "correct_insoluble": (
            (target == 0) & (predicted_class == 0)
        ),
        "misclassified_soluble": (
            (target == 1) & (predicted_class == 0)
        ),
        "misclassified_insoluble": (
            (target == 0) & (predicted_class == 1)
        ),
    }


def get_group_name(groups, molecule_idx):

    for group_name, indices in groups.items():
        if indices[molecule_idx]:
            return group_name

    raise ValueError(
        f"Molecule {molecule_idx} does not belong to an evaluation group."
    )


# ---------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------

def load_dataset(npz_path):
    """Load one entry per distinct SMILES, keeping annotations in atom order.

    In a node-level export, each molecule occupies a complete consecutive
    block of rows in RDKit atom order. Grouped annotation lists are accepted
    as well. If a SMILES occurs in several complete records, use the first.
    """
    with np.load(npz_path, allow_pickle=False) as data:
        annotations = [json.loads(value) for value in data["annotations"]]
        entities = [json.loads(value) for value in data["entities"]]
        #embeddings = data["embeddings"]
        targets = data["target"].reshape(-1)
        predictions = data["prediction"].reshape(-1)

    n_rows = len(entities)
    if len(annotations) != n_rows:
        raise ValueError("Entities and annotations must align.")

    node_rows = bool(annotations) and isinstance(annotations[0], dict)
    records = []
    start = 0
    while start < n_rows:
        smiles = entities[start]
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError(f"Invalid or empty SMILES at row {start}: {smiles!r}")

        n_atoms = mol.GetNumAtoms()
        stop = start + n_atoms if node_rows else start + 1
        if node_rows:
            if stop > n_rows or any(entity != smiles for entity in entities[start:stop]):
                raise ValueError(f"Expected {n_atoms} consecutive atom rows at row {start}.")
            atom_annotations = annotations[start:stop]
            #atom_embeddings = embeddings[start:stop]
        else:
            atom_annotations = annotations[start]
            #atom_embeddings = embeddings[start]

        if (
            not isinstance(atom_annotations, list)
            or len(atom_annotations) != n_atoms
            or not all(isinstance(item, dict) for item in atom_annotations)
        ):
            raise ValueError(f"Expected {n_atoms} atom annotation dictionaries for {smiles!r}.")

        records.append((smiles, start, stop, atom_annotations))
        start = stop

    molecule_targets = molecule_values(targets, records, n_rows, "target")
    molecule_predictions = molecule_values(predictions, records, n_rows, "prediction")
    first_indices = {}
    for index, (smiles, *_) in enumerate(records):
        first_indices.setdefault(smiles, index)

    unique_indices = list(first_indices.values())
    return {
        "entities": list(first_indices),
        "annotations": [records[index][3] for index in unique_indices],
        #"embeddings": [records[index][4] for index in unique_indices],
        "target": molecule_targets[unique_indices],
        "prediction": molecule_predictions[unique_indices],
    }


def molecule_values(values, records, n_rows, name):
    """Accept one value per input molecule record or repeated values per atom."""
    if len(values) == len(records):
        return values
    if len(values) != n_rows:
        raise ValueError(f"{name} must have one value per molecule record or input row.")

    grouped = []
    for smiles, start, stop, *_ in records:
        block = values[start:stop]
        if not np.all(block == block[0]):
            raise ValueError(f"{name} differs across the atom rows for {smiles!r}.")
        grouped.append(block[0])
    return np.asarray(grouped, dtype=values.dtype)


# ---------------------------------------------------------------------
# Explanation generation
# ---------------------------------------------------------------------

def generate_explanations(
    dataset,
    output_path,
    args, 
    ckpt_path,
    epochs=100,
    lr=0.01,
    edge_size=0.005,
    edge_ent=1.0,
    node_feat_size=1.0,
    node_feat_ent=0.1,
    indices=None,
):
    """
    Generate independent node-object and edge-object explanations.

    Parameters
    ----------
    dataset : dict
        Output from load_dataset().

    output_path : str
        Path to save the continuous explanation scores.

    ckpt_path: str
        Path to the pretrained GROVER model.

    indices : iterable, optional
        Molecule indices to explain. If None, all molecules are used.

    
    """

    model = model_preparation(
        current_args=args, 
        checkpoint_path=ckpt_path,
    )

    model.eval()

    entities = dataset["entities"]
    target = dataset["target"]
    prediction = dataset["prediction"]

    groups = assign_evaluation_groups(target, prediction)

    if indices is None:
        indices = np.arange(len(entities))

    results = {
        "metadata": {
            "indices": [],
            "smiles": [],
            "target": [],
            "prediction": [],
            "group": [],
        },
        "node": {},
        "edge": {},
    }

    for molecule_idx in indices:

        molecule_idx = int(molecule_idx)
        smiles = str(entities[molecule_idx])
        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            raise ValueError(f"Invalid SMILES: {smiles}")

        print(
            f"Explaining molecule {molecule_idx + 1}/{len(entities)}"
        )

        data_loader = data_preparation(current_args=args, smiles=[smiles])

        _, batch, features_batch, mask, targets = next(iter(data_loader))

        # -------------------------------------------------------------
        # Node-object explanation
        # -------------------------------------------------------------

        node_explainer = GROVERExplainer(
            model=model,
            epochs=epochs,
            lr=lr,
            node_mask_type="object",
            edge_mask_type=None,
            edge_size=edge_size,
            edge_ent=edge_ent,
            node_feat_size=node_feat_size,
            node_feat_ent=node_feat_ent,
        )

        node_explanation = node_explainer.forward(
            batch,
            features_batch,
        )

        node_explanation.validate()

        node_scores = (
            node_explanation.get_node_importance()
            .detach()
            .cpu()
            .numpy()
            .reshape(-1)
        )

        if len(node_scores) != mol.GetNumAtoms():
            raise ValueError(
                f"Node count mismatch for molecule {molecule_idx}: "
                f"GROVER returned {len(node_scores)} nodes, "
                f"but RDKit has {mol.GetNumAtoms()} atoms."
            )

        # -------------------------------------------------------------
        # Edge-object explanation
        # -------------------------------------------------------------

        edge_explainer = GROVERExplainer(
            model=model,
            epochs=epochs,
            lr=lr,
            node_mask_type=None,
            edge_mask_type="object",
            edge_size=edge_size,
            edge_ent=edge_ent,
            node_feat_size=node_feat_size,
            node_feat_ent=node_feat_ent,
        )

        edge_explanation = edge_explainer.forward(
            batch,
            features_batch,
        )

        edge_explanation.validate()
        edge_explanation.check_bond_mapping(smiles)

        # Combine the two directed GROVER edges belonging to
        # each chemical bond.
        bond_scores = (
            edge_explanation.get_undirected_edge_mask(
                reduction="mean"
            )
            .detach()
            .cpu()
            .numpy()
        )

        # Convert GROVER bond order to RDKit bond order.
        bond_mapping = edge_explanation.get_bond_mapping(smiles)

        rdkit_bond_scores = np.zeros(
            mol.GetNumBonds(),
            dtype=np.float32,
        )

        for grover_idx, rdkit_idx in enumerate(bond_mapping):
            rdkit_bond_scores[rdkit_idx] = bond_scores[grover_idx]

        # -------------------------------------------------------------
        # Save continuous scores
        # -------------------------------------------------------------

        results["metadata"]["indices"].append(molecule_idx)
        results["metadata"]["smiles"].append(smiles)
        results["metadata"]["target"].append(
            int(target[molecule_idx])
        )
        results["metadata"]["prediction"].append(
            float(prediction[molecule_idx])
        )
        results["metadata"]["group"].append(
            get_group_name(groups, molecule_idx)
        )

        results["node"][molecule_idx] = node_scores
        results["edge"][molecule_idx] = rdkit_bond_scores

    # Save tensors/arrays and metadata.
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(results, output_path)

    print(f"Explanations saved to: {output_path}")

    return results


# ---------------------------------------------------------------------
# Mask thresholding
# ---------------------------------------------------------------------

def threshold_node_mask(node_scores, threshold=0.5):

    node_scores = np.asarray(node_scores)

    return node_scores >= threshold


def threshold_edge_mask(bond_scores, threshold=0.5):

    bond_scores = np.asarray(bond_scores)

    return bond_scores >= threshold


def get_selected_atoms_from_bonds(mol, selected_bonds):
    """
    Select atoms incident to at least one selected chemical bond.
    """

    selected_atoms = np.zeros(
        mol.GetNumAtoms(),
        dtype=bool,
    )

    for bond_idx, selected in enumerate(selected_bonds):

        if not selected:
            continue

        bond = mol.GetBondWithIdx(bond_idx)

        selected_atoms[bond.GetBeginAtomIdx()] = True
        selected_atoms[bond.GetEndAtomIdx()] = True

    return selected_atoms


# ---------------------------------------------------------------------
# Node-level annotation counting
# ---------------------------------------------------------------------

def count_node_annotations(annotation_entry, selected_atoms):
    """
    Count node annotations over selected atoms.

    Expected structure:
        [
            {"annotation_A": 1, "annotation_B": 0},
            {"annotation_A": 0, "annotation_B": 1},
            ...
        ]

    Returns an empty dictionary if the annotation entry is not
    a list/array of per-atom dictionaries.
    """

    if isinstance(annotation_entry, np.ndarray):
        annotation_entry = annotation_entry.tolist()

    if not isinstance(annotation_entry, (list, tuple)):
        return {}

    if len(annotation_entry) != len(selected_atoms):
        return {}

    counts = {}

    for atom_idx, atom_annotations in enumerate(annotation_entry):

        if not selected_atoms[atom_idx]:
            continue

        if not isinstance(atom_annotations, dict):
            continue

        for annotation_name, value in atom_annotations.items():

            if value is None:
                continue

            if isinstance(value, (bool, np.bool_)):
                active = bool(value)

            elif isinstance(value, (int, float, np.integer, np.floating)):
                active = value > 0

            else:
                active = bool(value)

            if active:
                counts[annotation_name] = (
                    counts.get(annotation_name, 0) + 1
                )

    return counts


# ---------------------------------------------------------------------
# Motif coverage by SMARTS occurrence
# ---------------------------------------------------------------------

def find_motif_matches(mol, motif_smarts):
    """Find each motif's distinct atom matches in the molecule."""
    matches_by_motif = {}
    for name, smarts in motif_smarts.items():
        query = Chem.MolFromSmarts(smarts)
        if query is None or query.GetNumAtoms() == 0:
            raise ValueError(f"Invalid or empty SMARTS for motif {name!r}: {smarts!r}")
        matches_by_motif[name] = [
            np.asarray(match, dtype=int)
            for match in mol.GetSubstructMatches(query, uniquify=True)
        ]
    return matches_by_motif


def count_motif_coverage(
    motif_matches,
    selected_atoms,
    total_annotation_counts,
    selected_annotation_counts,
    min_atom_fraction=0.5,
):
    """Count qualifying occurrences and report the atom annotation totals."""
    if not 0 <= min_atom_fraction <= 1:
        raise ValueError("min_atom_fraction must be between 0 and 1.")

    coverage = {}
    for name, matches in motif_matches.items():
        fractions = [float(selected_atoms[match].mean()) for match in matches]
        coverage[name] = {
            "n_annotated_atoms": total_annotation_counts.get(name, 0),
            "n_selected_annotated_atoms": selected_annotation_counts.get(name, 0),
            "n_occurrences": len(matches),
            "occurrence_atom_fractions": fractions,
            "count": sum(fraction >= min_atom_fraction for fraction in fractions),
        }
    return coverage


# ---------------------------------------------------------------------
# Evaluate one explanation
# ---------------------------------------------------------------------

def evaluate_one_molecule(
    smiles,
    node_scores,
    bond_scores,
    annotation_entry,
    motif_smarts,
    threshold=0.5,
    min_atom_fraction=0.5,
):
    """
    Score node and edge explanations separately for each SMARTS match.

    motif_smarts maps motif names to SMARTS patterns. When a motif name
    is also an atom annotation key, its annotated atom counts are reported.
    """

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    if (
        not isinstance(annotation_entry, (list, tuple, np.ndarray))
        or len(annotation_entry) != mol.GetNumAtoms()
        or not all(isinstance(item, dict) for item in annotation_entry)
    ):
        raise ValueError(f"Expected one annotation dictionary per atom for {smiles!r}.")

    total_annotation_counts = count_node_annotations(
        annotation_entry, np.ones(mol.GetNumAtoms(), dtype=bool)
    )

    # Node-object mask.
    selected_nodes = threshold_node_mask(
        node_scores,
        threshold,
    )

    if len(selected_nodes) != mol.GetNumAtoms():
        raise ValueError(
            f"Node mask has {len(selected_nodes)} entries, "
            f"but molecule has {mol.GetNumAtoms()} atoms."
        )

    node_annotation_counts = count_node_annotations(
        annotation_entry,
        selected_nodes,
    )

    # Edge-object mask.
    selected_bonds = threshold_edge_mask(
        bond_scores,
        threshold,
    )

    if len(selected_bonds) != mol.GetNumBonds():
        raise ValueError(
            f"Bond mask has {len(selected_bonds)} entries, "
            f"but molecule has {mol.GetNumBonds()} bonds."
        )

    selected_edge_atoms = get_selected_atoms_from_bonds(
        mol,
        selected_bonds,
    )

    edge_annotation_counts = count_node_annotations(annotation_entry, selected_edge_atoms)

    motif_matches = find_motif_matches(mol, motif_smarts)
    node_motif_coverage = count_motif_coverage(
        motif_matches,
        selected_nodes,
        total_annotation_counts,
        node_annotation_counts,
        min_atom_fraction,
    )
    edge_motif_coverage = count_motif_coverage(
        motif_matches,
        selected_edge_atoms,
        total_annotation_counts,
        edge_annotation_counts,
        min_atom_fraction,
    )

    return {
        "node": {
            "selected_atoms": selected_nodes,
            "node_annotation_counts": node_annotation_counts,
            "motif_counts": {name: stats["count"] for name, stats in node_motif_coverage.items()},
            "motif_coverage": node_motif_coverage,
        },
        "edge": {
            "selected_bonds": selected_bonds,
            "selected_atoms": selected_edge_atoms,
            "motif_counts": {name: stats["count"] for name, stats in edge_motif_coverage.items()},
            "motif_coverage": edge_motif_coverage,
        },
    }


# ---------------------------------------------------------------------
# Evaluate all saved explanations
# ---------------------------------------------------------------------

def evaluate_explanations(
    explanation_path,
    annotations,
    motif_smarts,
    output_dir,
    threshold=0.5,
    min_atom_fraction=0.5,
):
    """
    Evaluate saved explanations at a chosen attribution threshold.

    The saved attribution scores can be reused when changing thresholds.
    The long table includes the fraction for each SMARTS match and the
    number of matches meeting min_atom_fraction.
    """

    results = torch.load(
        explanation_path,
        map_location="cpu",
        weights_only=False,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    molecule_records = []
    motif_records = []
    node_annotation_records = []

    metadata = results["metadata"]

    for position, molecule_idx in enumerate(metadata["indices"]):

        molecule_idx = int(molecule_idx)
        smiles = metadata["smiles"][position]

        evaluation = evaluate_one_molecule(
            smiles=smiles,
            node_scores=results["node"][molecule_idx],
            bond_scores=results["edge"][molecule_idx],
            annotation_entry=annotations[molecule_idx],
            motif_smarts=motif_smarts,
            threshold=threshold,
            min_atom_fraction=min_atom_fraction,
        )

        base_record = {
            "molecule_idx": molecule_idx,
            "smiles": smiles,
            "target": metadata["target"][position],
            "prediction": metadata["prediction"][position],
            "group": metadata["group"][position],
        }

        for explanation_type in ("node", "edge"):

            explanation_result = evaluation[explanation_type]

            record = {
                **base_record,
                "explanation_type": explanation_type,
                "n_selected_atoms": int(
                    explanation_result["selected_atoms"].sum()
                ),
                "n_atoms": len(
                    explanation_result["selected_atoms"]
                ),
            }

            if explanation_type == "edge":
                record["n_selected_bonds"] = int(
                    explanation_result["selected_bonds"].sum()
                )
                record["n_bonds"] = len(
                    explanation_result["selected_bonds"]
                )

            for motif_name, coverage in explanation_result["motif_coverage"].items():
                record[motif_name] = coverage["count"]

                motif_records.append({
                    **base_record,
                    "explanation_type": explanation_type,
                    "motif": motif_name,
                    **coverage,
                    "occurrence_atom_fractions": json.dumps(coverage["occurrence_atom_fractions"]),
                })

            molecule_records.append(record)

            if explanation_type == "node":

                for annotation_name, count in explanation_result[
                    "node_annotation_counts"
                ].items():

                    node_annotation_records.append({
                        **base_record,
                        "annotation": annotation_name,
                        "count": count,
                    })

    molecule_df = pd.DataFrame(molecule_records)
    motif_df = pd.DataFrame.from_records(
        motif_records,
        columns=[
            "molecule_idx", "smiles", "target", "prediction", "group",
            "explanation_type", "motif", "count", "n_annotated_atoms",
            "n_selected_annotated_atoms", "n_occurrences", "occurrence_atom_fractions",
        ],
    )
    node_annotation_df = pd.DataFrame(node_annotation_records)

    # -------------------------------------------------------------
    # Group-level summaries
    # -------------------------------------------------------------

    if not motif_df.empty:

        group_summary = (
            motif_df
            .groupby(
                ["explanation_type", "group", "motif"],
                as_index=False,
            )
            .agg(
                mean_count=("count", "mean"),
                median_count=("count", "median"),
                total_count=("count", "sum"),
                molecules_with_motif=(
                    "count",
                    lambda x: int((x > 0).sum()),
                ),
                n_molecules=("count", "size"),
            )
        )

        group_summary["prevalence"] = (
            group_summary["molecules_with_motif"]
            / group_summary["n_molecules"]
        )

    else:
        group_summary = pd.DataFrame()

    # -------------------------------------------------------------
    # Save outputs
    # -------------------------------------------------------------

    molecule_df.to_csv(
        output_dir / "molecule_level_results.csv",
        index=False,
    )

    motif_df.to_csv(
        output_dir / "motif_counts_long.csv",
        index=False,
    )

    group_summary.to_csv(
        output_dir / "group_level_summary.csv",
        index=False,
    )

    node_annotation_df.to_csv(
        output_dir / "node_annotation_counts.csv",
        index=False,
    )

    torch.save(
        {
            "threshold": threshold,
            "min_atom_fraction": min_atom_fraction,
            "molecule_results": molecule_records,
        },
        output_dir / "evaluation_results.pt",
    )

    return {
        "molecule_results": molecule_df,
        "motif_counts": motif_df,
        "group_summary": group_summary,
        "node_annotation_counts": node_annotation_df,
    }


# ---------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------

def run_pipeline(
    npz_path,
    args,
    ckpt_path,
    motif_smarts,
    output_dir,
    epochs=100,
    lr=0.01,
    threshold=0.5,
    min_atom_fraction=0.5,
    indices = None,
):
    """
    Run explanation generation and motif evaluation.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(npz_path)

    explanation_path = output_dir / "gnnexplainer_unique_entities.pt"

    # Generate explanations only if they do not already exist.
    if not explanation_path.exists():
    
        generate_explanations(
            dataset=dataset,
            args = args,
            ckpt_path = ckpt_path,
            output_path=explanation_path,
            epochs=epochs,
            lr=lr,
            edge_size=0.005,
            edge_ent=1.0,
            node_feat_size=1.0,
            node_feat_ent=0.1,
            indices=indices,
        )

    else:
        print(
            "Existing explanations found. "
            "Skipping explanation generation."
        )

    return evaluate_explanations(
        explanation_path=explanation_path,
        annotations=dataset["annotations"],
        motif_smarts=motif_smarts,
        output_dir=output_dir / f"motif_occurrences_threshold_{threshold}_fraction_{min_atom_fraction}",
        threshold=threshold,
        min_atom_fraction=min_atom_fraction,
    )
