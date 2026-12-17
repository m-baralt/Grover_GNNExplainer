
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
    data = np.load(npz_path, allow_pickle=False)

    annotations = np.array([
        json.loads(annotation)
        for annotation in data["annotations"]
    ], dtype=object)

    entities = np.array([
        json.loads(entity)
        for entity in data["entities"]
    ], dtype=object)

    return {
        "embeddings": data["embeddings"],
        "annotations": annotations,
        "entities": entities,
        "prediction": data["prediction"],
        "target": data["target"],
    }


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

        mol = Chem.MolFromSmiles(smiles)

        if len(node_scores) != mol.GetNumAtoms():
            raise ValueError(
                f"Node count mismatch for molecule {molecule_idx}: "
                f"GROVER returned {len(node_scores)} nodes, "
                f"but RDKit has {mol.GetNumAtoms()} atoms."
            )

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
# Graph-level SMARTS motif counting
# ---------------------------------------------------------------------

def count_graph_motifs(
    smiles,
    selected_atoms,
    motif_smarts,
    min_atom_fraction=0.5,
):
    """
    Count SMARTS motif occurrences covered by selected atoms.

    Each occurrence is counted if at least min_atom_fraction of
    its atoms are selected.

    SMARTS matches are counted independently, including hierarchical
    parent and child motifs.
    """

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    selected_atoms = np.asarray(selected_atoms, dtype=bool)

    if len(selected_atoms) != mol.GetNumAtoms():
        raise ValueError(
            "Selected atom mask length does not match molecule."
        )

    counts = {}

    for motif_name, smarts in motif_smarts.items():

        query = Chem.MolFromSmarts(smarts)

        if query is None:
            raise ValueError(
                f"Invalid SMARTS for motif '{motif_name}': {smarts}"
            )

        matches = mol.GetSubstructMatches(
            query,
            uniquify=True,
        )

        motif_count = 0

        for match in matches:

            match = np.asarray(match, dtype=int)

            atom_fraction = selected_atoms[match].mean()

            if atom_fraction >= min_atom_fraction:
                motif_count += 1

        counts[motif_name] = motif_count

    return counts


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
    Evaluate node-object and edge-object explanations independently.
    """

    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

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

    node_motif_counts = count_graph_motifs(
        smiles,
        selected_nodes,
        motif_smarts,
        min_atom_fraction,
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

    edge_motif_counts = count_graph_motifs(
        smiles,
        selected_edge_atoms,
        motif_smarts,
        min_atom_fraction,
    )

    return {
        "node": {
            "selected_atoms": selected_nodes,
            "node_annotation_counts": node_annotation_counts,
            "motif_counts": node_motif_counts,
        },
        "edge": {
            "selected_bonds": selected_bonds,
            "selected_atoms": selected_edge_atoms,
            "motif_counts": edge_motif_counts,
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

    The explanation-generation step does not need to be repeated
    when changing threshold.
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

            for motif_name, count in explanation_result[
                "motif_counts"
            ].items():

                record[motif_name] = count

                motif_records.append({
                    **base_record,
                    "explanation_type": explanation_type,
                    "motif": motif_name,
                    "count": count,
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
    motif_df = pd.DataFrame(motif_records)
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
    indices = None
):
    """
    Run explanation generation and motif evaluation.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(npz_path)

    explanation_path = output_dir / "gnnexplainer_explanations.pt"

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
        output_dir=output_dir / f"threshold_{threshold}",
        threshold=threshold,
        min_atom_fraction=min_atom_fraction,
    )
