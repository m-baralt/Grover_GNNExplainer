from pathlib import Path
import random
import numpy as np
import json
import pandas as pd
import torch
from rdkit import Chem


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
    """Read only SMILES, targets, and predictions, keeping the first exact SMILES."""
    with np.load(npz_path, allow_pickle=False) as data:
        raw_entities = data["entities"].reshape(-1).astype(str)
        targets = data["target"].reshape(-1)
        predictions = data["prediction"].reshape(-1)

    entities = [
        json.loads(value) if value.startswith('"') else value
        for value in raw_entities
    ]
    first_rows = {}
    for row, smiles in enumerate(entities):
        first_rows.setdefault(smiles, row)

    n_unique = len(first_rows)
    n_rows = len(entities)
    record_indices = {}
    if any(len(values) not in (n_unique, n_rows) for values in (targets, predictions)):
        # Older files may store a value per complete molecule block.
        row = 0
        record_index = 0
        while row < n_rows:
            smiles = entities[row]
            mol = Chem.MolFromSmiles(smiles)
            if mol is None or mol.GetNumAtoms() == 0:
                raise ValueError(f"Invalid or empty SMILES at row {row}: {smiles!r}")
            stop = row + mol.GetNumAtoms()
            if stop > n_rows or any(entity != smiles for entity in entities[row:stop]):
                raise ValueError(f"Expected a complete block of atom rows at row {row}.")
            record_indices.setdefault(smiles, record_index)
            row = stop
            record_index += 1
    else:
        record_index = 0

    def align(values, name):
        if len(values) == n_unique:
            return values
        if len(values) == n_rows:
            return values[list(first_rows.values())]
        if len(values) == record_index:
            return values[list(record_indices.values())]
        raise ValueError(f"{name} must align with SMILES rows or molecule records.")

    return {
        "entities": list(first_rows),
        "target": align(targets, "target"),
        "prediction": align(predictions, "prediction"),
    }


# ---------------------------------------------------------------------
# Explanation generation
# ---------------------------------------------------------------------

def seed_explainer(run_seed, molecule_idx, mask_index):
    seed = int(np.random.SeedSequence([run_seed, molecule_idx, mask_index]).generate_state(1)[0])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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
    model=None,
    seed=None,
):
    """
    Generate independent node-object and edge-object explanations.

    Parameters
    ----------
    dataset : dict
        Output from load_dataset().

    output_path : str
        Path to save the continuous scores, or None to return them in memory.

    ckpt_path: str
        Path to the pretrained GROVER model.

    indices : iterable, optional
        Molecule indices to explain. If None, all molecules are used.

    
    """

    from grover_adapter import GROVERExplainer, data_preparation, model_preparation

    if model is None:
        model = model_preparation(current_args=args, checkpoint_path=ckpt_path)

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

        if output_path is not None:
            print(f"Explaining molecule {molecule_idx + 1}/{len(entities)}")

        data_loader = data_preparation(current_args=args, smiles=[smiles])

        _, batch, features_batch, mask, targets = next(iter(data_loader))

        # -------------------------------------------------------------
        # Node-object explanation
        # -------------------------------------------------------------

        if seed is not None:
            seed_explainer(seed, molecule_idx, 0)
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

        if seed is not None:
            seed_explainer(seed, molecule_idx, 1)
            
        edge_explainer = GROVERExplainer(
            model=model,
            epochs=epochs,
            lr=lr,
            node_mask_type="common_attributes",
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
    if output_path is not None:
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
# Motif atoms and occurrences from SMARTS
# ---------------------------------------------------------------------

def compile_motif_queries(motif_smarts):
    queries = {}
    for name, smarts in motif_smarts.items():
        query = Chem.MolFromSmarts(smarts)
        if query is None or query.GetNumAtoms() == 0:
            raise ValueError(f"Invalid or empty SMARTS for motif {name!r}: {smarts!r}")
        queries[name] = query
    return queries


def find_motif_matches(mol, motif_queries):
    """Find the occurrences and distinct atom indices for each motif."""
    matches_by_motif = {}
    for name, query in motif_queries.items():
        matches = [
            np.asarray(match, dtype=int)
            for match in mol.GetSubstructMatches(query, uniquify=True)
        ]
        motif_atoms = np.unique(np.concatenate(matches)) if matches else np.empty(0, dtype=int)
        matches_by_motif[name] = (matches, motif_atoms)
    return matches_by_motif


def count_motif_coverage(motif_matches, selected_atoms, min_atom_fraction=0.5):
    """Count distinct motif atoms and occurrences that meet the cutoff."""
    if not 0 <= min_atom_fraction <= 1:
        raise ValueError("min_atom_fraction must be between 0 and 1.")

    coverage = {}
    for name, (matches, motif_atoms) in motif_matches.items():
        fractions = [float(selected_atoms[match].mean()) for match in matches]
        coverage[name] = {
            "n_motif_atoms": len(motif_atoms),
            "n_selected_motif_atoms": int(selected_atoms[motif_atoms].sum()),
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
    motif_smarts,
    threshold=0.5,
    min_atom_fraction=0.5,
):
    """Count motif atoms and score each SMARTS match for one molecule."""
    return _evaluate_one_molecule(
        smiles, node_scores, bond_scores, compile_motif_queries(motif_smarts),
        threshold, min_atom_fraction,
    )


def _evaluate_one_molecule(
    smiles, node_scores, bond_scores, motif_queries, threshold, min_atom_fraction,
):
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

    motif_matches = find_motif_matches(mol, motif_queries)
    node_motif_coverage = count_motif_coverage(
        motif_matches, selected_nodes, min_atom_fraction
    )
    edge_motif_coverage = count_motif_coverage(
        motif_matches, selected_edge_atoms, min_atom_fraction
    )

    return {
        "node": {
            "selected_atoms": selected_nodes,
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
    motif_queries = compile_motif_queries(motif_smarts)

    metadata = results["metadata"]

    for position, molecule_idx in enumerate(metadata["indices"]):

        molecule_idx = int(molecule_idx)
        smiles = metadata["smiles"][position]

        evaluation = _evaluate_one_molecule(
            smiles=smiles,
            node_scores=results["node"][molecule_idx],
            bond_scores=results["edge"][molecule_idx],
            motif_queries=motif_queries,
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

    molecule_df = pd.DataFrame(molecule_records)
    motif_df = pd.DataFrame.from_records(
        motif_records,
        columns=[
            "molecule_idx", "smiles", "target", "prediction", "group",
            "explanation_type", "motif", "count", "n_motif_atoms",
            "n_selected_motif_atoms", "n_occurrences", "occurrence_atom_fractions",
        ],
    )
    node_motif_df = motif_df.loc[
        motif_df["explanation_type"].eq("node"),
        [
            "molecule_idx", "smiles", "target", "prediction", "group",
            "motif", "n_motif_atoms", "n_selected_motif_atoms",
        ],
    ].reset_index(drop=True)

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

    node_motif_df.to_csv(
        output_dir / "node_motif_counts.csv",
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
        "node_motif_counts": node_motif_df,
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
    indices=None,
):
    """Generate explanations for the requested molecule indices and evaluate them."""
    dataset = load_dataset(npz_path)
    n_molecules = len(dataset["entities"])
    indices = list(range(n_molecules)) if indices is None else list(indices)
    if not indices:
        raise ValueError("No molecules selected.")
    if any(not 0 <= index < n_molecules for index in indices):
        raise ValueError(f"Molecule indices must be between 0 and {n_molecules - 1}.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    explanation_path = output_dir / "gnnexplainer_unique_entities.pt"

    if explanation_path.exists():
        saved = torch.load(explanation_path, map_location="cpu", weights_only=False)
        metadata = saved["metadata"]
        expected_metadata = {
            "indices": indices,
            "smiles": [dataset["entities"][index] for index in indices],
            "target": dataset["target"][indices].tolist(),
            "prediction": dataset["prediction"][indices].tolist(),
        }
        if any(list(metadata[key]) != values for key, values in expected_metadata.items()):
            raise ValueError(
                f"Cached explanations in {explanation_path} belong to a different "
                "selection or dataset. Choose a new output directory."
            )
        print(f"Using cached explanations: {explanation_path}")
    else:
        generate_explanations(
            dataset=dataset,
            args=args,
            ckpt_path=ckpt_path,
            output_path=explanation_path,
            epochs=epochs,
            lr=lr,
            indices=indices,
        )

    evaluation_dir = output_dir / f"smarts_threshold_{threshold}_fraction_{min_atom_fraction}"
    return evaluate_explanations(
        explanation_path=explanation_path,
        motif_smarts=motif_smarts,
        output_dir=evaluation_dir,
        threshold=threshold,
        min_atom_fraction=min_atom_fraction,
    )
