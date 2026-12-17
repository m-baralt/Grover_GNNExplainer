import numpy as np
import json
import torch

data = np.load("graph_embeddings_from_bond.npz", allow_pickle=True)

annotations_json = np.array([
    json.dumps(annotation)
    for annotation in data["annotations"]
])

entities_json = np.array([
    json.dumps(entity)
    for entity in data["entities"]
])

np.savez_compressed(
    "graph_embeddings_from_bond_compatible.npz",
    entities=entities_json,
    prediction=data["prediction"],
    target=data["target"],
)

data.close()

source = "/home/mabarr/GEA/gea/splits_graph_from_bond.pt"
destination = "/home/mabarr/GEA/gea/splits_graph_from_bond_portable.pt"

def to_python(value):
    if isinstance(value, np.ndarray):
        return to_python(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {to_python(k): to_python(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_python(item) for item in value]
    if isinstance(value, tuple):
        return tuple(to_python(item) for item in value)
    return value

splits = torch.load(source, map_location="cpu", weights_only=False)
torch.save(to_python(splits), destination)