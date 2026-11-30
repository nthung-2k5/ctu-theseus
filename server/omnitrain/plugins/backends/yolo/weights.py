"""How YOLO weights travel between the training host and everything that loads them: as safetensors.

An Ultralytics `.pt` is a pickle, so loading one runs whatever code it names. A trained model's files come out of
S3 and may have been written by a remote worker, so nothing on the API host may ever unpickle one. The training
host (which trusts the checkpoint it just wrote) saves only the network's tensors, and a loader rebuilds the
network itself from the architecture YAML that ships **inside the ultralytics package**.

That last part matters as much as safetensors does: Ultralytics' `parse_model` looks module names up in the
globals of `ultralytics.nn.tasks`, so a YAML taken from the run's results could call a function there. The only thing
read from the results is the architecture's id, checked against the catalog.

ultralytics and torch are imported inside the functions, so importing this module is free.
"""

import re
from pathlib import Path
from typing import Any

from omnitrain.plugins.backends.yolo.tasks import YOLO_TASKS

# Ultralytics names a YOLO11 architecture "yolo11" + size + an optional task suffix ("yolo11s-cls").
_ARCHITECTURE = re.compile(r"yolo11(?P<scale>[nsmlx])(?P<suffix>-cls)?")


def save_safetensors(checkpoint: str, destination: str) -> None:
    """Write the weights in `checkpoint`, a `.pt` this process just trained, to `destination`.

    Never call this on a file that came from somewhere else: reading a `.pt` unpickles it.
    """
    from safetensors.torch import save_file
    from ultralytics.nn.tasks import load_checkpoint

    network, _ = load_checkpoint(checkpoint)
    # safetensors refuses tensors that share storage, so every one is its own contiguous copy.
    save_file({k: v.detach().cpu().contiguous().clone() for k, v in network.state_dict().items()}, destination)


def check_architecture(architecture: Any, kind: str) -> str:
    """The architecture id if it is one the catalog offers for this kind of task, else ValueError."""
    known = {m.id for spec in YOLO_TASKS.values() if spec.kind == kind for m in spec.models}
    if not isinstance(architecture, str) or architecture not in known:
        raise ValueError(f"Unknown YOLO architecture for a {kind} model: {architecture!r}")
    return architecture


def load_network(path: Path, architecture: str, kind: str, names: list[str], image_size: int) -> Any:
    """An `ultralytics.YOLO` holding the weights at `path` (safetensors), with class names in index order."""
    match = _ARCHITECTURE.fullmatch(check_architecture(architecture, kind))
    if match is None:
        raise ValueError(f"No packaged definition for the YOLO architecture {architecture!r}")

    from safetensors.torch import load_file
    from ultralytics import YOLO
    from ultralytics.cfg import DEFAULT_CFG_DICT
    from ultralytics.nn.tasks import ClassificationModel, DetectionModel
    from ultralytics.utils import ROOT, YAML

    packaged = ROOT / "cfg" / "models" / "11" / f"yolo11{match['suffix'] or ''}.yaml"
    definition = YAML.load(packaged)
    definition["scale"] = match["scale"]
    definition["yaml_file"] = f"{architecture}.yaml"

    network_class = ClassificationModel if kind == "classify" else DetectionModel
    network = network_class(definition, nc=len(names), verbose=False)
    # Strict: a tensor that is missing or the wrong shape is an error, never left at its random initial value.
    network.load_state_dict(load_file(str(path)), strict=True)
    network.names = dict(enumerate(names))
    network.args = {**DEFAULT_CFG_DICT, "model": f"{architecture}.yaml", "task": kind, "imgsz": image_size}
    network.task = kind
    network.eval()

    # `YOLO` can only be built from a file name, so it is given the packaged definition and its throwaway
    # network is replaced.
    yolo = YOLO(str(packaged), task=kind, verbose=False)
    yolo.model = network
    yolo.overrides = {"model": f"{architecture}.yaml", "task": kind}
    return yolo
