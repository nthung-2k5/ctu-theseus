"""Apply a snapshot's preprocessing to an input a model is about to score.

A model learns from what its snapshot's ops produced, so serving has to run the same ops, with the state that was
fitted when the snapshot was built, on every new input: without that it sees values it never learned from. Each
function here does to one input exactly what `services/preprocessing.py` did to a snapshot item, including the
re-encoding of a file, so the model gets the same bytes it would have got in training.

`ops` come from `pipeline.replay_ops` (the train split's ops, in order). With no ops, every function hands the input
back untouched. The generated clients implement the same ops again (see CLAUDE.md): change one and change them all.
"""

import math
from collections.abc import Sequence
from typing import Any

from omnitrain.plugins.augmentation import media
from omnitrain.plugins.preprocessing.pipeline import ConfiguredOp, preprocess


def replay_file(ops: Sequence[ConfiguredOp], modality: str, data: bytes, ext: str) -> tuple[bytes, str]:
    """(bytes, extension) of an image, recording or clip after the ops."""
    if not ops:
        return data, ext
    sample = media.decode_sample(modality, data, ext)
    new, _ = preprocess(sample, ops)
    if modality == "video" and new is sample:
        return data, ext  # nothing to do: re-encoding would only degrade it, and the snapshot did not either
    encoded = media.encode_sample(modality, new, ext)
    return encoded.data, encoded.ext


def replay_text(ops: Sequence[ConfiguredOp], text: str) -> str:
    return preprocess(text, ops)[0] if ops else text


def replay_record(ops: Sequence[ConfiguredOp], record: dict[str, Any]) -> dict[str, Any]:
    """One row of a table after the ops.

    A scaling op only touches numbers, so a number that arrives as text (a form field, a CSV column pandas read as
    strings) is turned into one first, for the columns the ops were fitted on: it would otherwise reach the model
    unscaled.
    """
    if not ops:
        return dict(record)
    fitted = {column for op in ops if isinstance(op.state, dict) for column in op.state}
    prepared = {key: _plain(value, numeric=key in fitted) for key, value in record.items()}
    return preprocess(prepared, ops)[0]


def _plain(value: Any, *, numeric: bool) -> Any:
    if hasattr(value, "item"):  # a numpy scalar: the ops only recognise Python numbers
        value = value.item()
    if numeric and isinstance(value, str):
        try:
            number = float(value)
        except ValueError:
            return value
        return number if math.isfinite(number) else value
    return value
