"""Serving repeats a snapshot's preprocessing: what is stored, what a replay does, and where it is applied."""

# ruff: noqa: F401, F811  (pytest fixtures imported from other test modules are "redefined" by the tests that use them)

import io
import json
import wave

import numpy as np
import pandas as pd
import pytest
import sqlalchemy as sa
from test_inference import FakeModel, fields, model, succeeded_run
from test_snapshot_preprocessing import add_item, png, pre_config, s3, seed, version_items

from omnitrain.core import constants as C
from omnitrain.db.models import DatasetVersion, TabularFeatures, TrainingRun
from omnitrain.jobs import export as export_job
from omnitrain.plugins.augmentation.media import VideoClip
from omnitrain.plugins.backends.base import OutputSpec
from omnitrain.plugins.export import bundle
from omnitrain.plugins.export.metadata import extract_preprocessing
from omnitrain.plugins.preprocessing.config import PreprocessingConfig
from omnitrain.plugins.preprocessing.pipeline import (
    REPLAY_RECIPE,
    build_plan,
    preprocess,
    replay_ops,
    replay_recipe_of,
)
from omnitrain.plugins.preprocessing.registry import list_preprocessing
from omnitrain.plugins.preprocessing.replay import replay_file, replay_record, replay_text
from omnitrain.services import snapshot as snap
from omnitrain.services import storage
from omnitrain.services.preprocessing import raw_sample_input, replay_recipe

ROWS = [{"age": 10, "pay": 100.0, "city": "can tho"}, {"age": 30, "pay": 300.0, "city": "hue"}]


def recipe_for(samples, *ops):
    config = PreprocessingConfig.model_validate(pre_config(*ops))
    return replay_recipe_of(build_plan(config, samples))


# -- The stored recipe -------------------------------------------------------------------------


@pytest.mark.parametrize("op_id", ["tabular_standardize", "tabular_min_max"])
def test_fitted_state_survives_being_stored_as_json(op_id):
    config = PreprocessingConfig.model_validate(pre_config((op_id, {})))
    plan = build_plan(config, ROWS)

    stored = json.loads(json.dumps(replay_recipe_of(plan)))
    row = {"age": 20, "pay": 250.0, "city": "hue"}

    assert preprocess(row, replay_ops(stored))[0] == preprocess(row, plan)[0]
    assert preprocess(row, replay_ops(stored))[0] != row


def test_only_the_train_splits_ops_are_replayed_in_their_order():
    recipe = recipe_for(
        [],
        ("text_normalize_whitespace", {"splits": ["train"]}),
        ("text_lowercase", {"splits": ["test"]}),
    )
    assert recipe == {
        "recipe": REPLAY_RECIPE,
        "ops": [{"id": "text_normalize_whitespace", "params": {}, "state": None}],
    }
    assert replay_text(replay_ops(recipe), "  Two   WORDS ") == "Two WORDS"


def test_an_unknown_recipe_or_op_is_refused_rather_than_skipped():
    with pytest.raises(ValueError, match="Unknown preprocessing recipe"):
        replay_ops({"recipe": "dataset_ops_v9", "ops": []})
    with pytest.raises(ValueError, match="not installed"):
        replay_ops({"recipe": REPLAY_RECIPE, "ops": [{"id": "image_sharpen", "params": {}, "state": None}]})


def test_every_installed_op_can_be_stored_and_rebuilt():
    """A new op must survive the round trip, and every generated client must be taught it (CLAUDE.md)."""
    for op in list_preprocessing(include_disabled=True):
        samples = ROWS if op.modality == "tabular" else []
        stored = json.loads(json.dumps(recipe_for(samples, (op.id, {}))))
        assert [c.op for c in replay_ops(stored)] == [op]


def test_numbers_that_arrive_as_text_are_still_scaled():
    ops = replay_ops(recipe_for(ROWS, ("tabular_standardize", {})))

    scaled = replay_record(ops, {"age": "30", "pay": np.int64(300), "city": "30", "note": "7"})

    assert scaled == {"age": 1.0, "pay": 1.0, "city": "30", "note": "7"}


def test_a_video_with_nothing_to_do_keeps_its_bytes(monkeypatch):
    from omnitrain.plugins.augmentation import media

    clip = VideoClip(np.zeros((4, 64, 64, 3), dtype=np.uint8), 10.0)
    monkeypatch.setattr(media, "decode_video", lambda data, ext: clip)
    ops = replay_ops(recipe_for([], ("video_resample_fps", {"params": {"targetFps": 30}})))

    assert replay_file(ops, "video", b"original", ".mp4") == (b"original", ".mp4")


# -- A replay does what the snapshot build did -------------------------------------------------


def wav(rate=8000, channels=2, frames=800):
    rng = np.random.default_rng(4)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(rng.integers(-20000, 20000, frames * channels, dtype=np.int16).tobytes())
    return buf.getvalue()


@pytest.mark.parametrize(
    "ops",
    [
        [("image_resize", {"params": {"width": 12, "height": 9}})],
        [("image_resize", {"params": {"width": 32, "height": 32, "mode": "fit"}}), ("image_grayscale", {})],
    ],
)
async def test_replaying_an_image_gives_the_bytes_the_snapshot_stored(db, s3, ops):
    project_id, version_id, cat = await seed(db, "image_classification", "vision", pre_config(*ops))
    s3.objects["pool/a.png"] = png(5, size=(40, 24))
    await add_item(
        db, project_id, version_id, "train", cls=cat, storage_url="pool/a.png", data=s3.objects["pool/a.png"]
    )

    await snap.build_snapshot(version_id)

    async with db() as s:
        stored = (await s.get(DatasetVersion, version_id)).preprocessing_replay
    ((item, _),) = await version_items(db, version_id)
    data, ext = replay_file(replay_ops(stored), "vision", s3.objects["pool/a.png"], ".png")
    assert (data, ext) == (s3.objects[item.storage_url], ".png")


async def test_replaying_a_recording_gives_the_bytes_the_snapshot_stored(db, s3):
    ops = [("audio_to_mono", {}), ("audio_resample", {"params": {"sampleRateHz": 4000}})]
    project_id, version_id, cat = await seed(db, "audio_classification", "audio", pre_config(*ops))
    s3.objects["pool/a.wav"] = wav()
    await add_item(
        db, project_id, version_id, "train", cls=cat, storage_url="pool/a.wav", data=s3.objects["pool/a.wav"]
    )

    await snap.build_snapshot(version_id)

    async with db() as s:
        stored = (await s.get(DatasetVersion, version_id)).preprocessing_replay
    ((item, _),) = await version_items(db, version_id)
    assert replay_file(replay_ops(stored), "audio", s3.objects["pool/a.wav"], ".wav")[0] == s3.objects[item.storage_url]


async def tabular_snapshot(db, s3):
    project_id, version_id, cat = await seed(
        db, "tabular_classification", "tabular", pre_config(("tabular_standardize", {}))
    )
    train = [await add_item(db, project_id, version_id, "train", cls=cat, features=row) for row in ROWS]
    # A test row far from the train split: fitting on it too would change every number.
    test = await add_item(db, project_id, version_id, "test", cls=cat, features={"age": 90, "pay": 900.0, "city": "x"})
    await snap.build_snapshot(version_id)
    return project_id, version_id, train, test


async def test_a_build_stores_the_state_fitted_on_the_train_split_and_a_replay_matches_its_rows(db, s3):
    _, version_id, _, test = await tabular_snapshot(db, s3)

    async with db() as s:
        stored = (await s.get(DatasetVersion, version_id)).preprocessing_replay
    assert stored["ops"][0]["state"] == {"age": [20.0, 10.0], "pay": [200.0, 100.0]}
    replaced = next(i for i, _ in await version_items(db, version_id) if i.source_item_id == test)
    async with db() as s:
        built = await s.scalar(sa.select(TabularFeatures.features_json).where(TabularFeatures.item_id == replaced.id))
    assert replay_record(replay_ops(stored), {"age": 90, "pay": 900.0, "city": "x"}) == built


async def test_a_snapshot_built_before_recipes_were_stored_is_refitted_to_the_same_one(db, s3):
    _, version_id, _, _ = await tabular_snapshot(db, s3)
    async with db() as s:
        version = await s.get(DatasetVersion, version_id)
        stored = version.preprocessing_replay
        version.preprocessing_replay = None
        await s.commit()

    refitted = await replay_recipe(version_id)

    assert refitted == stored
    async with db() as s:
        assert (await s.get(DatasetVersion, version_id)).preprocessing_replay == stored


async def test_a_snapshot_without_preprocessing_has_nothing_to_replay(db, make_run):
    rid = await make_run(status="succeeded")
    async with db() as s:
        version_id = (await s.get(TrainingRun, rid)).dataset_version_id
    assert await replay_recipe(version_id) is None


async def test_the_golden_row_is_given_as_it_was_before_preprocessing(db, s3):
    _, version_id, _, test = await tabular_snapshot(db, s3)

    raw = await raw_sample_input(version_id)

    replaced = next(i for i, _ in await version_items(db, version_id) if i.source_item_id == test)
    assert raw.item_id == str(replaced.id)  # the id the snapshot's parquet row carries
    assert raw.features == {"age": 90, "pay": 900.0, "city": "x"}


# -- Serving -----------------------------------------------------------------------------------


async def give_the_run_preprocessing(db, run_id, recipe, ops):
    async with db() as s:
        run = (await s.execute(sa.select(TrainingRun).where(TrainingRun.id == run_id))).scalar_one()
        version = await s.get(DatasetVersion, run.dataset_version_id)
        version.preprocessing_config = pre_config(*ops)
        version.preprocessing_replay = recipe
        await s.commit()


async def test_a_prediction_is_scored_on_the_preprocessed_input(client, new_user, db, model):
    c = await new_user()
    run = await succeeded_run(c, db)
    ops = [("text_lowercase", {})]
    await give_the_run_preprocessing(db, run, recipe_for([], *ops), ops)

    r = await c.post(f"/api/inference/{run}", data=fields(text="GREAT Movie"))

    assert r.status_code == 200, r.text
    assert r.json()["preprocessing"] == ["text_lowercase"]
    assert FakeModel.predict_calls[-1]["text"].tolist() == ["great movie"]


async def test_a_batch_is_scored_preprocessed_but_echoes_the_uploaded_rows(client, new_user, db, model):
    c = await new_user()
    run = await succeeded_run(c, db)
    ops = [("text_lowercase", {})]
    await give_the_run_preprocessing(db, run, recipe_for([], *ops), ops)

    r = await c.post(f"/api/inference/{run}/batch", files={"file": ("rows.csv", b"text\nHELLO\nBye\n", "text/csv")})

    assert r.status_code == 200, r.text
    assert FakeModel.predict_calls[-1]["text"].tolist() == ["hello", "bye"]
    assert r.headers["X-Preprocessing"] == "text_lowercase"
    assert pd.read_csv(io.BytesIO(r.content))["text"].tolist() == ["HELLO", "Bye"]


async def test_a_run_without_preprocessing_is_served_as_before(client, new_user, db, model):
    c = await new_user()
    run = await succeeded_run(c, db)

    r = await c.post(f"/api/inference/{run}", data=fields(text="GREAT Movie"))

    assert r.json()["preprocessing"] == []
    assert FakeModel.predict_calls[-1]["text"].tolist() == ["GREAT Movie"]


# -- Exports -----------------------------------------------------------------------------------


async def test_the_bundle_manifest_carries_the_recipe(db, make_run, monkeypatch):
    rid = await make_run(status="succeeded", backend="pytorch")
    ops = [("image_grayscale", {})]
    await give_the_run_preprocessing(db, rid, recipe_for([], *ops), ops)
    from omnitrain.plugins.backends.registry import get_backend

    monkeypatch.setattr(get_backend("pytorch"), "preprocessing_manifest", lambda *a: {"inputs": [], "outputs": []})
    monkeypatch.setattr(storage, "list_keys", lambda b, p: [])

    async with db() as s:
        manifest = await extract_preprocessing(s, rid)

    assert manifest["datasetPreprocessing"] == recipe_for([], *ops)

    await give_the_run_preprocessing(db, rid, None, ops)  # not computed: shipping nothing would be silent skew
    async with db() as s:
        with pytest.raises(ValueError, match="no stored recipe"):
            await extract_preprocessing(s, rid)


class EchoModel:
    """Predicts the value it was given, so the test sees what the model was fed."""

    input_columns = ["age", "pay"]
    output = OutputSpec(name="y", kind="regression")

    def predict(self, frame):
        return frame[["age", "pay"]].reset_index(drop=True)

    def golden_prediction(self, predictions, threshold=0.0):
        return {c: float(predictions[c].iloc[0]) for c in predictions.columns}

    def to_output(self, predictions, **kw):
        return {"kind": "regression", "feature": "y", "value": 0.0}


def test_a_golden_sample_pairs_the_raw_input_with_what_the_replayed_one_predicts(monkeypatch):
    snapshot = pd.DataFrame(
        [
            {"age": 0.0, "pay": 0.0, C.SPLIT_COLUMN_NAME: "test", C.ITEM_ID_COLUMN_NAME: "other"},
            {"age": 7.0, "pay": 7.0, C.SPLIT_COLUMN_NAME: "test", C.ITEM_ID_COLUMN_NAME: "wanted"},
        ]
    )
    monkeypatch.setattr(export_job.pd, "read_parquet", lambda uri: snapshot)
    replay = export_job.Replay(
        recipe_for(ROWS, ("tabular_standardize", {})),
        export_job.RawInput("wanted", features={"age": 90, "pay": 900.0}),
        "tabular",
    )
    backend = type("Backend", (), {"load": staticmethod(lambda directory: EchoModel())})

    golden = export_job._build_golden_sample(backend, "dir", "key", replay)

    assert golden["inputValue"] == {"age": 90, "pay": 900.0}
    assert golden["predictions"] == {"age": 7.0, "pay": 7.0}  # (90 - 20) / 10 and (900 - 200) / 100
    assert golden["datasetPreprocessing"] == REPLAY_RECIPE


async def test_a_golden_sample_made_from_a_preprocessed_input_is_left_out_of_a_replaying_bundle(monkeypatch):
    old = {"inputValue": "already lowercased", "predictions": {}, "outputColumn": "y", "outputType": "category"}
    monkeypatch.setattr(storage, "file_exists", lambda b, k: True)
    monkeypatch.setattr(storage, "download_bytes", lambda b, k: json.dumps(old).encode())
    import uuid

    recipe = {"recipe": REPLAY_RECIPE, "ops": [{"id": "text_lowercase", "params": {}, "state": None}]}

    assert await bundle._load_golden(uuid.uuid4(), recipe) is None
    assert await bundle._load_golden(uuid.uuid4(), None) is not None
