"""The WD14 chain in Rust gives the tags the tagging task stores.

``Wd14Model`` reads, decodes, turns upright, preprocesses and runs the WD14
tagger with ONNX Runtime, then picks and names the tags, all in Rust. Here
it is checked against ``WD14Service`` on the same files: the probabilities
within 1e-5, and the tags exactly.

The model is the one the backend downloads to its own model folder; the ONNX
Runtime library is the ``onnxruntime`` package's own copy.
"""

import sys

import libpixlstash
import numpy as np
import pytest

from chain_support import onnxruntime_library, sample_files
from reference import Wd14Reference

TOLERANCE = 1e-5


@pytest.fixture(scope="module")
def python_wd14() -> Wd14Reference:
    """The backend's tagger, one picture per run. The chain's batches must
    give the same probabilities."""
    return Wd14Reference()


@pytest.fixture(scope="module")
def model(python_wd14) -> libpixlstash.Wd14Model:
    libpixlstash.load_onnxruntime(onnxruntime_library())
    return libpixlstash.Wd14Model(python_wd14.model_path, python_wd14.csv_path)


def test_the_general_tags_are_the_services(model, python_wd14):
    assert model.general_tags == python_wd14.general_tags


def test_files_give_the_python_task_paths_probabilities(model, python_wd14, tmp_path):
    paths = sample_files(tmp_path)
    probabilities, errors = model.probabilities(paths)
    assert errors == {}
    assert probabilities.shape == (len(paths), len(python_wd14.general_tags))
    for path, got in zip(paths, probabilities):
        want = python_wd14.probabilities(path)
        np.testing.assert_allclose(got, want, atol=TOLERANCE, rtol=0, err_msg=path.name)


@pytest.mark.parametrize("threshold", [0.85, 0.35, 0.05])
def test_files_give_the_tags_the_service_stores(
    model, python_wd14, tmp_path, threshold
):
    """The whole of ``tag_images``: threshold, order and names. WD14 drops no
    tag itself: the owner's undesired tags are dropped above every tagger.
    A low threshold gives each picture many tags to order."""
    paths = sample_files(tmp_path)
    expected = python_wd14.tag_images(paths, threshold)
    tags, errors = model.tag_files(paths, threshold=threshold)
    assert errors == {}
    for path, got in zip(paths, tags):
        assert got == expected[str(path)], path.name
    if threshold < 0.1:
        assert min(len(t) for t in tags) > 20


def test_the_threshold_is_compared_in_float32_as_numpy_compares_it(model, tmp_path):
    """numpy turns a Python threshold into float32 before comparing it with
    a float32 probability. A threshold a little above a probability, but
    within half a float32 step of it, still lets the tag in."""
    (path,) = sample_files(tmp_path)[:1]
    probabilities, _ = model.probabilities([path])
    order = np.argsort(-probabilities[0], kind="stable")
    tag_at = order[5]
    p = probabilities[0][tag_at]
    just_above = float(p) + float(np.spacing(p)) / 4
    assert just_above > float(p) and np.float32(just_above) == p
    tags, _ = model.tag_files([path], threshold=just_above)
    assert len(tags[0]) == int((probabilities[0] >= p).sum())


def test_an_excluded_tag_is_left_out_by_its_name_in_the_tag_file(model, tmp_path):
    (path,) = sample_files(tmp_path)[:1]
    probabilities, _ = model.probabilities([path])
    top = model.general_tags[int(np.argmax(probabilities[0]))]
    named = top.replace("_", " ").strip().lower()
    (every,), _ = model.tag_files([path], threshold=0.0)
    (without,), _ = model.tag_files([path], threshold=0.0, exclude=[top])
    assert every[0] == named
    assert without == every[1:]


def test_one_bad_file_does_not_stop_the_others(model, tmp_path):
    good = sample_files(tmp_path)[0]
    damaged = tmp_path / "damaged.jpg"
    damaged.write_bytes(good.read_bytes()[:500])
    paths = [good, tmp_path / "missing.jpg", damaged, good]
    tags, errors = model.tag_files(paths, threshold=0.35, workers=2)
    assert sorted(errors) == [1, 2]
    assert isinstance(errors[1], FileNotFoundError)
    assert isinstance(errors[2], ValueError)
    assert tags[1] is None and tags[2] is None
    assert tags[0] == tags[3] and tags[0]
    probabilities, errors = model.probabilities(paths, workers=2)
    assert sorted(errors) == [1, 2]
    assert np.isnan(probabilities[[1, 2]]).all()
    assert np.isfinite(probabilities[[0, 3]]).all()


def test_the_number_of_workers_does_not_change_the_probabilities(model, tmp_path):
    paths = sample_files(tmp_path)
    one, _ = model.probabilities(paths, workers=1)
    many, _ = model.probabilities(paths, workers=8)
    np.testing.assert_array_equal(one, many)


def test_a_tag_file_with_another_header_is_refused(model, python_wd14, tmp_path):
    tags = tmp_path / "tags.csv"
    tags.write_text("id,name,category\n1,a,0\n")
    with pytest.raises(RuntimeError, match="header"):
        libpixlstash.Wd14Model(python_wd14.model_path, tags)


def test_a_tag_file_over_16_mib_is_refused(model, python_wd14, tmp_path):
    """Parsed, a tag file takes many times its size in memory; WD14's own
    is about 300 KB."""
    tags = tmp_path / "tags.csv"
    tags.write_text("tag_id,name,category\n" + "\n" * (16 << 20))
    with pytest.raises(RuntimeError, match="larger than"):
        libpixlstash.Wd14Model(python_wd14.model_path, tags)


def test_the_threshold_must_be_given(model, tmp_path):
    with pytest.raises(TypeError):
        model.tag_files([])
    assert model.tag_files([], threshold=0.5) == ([], {})


def test_batches_give_each_picture_its_own_answer_in_place(model, tmp_path):
    """A batch runs its pictures as one tensor. Each row must still be its
    own picture's, in the order given, and a file that fails is left out of
    its batch without moving the others."""
    paths = sample_files(tmp_path)
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"not a picture")
    # In the middle of the first batch of three, so its neighbours on both
    # sides share the batch it is left out of.
    paths.insert(1, broken)
    alone, alone_errors = model.probabilities(paths, batch=1)
    batched, errors = model.probabilities(paths, batch=3)
    assert list(errors) == list(alone_errors) == [1]
    assert type(errors[1]) is ValueError, errors[1]
    assert np.isnan(batched[1]).all()
    rows = [i for i in range(len(paths)) if i != 1]
    np.testing.assert_allclose(batched[rows], alone[rows], atol=TOLERANCE, rtol=0)
    # Each row differs from its neighbours: no picture got another's row.
    assert all(not np.allclose(batched[a], batched[b]) for a, b in zip(rows, rows[1:]))


def test_a_batch_of_zero_is_a_value_error(model, tmp_path):
    with pytest.raises(ValueError, match="batch"):
        model.probabilities([tmp_path / "x.jpg"], batch=0)


@pytest.mark.skipif(sys.platform != "darwin", reason="CoreML is macOS only")
def test_coreml_runs_the_tagger_close_to_the_cpu(model, python_wd14, tmp_path):
    """PixlStash's Mac job allows CoreML 1e-2 from the CPU. Seven pictures
    in batches of three leave a last batch of one, which is padded to three
    so CoreML does not compile the model again."""
    paths = sample_files(tmp_path)
    assert len(paths) % 3 == 1
    coreml = libpixlstash.Wd14Model(
        python_wd14.model_path,
        python_wd14.csv_path,
        providers=[
            ("CoreMLExecutionProvider", {"ModelCacheDirectory": str(tmp_path)}),
            "CPUExecutionProvider",
        ],
    )
    assert coreml.providers == ["CoreMLExecutionProvider", "CPUExecutionProvider"]
    got, errors = coreml.probabilities(paths, batch=3)
    want, _ = model.probabilities(paths, batch=3)
    assert errors == {}
    np.testing.assert_allclose(got, want, atol=1e-2, rtol=0)
