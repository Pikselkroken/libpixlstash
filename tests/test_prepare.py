"""The _prepare_files functions and clip_prepare_frames against the Python they
replace.

The taggers' functions are compared with the tag task's steps, kept in
``reference.py``.

Before libpixlstash, the image embedding task read each picture with Pillow,
turned upright by ``exif_transposed``, hashed the full frame (``_python_dhash`` below, the task's code as
it was), reduced it with CLIP's first resize and ran ``preprocess_image``.
Libraries hold the hashes and vectors that made, so the crate must give the
same hash and exactly the same CLIP input, from one decode, for every format
it reads.
"""

import errno
import os

import libpixlstash
import numpy as np
import pillow_heif
import pytest
from PIL import Image

from reference import (
    clip_first_resize,
    clip_preprocess,
    exif_transposed,
    pixlstash_tagger_input,
    quality_crop,
    wd14_preprocess,
)

pillow_heif.register_heif_opener()


def _pixels(width: int, height: int, seed: int) -> np.ndarray:
    """A gradient with noise, so the hash has bits of both kinds."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    base = np.stack(
        [x * 255 // max(width - 1, 1), y * 255 // max(height - 1, 1), (x * y) % 256], -1
    )
    return np.clip(base + rng.integers(-60, 60, (height, width, 3)), 0, 255).astype(
        np.uint8
    )


def _python_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """``ImageEmbeddingTask._compute_dhash`` as the task had it, kept unchanged
    as the reference for the hashes libraries already store."""
    resample = getattr(Image, "Resampling", Image).LANCZOS
    img = image.convert("L").resize((hash_size + 1, hash_size), resample)
    pixels = np.asarray(img, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:0{hash_size * hash_size // 4}x}"


def _task(image: Image.Image) -> tuple[np.ndarray, str]:
    """What the task made from a decoded picture in Python."""
    rgb = exif_transposed(image).convert("RGB")
    dhash = _python_dhash(rgb)
    small = clip_first_resize(rgb)
    reduced = rgb if small.width * small.height >= rgb.width * rgb.height else small
    return clip_preprocess(reduced), dhash


SIZES = [
    (1, 1),
    (2, 3),
    (9, 8),
    (224, 224),
    (225, 223),
    (640, 31),
    (31, 640),
    (1201, 797),
]


def _cases(folder: str) -> list[str]:
    paths = []

    def save(name: str, image: Image.Image, **options) -> None:
        path = os.path.join(folder, name)
        image.save(path, **options)
        paths.append(path)

    for i, (w, h) in enumerate(SIZES):
        rgb = Image.fromarray(_pixels(w, h, i))
        save(f"q{i}.jpg", rgb, quality=85)
        save(f"s{i}.jpg", rgb, quality=90, subsampling=0)
        save(f"p{i}.png", rgb)
        save(f"w{i}.webp", rgb, quality=80)
    big = _pixels(1201, 797, 99)
    save("grey.png", Image.fromarray(big[..., 0], "L"))
    save("rgba.png", Image.fromarray(np.dstack([big, big[..., :1]]), "RGBA"))
    save("palette.png", Image.fromarray(big).quantize(64))
    save("palette.gif", Image.fromarray(big).quantize(200))
    save("picture.bmp", Image.fromarray(big))
    save("picture.tif", Image.fromarray(big), compression="tiff_lzw")
    save("deep.png", Image.fromarray(big[..., 0].astype(np.uint16) * 257))
    save("cmyk.jpg", Image.fromarray(big).convert("CMYK"), quality=90)
    save(
        "lossless.webp",
        Image.fromarray(np.dstack([big, big[..., 1:2]]), "RGBA"),
        lossless=True,
    )
    save("photo.heic", Image.fromarray(big), quality=80)
    save("photo.avif", Image.fromarray(big), quality=75)
    # Turned by its EXIF, as the tasks and the crate turn it.
    exif = Image.Exif()
    for turn in range(2, 9):
        exif[0x0112] = turn
        save(f"turn{turn}.jpg", Image.fromarray(big), quality=85, exif=exif.tobytes())
    return paths


@pytest.fixture(scope="module")
def cases(tmp_path_factory) -> list[str]:
    return _cases(str(tmp_path_factory.mktemp("prepare")))


def test_every_picture_gives_the_tasks_input_and_hash(cases):
    inputs, hashes, errors = libpixlstash.clip_prepare_files(cases, workers=4)
    assert errors == {}
    assert inputs.shape == (len(cases), 3, 224, 224) and inputs.dtype == np.float32
    for i, path in enumerate(cases):
        with Image.open(path) as image:
            want, want_hash = _task(image)
        assert hashes[i] == want_hash, path
        assert np.array_equal(inputs[i], want), path


def test_the_hash_is_the_tasks_on_any_rgb_frame():
    for seed, (w, h) in enumerate(SIZES + [(4000, 3000), (17, 1)]):
        frame = _pixels(w, h, seed + 100)
        assert libpixlstash.dhash(frame) == _python_dhash(Image.fromarray(frame)), (
            w,
            h,
        )


def test_frames_give_the_tasks_input_and_hash():
    frames = [
        _pixels(w, h, 7 + i)
        for i, (w, h) in enumerate([(1280, 720), (720, 1280), (300, 300)])
    ]
    inputs, hashes, errors = libpixlstash.clip_prepare_frames(frames, threads=2)
    assert errors == {}
    for i, frame in enumerate(frames):
        want, want_hash = _task(Image.fromarray(frame))
        assert hashes[i] == want_hash
        assert np.array_equal(inputs[i], want)


def test_each_failure_is_its_own_exception_and_the_rest_still_finish(cases, tmp_path):
    damaged = tmp_path / "damaged.png"
    (large,) = [path for path in cases if path.endswith("p7.png")]
    with open(large, "rb") as file:
        damaged.write_bytes(file.read()[:2000])
    text = tmp_path / "notes.jpg"
    text.write_text("not a picture")
    paths = [
        cases[0],
        str(tmp_path / "missing.png"),
        str(damaged),
        str(tmp_path),
        str(text),
        cases[1],
    ]
    inputs, hashes, errors = libpixlstash.clip_prepare_files(paths, workers=3)
    assert sorted(errors) == [1, 2, 3, 4]
    assert isinstance(errors[1], OSError) and errors[1].errno == errno.ENOENT
    assert isinstance(errors[2], ValueError)
    assert isinstance(errors[3], OSError)
    assert isinstance(errors[4], ValueError)
    for i in errors:
        assert hashes[i] is None and np.isnan(inputs[i]).all()
    for i in (0, 5):
        with Image.open(paths[i]) as image:
            want, want_hash = _task(image)
        assert hashes[i] == want_hash and np.array_equal(inputs[i], want)


def test_a_cancelled_batch_starts_nothing(cases):
    cancel = libpixlstash.Cancel()
    cancel.set()
    assert cancel.is_set()
    _, hashes, errors = libpixlstash.clip_prepare_files(cases[:5], cancel=cancel)
    assert sorted(errors) == list(range(5))
    assert all(isinstance(e, libpixlstash.Cancelled) for e in errors.values())
    assert hashes == [None] * 5
    cancel.clear()
    assert libpixlstash.clip_prepare_files(cases[:2], cancel=cancel)[2] == {}


def test_a_frame_that_is_not_rgb_is_refused():
    _, hashes, errors = libpixlstash.clip_prepare_frames(
        [np.zeros((8, 8, 4), np.uint8)]
    )
    assert hashes == [None] and isinstance(errors[0], ValueError)
    with pytest.raises(ValueError):
        libpixlstash.dhash(np.zeros((8, 8), np.uint8))


def test_a_read_error_carries_its_errno_from_every_function(tmp_path):
    """The backend's registry decides from errno whether to read again."""
    missing = str(tmp_path / "missing.gif")
    for call in (libpixlstash.read, libpixlstash.gif_is_animated):
        with pytest.raises(FileNotFoundError) as caught:
            call(missing)
        assert caught.value.errno == errno.ENOENT, call


def _upright(path: str) -> Image.Image:
    with Image.open(path) as image:
        return exif_transposed(image).convert("RGB")


def _faces(pictures: list) -> list:
    """A face box for two pictures in three. It lies left of the centre and high,
    so a picture turned the wrong way gives another crop."""
    return [
        None if i % 3 == 0 else (0.1 * w, 0.2 * h, 0.4 * w, 0.4 * h)
        for i, (w, h) in enumerate(picture.size for picture in pictures)
    ]


# The two settings the tag task runs with: crop_size and face_scale.
CROPS = [(320, None), (512, 1.4)]


@pytest.mark.parametrize(("crop_size", "face_scale"), CROPS)
def test_every_picture_gives_the_tagger_its_input_and_crop(
    cases, crop_size, face_scale
):
    pictures = [_upright(path) for path in cases]
    faces = _faces(pictures)
    full, crops, kinds, errors = libpixlstash.pixlstash_tagger_prepare_files(
        cases, faces, crop_size, face_scale, workers=4
    )
    assert errors == {}
    assert full.shape == (len(cases), 576, 576, 3) and full.dtype == np.uint8
    assert crops.shape == (len(cases), crop_size, crop_size, 3)
    assert crops.dtype == np.uint8
    for i, picture in enumerate(pictures):
        assert np.array_equal(full[i], pixlstash_tagger_input(picture)), cases[i]
        want, kind = quality_crop(picture, faces[i], crop_size, face_scale)
        assert kinds[i] == kind, cases[i]
        assert np.array_equal(crops[i], want), cases[i]


NAN, INF, HUGE = float("nan"), float("inf"), 1.7e308

# Per picture size: a face, then the kind of its crop at each of CROPS.
FACES = {
    (1024, 768): [
        (None, "centre", "centre"),
        ((300, 200, 700, 500), "face", "face"),
        ((300, 200, 360, 250), "face", "upscaled_face"),
        # At a corner, and larger than the picture.
        ((960, 700, 1024, 768), "face", "upscaled_face"),
        ((-200, -100, 1200, 800), "face", "face"),
        # Centred on the left and top edges, then on the right and bottom ones.
        ((-60, -50, 60, 50), "face", "upscaled_face"),
        ((964, 718, 1084, 818), "face", "upscaled_face"),
        # 1.4 times 365 is a pixel short of the 512 crop. 1.4 times 366 is not.
        ((300, 200, 665, 500), "face", "upscaled_face"),
        ((300, 200, 666, 500), "face", "face"),
        ((300, 200, 348, 248), "face", "upscaled_face"),
        ((300, 200, 347, 247), "face", "small_face"),
        # 1.4 times 187.5 is 262.5, and 401 - 262 / 2 or 401 - 320 / 2 is even.
        ((300, 200, 487.5, 303), "face", "upscaled_face"),
        ((300, 200, 501, 303), "face", "upscaled_face"),
        ((5000, 5000, 5100, 5100), None, None),
        ((300, 200, 300, 200), None, None),
        ((700, 500, 300, 200), None, None),
        ((NAN, 200, 700, 500), None, None),
        ((300, 200, 700, NAN), None, None),
        ((300, 200, INF, 500), None, None),
        ((-INF, 200, INF, 500), None, None),
        ((-HUGE, 200, HUGE, 500), "face", None),
    ],
    # Smaller than both crops.
    (201, 150): [
        (None, "centre", "centre"),
        ((20, 30, 120, 140), "face", "upscaled_face"),
        ((20, 30, 40, 50), "face", "small_face"),
    ],
}


@pytest.mark.parametrize("size", FACES)
def test_each_face_gives_the_tasks_crop_or_none(tmp_path, size):
    picture = Image.fromarray(_pixels(*size, 5))
    path = str(tmp_path / "picture.png")
    picture.save(path)
    faces = [face for face, *_ in FACES[size]]
    for (crop_size, face_scale), want_kinds in zip(
        CROPS, zip(*(kinds for _, *kinds in FACES[size])), strict=True
    ):
        full, crops, kinds, errors = libpixlstash.pixlstash_tagger_prepare_files(
            [path] * len(faces), faces, crop_size, face_scale
        )
        # A refused face costs the crop only.
        assert errors == {}
        assert (full == pixlstash_tagger_input(picture)).all()
        assert kinds == list(want_kinds)
        for i, face in enumerate(faces):
            want, kind = quality_crop(picture, face, crop_size, face_scale)
            assert kinds[i] == kind, face
            assert np.array_equal(crops[i], want), face


def test_a_picture_the_tagger_cannot_have_is_zeros_and_an_error(cases, tmp_path):
    text = tmp_path / "notes.png"
    text.write_text("not a picture")
    paths = [cases[0], str(tmp_path / "missing.png"), str(text), cases[1]]
    prepare = libpixlstash.pixlstash_tagger_prepare_files
    full, crops, kinds, errors = prepare(paths, [None] * 4)
    assert sorted(errors) == [1, 2]
    assert isinstance(errors[1], OSError) and errors[1].errno == errno.ENOENT
    assert isinstance(errors[2], ValueError)
    assert kinds == ["centre", None, None, "centre"]
    assert not full[1:3].any() and not crops[1:3].any()
    for i in (0, 3):
        assert np.array_equal(full[i], pixlstash_tagger_input(_upright(paths[i])))
    # Without faces there are no crops.
    alone, crops, kinds, _ = prepare(paths)
    assert np.array_equal(alone, full) and crops is None and kinds == [None] * 4

    cancel = libpixlstash.Cancel()
    cancel.set()
    full, _, kinds, errors = prepare(paths, [None] * 4, cancel=cancel)
    assert [type(errors[i]) for i in range(4)] == [libpixlstash.Cancelled] * 4
    assert not full.any() and kinds == [None] * 4


@pytest.mark.parametrize(
    "wrong",
    [
        {"faces": []},
        {"faces": [None, None]},
        {"crop_size": 0},
        {"crop_size": 1 << 40},
        {"face_scale": 0.0},
        {"face_scale": NAN},
        {"face_scale": INF},
        {"workers": 0},
    ],
    ids=str,
)
def test_an_argument_the_tagger_functions_cannot_use_is_a_value_error(cases, wrong):
    with pytest.raises(ValueError):
        libpixlstash.pixlstash_tagger_prepare_files(
            cases[:1], **{"faces": [None], **wrong}
        )


def test_every_picture_gives_wd14_its_bgr_square_and_the_same_crop(cases):
    pictures = [_upright(path) for path in cases]
    faces = _faces(pictures)
    full, *crops, errors = libpixlstash.wd14_prepare_files(cases, 448, faces, 512, 1.4)
    assert errors == {}
    assert full.shape == (len(cases), 448, 448, 3) and full.dtype == np.uint8
    for i, picture in enumerate(pictures):
        assert np.array_equal(full[i], wd14_preprocess(picture)), cases[i]
    _, *want, _ = libpixlstash.pixlstash_tagger_prepare_files(cases, faces, 512, 1.4)
    assert np.array_equal(crops[0], want[0]) and crops[1] == want[1]


def test_wd14_refuses_a_side_it_cannot_pad_and_a_size_of_zero(cases, tmp_path):
    strip = str(tmp_path / "strip.png")
    Image.new("RGB", (32769, 2), "red").save(strip)
    paths = [strip, cases[0]]
    full, crops, kinds, errors = libpixlstash.wd14_prepare_files(
        paths, 100, [None, None]
    )
    assert list(errors) == [0] and isinstance(errors[0], ValueError)
    assert not full[0].any() and not crops[0].any() and kinds == [None, "centre"]
    assert np.array_equal(full[1], wd14_preprocess(_upright(cases[0]), 100))
    with pytest.raises(ValueError):
        libpixlstash.wd14_prepare_files(cases[:1], 0)
