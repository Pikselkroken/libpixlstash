"""The Python code libpixlstash must match, byte for byte or to float tolerance.

Copied from PixlStash (https://github.com/pikselkroken/pixlstash), where
these functions prepare pictures for its models today. They are frozen here so
the crate's tests keep their reference when PixlStash stops using Pillow.
Each function names the PixlStash code it came from.

Like every file under ``tests/``, this file is GPL-3.0 (see ``tests/LICENSE``),
as PixlStash is. It is not part of the library or the wheel.
"""

from __future__ import annotations

import csv
import logging
import struct

import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw, ImageOps

logger = logging.getLogger(__name__)

# --- EXIF orientation: pixlstash/utils/image_processing/orientation.py ------

ORIENTATION_TAG = 0x0112
EXIF_PARSE_ERRORS = (SyntaxError, struct.error, ValueError)
EXIF_WRITE_ERRORS = (struct.error, TypeError, AttributeError)


def _exif_payload(orientation: int) -> bytes:
    """A minimal TIFF/EXIF block carrying nothing but the orientation."""
    exif = Image.Exif()
    exif[ORIENTATION_TAG] = orientation
    return exif.tobytes()


def exif_transposed(img: Image.Image) -> Image.Image:
    """``ImageOps.exif_transpose(img)``, or a copy of *img* as stored and
    without its EXIF block when that does not parse, as for an image without
    one. A block that parses but does not write back gives a turned copy whose
    block holds no tags."""
    try:
        exif = img.getexif()
        # Pillow parses the block once per image and answers every later
        # getexif() from that parse, so only the first read raises, and its
        # JPEG reader may have made that read on open. A fresh parse of the
        # bytes getexif() reads raises whatever read them first.
        raw = img.info.get("exif")
        if raw is None and "Raw profile type exif" in img.info:
            raw = bytes.fromhex(
                "".join(img.info["Raw profile type exif"].split("\n")[3:])
            )
        if raw is not None:
            Image.Exif().load(raw)
    except EXIF_PARSE_ERRORS as exc:
        logger.warning(
            "EXIF does not parse (%s: %s); shown as stored", type(exc).__name__, exc
        )
        copy = img.copy()
        copy.info.pop("exif", None)
        copy.info.pop("Raw profile type exif", None)
        return copy
    try:
        return ImageOps.exif_transpose(img)
    except EXIF_WRITE_ERRORS as exc:
        logger.warning(
            "EXIF does not write back (%s: %s); turned without its tags",
            type(exc).__name__,
            exc,
        )
    # Turn a copy whose block holds the orientation alone. Pillow writes that
    # one back, and takes the orientation out of the XMP as it does. The
    # orientation can be stored as a float, which a SHORT cannot hold.
    bare = img.copy()
    block = _exif_payload(int(exif[ORIENTATION_TAG]))
    if "exif" in bare.info:
        bare.info["exif"] = block
    else:
        # The only other key Pillow writes the turned block back into.
        bare.info["Raw profile type exif"] = f"\nexif\n{len(block):8}\n{block.hex()}\n"
    return ImageOps.exif_transpose(bare)


# --- CLIP: pixlstash/tagger_plugins/clip_service.py -------------------------

#: Immich's export of open_clip's ViT-B-32 (laion2b_s34b_b79k), pinned.
CLIP_ONNX_REPO = "immich-app/ViT-B-32__laion2b-s34b-b79k"
CLIP_ONNX_REVISION = "19a057a0fb927cf239541300e74237cd56c7ffe2"
CLIP_VISUAL_FILE = "visual/model.onnx"
CLIP_TEXTUAL_FILE = "textual/model.onnx"

CLIP_IMAGE_SIZE = 224
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def clip_file(filename: str) -> str:
    """A file of the pinned CLIP export, from the Hugging Face cache."""
    return hf_hub_download(CLIP_ONNX_REPO, filename, revision=CLIP_ONNX_REVISION)


def clip_first_resize(img: Image.Image) -> Image.Image:
    """Resize *img* so its short side is 224 px, as torchvision's ``Resize``.

    For a PIL image torchvision calls PIL's own ``resize``, so this gives the
    same pixels. The long side is truncated, not rounded, and an image whose
    short side is already 224 px comes back untouched.
    """
    width, height = img.size
    short, long = (width, height) if width <= height else (height, width)
    if short == CLIP_IMAGE_SIZE:
        return img
    new_long = int(CLIP_IMAGE_SIZE * long / short)
    size = (
        (CLIP_IMAGE_SIZE, new_long) if width <= height else (new_long, CLIP_IMAGE_SIZE)
    )
    return img.resize(size, Image.BICUBIC)


def clip_preprocess(img: Image.Image) -> np.ndarray:
    """open_clip's preprocessing of one image, as a ``(3, 224, 224)`` array.

    Resize, centre crop, convert to RGB, scale to 0..1 and normalise, in
    open_clip's order. The conversion comes after the resize there too.
    """
    img = clip_first_resize(img)
    width, height = img.size
    top = int(round((height - CLIP_IMAGE_SIZE) / 2.0))
    left = int(round((width - CLIP_IMAGE_SIZE) / 2.0))
    img = img.crop((left, top, left + CLIP_IMAGE_SIZE, top + CLIP_IMAGE_SIZE))
    if img.mode != "RGB":
        img = img.convert("RGB")
    pixels = np.asarray(img, dtype=np.uint8).astype(np.float32) / 255.0
    pixels = (pixels - CLIP_MEAN) / CLIP_STD
    return np.ascontiguousarray(pixels.transpose(2, 0, 1))


class ClipReference:
    """``ClipService.encode_image_batch`` on the CPU: each picture prepared by
    :func:`clip_preprocess`, run alone (the export takes a batch of one), and
    scaled to unit length."""

    def __init__(self) -> None:
        # Local import: onnxruntime is only needed by the chain tests.
        import onnxruntime as ort

        self._session = ort.InferenceSession(
            clip_file(CLIP_VISUAL_FILE), providers=["CPUExecutionProvider"]
        )

    def encode_image_batch(self, images: list) -> np.ndarray:
        rows = [
            self._session.run(None, {"image": clip_preprocess(img)[None]})[0]
            for img in images
        ]
        vectors = np.concatenate(rows).astype(np.float32)
        norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
        return (vectors / np.clip(norms, 1e-12, None)).astype(np.float32)


def clip_reference_images() -> dict:
    """Test images, the same on every run, for the CLIP reference vectors.

    From pixlstash/tests/test_clip_text_embedding_similarity.py. One of each
    case the preprocessing treats differently: landscape and portrait, RGBA,
    greyscale smaller than the 224 px input, a thin strip, a palette image and
    one already 224 px square. ``data/clip_reference_vectors.json`` holds
    open_clip's own vectors for them.
    """
    rng = np.random.default_rng(20261220)
    yy, xx = np.mgrid[0:480, 0:640]
    gradient = np.stack([xx * 255 / 639, yy * 255 / 479, (xx + yy) * 255 / 1118], -1)
    noise = rng.integers(0, 40, (480, 640, 3))
    landscape = Image.fromarray(np.clip(gradient + noise, 0, 255).astype(np.uint8))
    square = Image.new("RGB", (224, 224), (40, 90, 200))
    ImageDraw.Draw(square).ellipse((40, 40, 184, 184), fill=(230, 200, 40))
    return {
        "landscape": landscape,
        "portrait_rgba": Image.fromarray(rng.integers(0, 256, (900, 300, 4), np.uint8)),
        "small_grey": Image.fromarray(rng.integers(0, 256, (50, 100), np.uint8)),
        "thin_strip": landscape.resize((1201, 77)),
        "palette": landscape.convert("P", palette=Image.ADAPTIVE, colors=16),
        "square_224": square,
    }


# --- The tag task: pixlstash/tasks/tag_task.py, inference/workflows/tagging.py
# --- and utils/image_processing/face_utils.py -------------------------------

PIXLSTASH_TAGGER_IMAGE_SIZE_FULL = 576
MIN_FACE_CROP_PX = 48


def expand_bbox_to_square(
    bbox, img_width: int, img_height: int, target_size: int
) -> list:
    """Expand [x1, y1, x2, y2] outward from its centre to a square of
    ``target_size`` pixels, kept inside the image."""
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    side = max(1, min(int(round(target_size)), img_width, img_height))
    nx1 = max(0, min(img_width - side, int(round(cx - side / 2.0))))
    ny1 = max(0, min(img_height - side, int(round(cy - side / 2.0))))
    return [nx1, ny1, nx1 + side, ny1 + side]


def _build_quality_crop(img: Image.Image, bbox, target: int, face_scale):
    """``TagTask._build_quality_crop`` for a picture's largest face, or None for
    a picture without one: ``(crop, kind)``. It raises where the task logs the
    error and goes on without a crop."""
    w, h = img.size
    if bbox is not None:
        x1, y1, x2, y2 = (float(v) for v in bbox)
        long_side = max(x2 - x1, y2 - y1)
        if not long_side > 0:
            raise ValueError(f"degenerate face bbox {bbox}")
        if not (0 <= (x1 + x2) / 2 <= w and 0 <= (y1 + y2) / 2 <= h):
            raise ValueError(f"face bbox {bbox} lies outside the {w}x{h} frame")
        if not (face_scale and long_side < MIN_FACE_CROP_PX):
            side = face_scale * long_side if face_scale else target
            expanded = expand_bbox_to_square(bbox, w, h, side)
            upscaled = face_scale and expanded[2] - expanded[0] < target
            return img.crop(expanded), "upscaled_face" if upscaled else "face"
    centre_bbox = [w / 2.0, h / 2.0, w / 2.0, h / 2.0]
    expanded = expand_bbox_to_square(centre_bbox, w, h, target)
    return img.crop(expanded), "small_face" if bbox is not None else "centre"


def quality_crop(img: Image.Image, bbox, target: int, face_scale):
    """The crop ``TagTask._preload_images`` keeps, as an array, and its kind, or
    zeros and None where the task makes no crop."""
    try:
        crop, kind = _build_quality_crop(img, bbox, target, face_scale)
    except (ValueError, OverflowError):
        return np.zeros((target, target, 3), np.uint8), None
    return np.asarray(crop.resize((target, target), Image.Resampling.BILINEAR)), kind


def pixlstash_tagger_input(img: Image.Image) -> np.ndarray:
    """``TaggingWorkflow.full_pass_input`` for the PixlStash tagger."""
    size = PIXLSTASH_TAGGER_IMAGE_SIZE_FULL
    return np.asarray(img.resize((size, size), Image.Resampling.BILINEAR))


# --- WD14: pixlstash/image_loading_dataset_prepper.py and wd14.py -----------

WD14_HF_REPO = "SmilingWolf/wd-convnext-tagger-v3"
#: Pinned as CLIP is, so every run compares the same model.
WD14_REVISION = "d39e46de298d27340111b64965e20b8185c407e6"
WD14_CSV_FILE = "selected_tags.csv"
WD14_IMAGE_SIZE = 448


def wd14_preprocess(image, image_size: int = WD14_IMAGE_SIZE) -> np.ndarray:
    """``ImageLoadingDatasetPrepper.preprocess_image``: BGR, padded square with
    white, resized with OpenCV's INTER_AREA, as float32."""
    image = np.array(image)
    image = image[:, :, ::-1]  # RGB->BGR
    # pad to square
    size = max(image.shape[0:2])
    pad_x = size - image.shape[1]
    pad_y = size - image.shape[0]
    pad_l = pad_x // 2
    pad_t = pad_y // 2
    image = np.pad(
        image,
        ((pad_t, pad_y - pad_t), (pad_l, pad_x - pad_l), (0, 0)),
        mode="constant",
        constant_values=255,
    )
    image = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return image.astype(np.float32)


def wd14_load(path) -> np.ndarray:
    """``ImageLoadingDatasetPrepper[i]`` for a picture: upright, RGB, prepared."""
    with Image.open(path) as picture:
        return wd14_preprocess(exif_transposed(picture).convert("RGB"))


class Wd14Reference:
    """``WD14Service`` on the CPU, one picture per run: the model and tag list
    as it downloads them, and the general tags' probabilities as it reads them."""

    def __init__(self) -> None:
        # Local import: onnxruntime is only needed by the chain tests.
        import onnxruntime as ort

        self.model_path = hf_hub_download(
            WD14_HF_REPO, "model.onnx", revision=WD14_REVISION
        )
        self.csv_path = hf_hub_download(
            WD14_HF_REPO, WD14_CSV_FILE, revision=WD14_REVISION
        )
        self._session = ort.InferenceSession(
            self.model_path, providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        with open(self.csv_path, encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            rows = list(reader)
        assert header[:3] == ["tag_id", "name", "category"], header
        self.general_tags = [row[1] for row in rows if row[2] == "0"]

    def probabilities(self, path) -> np.ndarray:
        """The general tags' probabilities for the picture at *path*."""
        image = wd14_load(path)
        out = self._session.run(None, {self._input_name: image[None]})
        return out[0][0][4 : 4 + len(self.general_tags)]

    def tag_images(self, paths, threshold: float) -> dict:
        """``WD14Service.tag_images``: per picture, the general tags at or above
        *threshold*, most likely first, as ``sanitise_tag`` writes them."""
        result = {}
        for path in paths:
            prob = self.probabilities(path)
            # A float32 probability against a Python float: numpy compares in
            # float32, as the service's comparison does.
            pairs = [
                (self.general_tags[i], p) for i, p in enumerate(prob) if p >= threshold
            ]
            tags = [tag for tag, _ in sorted(pairs, key=lambda x: x[1], reverse=True)]
            tags = [t.replace("_", " ").strip().lower() for t in tags]
            result[str(path)] = [t for t in tags if t]
        return result
