//! What PixlStash's tasks make from each picture before a model runs, from one
//! decode.
//!
//! Each task reads a picture in RGB, turned upright as it is shown. The image
//! embedding task uses `exif_transposed(Image.open(path)).convert("RGB")`. The
//! tag task uses `ImageOps.exif_transpose`, and PixlStash's shared loader, which
//! uses `exif_transposed`, for a file where that fails.
//!
//! The image embedding task makes CLIP's input and the perceptual hash (dHash)
//! from that one frame:
//!
//! - the dHash, `ImageEmbeddingTask._compute_dhash`: the frame as grey
//!   (`convert("L")`), a LANCZOS resize to 9 by 8, and one bit per pair of
//!   neighbours in a row, set where the right one is brighter, written as 16
//!   hex digits;
//! - CLIP's input, as [`preprocess::clip_preprocess`] makes it.
//!
//! Video frames, which the task reads with OpenCV, go through [`clip_prepare`]
//! as RGB pixels.
//!
//! The tag task makes the tagger's input, the whole picture on a small square,
//! and a quality crop: a square cut at full size, around the largest face or
//! at the centre, for the tags that a reduced picture cannot show.

use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use crate::batch::{Panicked, guarded, parallel_map};
use crate::decode::{self, DecodeError};
use crate::image::{Image, ImageError, ImageView};
use crate::pillow::{self, Filter};
use crate::preprocess;

/// The side of the dHash: 8 by 8 bits, from a 9 by 8 grey picture.
pub const DHASH_SIZE: usize = 8;

/// Why one picture was not prepared.
#[derive(Debug)]
pub enum PrepareError {
    /// The file could not be read.
    Read(io::Error),
    /// The file is not a picture this crate decodes, is damaged, or there is
    /// no memory for it.
    Decode(DecodeError),
    /// The picture could not be resized.
    Image(ImageError),
    /// The batch was cancelled before this picture was started.
    Cancelled,
    /// A bug in this crate: the code for this picture panicked. The message
    /// is the panic's.
    Panic(String),
}

impl fmt::Display for PrepareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PrepareError::Read(e) => write!(f, "the file cannot be read: {e}"),
            PrepareError::Decode(e) => e.fmt(f),
            PrepareError::Image(e) => e.fmt(f),
            PrepareError::Cancelled => f.write_str("the batch was cancelled"),
            PrepareError::Panic(message) => {
                write!(f, "libpixlstash failed on this picture: {message}")
            }
        }
    }
}

impl std::error::Error for PrepareError {}

impl From<io::Error> for PrepareError {
    fn from(e: io::Error) -> Self {
        PrepareError::Read(e)
    }
}

impl From<DecodeError> for PrepareError {
    fn from(e: DecodeError) -> Self {
        PrepareError::Decode(e)
    }
}

impl From<ImageError> for PrepareError {
    fn from(e: ImageError) -> Self {
        PrepareError::Image(e)
    }
}

impl From<Panicked> for PrepareError {
    fn from(p: Panicked) -> Self {
        PrepareError::Panic(p.0)
    }
}

/// One picture, prepared.
#[derive(Debug, Clone, PartialEq)]
pub struct ClipPrepared {
    /// CLIP's input: `3 * 224 * 224` values, channel by channel.
    pub input: Vec<f32>,
    /// The dHash, 16 lower-case hex digits.
    pub dhash: String,
}

/// The dHash of an RGB picture, as `ImageEmbeddingTask._compute_dhash`
/// makes it.
///
/// # Errors
///
/// [`ImageError::Channels`] for a picture that is not RGB, and
/// [`DecodeError::OutOfMemory`] when there is no memory for its grey copy.
pub fn dhash<'a>(picture: impl Into<ImageView<'a>>) -> Result<String, PrepareError> {
    let picture = picture.into();
    if picture.channels() != 3 {
        return Err(ImageError::Channels(picture.channels()).into());
    }
    let (width, height) = (picture.width(), picture.height());
    let mut grey = decode::with_capacity(width * height)?;
    for y in 0..height {
        pillow::rgb_row_to_grey(picture.row(y), &mut grey);
    }
    let grey = Image::from_parts(width, height, 1, grey);
    let small = pillow::resize(&grey, DHASH_SIZE + 1, DHASH_SIZE, Filter::Lanczos)?;
    drop(grey);
    let mut value = 0u64;
    for y in 0..DHASH_SIZE {
        let row = small.row(y);
        for x in 0..DHASH_SIZE {
            value = (value << 1) | u64::from(row[x + 1] > row[x]);
        }
    }
    Ok(format!("{value:016x}"))
}

/// CLIP's input and the dHash of an RGB picture.
///
/// # Errors
///
/// See [`dhash`].
pub fn clip_prepare<'a>(picture: impl Into<ImageView<'a>>) -> Result<ClipPrepared, PrepareError> {
    let picture = picture.into();
    let dhash = dhash(picture)?;
    let input = preprocess::clip_preprocess(picture, false)?;
    Ok(ClipPrepared { input, dhash })
}

/// [`clip_prepare`] for the picture in the file at `path`, turned upright by
/// its EXIF orientation, as the image embedding task reads it: a photo stored
/// on its side is embedded and hashed as it is shown.
///
/// # Errors
///
/// See [`PrepareError`].
pub fn clip_prepare_file(path: &Path) -> Result<ClipPrepared, PrepareError> {
    clip_prepare(&read_upright(path)?)
}

/// The picture in the file at `path`, turned upright, in RGB.
fn read_upright(path: &Path) -> Result<Image, PrepareError> {
    let bytes = decode::read_file(path)?;
    let decoded = decode::decode(&bytes)?;
    drop(bytes);
    Ok(decoded.upright()?)
}

/// [`clip_prepare_file`] for each of `paths`, `workers` pictures at a time,
/// in the order given. Once `cancel` is set, pictures not yet started are
/// [`PrepareError::Cancelled`]; those under way finish.
pub fn clip_prepare_files(
    paths: &[PathBuf],
    workers: usize,
    cancel: &AtomicBool,
) -> Vec<Result<ClipPrepared, PrepareError>> {
    each_picture(paths.len(), workers, cancel, |i| {
        clip_prepare_file(&paths[i])
    })
}

/// `prepare(i)` for each of `n` pictures, `workers` at a time, until `cancel`
/// is set. A panic is that picture's error.
fn each_picture<T: Send>(
    n: usize,
    workers: usize,
    cancel: &AtomicBool,
    prepare: impl Fn(usize) -> Result<T, PrepareError> + Sync,
) -> Vec<Result<T, PrepareError>> {
    parallel_map(n, workers, |i| {
        if cancel.load(Ordering::Relaxed) {
            return Err(PrepareError::Cancelled);
        }
        guarded(|| prepare(i))
    })
}

/// The side of the PixlStash tagger's square input.
pub(crate) const PIXLSTASH_TAGGER_IMAGE_SIZE: usize = 576;

/// A face whose box's long side is below this gets no crop of its own size:
/// enlarged that much it would show blur, not a face.
const MIN_FACE_SIDE: f64 = 48.0;

/// A face's box: left, top, right and bottom, in pixels of the upright picture.
pub type FaceBox = [f64; 4];

/// The quality crops a batch makes, one for each picture.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QualityCrops<'a> {
    /// Each picture's largest face, or `None` for a picture with no face,
    /// whose crop is cut at the centre.
    pub faces: &'a [Option<FaceBox>],
    /// The side every crop is resized to.
    pub size: usize,
    /// The side of the square around a face, as a multiple of the long side of
    /// its box. With `None` the square is `size` pixels, whatever the face's.
    pub face_scale: Option<f64>,
}

/// What a quality crop shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CropKind {
    /// The face.
    Face,
    /// The face, from a square smaller than the crop, so it was enlarged.
    UpscaledFace,
    /// The centre of a picture with no face.
    Centre,
    /// The centre of a picture whose face is too small for its own crop.
    SmallFace,
}

impl CropKind {
    /// PixlStash's name for it.
    pub fn as_str(self) -> &'static str {
        match self {
            CropKind::Face => "face",
            CropKind::UpscaledFace => "upscaled_face",
            CropKind::Centre => "centre",
            CropKind::SmallFace => "small_face",
        }
    }
}

/// One picture, prepared for a tagger.
#[derive(Debug, Clone, PartialEq)]
pub struct TaggerPrepared {
    /// The whole picture, as the tagger's square input.
    pub full: Image,
    /// The quality crop, in RGB, and what it shows. `None` when none was asked
    /// for, or when the face's box was refused: it has no size, its numbers
    /// are not finite, or its centre is not in the picture.
    pub crop: Option<(Image, CropKind)>,
}

/// The square to cut for a `width` x `height` picture's quality crop, as its
/// left, top and side, or `None` for a refused box.
///
/// The square stays in the picture. It slides inward at an edge, and only one
/// longer than the picture's short side shrinks.
fn crop_square(
    width: usize,
    height: usize,
    face: Option<FaceBox>,
    crops: &QualityCrops,
) -> Option<([usize; 3], CropKind)> {
    let (w, h, size) = (width as f64, height as f64, crops.size as f64);
    // Python's round() rounds half to even.
    let square = |cx: f64, cy: f64, side: f64| {
        let side = side.round_ties_even().clamp(1.0, w.min(h));
        let start = |c: f64, len: f64| (c - side / 2.0).round_ties_even().clamp(0.0, len - side);
        [start(cx, w), start(cy, h), side].map(|v| v as usize)
    };
    let centre = square(w / 2.0, h / 2.0, size);
    let Some([x1, y1, x2, y2]) = face else {
        return Some((centre, CropKind::Centre));
    };
    let long_side = (x2 - x1).max(y2 - y1);
    let (cx, cy) = ((x1 + x2) / 2.0, (y1 + y2) / 2.0);
    // A NaN or an infinity anywhere in the box makes one of these false.
    if !(long_side > 0.0 && (0.0..=w).contains(&cx) && (0.0..=h).contains(&cy)) {
        return None;
    }
    match crops.face_scale {
        None => Some((square(cx, cy, size), CropKind::Face)),
        Some(_) if long_side < MIN_FACE_SIDE => Some((centre, CropKind::SmallFace)),
        Some(scale) => {
            // The box's sides can still overflow, and Python cannot round that.
            let side = Some(scale * long_side).filter(|side| side.is_finite())?;
            let cut = square(cx, cy, side);
            let kind = if cut[2] < crops.size {
                CropKind::UpscaledFace
            } else {
                CropKind::Face
            };
            Some((cut, kind))
        }
    }
}

/// The quality crop of an upright picture, and what it shows.
fn quality_crop(
    picture: &Image,
    face: Option<FaceBox>,
    crops: &QualityCrops,
) -> Result<Option<(Image, CropKind)>, PrepareError> {
    let (width, height, cn) = (picture.width(), picture.height(), picture.channels());
    let Some(([left, top, side], kind)) = crop_square(width, height, face, crops) else {
        return Ok(None);
    };
    let mut cut = decode::with_capacity(side * side * cn)?;
    for y in top..top + side {
        cut.extend_from_slice(&picture.row(y)[left * cn..(left + side) * cn]);
    }
    let cut = Image::from_parts(side, side, cn, cut);
    let crop = pillow::resize(&cut, crops.size, crops.size, Filter::Bilinear)?;
    Ok(Some((crop, kind)))
}

/// What the tag task makes from each of `paths` for the PixlStash tagger,
/// `workers` pictures at a time, in the order given: the whole picture in RGB,
/// resized to 576 x 576 with Pillow's bilinear filter whatever its shape, and
/// its quality crop, if `crops` asks for them. `cancel` works as in
/// [`clip_prepare_files`].
///
/// # Panics
///
/// When `crops` does not have one face entry for each path.
pub fn pixlstash_tagger_prepare_files(
    paths: &[PathBuf],
    crops: Option<&QualityCrops>,
    workers: usize,
    cancel: &AtomicBool,
) -> Vec<Result<TaggerPrepared, PrepareError>> {
    let side = PIXLSTASH_TAGGER_IMAGE_SIZE;
    tagger_prepare_files(paths, crops, workers, cancel, |picture| {
        pillow::resize(picture, side, side, Filter::Bilinear)
    })
}

/// [`pixlstash_tagger_prepare_files`] for the WD14 tagger, whose input is the
/// whole picture on a white square of `size` pixels, in BGR: the numbers
/// [`preprocess::wd14_preprocess`] gives, as `u8`. The crops stay RGB.
///
/// A picture with a side over [`preprocess::WD14_MAX_PADDED_SIDE`] fails, and
/// its crop with it.
///
/// # Panics
///
/// When `crops` does not have one face entry for each path.
pub fn wd14_prepare_files(
    paths: &[PathBuf],
    size: usize,
    crops: Option<&QualityCrops>,
    workers: usize,
    cancel: &AtomicBool,
) -> Vec<Result<TaggerPrepared, PrepareError>> {
    tagger_prepare_files(paths, crops, workers, cancel, |picture| {
        preprocess::wd14_square(picture.into(), size)
    })
}

/// The part of the tag task's work that its taggers share. `full` makes a
/// tagger's input from the upright picture.
fn tagger_prepare_files(
    paths: &[PathBuf],
    crops: Option<&QualityCrops>,
    workers: usize,
    cancel: &AtomicBool,
    full: impl Fn(&Image) -> Result<Image, ImageError> + Sync,
) -> Vec<Result<TaggerPrepared, PrepareError>> {
    assert!(
        crops.is_none_or(|crops| crops.faces.len() == paths.len()),
        "the crops need one face entry for each path"
    );
    each_picture(paths.len(), workers, cancel, |i| {
        let picture = read_upright(&paths[i])?;
        let crop = match crops {
            Some(crops) => quality_crop(&picture, crops.faces[i], crops)?,
            None => None,
        };
        let full = full(&picture)?;
        Ok(TaggerPrepared { full, crop })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(width: usize, height: usize) -> Image {
        let data = (0..width * height * 3)
            .map(|i| ((i * 37 + i / 7) % 256) as u8)
            .collect();
        Image::new(width, height, 3, data).unwrap()
    }

    #[test]
    fn the_grey_conversion_is_pillows_rounded_luma() {
        let mut grey = Vec::new();
        pillow::rgb_row_to_grey(&[255, 255, 255, 0, 0, 0, 1, 2, 3, 200, 100, 50], &mut grey);
        // (r*19595 + g*38470 + b*7471 + 0x8000) >> 16
        assert_eq!(grey, [255, 0, 2, 124]);
    }

    #[test]
    fn a_flat_picture_hashes_to_zero_and_a_left_to_right_ramp_to_all_ones() {
        let flat = Image::filled(50, 40, 3, 90).unwrap();
        assert_eq!(dhash(&flat).unwrap(), "0000000000000000");
        let ramp: Vec<u8> = (0..40)
            .flat_map(|_| (0..90u32).flat_map(|x| [(x * 2) as u8; 3]))
            .collect();
        let ramp = Image::new(90, 40, 3, ramp).unwrap();
        assert_eq!(dhash(&ramp).unwrap(), "ffffffffffffffff");
    }

    #[test]
    fn only_rgb_is_hashed() {
        let grey = Image::filled(20, 20, 1, 7).unwrap();
        assert!(matches!(
            dhash(&grey),
            Err(PrepareError::Image(ImageError::Channels(1)))
        ));
    }

    #[test]
    fn a_cancelled_batch_starts_no_picture() {
        let cancel = AtomicBool::new(true);
        let paths = vec![PathBuf::from("/nonexistent/a.png"); 3];
        let results = clip_prepare_files(&paths, 2, &cancel);
        assert!(
            results
                .iter()
                .all(|r| matches!(r, Err(PrepareError::Cancelled)))
        );
    }

    #[test]
    fn a_face_is_cut_as_a_square_inside_the_picture() {
        let cut = |(w, h), face, size, face_scale| {
            let crops = QualityCrops {
                faces: &[],
                size,
                face_scale,
            };
            crop_square(w, h, Some(face), &crops)
        };
        use CropKind::{Face, SmallFace, UpscaledFace};
        let photo = (800, 600);
        let whole = Some(1.4);
        for (face, size, scale, want) in [
            // It slides inward at an edge, and shrinks to the short side.
            (
                [700., 400., 800., 600.],
                320,
                whole,
                ([520, 320, 280], UpscaledFace),
            ),
            ([100., 50., 700., 550.], 320, whole, ([100, 0, 600], Face)),
            ([400., 300., 700., 600.], 320, None, ([390, 280, 320], Face)),
            // Halves go to the even number: a side of 262.5, a left of 40.5.
            (
                [200., 200., 387.5, 300.],
                100,
                whole,
                ([163, 119, 262], Face),
            ),
            ([151., 153., 251., 253.], 321, None, ([40, 42, 321], Face)),
            // Under 48 pixels only a crop of the face's own size is refused.
            (
                [10., 10., 57., 57.],
                100,
                whole,
                ([350, 250, 100], SmallFace),
            ),
            ([10., 10., 57., 57.], 100, None, ([0, 0, 100], Face)),
        ] {
            assert_eq!(cut(photo, face, size, scale), Some(want), "{face:?}");
        }
        for face in [
            [5000., 5000., 5100., 5100.],
            [50., 50., 50., 50.],
            [f64::NAN, 0., 100., 100.],
            [0., 0., f64::INFINITY, 100.],
            [f64::NEG_INFINITY, 0., f64::INFINITY, 100.],
        ] {
            assert_eq!(cut(photo, face, 320, whole), None, "{face:?}");
            assert_eq!(cut(photo, face, 320, None), None, "{face:?}");
        }
        // Finite numbers whose difference is not.
        let huge = [f64::MIN, 0., f64::MAX, 100.];
        assert_eq!(cut(photo, huge, 320, whole), None);
        assert_eq!(cut(photo, huge, 320, None), Some(([0, 0, 320], Face)));
    }

    #[test]
    fn a_picture_gives_its_input_and_hash() {
        let p = picture(301, 157);
        let prepared = clip_prepare(&p).unwrap();
        assert_eq!(prepared.input.len(), 3 * 224 * 224);
        assert_eq!(prepared.dhash.len(), 16);
        assert_eq!(
            prepared.input,
            preprocess::clip_preprocess(&p, false).unwrap()
        );
    }
}
