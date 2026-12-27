//! The models' own preprocessing, from a decoded picture to the array the
//! ONNX model takes.
//!
//! Each function reproduces a Python function in `pixlstash` exactly, so the
//! model sees the same input and gives the same vector or tags:
//!
//! - [`clip_preprocess`] reproduces `pixlstash.tagger_plugins.clip_service.preprocess_image`.
//! - [`wd14_preprocess`] reproduces `ImageLoadingDatasetPrepper.preprocess_image`.

use crate::image::{Image, ImageError, ImageView, Rows};
use crate::opencv::resize_area_rows;
use crate::pillow::{Filter, resize_crop, resize_nearest_crop};

/// The side of CLIP's square input.
pub const CLIP_IMAGE_SIZE: usize = 224;
/// OpenAI's per-channel mean, which open_clip uses for this model.
///
/// The constants keep the digits of the Python source, so the two can be
/// compared by eye. Parsing rounds them to the nearest `f32`, as numpy does
/// for its `float32` array of the same decimals.
#[allow(clippy::excessive_precision)]
pub const CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
/// OpenAI's per-channel standard deviation.
#[allow(clippy::excessive_precision)]
pub const CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_11];
/// The side of WD14's square input.
pub const WD14_IMAGE_SIZE: usize = 448;
/// The longest side WD14 pads to a square.
///
/// The square is never built: the resize reads it a row at a time (see
/// [`PaddedBgr`]). But the resize still visits every one of its pixels, and a
/// 20000 x 5000 panorama, which Pillow opens and the Python code tags, pads to
/// 400 million. A strip of one pixel by a million would pad to a trillion and
/// keep the CPU busy for hours. This side bounds that work at about a second.
pub const WD14_MAX_PADDED_SIDE: usize = 1 << 15;

/// Resize so the short side is [`CLIP_IMAGE_SIZE`], as torchvision's `Resize`
/// does for a PIL image. The long side is truncated, and an image whose short
/// side is already the size is returned unchanged.
///
/// This makes the whole resize, which for a long strip can be hundreds of
/// megabytes or too big to make. [`clip_preprocess`] resizes only its crop.
///
/// `nearest` is for a palette (`P`) or bilevel (`1`) picture, given already
/// converted to RGB or grey: Pillow resizes those with nearest neighbour
/// whatever filter is asked for.
pub fn clip_first_resize<'a>(
    img: impl Into<ImageView<'a>>,
    nearest: bool,
) -> Result<Image, ImageError> {
    let img = img.into();
    let (out_w, out_h) = clip_resized_size(img.width(), img.height());
    clip_resize_crop(img, nearest, (out_w, out_h), (0, 0, out_w, out_h))
}

/// The size [`clip_first_resize`] gives a `w` x `h` picture.
fn clip_resized_size(w: usize, h: usize) -> (usize, usize) {
    let (short, long) = if w <= h { (w, h) } else { (h, w) };
    if short == CLIP_IMAGE_SIZE {
        return (w, h);
    }
    // Python's true division of two ints, then int(): both exact here, as the
    // operands are integers well inside f64's range.
    let new_long = ((CLIP_IMAGE_SIZE * long) as f64 / short as f64) as usize;
    if w <= h {
        (CLIP_IMAGE_SIZE, new_long)
    } else {
        (new_long, CLIP_IMAGE_SIZE)
    }
}

/// [`clip_first_resize`] to `size`, computing only `crop` of it.
fn clip_resize_crop(
    img: ImageView<'_>,
    nearest: bool,
    (out_w, out_h): (usize, usize),
    crop: (usize, usize, usize, usize),
) -> Result<Image, ImageError> {
    if nearest {
        return resize_nearest_crop(img, out_w, out_h, crop);
    }
    resize_crop(img, out_w, out_h, crop, Filter::Bicubic)
}

/// open_clip's preprocessing of one image: a bicubic resize of the short side
/// to 224, a centre crop, RGB, then scaling to 0..1 and normalising.
///
/// `img` is a grey, RGB or RGBA picture as Pillow decoded it. For a palette or
/// bilevel picture, pass its RGB conversion and `nearest` (see
/// [`clip_first_resize`]).
///
/// Returns `3 * 224 * 224` values, channel by channel (CHW).
///
/// # Errors
///
/// None in practice: the crop is always 224 x 224, so its size check passes.
pub fn clip_preprocess<'a>(
    img: impl Into<ImageView<'a>>,
    nearest: bool,
) -> Result<Vec<f32>, ImageError> {
    let img = img.into();
    let (w, h) = clip_resized_size(img.width(), img.height());
    // Python's round() rounds half to even.
    let top = ((h - CLIP_IMAGE_SIZE) as f64 / 2.0).round_ties_even() as usize;
    let left = ((w - CLIP_IMAGE_SIZE) as f64 / 2.0).round_ties_even() as usize;
    // Only the crop is resized: a long strip's full resize can be hundreds of
    // megabytes. open_clip converts to RGB after the crop, so a grey picture
    // is resized as grey.
    let crop = clip_resize_crop(
        img,
        nearest,
        (w, h),
        (left, top, CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE),
    )?
    .to_rgb();
    let plane = CLIP_IMAGE_SIZE * CLIP_IMAGE_SIZE;
    let mut out = vec![0f32; 3 * plane];
    for (i, px) in crop.data().as_chunks::<3>().0.iter().enumerate() {
        for c in 0..3 {
            // numpy's float32 ops in the same order: / 255, - mean, / std.
            out[c * plane + i] = (f32::from(px[c]) / 255.0 - CLIP_MEAN[c]) / CLIP_STD[c];
        }
    }
    Ok(out)
}

/// WD14's square: a colour image in BGR order, centred on white, made a row
/// at a time as the resize asks for it.
///
/// The Python code builds the BGR copy and the padded square whole, and for a
/// 12-megapixel photo those copies took longer than the resize itself.
struct PaddedBgr<'a> {
    img: ImageView<'a>,
    side: usize,
    pad_l: usize,
    pad_t: usize,
    /// One white row, handed out for the padding above and below.
    white: Vec<u8>,
}

impl<'a> PaddedBgr<'a> {
    /// Centre `img`, which has 3 channels, on a white square. The offsets
    /// round down, as Python's `//` does.
    fn new(img: ImageView<'a>) -> Self {
        let side = img.width().max(img.height());
        PaddedBgr {
            img,
            side,
            pad_l: (side - img.width()) / 2,
            pad_t: (side - img.height()) / 2,
            white: vec![255; side * 3],
        }
    }
}

impl Rows for PaddedBgr<'_> {
    fn width(&self) -> usize {
        self.side
    }

    fn height(&self) -> usize {
        self.side
    }

    fn channels(&self) -> usize {
        3
    }

    fn row<'a>(&'a self, y: usize, scratch: &'a mut Vec<u8>) -> &'a [u8] {
        let Some(sy) = y
            .checked_sub(self.pad_t)
            .filter(|&sy| sy < self.img.height())
        else {
            return &self.white;
        };
        scratch.clear();
        scratch.resize(self.side * 3, 255);
        let start = self.pad_l * 3;
        let pixels = &mut scratch[start..start + self.img.width() * 3];
        for (dst, src) in pixels
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(self.img.row(sy).as_chunks::<3>().0)
        {
            dst[0] = src[2];
            dst[1] = src[1];
            dst[2] = src[0];
        }
        scratch
    }
}

/// WD14's preprocessing of one colour image: RGB to BGR, padded to a square
/// with white, centred, and shrunk to `size` with OpenCV's area resize.
///
/// Returns `size * size * 3` values in rows of BGR pixels (HWC), 0 to 255.
///
/// # Errors
///
/// [`ImageError::Channels`] for a grey image; the Python code takes colour only.
/// [`ImageError::Size`] when the long side is above [`WD14_MAX_PADDED_SIDE`],
/// or `size` is zero or too large.
pub fn wd14_preprocess<'a>(
    img: impl Into<ImageView<'a>>,
    size: usize,
) -> Result<Vec<f32>, ImageError> {
    let square = wd14_square(img.into(), size)?;
    Ok(square.data().iter().map(|&v| f32::from(v)).collect())
}

/// [`wd14_preprocess`] before its last step, as whole numbers.
pub(crate) fn wd14_square(img: ImageView<'_>, size: usize) -> Result<Image, ImageError> {
    if img.channels() != 3 {
        return Err(ImageError::Channels(img.channels()));
    }
    if img.width().max(img.height()) > WD14_MAX_PADDED_SIDE {
        return Err(ImageError::Size {
            width: img.width(),
            height: img.height(),
        });
    }
    resize_area_rows(&PaddedBgr::new(img), size, size)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_keeps_a_224_square_and_normalises_it() {
        let img = Image::filled(224, 224, 3, 255).unwrap();
        let out = clip_preprocess(&img, false).unwrap();
        assert_eq!(out.len(), 3 * 224 * 224);
        let want = (1.0f32 - CLIP_MEAN[0]) / CLIP_STD[0];
        assert_eq!(out[0], want);
    }

    #[test]
    fn clip_turns_grey_into_three_equal_planes() {
        let img = Image::filled(300, 250, 1, 128).unwrap();
        let out = clip_preprocess(&img, false).unwrap();
        let plane = 224 * 224;
        for c in 0..3 {
            assert_eq!(
                out[c * plane],
                (128.0f32 / 255.0 - CLIP_MEAN[c]) / CLIP_STD[c]
            );
        }
    }

    #[test]
    fn clip_takes_strips_too_long_to_resize_whole() {
        // 3567 x 1 resizes to 799,008 x 224, over MAX_PIXELS; 6000 x 1 to a
        // side over MAX_SIDE. Only the 224 x 224 crop is made.
        for (w, h, cn) in [(3567, 1, 4), (1, 3567, 3), (6000, 1, 1)] {
            let img = Image::filled(w, h, cn, 200).unwrap();
            let want = (200.0f32 / 255.0 - CLIP_MEAN[0]) / CLIP_STD[0];
            for nearest in [false, true] {
                let out = clip_preprocess(&img, nearest).unwrap();
                assert_eq!(out.len(), 3 * 224 * 224);
                assert_eq!(out[0], want, "{w}x{h}x{cn} nearest={nearest}");
            }
        }
    }

    #[test]
    fn wd14_pads_with_white_and_swaps_to_bgr() {
        // A 2 x 1 red image becomes a 2 x 2 square: red on top, white below.
        let img = Image::new(2, 1, 3, vec![255, 0, 0, 255, 0, 0]).unwrap();
        let out = wd14_preprocess(&img, 2).unwrap();
        assert_eq!(&out[..6], &[0.0, 0.0, 255.0, 0.0, 0.0, 255.0]);
        assert_eq!(&out[6..], &[255.0; 6]);
    }

    #[test]
    fn wd14_refuses_grey() {
        let img = Image::filled(4, 4, 1, 0).unwrap();
        assert_eq!(wd14_preprocess(&img, 2), Err(ImageError::Channels(1)));
    }

    #[test]
    fn wd14_refuses_a_strip_too_long_to_pad() {
        // 98 KB of pixels that would pad to a 3 GiB square.
        let img = Image::filled(WD14_MAX_PADDED_SIDE + 1, 1, 3, 0).unwrap();
        assert_eq!(
            wd14_preprocess(&img, 2),
            Err(ImageError::Size {
                width: WD14_MAX_PADDED_SIDE + 1,
                height: 1
            })
        );
    }
}
