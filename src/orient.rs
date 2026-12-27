//! The eight EXIF orientations, applied as Pillow's `ImageOps.exif_transpose`
//! applies them.

use crate::image::{Image, ImageError, ImageView};

/// Turn `src` upright for EXIF orientation `orientation` (1 to 8), as
/// `ImageOps.exif_transpose` does. Orientation 1 is a copy.
///
/// Pillow maps 2 to `FLIP_LEFT_RIGHT`, 3 to `ROTATE_180`, 4 to
/// `FLIP_TOP_BOTTOM`, 5 to `TRANSPOSE`, 6 to `ROTATE_270`, 7 to `TRANSVERSE`
/// and 8 to `ROTATE_90`. Its rotations are counter-clockwise.
///
/// # Errors
///
/// [`ImageError::Orientation`] for a value outside 1 to 8.
pub fn exif_transpose<'a>(
    src: impl Into<ImageView<'a>>,
    orientation: u16,
) -> Result<Image, ImageError> {
    exif_transpose_into(src, orientation, Vec::new())
}

/// [`exif_transpose`], writing into `out`, whose memory is reused. A caller
/// that reserved it with `try_reserve` gets an error, not an abort, when
/// there is no memory for the turned copy.
///
/// # Errors
///
/// [`ImageError::Orientation`] for a value outside 1 to 8.
pub fn exif_transpose_into<'a>(
    src: impl Into<ImageView<'a>>,
    orientation: u16,
    mut out: Vec<u8>,
) -> Result<Image, ImageError> {
    let src = src.into();
    let (w, h, cn) = (src.width(), src.height(), src.channels());
    // Output pixel (x, y) is source pixel `start + x * dx + y * dy`, with the
    // source's pixels counted in reading order.
    let (down, last) = (w as isize, w * h - 1);
    let (start, dx, dy) = match orientation {
        1 => return Ok(src.to_image()),
        2 => (w - 1, -1, down),
        3 => (last, -1, -down),
        4 => (last + 1 - w, 1, -down),
        5 => (0, down, 1),
        6 => (last + 1 - w, -down, 1),
        7 => (last, -down, -1),
        8 => (w - 1, down, -1),
        other => return Err(ImageError::Orientation(other)),
    };
    let (out_w, out_h) = if orientation > 4 { (h, w) } else { (w, h) };
    out.clear();
    out.reserve_exact(w * h * cn);
    out.resize(w * h * cn, 0);
    match cn {
        1 => copy_tiles::<1>(src.data(), &mut out, out_w, start, dx, dy),
        3 => copy_tiles::<3>(src.data(), &mut out, out_w, start, dx, dy),
        _ => copy_tiles::<4>(src.data(), &mut out, out_w, start, dx, dy),
    }
    Ok(Image::from_parts(out_w, out_h, cn, out))
}

/// The side of the squares [`copy_tiles`] works in, in pixels.
const TILE: usize = 32;

/// Fill `out`, whose rows are `width` pixels of `CN` channels: its pixel
/// (x, y) is pixel `start + x * dx + y * dy` of `src`.
///
/// A turned row reads down a source column, a cache line for each pixel, and
/// the next row needs the same lines again. In small squares, as Pillow's
/// `Geometry.c` works, they are still in the cache.
fn copy_tiles<const CN: usize>(
    src: &[u8],
    out: &mut [u8],
    width: usize,
    start: usize,
    dx: isize,
    dy: isize,
) {
    let src = src.as_chunks::<CN>().0;
    let out = out.as_chunks_mut::<CN>().0;
    for (band, rows) in out.chunks_mut(width * TILE).enumerate() {
        for x in (0..width).step_by(TILE) {
            for (y, row) in rows.chunks_exact_mut(width).enumerate() {
                let y = band * TILE + y;
                let mut at = start.wrapping_add_signed(x as isize * dx + y as isize * dy);
                for px in &mut row[x..width.min(x + TILE)] {
                    *px = src[at];
                    at = at.wrapping_add_signed(dx);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 3 x 2 grey image numbered 0 to 5 in reading order.
    fn numbered() -> Image {
        Image::new(3, 2, 1, (0..6).collect()).unwrap()
    }

    #[test]
    fn each_orientation_moves_the_corners_as_pillow_does() {
        // 0 1 2
        // 3 4 5
        let cases: [(u16, usize, &[u8]); 8] = [
            (1, 3, &[0, 1, 2, 3, 4, 5]),
            (2, 3, &[2, 1, 0, 5, 4, 3]),
            (3, 3, &[5, 4, 3, 2, 1, 0]),
            (4, 3, &[3, 4, 5, 0, 1, 2]),
            (5, 2, &[0, 3, 1, 4, 2, 5]),
            (6, 2, &[3, 0, 4, 1, 5, 2]),
            (7, 2, &[5, 2, 4, 1, 3, 0]),
            (8, 2, &[2, 5, 1, 4, 0, 3]),
        ];
        for (orientation, width, want) in cases {
            let out = exif_transpose(&numbered(), orientation).unwrap();
            assert_eq!(out.width(), width, "orientation {orientation}");
            assert_eq!(out.data(), want, "orientation {orientation}");
        }
    }

    #[test]
    fn an_unknown_orientation_is_refused() {
        assert_eq!(
            exif_transpose(&numbered(), 9),
            Err(ImageError::Orientation(9))
        );
        assert_eq!(
            exif_transpose(&numbered(), 0),
            Err(ImageError::Orientation(0))
        );
    }
}
