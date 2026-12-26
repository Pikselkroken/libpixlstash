//! Processing chains: a picture's file in, a model's answer out.
//!
//! Each chain does in Rust what a backend task does in Python, step for step,
//! so its answers match the ones already stored:
//!
//! - [`ClipImage`]: the image-embedding task. The file is decoded as stored,
//!   not turned upright (the task opens it with `Image.open(...).convert("RGB")`;
//!   `embed_files` turns it upright when asked),
//!   preprocessed as `clip_service.preprocess_image` does, run through the
//!   CLIP visual model and scaled to unit length.
//! - [`Wd14`]: the WD14 tagger. The file is decoded and turned upright, as
//!   `ImageLoadingDatasetPrepper` reads it, preprocessed as its
//!   `preprocess_image` does, run through the model, and the general tags at
//!   or above the threshold are named as `WD14Service` names them.
//!
//! Each picture is prepared on one thread, several pictures at once. The
//! model then runs on a batch of pictures, never on one picture split across
//! threads: ONNX Runtime spreads the batch over its own threads while the
//! next batch is prepared. A model whose export takes one picture per run
//! gets batches of one.

use std::collections::HashSet;
use std::fmt;
use std::io;
use std::path::{Path, PathBuf};

use crate::batch::{Panicked, guarded, parallel_map};
use crate::decode::{self, DecodeError};
use crate::image::{ImageError, ImageView};
use crate::preprocess::{self, CLIP_IMAGE_SIZE};
use crate::runtime::{Model, ModelError, Provider};

/// Pictures per model run unless the caller says otherwise. On the CPU a
/// larger batch is no faster per picture, and WD14 takes about 220 MB more
/// for each picture in it; GPUs and CoreML run a batch faster than its
/// pictures one by one.
pub const DEFAULT_BATCH: usize = 4;

/// Why one picture got no answer.
#[derive(Debug)]
pub enum ChainError {
    /// The file could not be read.
    Read(io::Error),
    /// The file is not a picture this crate decodes, or is damaged.
    Decode(DecodeError),
    /// The picture could not be prepared for the model.
    Image(ImageError),
    /// The model failed.
    Model(ModelError),
    /// A bug in this crate: the code for this picture panicked. The message
    /// is the panic's.
    Panic(String),
}

impl fmt::Display for ChainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ChainError::Read(e) => write!(f, "the file cannot be read: {e}"),
            ChainError::Decode(e) => e.fmt(f),
            ChainError::Image(e) => e.fmt(f),
            ChainError::Model(e) => write!(f, "the model failed: {e}"),
            ChainError::Panic(message) => {
                write!(f, "libpixlstash failed on this picture: {message}")
            }
        }
    }
}

impl std::error::Error for ChainError {}

impl From<io::Error> for ChainError {
    fn from(e: io::Error) -> Self {
        ChainError::Read(e)
    }
}

impl From<DecodeError> for ChainError {
    fn from(e: DecodeError) -> Self {
        ChainError::Decode(e)
    }
}

impl From<ImageError> for ChainError {
    fn from(e: ImageError) -> Self {
        ChainError::Image(e)
    }
}

impl From<ModelError> for ChainError {
    fn from(e: ModelError) -> Self {
        ChainError::Model(e)
    }
}

impl From<Panicked> for ChainError {
    fn from(p: Panicked) -> Self {
        ChainError::Panic(p.0)
    }
}

/// The CLIP visual model, ViT-B-32 as Immich exports it: one picture of
/// 3 x 224 x 224 in, a 512-value embedding out.
#[derive(Debug)]
pub struct ClipImage {
    model: Model,
}

impl ClipImage {
    /// Values in one embedding.
    pub const DIMENSIONS: usize = 512;

    const INPUT: [usize; 4] = [1, 3, CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE];

    /// Load the visual model from `path`, to run on `providers` (see
    /// [`Model::open`]). ONNX Runtime must be loaded first
    /// ([`crate::runtime::load`]).
    ///
    /// # Errors
    ///
    /// The model does not load, or its input is not one 3 x 224 x 224
    /// picture.
    pub fn open(
        path: &Path,
        threads: Option<usize>,
        providers: &[Provider],
    ) -> Result<ClipImage, ModelError> {
        let model = Model::open(path, threads, providers)?;
        let fits = model.input_shape().len() == 4
            && model
                .input_shape()
                .iter()
                .zip(Self::INPUT)
                .all(|(&have, want)| have == -1 || have == want as i64);
        if !fits {
            return Err(ModelError::new(format!(
                "{}: the input is {:?}, not a 1 x 3 x 224 x 224 picture",
                path.display(),
                model.input_shape()
            )));
        }
        Ok(ClipImage { model })
    }

    /// The model, to ask which providers it runs on.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// The unit-length embedding of an RGB picture.
    ///
    /// # Errors
    ///
    /// The picture cannot be prepared, or the model fails or gives a
    /// different number of values.
    pub fn embed<'a>(&self, picture: impl Into<ImageView<'a>>) -> Result<Vec<f32>, ChainError> {
        let input = preprocess::clip_preprocess(picture, false)?;
        let output = self.run(&[input], 1)?.pop().unwrap_or_default();
        Self::finish(output)
    }

    fn run(&self, inputs: &[Vec<f32>], batch: usize) -> Result<Vec<Vec<f32>>, ModelError> {
        self.model.run_batch(&Self::INPUT[1..], inputs, batch)
    }

    fn finish(output: Vec<f32>) -> Result<Vec<f32>, ChainError> {
        if output.len() != Self::DIMENSIONS {
            return Err(ChainError::Model(ModelError::new(format!(
                "the model gave {} values, not {}",
                output.len(),
                Self::DIMENSIONS
            ))));
        }
        finite(&output)?;
        Ok(unit(output))
    }

    /// The embedding of the picture in the file at `path`, read as the
    /// image-embedding task reads it: as stored, or turned upright when
    /// `upright` is set.
    ///
    /// # Errors
    ///
    /// See [`ChainError`].
    pub fn embed_file(&self, path: &Path, upright: bool) -> Result<Vec<f32>, ChainError> {
        let input = Self::prepare_file(path, upright)?;
        Self::finish(self.run(&[input], 1)?.pop().unwrap_or_default())
    }

    fn prepare_file(path: &Path, upright: bool) -> Result<Vec<f32>, ChainError> {
        let bytes = decode::read_file(path)?;
        let decoded = decode::decode(&bytes)?;
        drop(bytes);
        let picture = if upright {
            decoded.upright()?
        } else {
            decoded.image
        };
        Ok(preprocess::clip_preprocess(&picture, false)?)
    }

    /// [`ClipImage::embed_file`] for each of `paths`, in the order given:
    /// `workers` pictures prepared at a time, and up to `batch` per model run
    /// (fewer when the model's export takes fewer).
    pub fn embed_files(
        &self,
        paths: &[PathBuf],
        workers: usize,
        batch: usize,
        upright: bool,
    ) -> Vec<Result<Vec<f32>, ChainError>> {
        let batch = batch_size(&self.model, batch);
        batched(
            paths.len(),
            workers,
            batch,
            |i| Self::prepare_file(&paths[i], upright),
            // A short batch is padded to `batch` on some providers; never
            // beyond the pictures there are.
            |inputs| self.run(inputs, batch.min(paths.len())),
            Self::finish,
        )
    }
}

/// A WD14 tagger (`SmilingWolf/wd-*-tagger-v3`): one BGR picture of
/// `size` x `size` in, as rows of pixels with values 0 to 255, and one
/// probability per tag in its `selected_tags.csv` out.
#[derive(Debug)]
pub struct Wd14 {
    model: Model,
    size: usize,
    /// The output index and name of each general tag, in the file's order.
    general: Vec<(usize, String)>,
}

impl Wd14 {
    /// The tag file's category for general tags. The others are ratings (9)
    /// and characters (4), which `WD14Service` does not store.
    const GENERAL: &'static str = "0";

    /// Load the model from `model`, to run on `providers` (see
    /// [`Model::open`]), and its tag list from `tags`. ONNX Runtime must be
    /// loaded first ([`crate::runtime::load`]).
    ///
    /// # Errors
    ///
    /// The model does not load or does not take one square BGR picture; the
    /// tag file cannot be read, or its header is not `tag_id,name,category`.
    pub fn open(
        model: &Path,
        tags: &Path,
        threads: Option<usize>,
        providers: &[Provider],
    ) -> Result<Wd14, ModelError> {
        let text =
            read_tag_file(tags).map_err(|e| ModelError::new(format!("{}: {e}", tags.display())))?;
        let general =
            general_tags(&text).map_err(|e| ModelError::new(format!("{}: {e}", tags.display())))?;
        let model_path = model;
        let model = Model::open(model_path, threads, providers)?;
        let size = match model.input_shape() {
            [batch, height, width, 3] if (*batch == -1 || *batch == 1) && height == width => {
                usize::try_from(*height).ok().filter(|&s| s > 0)
            }
            _ => None,
        };
        let Some(size) = size else {
            return Err(ModelError::new(format!(
                "{}: the input is {:?}, not 1 x size x size x 3 BGR pictures",
                model_path.display(),
                model.input_shape()
            )));
        };
        Ok(Wd14 {
            model,
            size,
            general,
        })
    }

    /// The model, to ask which providers it runs on.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// The general tags' names as the tag file gives them, in the order of
    /// [`Wd14::probabilities`].
    pub fn general_tags(&self) -> impl ExactSizeIterator<Item = &str> {
        self.general.iter().map(|(_, name)| name.as_str())
    }

    /// The probability of each general tag for an RGB picture.
    ///
    /// # Errors
    ///
    /// The picture cannot be prepared, or the model fails or gives fewer
    /// values than the tag file has rows.
    pub fn probabilities<'a>(
        &self,
        picture: impl Into<ImageView<'a>>,
    ) -> Result<Vec<f32>, ChainError> {
        let input = preprocess::wd14_preprocess(picture, self.size)?;
        self.finish(self.run(&[input], 1)?.pop().unwrap_or_default())
    }

    fn run(&self, inputs: &[Vec<f32>], batch: usize) -> Result<Vec<Vec<f32>>, ModelError> {
        self.model
            .run_batch(&[self.size, self.size, 3], inputs, batch)
    }

    fn finish(&self, output: Vec<f32>) -> Result<Vec<f32>, ChainError> {
        let needed = self.general.last().map_or(0, |&(at, _)| at + 1);
        if output.len() < needed {
            return Err(ChainError::Model(ModelError::new(format!(
                "the model gave {} values; the tag file needs {needed}",
                output.len()
            ))));
        }
        let probabilities: Vec<f32> = self.general.iter().map(|&(at, _)| output[at]).collect();
        finite(&probabilities)?;
        Ok(probabilities)
    }

    /// [`Wd14::probabilities`] for the file at `path`, decoded and turned
    /// upright as the tagging task reads it.
    ///
    /// # Errors
    ///
    /// See [`ChainError`].
    pub fn probabilities_file(&self, path: &Path) -> Result<Vec<f32>, ChainError> {
        let input = self.prepare_file(path)?;
        self.finish(self.run(&[input], 1)?.pop().unwrap_or_default())
    }

    fn prepare_file(&self, path: &Path) -> Result<Vec<f32>, ChainError> {
        let bytes = decode::read_file(path)?;
        let decoded = decode::decode(&bytes)?;
        drop(bytes);
        Ok(preprocess::wd14_preprocess(&decoded.upright()?, self.size)?)
    }

    /// [`Wd14::probabilities_file`] for each of `paths`, in the order given:
    /// `workers` pictures prepared at a time, and up to `batch` per model
    /// run.
    pub fn probabilities_files(
        &self,
        paths: &[PathBuf],
        workers: usize,
        batch: usize,
    ) -> Vec<Result<Vec<f32>, ChainError>> {
        let batch = batch_size(&self.model, batch);
        batched(
            paths.len(),
            workers,
            batch,
            |i| self.prepare_file(&paths[i]),
            // A short batch is padded to `batch` on some providers; never
            // beyond the pictures there are.
            |inputs| self.run(inputs, batch.min(paths.len())),
            |output| self.finish(output),
        )
    }

    /// The tags `WD14Service` stores for `probabilities`: each general tag
    /// at or above `threshold` and not in `exclude` (by its name in the tag
    /// file), most probable first, named as `sanitise_tag` names it.
    ///
    /// The threshold is compared in `f32`, as numpy compares a `float32`
    /// with a Python float. Equal probabilities keep the file's order, as
    /// Python's stable sort keeps it.
    pub fn tags(
        &self,
        probabilities: &[f32],
        threshold: f64,
        exclude: &HashSet<String>,
    ) -> Vec<String> {
        let threshold = threshold as f32;
        let mut picked: Vec<(&str, f32)> = self
            .general
            .iter()
            .zip(probabilities)
            .filter(|&((_, name), &p)| p >= threshold && !exclude.contains(name))
            .map(|((_, name), &p)| (name.as_str(), p))
            .collect();
        picked.sort_by(|a, b| b.1.total_cmp(&a.1));
        picked
            .into_iter()
            .map(|(name, _)| sanitise_tag(name))
            .filter(|tag| !tag.is_empty())
            .collect()
    }
}

/// `batch`, at least 1 and no more than the model's export takes.
fn batch_size(model: &Model, batch: usize) -> usize {
    batch.clamp(1, model.max_batch().unwrap_or(usize::MAX))
}

/// For each of `n` pictures, in order: `prepare(i)` on `workers` threads,
/// one picture per thread, then `run` on up to `batch` prepared pictures at
/// once, then `finish` on each picture's output. Each step prepares enough
/// whole batches to keep every worker busy, and the next step is prepared
/// while `run` works through the last one. A picture that fails to prepare
/// is left out of its batch; a failed run fails each picture in it.
fn batched<T: Send>(
    n: usize,
    workers: usize,
    batch: usize,
    prepare: impl Fn(usize) -> Result<Vec<f32>, ChainError> + Sync,
    run: impl Fn(&[Vec<f32>]) -> Result<Vec<Vec<f32>>, ModelError> + Sync,
    finish: impl Fn(Vec<f32>) -> Result<T, ChainError> + Sync,
) -> Vec<Result<T, ChainError>> {
    let batch = batch.max(1);
    let run_one = |mut prepared: Vec<Result<Vec<f32>, ChainError>>| {
        let inputs: Vec<Vec<f32>> = prepared
            .iter_mut()
            .filter_map(|p| p.as_mut().ok().map(std::mem::take))
            .collect();
        let outputs: Vec<Result<Vec<f32>, ChainError>> = if inputs.is_empty() {
            Vec::new()
        } else {
            match guarded(|| Ok(run(&inputs)?)) {
                Ok(outputs) if outputs.len() == inputs.len() => {
                    outputs.into_iter().map(Ok).collect()
                }
                Ok(outputs) => {
                    let message = format!(
                        "the model gave {} outputs for {} pictures",
                        outputs.len(),
                        inputs.len()
                    );
                    (0..inputs.len())
                        .map(|_| Err(ChainError::Model(ModelError::new(message.clone()))))
                        .collect()
                }
                Err(e) => (0..inputs.len()).map(|_| Err(clone_error(&e))).collect(),
            }
        };
        let mut outputs = outputs.into_iter();
        prepared
            .into_iter()
            .map(|p| {
                p?;
                let output = outputs.next().ok_or_else(|| {
                    ChainError::Panic("a prepared picture had no output".into())
                })??;
                guarded(|| finish(output))
            })
            .collect::<Vec<_>>()
    };
    let run_one = &run_one;
    let mut results = Vec::with_capacity(n);
    std::thread::scope(|scope| {
        let mut running = None;
        // A batch of one, as the CLIP export takes, must still prepare
        // `workers` pictures at a time.
        let step = workers.max(1).div_ceil(batch) * batch;
        for start in (0..n).step_by(step) {
            let count = step.min(n - start);
            let prepared = parallel_map(count, workers, |i| guarded(|| prepare(start + i)));
            if let Some(done) = running.take() {
                results.extend(join(done));
            }
            running = Some(scope.spawn(move || {
                let mut prepared = prepared.into_iter();
                let mut done = Vec::with_capacity(count);
                loop {
                    let one: Vec<_> = prepared.by_ref().take(batch).collect();
                    if one.is_empty() {
                        break done;
                    }
                    done.extend(run_one(one));
                }
            }));
        }
        if let Some(done) = running {
            results.extend(join(done));
        }
    });
    results
}

fn join<T>(handle: std::thread::ScopedJoinHandle<'_, T>) -> T {
    handle
        .join()
        .unwrap_or_else(|payload| std::panic::resume_unwind(payload))
}

/// A copy of a batch's error for each picture in the batch.
fn clone_error(e: &ChainError) -> ChainError {
    match e {
        ChainError::Model(m) => ChainError::Model(m.clone()),
        ChainError::Panic(m) => ChainError::Panic(m.clone()),
        other => ChainError::Model(ModelError::new(other.to_string())),
    }
}

/// An error when the model gave a value that is not finite, so that a NaN
/// row always means a picture that failed with an error to say why.
fn finite(values: &[f32]) -> Result<(), ChainError> {
    match values.iter().position(|v| !v.is_finite()) {
        Some(at) => Err(ChainError::Model(ModelError::new(format!(
            "the model gave {} at value {at}",
            values[at]
        )))),
        None => Ok(()),
    }
}

/// The largest tag file [`Wd14::open`] reads: 16 MiB. WD14's own is about
/// 300 KB; parsed, a file takes many times its size in memory.
const MAX_TAG_FILE_BYTES: u64 = 16 << 20;

fn read_tag_file(path: &Path) -> io::Result<String> {
    use std::io::Read;
    let mut text = String::new();
    std::fs::File::open(path)?
        .take(MAX_TAG_FILE_BYTES + 1)
        .read_to_string(&mut text)?;
    if text.len() as u64 > MAX_TAG_FILE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::FileTooLarge,
            format!("the tag file is larger than {MAX_TAG_FILE_BYTES} bytes"),
        ));
    }
    Ok(text)
}

/// The output index and name of every general tag in a `selected_tags.csv`,
/// read as Python's `csv.reader` reads it.
fn general_tags(text: &str) -> Result<Vec<(usize, String)>, String> {
    let rows = parse_csv(text);
    let Some((header, rows)) = rows.split_first() else {
        return Err("the tag file is empty".into());
    };
    if header.len() < 3 || header[..3] != ["tag_id", "name", "category"] {
        return Err(format!("unexpected tag file header {header:?}"));
    }
    let mut general = Vec::new();
    for (at, row) in rows.iter().enumerate() {
        if row.len() < 3 {
            return Err(format!(
                "row {} has {} fields, not 3 or more",
                at + 2,
                row.len()
            ));
        }
        if row[2] == Wd14::GENERAL {
            general.push((at, row[1].clone()));
        }
    }
    Ok(general)
}

/// Rows of comma-separated fields, as Python's `csv.reader` gives them with
/// its default dialect: a field in double quotes may hold commas, line
/// breaks and doubled quotes; a quote inside an unquoted field is kept as it
/// is; a blank line is a row with no fields.
fn parse_csv(text: &str) -> Vec<Vec<String>> {
    let mut rows = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut quoted = false;
    let mut field_start = true;
    let mut line_started = false;
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if quoted {
            if c != '"' {
                field.push(c);
            } else if chars.peek() == Some(&'"') {
                chars.next();
                field.push('"');
            } else {
                quoted = false;
            }
            continue;
        }
        match c {
            '\r' | '\n' => {
                if c == '\r' && chars.peek() == Some(&'\n') {
                    chars.next();
                }
                if line_started {
                    row.push(std::mem::take(&mut field));
                }
                rows.push(std::mem::take(&mut row));
                field_start = true;
                line_started = false;
                continue;
            }
            '"' if field_start => quoted = true,
            ',' => row.push(std::mem::take(&mut field)),
            _ => field.push(c),
        }
        field_start = c == ',';
        line_started = true;
    }
    if line_started {
        row.push(field);
        rows.push(row);
    }
    rows
}

/// `caption_utils.sanitise_tag`: `tag.replace("_", " ").strip().lower()`.
/// Python's `strip` also takes the separators U+001C to U+001F, which Rust's
/// `trim` keeps.
fn sanitise_tag(tag: &str) -> String {
    tag.replace('_', " ")
        .trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
        .to_lowercase()
}

/// `vector` scaled to unit length, as `clip_service._unit` scales it. The
/// length is summed in `f64`; the result is within a few `f32` steps of
/// numpy's, far inside the 1e-5 the reference vectors allow.
fn unit(vector: Vec<f32>) -> Vec<f32> {
    let norm = vector
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum::<f64>()
        .sqrt()
        .max(1e-12);
    vector
        .into_iter()
        .map(|v| (f64::from(v) / norm) as f32)
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    #[test]
    fn a_panic_on_one_picture_fails_that_picture_only() {
        let results = parallel_map(3, 2, |i| {
            guarded(|| {
                assert_ne!(i, 1, "picture {i} met a bug");
                Ok(i)
            })
        });
        assert!(matches!(results[0], Ok(0)));
        assert!(
            matches!(&results[1], Err(ChainError::Panic(m)) if m.contains("picture 1 met a bug"))
        );
        assert!(matches!(results[2], Ok(2)));
    }

    #[test]
    fn batches_keep_order_skip_failed_pictures_and_fail_together() {
        let sizes = Mutex::new(Vec::new());
        let results = batched(
            7,
            3,
            3,
            |i| match i {
                1 => Err(ChainError::Image(ImageError::Channels(7))),
                _ => Ok(vec![i as f32]),
            },
            |inputs| {
                sizes.lock().unwrap().push(inputs.len());
                if inputs.iter().any(|v| v[0] == 4.0) {
                    return Err(ModelError::new("batch with picture 4"));
                }
                Ok(inputs.iter().map(|v| vec![v[0] * 10.0]).collect())
            },
            |output| Ok(output[0]),
        );
        // Pictures 0-2 run as one batch less the failed picture 1; 3-5 fail
        // together; 6 runs alone.
        assert_eq!(*sizes.lock().unwrap(), vec![2, 3, 1]);
        assert!(matches!(results[0], Ok(v) if v == 0.0));
        assert!(matches!(&results[1], Err(ChainError::Image(_))));
        assert!(matches!(results[2], Ok(v) if v == 20.0));
        for r in &results[3..6] {
            assert!(matches!(r, Err(ChainError::Model(m)) if m.to_string().contains("picture 4")));
        }
        assert!(matches!(results[6], Ok(v) if v == 60.0));
    }

    #[test]
    fn a_batch_of_one_still_prepares_workers_pictures_at_a_time() {
        let (active, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let sizes = Mutex::new(Vec::new());
        let results = batched(
            8,
            4,
            1,
            |i| {
                most.fetch_max(active.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                std::thread::sleep(std::time::Duration::from_millis(30));
                active.fetch_sub(1, Ordering::SeqCst);
                Ok(vec![i as f32])
            },
            |inputs| {
                sizes.lock().unwrap().push(inputs.len());
                Ok(inputs.to_vec())
            },
            |output| Ok(output[0]),
        );
        assert!(
            most.load(Ordering::SeqCst) > 1,
            "pictures were prepared one at a time"
        );
        assert_eq!(*sizes.lock().unwrap(), vec![1; 8]);
        assert!(
            results
                .iter()
                .enumerate()
                .all(|(i, r)| matches!(r, Ok(v) if *v == i as f32))
        );
    }

    #[test]
    fn a_model_giving_too_few_outputs_fails_its_batch_without_a_panic() {
        let results = batched(
            2,
            1,
            2,
            |i| Ok(vec![i as f32]),
            |_| Ok(vec![vec![0.0]]),
            |output| Ok(output[0]),
        );
        assert!(results.iter().all(
            |r| matches!(r, Err(ChainError::Model(m)) if m.to_string().contains("1 outputs for 2"))
        ));
    }

    #[test]
    fn csv_reads_as_pythons_csv_reader() {
        let rows = parse_csv("a,b\r\n\n\"x,\"\"y\"\"\",z\"q\n,\n\"\"\nlast");
        let want: Vec<Vec<&str>> = vec![
            vec!["a", "b"],
            vec![],
            vec!["x,\"y\"", "z\"q"],
            vec!["", ""],
            vec![""],
            vec!["last"],
        ];
        assert_eq!(rows, want);
    }

    #[test]
    fn general_tags_keep_their_output_index() {
        let text = "tag_id,name,category,count\n1,general,9,5\n2,1girl,0,4\n3,someone,4,1\n4,\"don't_say_\"\"lazy\"\"\",0,1\n";
        let tags = general_tags(text).unwrap();
        assert_eq!(
            tags,
            vec![
                (1, "1girl".to_string()),
                (3, "don't_say_\"lazy\"".to_string())
            ]
        );
        assert!(general_tags("id,name,category\n").is_err());
        assert!(general_tags("tag_id,name,category\n1,a\n").is_err());
    }

    #[test]
    fn sanitise_tag_is_pythons() {
        assert_eq!(sanitise_tag("Open_Mouth"), "open mouth");
        assert_eq!(sanitise_tag("_x_"), "x");
        assert_eq!(sanitise_tag("\u{1c}^_^\u{1f}"), "^ ^");
        assert_eq!(sanitise_tag("_"), "");
    }

    #[test]
    fn unit_gives_length_one_and_keeps_a_zero_vector_finite() {
        let v = unit(vec![3.0, 4.0]);
        assert!((v[0] - 0.6).abs() < 1e-7 && (v[1] - 0.8).abs() < 1e-7);
        assert_eq!(unit(vec![0.0, 0.0]), vec![0.0, 0.0]);
    }
}
