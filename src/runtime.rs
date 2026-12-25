//! ONNX Runtime, loaded from its shared library at run time.
//!
//! The library is not linked in: a CPU build, a CUDA build and the Python
//! wheel's copy are all the same C API, and which one a machine has is only
//! known when PixlStash starts. `ort` loads it with `dlopen` (`LoadLibrary`
//! on Windows).
//!
//! ONNX Runtime allows one environment per process, and `ort` loads the
//! library once. So [`load`] keeps both for the life of the process, and
//! refuses a second, different library rather than quietly keeping the
//! first.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;

/// Why a model could not be loaded or run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelError(String);

impl ModelError {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        ModelError(message.into())
    }
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ModelError {}

impl<R> From<ort::Error<R>> for ModelError {
    fn from(error: ort::Error<R>) -> Self {
        ModelError(error.to_string())
    }
}

/// The ONNX Runtime API level the crate asks for: that of 1.24, the oldest
/// version the backend allows. A newer library serves an older level.
pub const MIN_ONNXRUNTIME: &str = "1.24";

static RUNTIME: OnceLock<Environment> = OnceLock::new();
/// The library ONNX Runtime was loaded from. `ort` keeps it even when making
/// the environment then fails, so a later load from another path would
/// silently use this one; it is refused instead.
static LOADING: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Load ONNX Runtime from `library`, an absolute path to its shared library
/// (`libonnxruntime.so.1.x`, `libonnxruntime.1.x.dylib` or
/// `onnxruntime.dll`). Loading the same library again does nothing.
///
/// # Errors
///
/// A relative path, a library that does not load or is older than
/// [`MIN_ONNXRUNTIME`], or a different library than the one already loaded.
pub fn load(library: &Path) -> Result<(), ModelError> {
    if !library.is_absolute() {
        // `ort` would look for a relative path beside the executable, which
        // for Python is the interpreter's directory.
        return Err(ModelError::new(format!(
            "give ONNX Runtime's library as an absolute path, not {}",
            library.display()
        )));
    }
    let mut loaded = LOADING.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(first) = loaded.as_deref() {
        if first != library {
            return Err(ModelError::new(format!(
                "ONNX Runtime is already loaded from {}; a process can load it once",
                first.display()
            )));
        }
        if RUNTIME.get().is_some() {
            return Ok(());
        }
    }
    let builder = ort::init_from(library).map_err(|e| ModelError::new(e.to_string()))?;
    // The library is loaded from here on, whether or not the environment
    // can be made.
    *loaded = Some(library.to_path_buf());
    let environment = builder.with_name("libpixlstash").build()?;
    // Cannot fail: `LOADING` is held and the cell was empty.
    let _ = RUNTIME.set(environment);
    Ok(())
}

fn environment() -> Result<&'static Environment, ModelError> {
    RUNTIME
        .get()
        .ok_or_else(|| ModelError::new("ONNX Runtime is not loaded; call load first"))
}

/// An ONNX model with one `float32` input and one `float32` output, run on
/// the CPU.
///
/// One run at a time: `ort` needs the session exclusively, and ONNX Runtime
/// spreads each run over its own threads. Callers prepare inputs on other
/// threads while a run is under way.
pub struct Model {
    session: Mutex<Session>,
    input: String,
    input_shape: Vec<i64>,
}

impl fmt::Debug for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Model(input {} {:?})", self.input, self.input_shape)
    }
}

impl Model {
    /// Load the model at `path`. `threads` is ONNX Runtime's thread count for
    /// one run; `None` leaves it to ONNX Runtime, which uses every core.
    ///
    /// # Errors
    ///
    /// ONNX Runtime not loaded, a file that is not a model, or a model whose
    /// first input is not a `float32` tensor.
    pub fn open(path: &Path, threads: Option<usize>) -> Result<Model, ModelError> {
        // `ort` asks ONNX Runtime to pick the most efficient device, which
        // on a Mac can be CoreML, set up with none of its options, rather
        // than the CPU this type promises. ONNX Runtime's own CPU provider is
        // named, so no plugin provider for the CPU is picked either.
        // ONNX Runtime's threads spin between runs by default. Here they
        // would spin while other threads decode the next pictures, and slow
        // them down.
        let environment = environment()?;
        // With no device given, ort's own policy would pick one again.
        let cpu = environment
            .devices()
            .find(|device| device.ep().is_ok_and(|ep| ep == "CPUExecutionProvider"))
            .ok_or_else(|| ModelError::new("ONNX Runtime lists no CPU device"))?;
        let mut builder = Session::builder(environment)?
            .with_devices([cpu], None)?
            .with_intra_op_spinning(false)?;
        if let Some(threads) = threads {
            builder = builder.with_intra_threads(threads)?;
        }
        let session = builder.commit_from_file(path)?;
        let first = session
            .inputs()
            .first()
            .ok_or_else(|| ModelError::new(format!("{} has no inputs", path.display())))?;
        let input = first.name().to_string();
        let input_shape = match first.dtype() {
            ort::value::ValueType::Tensor {
                ty: ort::value::TensorElementType::Float32,
                shape,
                ..
            } => shape.iter().copied().collect(),
            other => {
                return Err(ModelError::new(format!(
                    "{}: the input {input} is {other:?}, not a float32 tensor",
                    path.display()
                )));
            }
        };
        Ok(Model {
            session: Mutex::new(session),
            input,
            input_shape,
        })
    }

    /// The shape of the model's input; -1 for a dimension it leaves open.
    pub fn input_shape(&self) -> &[i64] {
        &self.input_shape
    }

    /// The most inputs one run takes: the input's first dimension when the
    /// export fixes it (CLIP's takes 1), or `None` when it is left open.
    pub fn max_batch(&self) -> Option<usize> {
        match self.input_shape.first() {
            Some(&n) if n > 0 => usize::try_from(n).ok(),
            _ => None,
        }
    }

    /// Run the model once on all of `inputs`, each of `shape`, stacked along
    /// a new first dimension, and give each input's share of the first
    /// output.
    ///
    /// # Errors
    ///
    /// An input that does not match `shape`, an output that does not split
    /// evenly, or a failed run.
    pub fn run_batch(
        &self,
        shape: &[usize],
        inputs: &[Vec<f32>],
    ) -> Result<Vec<Vec<f32>>, ModelError> {
        let n = inputs.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let size: usize = shape.iter().product();
        if let Some(bad) = inputs.iter().position(|input| input.len() != size) {
            return Err(ModelError::new(format!(
                "input {bad} has {} values, not {size} for {shape:?}",
                inputs[bad].len()
            )));
        }
        let mut stacked = Vec::new();
        stacked
            .try_reserve_exact(n * size)
            .map_err(|e| ModelError::new(format!("a batch of {n} inputs of {size} values: {e}")))?;
        for input in inputs {
            stacked.extend_from_slice(input);
        }
        let mut batch_shape = vec![n];
        batch_shape.extend_from_slice(shape);
        split_outputs(&self.run(&batch_shape, stacked)?, n)
    }

    /// Run the model on one input of `shape`, and give its first output.
    ///
    /// # Errors
    ///
    /// A shape that does not match `values`, or a failed run.
    pub fn run(&self, shape: &[usize], values: Vec<f32>) -> Result<Vec<f32>, ModelError> {
        let tensor = Tensor::from_array((shape.to_vec(), values))?;
        let mut session = self.session.lock().unwrap_or_else(|e| e.into_inner());
        let outputs = session.run(ort::inputs![self.input.as_str() => tensor])?;
        let (_, data) = outputs[0].try_extract_tensor::<f32>()?;
        Ok(data.to_vec())
    }
}

/// A batch's output, `n` equal shares of at least one value each.
fn split_outputs(output: &[f32], n: usize) -> Result<Vec<Vec<f32>>, ModelError> {
    if output.is_empty() || !output.len().is_multiple_of(n) {
        return Err(ModelError::new(format!(
            "the model gave {} values for {n} inputs",
            output.len()
        )));
    }
    Ok(output
        .chunks_exact(output.len() / n)
        .map(<[f32]>::to_vec)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outputs_split_evenly_or_fail_without_a_panic() {
        assert_eq!(
            split_outputs(&[1.0, 2.0, 3.0, 4.0], 2).unwrap(),
            vec![vec![1.0, 2.0], vec![3.0, 4.0]]
        );
        assert!(split_outputs(&[1.0, 2.0, 3.0], 2).is_err());
        assert!(split_outputs(&[], 2).is_err());
    }
}
