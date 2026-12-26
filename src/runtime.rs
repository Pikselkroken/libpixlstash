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
//!
//! Models run on the CPU unless the caller names other execution providers
//! ([`Provider`]), as PixlStash names them for its own Python sessions.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use ort::environment::Environment;
use ort::ep::{self, ArbitrarilyConfigurableExecutionProvider, ExecutionProviderDispatch};
use ort::session::Session;
use ort::session::builder::SessionBuilder;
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

const CPU: &str = "CPUExecutionProvider";
const COREML: &str = "CoreMLExecutionProvider";

/// One ONNX Runtime execution provider for [`Model::open`] to try: its name
/// as ONNX Runtime gives it (`"CUDAExecutionProvider"`) and its options as
/// text, as one entry of a `providers` list in ONNX Runtime's Python API.
///
/// The names taken are those PixlStash picks from: CoreML, CUDA, OpenVINO,
/// ROCm, MIGraphX and the CPU. CoreML gets `ModelFormat` `MLProgram` and
/// `MLComputeUnits` `CPUAndGPU` unless the options say otherwise: with its
/// own default format the WD14 tagger fails, or gives other answers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Provider {
    pub name: String,
    pub options: Vec<(String, String)>,
}

impl Provider {
    /// The provider called `name`, with `options`.
    pub fn new(name: impl Into<String>, options: Vec<(String, String)>) -> Provider {
        Provider {
            name: name.into(),
            options,
        }
    }
}

/// `provider` set up for `ort`: its name, and `None` for the CPU, which
/// ONNX Runtime always adds last by itself.
fn dispatch(
    provider: &Provider,
) -> Result<(&'static str, Option<ExecutionProviderDispatch>), ModelError> {
    fn configured<E>(
        name: &'static str,
        ep: E,
        options: &[(String, String)],
    ) -> (&'static str, Option<ExecutionProviderDispatch>)
    where
        E: ArbitrarilyConfigurableExecutionProvider + Into<ExecutionProviderDispatch>,
    {
        let ep = options
            .iter()
            .fold(ep, |ep, (key, value)| ep.with_arbitrary_config(key, value));
        (name, Some(ep.into()))
    }
    let options = provider.options.as_slice();
    let no_options = |name: &'static str| {
        if options.is_empty() {
            Ok(name)
        } else {
            Err(ModelError::new(format!("{name} takes no options here")))
        }
    };
    Ok(match provider.name.as_str() {
        CPU => (no_options(CPU)?, None),
        COREML => configured(
            COREML,
            ep::CoreML::default()
                .with_arbitrary_config("ModelFormat", "MLProgram")
                .with_arbitrary_config("MLComputeUnits", "CPUAndGPU"),
            options,
        ),
        "CUDAExecutionProvider" => {
            configured("CUDAExecutionProvider", ep::CUDA::default(), options)
        }
        "OpenVINOExecutionProvider" => configured(
            "OpenVINOExecutionProvider",
            ep::OpenVINO::default(),
            options,
        ),
        "ROCMExecutionProvider" => {
            configured("ROCMExecutionProvider", ep::ROCm::default(), options)
        }
        // `ort` sets MIGraphX up through a fixed struct, not named options.
        "MIGraphXExecutionProvider" => (
            no_options("MIGraphXExecutionProvider")?,
            Some(ep::MIGraphX::default().into()),
        ),
        other => {
            return Err(ModelError::new(format!(
                "unknown execution provider {other:?}"
            )));
        }
    })
}

/// An ONNX model with one `float32` input and one `float32` output, run on
/// the execution providers the caller names, or on the CPU.
///
/// One run at a time: `ort` needs the session exclusively, and ONNX Runtime
/// spreads each run over its own threads. Callers prepare inputs on other
/// threads while a run is under way.
pub struct Model {
    session: Mutex<Session>,
    input: String,
    input_shape: Vec<i64>,
    providers: Vec<&'static str>,
    warnings: Vec<String>,
}

impl fmt::Debug for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Model(input {} {:?} on {:?})",
            self.input, self.input_shape, self.providers
        )
    }
}

impl Model {
    /// Load the model at `path`. `threads` is ONNX Runtime's thread count for
    /// one run; `None` leaves it to ONNX Runtime, which uses every core.
    /// `providers` are tried in order, and the CPU takes what they do not;
    /// none means the CPU alone.
    ///
    /// A provider this ONNX Runtime cannot set up is left out, and so is
    /// CoreML when it refuses the model: the model then runs on the CPU.
    /// [`Model::warnings`] says why.
    ///
    /// # Errors
    ///
    /// ONNX Runtime not loaded, a provider name this crate does not know, a
    /// file that is not a model, or a model whose first input is not a
    /// `float32` tensor.
    pub fn open(
        path: &Path,
        threads: Option<usize>,
        providers: &[Provider],
    ) -> Result<Model, ModelError> {
        let environment = environment()?;
        let providers = providers
            .iter()
            .map(dispatch)
            .collect::<Result<Vec<_>, _>>()?;
        let mut warnings = Vec::new();
        let mut active = Vec::new();
        let session = match Self::session(
            environment,
            path,
            threads,
            &providers,
            &mut active,
            &mut warnings,
        ) {
            // PixlStash's rule for the tagger: a graph CoreML cannot compile
            // runs on the CPU rather than not at all. Only when CoreML was
            // set up: any other failure is the caller's to see.
            Err(e) if active.contains(&COREML) => {
                let coreml = format!("{COREML} could not load {}: {e}", path.display());
                active.clear();
                let session =
                    Self::session(environment, path, threads, &[], &mut active, &mut warnings)
                        .map_err(|cpu| ModelError::new(format!("{coreml}; nor the CPU: {cpu}")))?;
                warnings.push(format!("{coreml}; it runs on the CPU"));
                session
            }
            opened => opened?,
        };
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
            providers: active,
            warnings,
        })
    }

    /// A session for `path` on those of `providers` ONNX Runtime can set up,
    /// whose names go to `active`, the CPU last.
    fn session(
        environment: &Environment,
        path: &Path,
        threads: Option<usize>,
        providers: &[(&'static str, Option<ExecutionProviderDispatch>)],
        active: &mut Vec<&'static str>,
        warnings: &mut Vec<String>,
    ) -> Result<Session, ModelError> {
        // ONNX Runtime's threads spin between runs by default. Here they
        // would spin while other threads decode the next pictures, and slow
        // them down.
        let mut builder: SessionBuilder =
            Session::builder(environment)?.with_intra_op_spinning(false)?;
        if let Some(threads) = threads {
            builder = builder.with_intra_threads(threads)?;
        }
        for (name, ep) in providers {
            let Some(ep) = ep else { continue };
            match ep.register(&mut builder) {
                Ok(()) => active.push(*name),
                // As ONNX Runtime's Python API does with a provider it
                // cannot set up: the session goes on without it.
                Err(e) => warnings.push(format!("{name} is not used: {e}")),
            }
        }
        if active.is_empty() {
            // With no provider given, `ort` asks ONNX Runtime to pick the
            // most efficient device, which on a Mac can be CoreML with none
            // of its options. ONNX Runtime's own CPU provider is named, so
            // no plugin provider for the CPU is picked either.
            let cpu = environment
                .devices()
                .find(|device| device.ep().is_ok_and(|ep| ep == CPU))
                .ok_or_else(|| ModelError::new("ONNX Runtime lists no CPU device"))?;
            builder = builder.with_devices([cpu], None)?;
        } else if active.contains(&COREML) {
            // With it, Core ML parses about 1.2 GB of text for 35-40 s each
            // time the WD14 tagger loads.
            builder = builder.with_disabled_optimizers("MatMulAddFusion")?;
        }
        active.push(CPU);
        Ok(builder.commit_from_file(path)?)
    }

    /// The execution providers the model runs on, in ONNX Runtime's order
    /// of preference, the CPU last.
    pub fn providers(&self) -> &[&'static str] {
        &self.providers
    }

    /// Why a provider asked for in [`Model::open`] is not used.
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    /// Whether a run on a new input shape compiles the model again: CoreML
    /// and MIGraphX do.
    fn compiles_per_shape(&self) -> bool {
        self.providers
            .iter()
            .any(|&name| name == COREML || name == "MIGraphXExecutionProvider")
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
    /// output. On a provider that compiles the model for each input shape,
    /// fewer than `batch` inputs are padded to `batch` with zeros, and the
    /// padding's outputs dropped, so a short last batch costs no compile.
    /// Callers keep `batch` to the inputs there are.
    ///
    /// # Errors
    ///
    /// An input that does not match `shape`, an output that does not split
    /// evenly, or a failed run.
    pub fn run_batch(
        &self,
        shape: &[usize],
        inputs: &[Vec<f32>],
        batch: usize,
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
        let rows = if self.compiles_per_shape() {
            n.max(batch)
        } else {
            n
        };
        let stacked = stack(inputs, size, rows)?;
        let mut batch_shape = vec![rows];
        batch_shape.extend_from_slice(shape);
        let mut outputs = split_outputs(&self.run(&batch_shape, stacked)?, rows)?;
        outputs.truncate(n);
        Ok(outputs)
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

/// `inputs`, each of `size` values, one after another, and zeros after them
/// up to `rows` inputs.
fn stack(inputs: &[Vec<f32>], size: usize, rows: usize) -> Result<Vec<f32>, ModelError> {
    let total = rows
        .checked_mul(size)
        .ok_or_else(|| ModelError::new(format!("a batch of {rows} inputs of {size} values")))?;
    let mut stacked = Vec::new();
    stacked
        .try_reserve_exact(total)
        .map_err(|e| ModelError::new(format!("a batch of {rows} inputs of {size} values: {e}")))?;
    for input in inputs {
        stacked.extend_from_slice(input);
    }
    stacked.resize(total, 0.0);
    Ok(stacked)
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

    #[test]
    fn a_short_batch_is_padded_with_zeros_to_its_rows() {
        let inputs = [vec![1.0, 2.0], vec![3.0, 4.0]];
        assert_eq!(stack(&inputs, 2, 2).unwrap(), [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(
            stack(&inputs, 2, 4).unwrap(),
            [1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0]
        );
        assert!(stack(&inputs, 2, usize::MAX).is_err());
    }

    #[test]
    fn providers_are_named_as_onnx_runtime_names_them() {
        let names = [
            "CoreMLExecutionProvider",
            "CUDAExecutionProvider",
            "OpenVINOExecutionProvider",
            "ROCMExecutionProvider",
            "MIGraphXExecutionProvider",
        ];
        for name in names {
            let (got, ep) = dispatch(&Provider::new(name, Vec::new())).unwrap();
            assert_eq!(got, name);
            assert_eq!(ep.unwrap().name(), name);
        }
        let options = vec![("device_id".to_string(), "1".to_string())];
        assert!(dispatch(&Provider::new("CUDAExecutionProvider", options.clone())).is_ok());
        // The CPU is always added by ONNX Runtime, so nothing is registered.
        assert!(
            dispatch(&Provider::new(CPU, Vec::new()))
                .unwrap()
                .1
                .is_none()
        );
        for refused in [
            Provider::new("CPUExecutionProvider", options.clone()),
            Provider::new("MIGraphXExecutionProvider", options),
            Provider::new("cuda", Vec::new()),
            Provider::new("TensorrtExecutionProvider", Vec::new()),
        ] {
            assert!(dispatch(&refused).is_err(), "{refused:?}");
        }
    }
}
