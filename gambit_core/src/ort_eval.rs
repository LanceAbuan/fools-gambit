//! WP-H H2 - ONNX Runtime inference for the v2 `GambitNet` (the `ort` crate,
//! `load-dynamic` so the extension module has no link-time dependency).
//!
//! Two faces:
//! - [`OrtModel`]: load `models/gambitnet-v2.onnx`, batched forward on
//!   pre-encoded (N, 104, 8, 8) f32 planes -> (policy logits (N, 4672),
//!   W/D/L value logits (N, 3)). Python bridge: `gambit_core.OrtModel`
//!   (`evaluate`, `evaluate_v2`, `used_cuda`). The H1 parity fixture
//!   (`tests/fixtures/onnx_parity_v2.npz`) is the validation gate (<= 1e-5).
//! - [`OrtMctsEvaluator`]: the [`crate::mcts::Evaluator`] the H3 game loop
//!   searches with - v2-encodes each leaf from its ancestry, truncated to the
//!   LAST 7 positions exactly like python `v2_history_from_stack` (python's
//!   repetition planes only see a 7-ply window; `encode_batch_v2_rows`'s
//!   full-stack bridge is a DIFFERENT contract and must not be used here).
//!
//! CUDA EP status is decided at load time: `prefer_cuda=true` tries
//! [`ort::ep::CUDA::register`] and falls back to CPU (loudly) on any error -
//! ONNX Runtime would otherwise silently fall back, which is exactly what the
//! WP-H report must not do.

use std::path::{Path, PathBuf};

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray4};
use ort::environment::Environment;
use ort::ep::cuda::CUDA;
use ort::ep::{ExecutionProvider, CPU};
use ort::session::builder::{GraphOptimizationLevel, SessionBuilder};
use ort::session::Session;
use ort::value::Tensor;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::encoder::{encode_planes_v2, encode_batch_v2_rows, NUM_PLANES_V2, POLICY_MOVES};

/// The `(policy (N, 4672), value (N, 3))` pyarray pair `PyOrtModel::evaluate*`
/// returns (factored for clippy::type_complexity).
type PolicyValueArrays<'py> = (Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<f32>>);
use crate::mcts::Evaluator;
use crate::position::Position;

/// ONNX graph I/O names as exported by `scripts/export_onnx.py` (H1).
pub const INPUT_NAME: &str = "input";
pub const POLICY_NAME: &str = "policy";
pub const VALUE_NAME: &str = "value";

/// python `v2_history_from_stack` max_steps: the repetition-count window is
/// the LAST 7 prior positions, not the full move stack.
const V2_ENCODE_HISTORY_STEPS: usize = 7;

/// Candidate runtime library spellings across Windows / Linux / macOS.
const DYLIB_NAMES: [&str; 3] = [
    "onnxruntime.dll",
    "libonnxruntime.so",
    "libonnxruntime.dylib",
];

/// Numeric version key for a versioned ONNX Runtime dylib filename
/// (`libonnxruntime.so.1.3.0` -> `[1, 3, 0]`), so `.1.22.0` sorts above
/// `.1.3.0` instead of lexicographically below it.
fn versioned_dylib_key(name: &str) -> Vec<u64> {
    let suffix = name
        .strip_prefix("libonnxruntime.so.")
        .or_else(|| name.strip_prefix("libonnxruntime.dylib."));
    match suffix {
        Some(suffix) => suffix
            .split('.')
            .map(|part| part.parse::<u64>().unwrap_or(0))
            .collect(),
        None => Vec::new(),
    }
}

/// Probe one directory for a platform runtime library, including Linux/macOS
/// versioned names such as `libonnxruntime.so.1.22.0` (highest version wins).
fn probe_dylib_dir(dir: &Path) -> Option<PathBuf> {
    if !dir.is_dir() {
        return None;
    }
    let names = DYLIB_NAMES;
    for name in names {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    let entries = std::fs::read_dir(dir).ok()?;
    let mut versioned: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| {
                        n.starts_with("libonnxruntime.so.")
                            || n.starts_with("libonnxruntime.dylib.")
                    })
                    .unwrap_or(false)
        })
        .collect();
    versioned.sort_by(|a, b| {
        let key = |p: &Path| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(versioned_dylib_key)
                .unwrap_or_default()
        };
        key(b.as_path()).cmp(&key(a.as_path())).then_with(|| a.cmp(b))
    });
    versioned.into_iter().next()
}

/// Probe the common Python package layout under a venv/sys.prefix:
/// `<prefix>/Lib/site-packages/onnxruntime/capi` (Windows) or
/// `<prefix>/lib/pythonX.Y/site-packages/onnxruntime/capi` (POSIX).
fn probe_onnxruntime_package(prefix: &Path) -> Option<PathBuf> {
    if let Some(hit) = probe_dylib_dir(
        &prefix
            .join("Lib")
            .join("site-packages")
            .join("onnxruntime")
            .join("capi"),
    ) {
        return Some(hit);
    }
    if let Ok(entries) = std::fs::read_dir(prefix.join("lib")) {
        let mut dirs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.is_dir()
                    && p.file_name()
                        .and_then(|n| n.to_str())
                        .map(|n| n.starts_with("python"))
                        .unwrap_or(false)
            })
            .collect();
        dirs.sort();
        for dir in dirs.into_iter().rev() {
            if let Some(hit) = probe_dylib_dir(
                &dir.join("site-packages")
                    .join("onnxruntime")
                    .join("capi"),
            ) {
                return Some(hit);
            }
        }
    }
    probe_dylib_dir(
        &prefix
            .join("lib")
            .join("site-packages")
            .join("onnxruntime")
            .join("capi"),
    )
}

/// Probe the active Python interpreter's `sys.prefix` / `sys.path` for an
/// `onnxruntime/capi` install. On POSIX a symlinked `.venv/bin/python` makes
/// `current_exe()` resolve to the system interpreter, and `VIRTUAL_ENV` is not
/// set unless the venv was activated; `sys.prefix`/`sys.path` still point at
/// the venv site-packages. Safe to call from Python-facing entry points and
/// from detached Rust code that can reacquire the GIL.
fn probe_python_sys_onnxruntime() -> Option<PathBuf> {
    Python::attach(|py| {
        let sys = py.import("sys").ok()?;
        for attr in ["prefix", "exec_prefix", "base_prefix"] {
            let Ok(value) = sys.getattr(attr) else {
                continue;
            };
            let Ok(prefix) = value.extract::<String>() else {
                continue;
            };
            if prefix.is_empty() {
                continue;
            }
            if let Some(hit) = probe_onnxruntime_package(Path::new(&prefix)) {
                return Some(hit);
            }
        }
        let Ok(path) = sys.getattr("path") else {
            return None;
        };
        let Ok(entries) = path.extract::<Vec<String>>() else {
            return None;
        };
        for entry in entries {
            if entry.is_empty() {
                continue;
            }
            let capi = Path::new(&entry).join("onnxruntime").join("capi");
            if let Some(hit) = probe_dylib_dir(&capi) {
                return Some(hit);
            }
        }
        None
    })
}

/// Locate the ONNX Runtime shared library for `load-dynamic` builds.
///
/// Resolution order: `ORT_DYLIB_PATH` (respected untouched) -> the compiled
/// extension's matching profile first (release wheels probe `target/release`,
/// debug/test builds probe `target/debug`) under `<crate>/../target/<profile>/`
/// and its ort-sys build cache, then the other profile -> adjacent to the
/// current executable / virtualenv `site-packages/onnxruntime/capi` -> the
/// active interpreter's `sys.prefix`/`sys.path` (symlinked venv fallback) ->
/// `None`.
/// `shared_environment` turns `None` into a normal error before any `ort` API
/// call because the default dynamic initializer would panic inside `setup_api` under
/// `load-dynamic` when no dylib was loaded.
pub fn resolve_dylib() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("ORT_DYLIB_PATH") {
        if !p.is_empty() {
            return Some(PathBuf::from(p));
        }
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest.parent()?;
    // Prefer the profile that matches the compiled extension (release wheels
    // probe target/release first; debug/test binaries probe target/debug).
    let profiles: [&str; 2] = if cfg!(debug_assertions) {
        ["debug", "release"]
    } else {
        ["release", "debug"]
    };
    for profile in profiles {
        // The copied-dylib layout (WP-H H2): target/<profile>/<dylib-name>;
        // probe every platform spelling, not only the Windows DLL name.
        if let Some(hit) = probe_dylib_dir(&root.join("target").join(profile)) {
            return Some(hit);
        }
        let build_dir = root.join("target").join(profile).join("build");
        let Ok(entries) = std::fs::read_dir(&build_dir) else {
            continue;
        };
        let mut dirs: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| n.starts_with("ort-sys-"))
                    .unwrap_or(false)
            })
            .collect();
        dirs.sort();
        for dir in dirs.into_iter().rev() {
            if let Some(hit) = probe_dylib_dir(&dir.join("out")) {
                return Some(hit);
            }
        }
    }
    // Fallback: next to the interpreter/executable or the active virtualenv
    // (covers wheel/venv installs where onnxruntime ships its own capi dir).
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            if let Some(hit) = probe_dylib_dir(exe_dir) {
                return Some(hit);
            }
            if let Some(hit) = probe_onnxruntime_package(exe_dir) {
                return Some(hit);
            }
            if let Some(prefix) = exe_dir.parent() {
                if let Some(hit) = probe_onnxruntime_package(prefix) {
                    return Some(hit);
                }
            }
        }
    }
    if let Ok(venv) = std::env::var("VIRTUAL_ENV") {
        if !venv.is_empty() {
            if let Some(hit) = probe_onnxruntime_package(Path::new(&venv)) {
                return Some(hit);
            }
        }
    }
    probe_python_sys_onnxruntime()
}

/// python `value_head_scalar` for a W/D/L head: softmax over the 3 logits,
/// then `p_win - p_loss` (side-to-move perspective), f64 internally.
pub fn wdl_scalar(logits: &[f32; 3]) -> f32 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let ex: Vec<f64> = logits.iter().map(|l| ((*l - max) as f64).exp()).collect();
    let sum: f64 = ex.iter().sum();
    ((ex[0] - ex[2]) / sum) as f32
}

fn wdl_to_scalar_batch(wdl: &[f32]) -> Vec<f32> {
    wdl.as_chunks::<3>()
        .0
        .iter()
        .map(|c| wdl_scalar(&[c[0], c[1], c[2]]))
        .collect()
}

fn ort_err(context: &str, e: impl std::fmt::Display) -> String {
    format!("ort_eval {context}: {e}")
}

/// ONNX Runtime allows exactly ONE Environment per process; every
/// `OrtModel::load` shares it (fresh SESSIONS are cheap and per-load, so H4
/// weight hot-reload keeps working — only the API init + environment are
/// process-global). The dylib is resolved once, on first use.
fn shared_environment() -> Result<Environment, String> {
    // Cache only SUCCESS: a transient init failure (missing/blocked dylib)
    // must be retryable after `ORT_DYLIB_PATH` or environment state changes.
    static ORT_ENVIRONMENT: std::sync::OnceLock<Environment> = std::sync::OnceLock::new();
    static INIT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    if let Some(environment) = ORT_ENVIRONMENT.get() {
        return Ok(environment.clone());
    }
    let _guard = INIT_LOCK
        .lock()
        .map_err(|_| ort_err("environment", "init lock poisoned"))?;
    if let Some(environment) = ORT_ENVIRONMENT.get() {
        return Ok(environment.clone());
    }
    // load-dynamic: never call the default initializer with no resolved dylib - its
    // setup_api panics on load failure. Probe first and return a normal error.
    let dylib = resolve_dylib().ok_or_else(|| {
        ort_err(
            "dylib load",
            "ONNX Runtime shared library not found (set ORT_DYLIB_PATH to onnxruntime.dll / libonnxruntime.so / libonnxruntime.dylib)",
        )
    })?;
    let env_builder = ort::init_from(&dylib).map_err(|e| ort_err("dylib load", e))?;
    let environment = env_builder
        .with_name("gambit-core")
        .build()
        .map_err(|e| ort_err("environment", e))?;
    match ORT_ENVIRONMENT.set(environment.clone()) {
        Ok(()) => Ok(environment),
        Err(_) => Ok(ORT_ENVIRONMENT
            .get()
            .expect("OnceLock was populated by another thread")
            .clone()),
    }
}

/// A loaded ONNX model + its execution-provider status.
pub struct OrtModel {
    // The environment owns ORT's global thread pool; sessions reference it.
    _environment: Environment,
    session: Session,
    used_cuda: bool,
}

impl OrtModel {
    /// Load `model_path`. With `prefer_cuda`, the CUDA EP is attempted FIRST;
    /// a failed load/registration falls back to the CPU EP with a loud
    /// stderr note (the fallback is ALWAYS visible in the returned flag).
    pub fn load(model_path: &Path, prefer_cuda: bool) -> Result<OrtModel, String> {
        // load-dynamic (always on for our `onnx` feature): the dylib + API
        // init + environment are shared per process (see `shared_environment`);
        // each load builds its own session on top.
        let environment = shared_environment()?;
        // WP7 (measured guidance for small models under concurrency): one
        // compute thread per SESSION; parallelism belongs to the worker
        // processes (one per physical core). ORT's default spawns a pool per
        // physical core PER session, which oversubscribes the box.
        let intra_threads: usize = std::env::var("GAMBIT_ORT_INTRA_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1);
        let mut try_cuda = prefer_cuda;
        loop {
            let builder = Session::builder(&environment).map_err(|e| ort_err("builder", e))?;
            let (builder, used_cuda) = configure_execution_providers(builder, try_cuda)?;
            let builder = builder
                .with_optimization_level(GraphOptimizationLevel::Level3)
                .map_err(|e| ort_err("optimization level", e))?;
            let builder = builder
                .with_intra_threads(intra_threads)
                .map_err(|e| ort_err("intra threads", e))?;
            let builder = builder
                .with_config_entry("session.intra_op.allow_spinning", "0")
                .map_err(|e| ort_err("spinning config", e))?;
            let mut builder = builder;
            match builder.commit_from_file(model_path) {
                Ok(session) => {
                    return Ok(OrtModel {
                        _environment: environment,
                        session,
                        used_cuda,
                    });
                }
                Err(error) if used_cuda => {
                    eprintln!(
                        "[ort_eval] CUDA session creation failed ({error}); retrying with the CPU EP"
                    );
                    try_cuda = false;
                }
                Err(error) => {
                    return Err(ort_err(
                        format!("commit {}", model_path.display()).as_str(),
                        error,
                    ));
                }
            }
        }
    }

    /// True when the session runs on the CUDA execution provider.
    pub fn used_cuda(&self) -> bool {
        self.used_cuda
    }

    /// Registered execution provider names (reporting only).
    pub fn providers(&self) -> Vec<&'static str> {
        if self.used_cuda {
            vec!["CUDAExecutionProvider", "CPUExecutionProvider"]
        } else {
            vec!["CPUExecutionProvider"]
        }
    }

    /// Batched forward: `planes` is `n` row-major (104, 8, 8) f32 rows.
    /// Returns (policy logits `n * 4672`, W/D/L value logits `n * 3`).
    pub fn forward(&mut self, planes: &[f32], n: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
        let expected = n
            .checked_mul(NUM_PLANES_V2)
            .and_then(|v| v.checked_mul(64))
            .ok_or_else(|| ort_err("input tensor", "plane count overflow"))?;
        if planes.len() != expected {
            return Err(ort_err(
                "input tensor",
                format!(
                    "planes len {} != expected {expected} for n={n}",
                    planes.len()
                ),
            ));
        }
        let input = Tensor::from_array((
            vec![n as i64, NUM_PLANES_V2 as i64, 8, 8],
            planes.to_vec(),
        ))
        .map_err(|e| ort_err("input tensor", e))?;
        let outputs = self
            .session
            .run(ort::inputs![INPUT_NAME => input])
            .map_err(|e| ort_err("run", e))?;
        let policy_output = outputs.get(POLICY_NAME).ok_or_else(|| {
            ort_err("policy output", format!("missing output {POLICY_NAME}"))
        })?;
        let (policy_shape, policy) = policy_output
            .try_extract_tensor::<f32>()
            .map_err(|e| ort_err("policy output", e))?;
        let value_output = outputs.get(VALUE_NAME).ok_or_else(|| {
            ort_err("value output", format!("missing output {VALUE_NAME}"))
        })?;
        let (value_shape, value) = value_output
            .try_extract_tensor::<f32>()
            .map_err(|e| ort_err("value output", e))?;
        // Shape is part of the model contract: a correctly sized but
        // transposed/reshaped output must not flow into the tree.
        if policy_shape.len() != 2
            || policy_shape[0] != n as i64
            || policy_shape[1] != POLICY_MOVES as i64
        {
            return Err(ort_err(
                "policy output shape",
                format!(
                    "{:?} (expected [{n}, {POLICY_MOVES}])",
                    policy_shape.to_vec()
                ),
            ));
        }
        if value_shape.len() != 2 || value_shape[0] != n as i64 || value_shape[1] != 3 {
            return Err(ort_err(
                "value output shape",
                format!("{:?} (expected [{n}, 3])", value_shape.to_vec()),
            ));
        }
        let policy = policy.to_vec();
        let value = value.to_vec();
        if policy.iter().chain(value.iter()).any(|v| !v.is_finite()) {
            return Err(ort_err("outputs", "model returned non-finite values"));
        }
        Ok((policy, value))
    }

    /// `gambit_core.encode_batch_v2` rows (fen + full UCI stack, the REPLAY
    /// contract) -> forward. Fixture/test bridge; the self-play search uses
    /// [`OrtMctsEvaluator`] instead (last-7 history, not full stacks).
    pub fn evaluate_v2_rows(
        &mut self,
        fens: &[String],
        stacks: &[Vec<String>],
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let rows = encode_batch_v2_rows(fens, stacks)?;
        let n = rows.len();
        let mut flat = Vec::with_capacity(n * NUM_PLANES_V2 * 64);
        for row in &rows {
            flat.extend_from_slice(row);
        }
        self.forward(&flat, n)
    }
}

/// CUDA-first registration with explicit, loud CPU fallback (ONNX Runtime's
/// own EP fallback is silent, which is what the WP-H report must not be).
fn configure_execution_providers(
    mut builder: SessionBuilder,
    prefer_cuda: bool,
) -> Result<(SessionBuilder, bool), String> {
    if prefer_cuda {
        match CUDA::default().register(&mut builder) {
            Ok(()) => return Ok((builder, true)),
            Err(e) => {
                eprintln!(
                    "[ort_eval] CUDA EP FAILED to load ({e}); falling back to the CPU EP \
                     (flag this in the WP-H report)"
                );
            }
        }
    }
    CPU::default()
        .register(&mut builder)
        .map_err(|e| ort_err("cpu ep", e))?;
    Ok((builder, false))
}

/// `mcts::Evaluator` over an ONNX model - the H3 game loop's embedded
/// inference. History-aware: each leaf is v2-encoded from its ancestry,
/// truncated to the LAST 7 positions (python `v2_history_from_stack`
/// semantics - repetition planes see a 7-ply window, NOT the full stack).
pub struct OrtMctsEvaluator {
    model: OrtModel,
    /// First inference failure. The Evaluator trait cannot return a Result, so
    /// (like the Python search bridge) failed calls feed neutral rows to keep
    /// the search well-defined and the outer pyfunction re-raises this error.
    error: Option<String>,
}

impl OrtMctsEvaluator {
    pub fn new(model: OrtModel) -> OrtMctsEvaluator {
        OrtMctsEvaluator {
            model,
            error: None,
        }
    }

    /// First inference error captured during a game, if any.
    pub fn take_error(&mut self) -> Option<String> {
        self.error.take()
    }

    fn run_forward(&mut self, planes: &[f32], n: usize) -> (Vec<f32>, Vec<f32>) {
        let neutral = || (vec![0.0; n * POLICY_MOVES], vec![0.0; n]);
        if self.error.is_some() {
            return neutral();
        }
        match self.model.forward(planes, n) {
            Ok((logits, wdl)) => {
                if logits.len() != n * POLICY_MOVES || wdl.len() != n * 3 {
                    self.error = Some(ort_err(
                        "outputs",
                        format!(
                            "unexpected lengths policy={} value={} for n={n}",
                            logits.len(),
                            wdl.len()
                        ),
                    ));
                    neutral()
                } else {
                    (logits, wdl_to_scalar_batch(&wdl))
                }
            }
            Err(err) => {
                self.error = Some(err);
                neutral()
            }
        }
    }
}

/// Last-7 prior positions of `path` (chronological root..=leaf), most-recent
/// first - python `v2_history_from_stack(board)`.
fn encode_history(path: &[Position]) -> Vec<Position> {
    path[..path.len() - 1]
        .iter()
        .rev()
        .take(V2_ENCODE_HISTORY_STEPS)
        .copied()
        .collect()
}

impl Evaluator for OrtMctsEvaluator {
    fn evaluate(&mut self, batch: &[Position]) -> (Vec<f32>, Vec<f32>) {
        // History-free fallback (empty history: history planes zero). The H3
        // game loop always drives `evaluate_history`; this path only exists
        // so v1-style batch callers keep a defined encoding.
        let n = batch.len();
        let mut flat = vec![0f32; n * NUM_PLANES_V2 * 64];
        for (i, pos) in batch.iter().enumerate() {
            let planes = encode_planes_v2(pos, &[]);
            flat[i * NUM_PLANES_V2 * 64..(i + 1) * NUM_PLANES_V2 * 64].copy_from_slice(&planes);
        }
        self.run_forward(&flat, n)
    }

    fn evaluate_history(&mut self, batch: &[Position], paths: &[Vec<Position>]) -> (Vec<f32>, Vec<f32>) {
        debug_assert_eq!(batch.len(), paths.len());
        let n = batch.len();
        let mut flat = vec![0f32; n * NUM_PLANES_V2 * 64];
        for (i, pos) in batch.iter().enumerate() {
            let history = encode_history(&paths[i]);
            let planes = encode_planes_v2(pos, &history);
            flat[i * NUM_PLANES_V2 * 64..(i + 1) * NUM_PLANES_V2 * 64].copy_from_slice(&planes);
        }
        self.run_forward(&flat, n)
    }

    fn has_error(&self) -> bool {
        self.error.is_some()
    }
}

// ---------------------------------------------------------------------------
// Python bridge
// ---------------------------------------------------------------------------

/// ONNX Runtime evaluator for the v2 `GambitNet` (WP-H H2).
///
/// Load `models/gambitnet-v2.onnx` and run batched forwards in Rust. The H1
/// parity fixture (`tests/fixtures/onnx_parity_v2.npz`) is the validation
/// gate: outputs must match PyTorch to 1e-5.
#[pyclass(name = "OrtModel")]
pub struct PyOrtModel {
    inner: OrtModel,
}

#[pymethods]
impl PyOrtModel {
    /// Load an ONNX model. `prefer_cuda` tries the CUDA EP first and falls
    /// back to CPU (loudly) when it fails to load.
    #[new]
    #[pyo3(signature = (model_path, prefer_cuda = false))]
    fn new(model_path: &str, prefer_cuda: bool) -> PyResult<Self> {
        let inner = OrtModel::load(Path::new(model_path), prefer_cuda)
            .map_err(PyValueError::new_err)?;
        Ok(PyOrtModel { inner })
    }

    /// True when the session runs on the CUDA EP.
    #[getter]
    fn used_cuda(&self) -> bool {
        self.inner.used_cuda()
    }

    /// Registered execution providers (reporting only).
    #[getter]
    fn providers(&self) -> Vec<&'static str> {
        self.inner.providers()
    }

    /// Batched forward on pre-encoded (N, 104, 8, 8) float32 planes.
    /// Returns (policy_logits (N, 4672) float32, value_logits (N, 3) float32).
    fn evaluate<'py>(
        &mut self,
        py: Python<'py>,
        planes: PyReadonlyArray4<f32>,
    ) -> PyResult<PolicyValueArrays<'py>> {
        let shape = planes.as_array().shape().to_vec();
        if shape.len() != 4
            || shape[1] != NUM_PLANES_V2
            || shape[2] != 8
            || shape[3] != 8
        {
            return Err(PyValueError::new_err(format!(
                "planes must have shape (N, {NUM_PLANES_V2}, 8, 8), got {shape:?}"
            )));
        }
        let slice = planes
            .as_slice()
            .map_err(|_| PyValueError::new_err("planes must be C-contiguous"))?;
        let n = shape[0];
        // Copy while holding the GIL: a borrowed numpy slice must not be read
        // after py.detach because another Python thread could mutate it.
        let owned = slice.to_vec();
        let (policy, value) = py
            .detach(|| self.inner.forward(&owned, n))
            .map_err(PyValueError::new_err)?;
        let policy =
            Array2::from_shape_vec((n, POLICY_MOVES), policy).expect("n * 4672 is exact");
        let value = Array2::from_shape_vec((n, 3), value).expect("n * 3 is exact");
        Ok((policy.into_pyarray(py), value.into_pyarray(py)))
    }

    /// Batched forward on (fen, full-UCI-stack) rows - the
    /// `gambit_core.encode_batch_v2` replay contract. Same outputs as
    /// `evaluate`.
    fn evaluate_v2<'py>(
        &mut self,
        py: Python<'py>,
        fens: Vec<String>,
        histories: Vec<Vec<String>>,
    ) -> PyResult<PolicyValueArrays<'py>> {
        let (policy, value) = py
            .detach(|| self.inner.evaluate_v2_rows(&fens, &histories))
            .map_err(PyValueError::new_err)?;
        let n = fens.len();
        let policy =
            Array2::from_shape_vec((n, POLICY_MOVES), policy).expect("n * 4672 is exact");
        let value = Array2::from_shape_vec((n, 3), value).expect("n * 3 is exact");
        Ok((policy.into_pyarray(py), value.into_pyarray(py)))
    }
}

/// The resolved ONNX Runtime dylib path (diagnostics for `ORT_DYLIB_PATH`).
#[pyfunction]
pub fn ort_dylib_path() -> Option<String> {
    resolve_dylib().map(|p| p.to_string_lossy().into_owned())
}

#[cfg(all(test, feature = "onnx"))]
mod tests {
    use super::*;

    /// Minimal .npz reader for the committed H1 fixture (np.savez writes
    /// ZIP_STORED members of raw little-endian .npy - no compression, no
    /// external crates needed).
    fn npz_f32_member(archive: &[u8], member: &str) -> (Vec<usize>, Vec<f32>) {
        let wanted = format!("{member}.npy");
        // np.savez entries use data descriptors (sizes live in the central
        // directory), so walk the CENTRAL DIRECTORY, not the local headers.
        let eocd = archive
            .windows(4)
            .rposition(|w| w == [0x50, 0x4b, 0x05, 0x06])
            .expect("zip EOCD");
        let entries = u16::from_le_bytes(archive[eocd + 10..eocd + 12].try_into().unwrap());
        let cd_offset = u32::from_le_bytes(archive[eocd + 16..eocd + 20].try_into().unwrap()) as usize;
        let mut cursor = cd_offset;
        for _ in 0..entries {
            let h = &archive[cursor..];
            assert_eq!(&h[0..4], &[0x50, 0x4b, 0x01, 0x02], "central header");
            let method = u16::from_le_bytes(h[10..12].try_into().unwrap());
            let compressed_size = u32::from_le_bytes(h[20..24].try_into().unwrap()) as usize;
            let name_len = u16::from_le_bytes(h[28..30].try_into().unwrap()) as usize;
            let extra_len = u16::from_le_bytes(h[30..32].try_into().unwrap()) as usize;
            let comment_len = u16::from_le_bytes(h[32..34].try_into().unwrap()) as usize;
            let local_offset = u32::from_le_bytes(h[42..46].try_into().unwrap()) as usize;
            let name = String::from_utf8(h[46..46 + name_len].to_vec()).unwrap();
            if name == wanted {
                assert_eq!(method, 0, "fixture member {member} must be ZIP_STORED");
                let local = &archive[local_offset..];
                let l_name = u16::from_le_bytes(local[26..28].try_into().unwrap()) as usize;
                let l_extra = u16::from_le_bytes(local[28..30].try_into().unwrap()) as usize;
                let data_start = local_offset + 30 + l_name + l_extra;
                return read_npy_f32(&archive[data_start..data_start + compressed_size]);
            }
            cursor += 46 + name_len + extra_len + comment_len;
        }
        panic!("npz member {member} not found");
    }

    fn read_npy_f32(npy: &[u8]) -> (Vec<usize>, Vec<f32>) {
        assert_eq!(&npy[0..6], b"\x93NUMPY", "not an npy member");
        assert_eq!(npy[6], 1, "npy major version");
        let header_len = u16::from_le_bytes(npy[8..10].try_into().unwrap()) as usize;
        let header = String::from_utf8_lossy(&npy[10..10 + header_len]).to_string();
        assert!(header.contains("'<f4'"), "expected f4 dtype: {header}");
        assert!(header.contains("False"), "fortran_order expected False: {header}");
        let shape_part = header.split("'shape':").nth(1).expect("shape key");
        let shape: Vec<usize> = shape_part
            .split('(')
            .nth(1)
            .expect("shape tuple")
            .split(')')
            .next()
            .unwrap()
            .split(',')
            .filter_map(|s| s.trim().parse::<usize>().ok())
            .collect();
        let data_start = 10 + header_len;
        let mut out = Vec::with_capacity((npy.len() - data_start) / 4);
        for chunk in npy[data_start..].as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(*chunk));
        }
        (shape, out)
    }

    #[test]
    fn versioned_dylib_lookup_prefers_highest_numeric_version() {
        let mut names = vec![
            "libonnxruntime.so.1.3.0",
            "libonnxruntime.so.1.22.0",
            "libonnxruntime.so.1.9.1",
        ];
        names.sort_by(|a, b| {
            versioned_dylib_key(b)
                .cmp(&versioned_dylib_key(a))
                .then_with(|| a.cmp(b))
        });
        assert_eq!(names[0], "libonnxruntime.so.1.22.0");
        assert_eq!(versioned_dylib_key("libonnxruntime.dylib.1.22.3"), vec![1, 22, 3]);
    }

    /// H2 gate: the rust ort evaluator reproduces the committed H1 fixture
    /// (PyTorch reference outputs) within 1e-5.
    #[test]
    fn fixture_parity_gate_1e5() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .to_path_buf();
        let model_path = root.join("models").join("gambitnet-v2.onnx");
        let fixture_path = root.join("tests").join("fixtures").join("onnx_parity_v2.npz");
        assert!(
            model_path.exists() && fixture_path.exists(),
            "H1 artifacts missing ({model_path:?}, {fixture_path:?}); run scripts/export_onnx.py"
        );
        let mut model = OrtModel::load(&model_path, false).expect("cpu ort session");
        println!(
            "[ort_eval] dylib: {:?}, providers: {:?}",
            resolve_dylib(),
            model.providers()
        );
        let bytes = std::fs::read(&fixture_path).unwrap();
        let (in_shape, inputs) = npz_f32_member(&bytes, "inputs");
        assert_eq!(&in_shape[1..], &[NUM_PLANES_V2, 8, 8]);
        let n = in_shape[0];
        let (pol_shape, policy_ref) = npz_f32_member(&bytes, "policy");
        assert_eq!(pol_shape, vec![n, POLICY_MOVES]);
        let (val_shape, value_ref) = npz_f32_member(&bytes, "value");
        assert_eq!(val_shape, vec![n, 3]);

        let (policy, value) = model.forward(&inputs, n).expect("forward");
        assert_eq!(policy.len(), n * POLICY_MOVES);
        assert_eq!(value.len(), n * 3);
        let dp = policy
            .iter()
            .zip(policy_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let dv = value
            .iter()
            .zip(value_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("[ort_eval] fixture parity: max|dPolicy|={dp:.3e} max|dValue|={dv:.3e} over {n} rows");
        assert!(dp <= 1e-5, "policy parity {dp} > 1e-5");
        assert!(dv <= 1e-5, "value parity {dv} > 1e-5");
    }

    /// CUDA EP status probe (run explicitly: `cargo test --features onnx --
    /// --ignored cuda_ep_probe`). Passes either way; prints the status the
    /// WP-H report needs. Kept #[ignore] so routine test runs never touch the
    /// GPU while training owns it.
    #[test]
    #[ignore]
    fn cuda_ep_probe() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .to_path_buf();
        let model_path = root.join("models").join("gambitnet-v2.onnx");
        let model = OrtModel::load(&model_path, true).expect("session load");
        println!(
            "[ort_eval] CUDA EP probe: used_cuda={} providers={:?}",
            model.used_cuda(),
            model.providers()
        );
    }
}
