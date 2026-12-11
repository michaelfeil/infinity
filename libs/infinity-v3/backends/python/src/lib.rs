//! Bring-your-own-Python inference backend.
//!
//! Rust owns scheduling, batching geometry and response envelopes. One Python
//! thread per backend replica executes plugin submissions; the native backend
//! worker never blocks on a forward pass. The executor is selected at runtime
//! through an installed entry point or a `module:attribute` factory.

mod batch;
mod envelope;
mod executor;
mod images;
#[cfg(target_os = "linux")]
pub mod process;

use batch::{
    pack_decisions, pack_embeddings, pack_predictions, pad_batch, DecisionArrays, PackedInputs,
    PaddedInputs,
};
use envelope::{OutputSnapshot, ResponseEnvelope};
use executor::{Executor, ExecutorConfig};
use infinity_v3_backend_core::{
    Backend, BackendError, Batch, DecisionInput, DecisionOutput, Embeddings, Inference, ModelType,
    Pool, Predictions, TokenPredictions,
};
use pyo3::prelude::*;
use std::path::Path;
use std::sync::Arc;
use tokio::sync::Semaphore;

pub use infinity_v3_backend_core::ServingLimits;

/// Runtime configuration supplied by the shared frontend.
#[derive(Clone, Debug, Default)]
pub struct PythonBackendConfig {
    /// JSON object. The `backend` key selects the plugin; other keys are
    /// passed to the plugin.
    pub config: Option<String>,
}

struct ParsedConfig {
    selector: Option<String>,
    config_json: String,
}

fn parse_config(config: &PythonBackendConfig) -> Result<ParsedConfig, BackendError> {
    let config_json = config.config.clone().unwrap_or_else(|| "{}".into());
    let value: serde_json::Value = serde_json::from_str(&config_json)
        .map_err(|error| BackendError::Start(format!("Invalid --python-config JSON: {error}")))?;
    let object = value
        .as_object()
        .ok_or_else(|| BackendError::Start("--python-config must be a JSON object".into()))?;
    let selector = match object.get("backend") {
        Some(serde_json::Value::String(value)) => Some(value.clone()),
        Some(_) => {
            return Err(BackendError::Start(
                "--python-config backend must be a string".into(),
            ))
        }
        None => None,
    };
    Ok(ParsedConfig {
        selector,
        config_json,
    })
}

pub struct PythonBackend {
    executor: Executor,
    classifier: bool,
    decision: bool,
    admission: Arc<Semaphore>,
}

/// Position of a child in the ordered process layout for one model.
#[derive(Clone, Copy)]
#[cfg_attr(target_os = "linux", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct ProcessGroupPosition {
    index: usize,
    count: usize,
}

impl ProcessGroupPosition {
    const SINGLE: Self = Self { index: 0, count: 1 };
}

impl PythonBackend {
    pub fn new(
        model_path: &Path,
        dtype: &str,
        model_type: ModelType,
        device_id: usize,
        config: PythonBackendConfig,
        serving_limits: ServingLimits,
    ) -> Result<Self, BackendError> {
        Self::new_with_dispatch(
            model_path,
            dtype,
            model_type,
            device_id,
            config,
            serving_limits,
            None,
        )
    }

    pub(crate) fn new_with_dispatch(
        model_path: &Path,
        dtype: &str,
        model_type: ModelType,
        device_id: usize,
        config: PythonBackendConfig,
        serving_limits: ServingLimits,
        process_group: Option<ProcessGroupPosition>,
    ) -> Result<Self, BackendError> {
        let (pool, classifier, decision, model_type) = match model_type {
            ModelType::Embedding(pool) => (pool, false, false, "embedding"),
            ModelType::Classifier => (Pool::Cls, true, false, "classifier"),
            // The router prepares typed decision inputs; the plugin runs the model
            // and its decision head and returns per-option values.
            ModelType::Decision => (Pool::Cls, false, true, "decision"),
        };
        let parsed = parse_config(&config)?;
        let executor = Executor::new(
            ExecutorConfig {
                selector: parsed.selector,
                model_path: model_path.to_owned(),
                dtype: dtype.to_owned(),
                model_type: model_type.to_owned(),
                pooling: pool.to_string(),
                device_id,
                config_json: parsed.config_json,
                serving_limits,
                process_group: process_group.unwrap_or(ProcessGroupPosition::SINGLE),
            },
            process_group.is_some(),
        )?;
        Ok(Self {
            executor,
            classifier,
            decision,
            admission: Arc::new(Semaphore::new(1)),
        })
    }

    /// Discover optional replica capabilities before backend placement.
    pub fn discover_capabilities(
        config: &PythonBackendConfig,
    ) -> Result<(usize, bool), BackendError> {
        let parsed = parse_config(config)?;
        executor::discover_capabilities(parsed.selector, &parsed.config_json)
    }

    fn submit<T: Send + 'static>(
        &self,
        route: &str,
        inputs: Arc<PaddedInputs>,
        complete: impl FnOnce(OutputSnapshot, &PaddedInputs) -> Result<T, BackendError> + Send + 'static,
    ) -> Result<Inference<T>, BackendError> {
        let permit =
            self.admission.clone().try_acquire_owned().map_err(|_| {
                BackendError::Overloaded("Python backend pending queue is full".into())
            })?;
        let receiver = Python::attach(|py| {
            let (envelope, receiver) = ResponseEnvelope::channel(py, Some(permit))
                .map_err(|error| BackendError::Inference(error.to_string()))?;
            let payload = inputs
                .to_python(py)
                .map_err(|error| BackendError::Inference(error.to_string()))?;
            self.executor
                .submit(py, route, envelope, payload)
                .map(|_| receiver)
        })?;
        Ok(Inference::Queued(Box::new(move || {
            let result = receiver
                .blocking_recv()
                .map_err(|_| {
                    BackendError::Inference("Python backend executor dropped its response".into())
                })?
                .map_err(|error| {
                    Python::try_attach(|py| {
                        let message = error.to_string();
                        if error.is_instance_of::<pyo3::exceptions::PyMemoryError>(py)
                            || message.contains("queue is full")
                        {
                            BackendError::Overloaded(message)
                        } else if message.contains("executor is closed") {
                            BackendError::Unhealthy
                        } else {
                            BackendError::Inference(format!(
                                "Python backend forward failed: {message}"
                            ))
                        }
                    })
                    .unwrap_or_else(|| {
                        BackendError::Inference(
                            "Python interpreter is unavailable for backend completion".into(),
                        )
                    })
                })?;
            complete(result, &inputs)
        })))
    }
    pub(crate) fn submit_padded_embed(
        &self,
        inputs: PaddedInputs,
    ) -> Result<Inference<Embeddings>, BackendError> {
        if self.classifier || self.decision {
            return Err(BackendError::Inference(
                "Python checkpoint is not an embedding model".into(),
            ));
        }
        if inputs.pooled_indices.is_empty() && inputs.raw_indices.is_empty() {
            return Err(BackendError::Inference(
                "Python embedding batch has no requested rows".into(),
            ));
        }
        self.submit("embed", Arc::new(inputs), pack_embeddings)
    }

    pub(crate) fn submit_padded_predict(
        &self,
        inputs: PaddedInputs,
    ) -> Result<Inference<Predictions>, BackendError> {
        if !self.classifier {
            return Err(BackendError::Inference(
                "Python checkpoint has no classification head".into(),
            ));
        }
        self.submit("predict", Arc::new(inputs), |output, inputs| {
            let pool = infinity_v3_backend_core::result_memory::global_pool()?;
            pack_predictions(output, inputs, &pool)
        })
    }

    pub(crate) fn submit_padded_decide(
        &self,
        inputs: PaddedInputs,
    ) -> Result<Inference<Vec<DecisionOutput>>, BackendError> {
        if !self.decision {
            return Err(BackendError::Inference(
                "Python checkpoint is not a decision model".into(),
            ));
        }
        if inputs.decision.is_none() {
            return Err(BackendError::Inference(
                "Python decision batch has no decision metadata".into(),
            ));
        }
        self.submit("decide", Arc::new(inputs), |output, inputs| {
            let pool = infinity_v3_backend_core::result_memory::global_pool()?;
            pack_decisions(output, inputs, &pool)
        })
    }

    /// Run a startup or health probe through the route of this model type.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(crate) fn probe_packed(&self, batch: PackedInputs<'_>) -> Result<(), BackendError> {
        if self.decision {
            let rows = batch.cumulative_seq_lengths.len().saturating_sub(1);
            let arrays = DecisionArrays::warmup(rows)?;
            self.submit_padded_decide(without_output_rows(batch).pad_decision(arrays)?)?
                .complete()
                .map(|_| ())
        } else if self.classifier {
            self.submit_padded_predict(batch.pad()?)?
                .complete()
                .map(|_| ())
        } else {
            self.submit_padded_embed(batch.pad()?)?
                .complete()
                .map(|_| ())
        }
    }
}

/// Decisions return one row per sequence and read no pooled or raw rows.
pub(crate) fn without_output_rows(mut batch: PackedInputs<'_>) -> PackedInputs<'_> {
    batch.pooled_indices = &[];
    batch.raw_indices = &[];
    batch
}

impl Backend for PythonBackend {
    fn decide(
        &self,
        batch: Batch,
        inputs: Vec<DecisionInput>,
    ) -> Result<Vec<DecisionOutput>, BackendError> {
        let arrays = DecisionArrays::new(&inputs)?;
        let images = images::ImageTables::from_batch(&batch.multimodal)?;
        let packed = without_output_rows(PackedInputs::for_decision(&batch)?);
        self.submit_padded_decide(packed.pad_decision_with_images(arrays, images)?)?
            .complete()
    }

    fn submit_embed(&self, batch: Batch) -> Result<Inference<Embeddings>, BackendError> {
        self.submit_padded_embed(pad_batch(&batch)?)
    }

    fn submit_predict(&self, batch: Batch) -> Result<Inference<Predictions>, BackendError> {
        self.submit_padded_predict(pad_batch(&batch)?)
    }

    fn submit_predict_tokens(
        &self,
        _batch: Batch,
    ) -> Result<Inference<TokenPredictions>, BackendError> {
        Err(BackendError::Inference(
            "Python backend does not support token predictions".into(),
        ))
    }

    fn health(&self) -> Result<(), BackendError> {
        self.executor.health()
    }

    fn shutdown(&self) {
        self.executor.close();
    }

    fn embed(&self, batch: Batch) -> Result<Embeddings, BackendError> {
        self.submit_embed(batch)?.complete()
    }

    fn predict(&self, batch: Batch) -> Result<Predictions, BackendError> {
        self.submit_predict(batch)?.complete()
    }

    fn predict_tokens(&self, batch: Batch) -> Result<TokenPredictions, BackendError> {
        self.submit_predict_tokens(batch)?.complete()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use infinity_v3_backend_core::Embedding;
    use std::ffi::CString;

    fn install_module(name: &str, source: &str) {
        Python::attach(|py| {
            let source = CString::new(source).unwrap();
            let filename = CString::new(format!("{name}.py")).unwrap();
            let module_name = CString::new(name).unwrap();
            let module = pyo3::types::PyModule::from_code(
                py,
                source.as_c_str(),
                filename.as_c_str(),
                module_name.as_c_str(),
            )
            .unwrap();
            pyo3::types::PyModule::import(py, "sys")
                .unwrap()
                .getattr("modules")
                .unwrap()
                .set_item(name, module)
                .unwrap();
        });
    }

    fn config() -> PythonBackendConfig {
        PythonBackendConfig {
            config: Some(
                r#"{"backend":"infinity_v3_python.testing:create_executor","device":"cpu"}"#.into(),
            ),
        }
    }

    fn serving_limits() -> infinity_v3_backend_core::ServingLimits {
        infinity_v3_backend_core::ServingLimits::new(16_384, 512, None).unwrap()
    }

    fn batch() -> Batch {
        Batch {
            multimodal: vec![],
            input_ids: vec![10, 11, 20, 21, 22],
            token_type_ids: vec![0, 0, 1, 1, 1],
            position_ids: vec![0, 1, 0, 1, 2],
            cumulative_seq_lengths: vec![0, 2, 5],
            max_length: 3,
            pooled_indices: vec![0, 1],
            raw_indices: vec![],
            compact_input_ids: None,
            compact_position_ids: None,
            fold_gather: None,
            scatter_unfold: None,
            tokens: vec![],
            offsets: vec![],
        }
    }

    #[test]
    fn fake_backend_completes_embeddings_through_the_python_executor() {
        let backend = PythonBackend::new(
            Path::new("."),
            "float32",
            ModelType::Embedding(Pool::Mean),
            0,
            config(),
            serving_limits(),
        )
        .unwrap();
        backend.health().unwrap();
        let embeddings = backend.embed(batch()).unwrap();
        assert_eq!(embeddings.len(), 2);
        assert!(matches!(&embeddings[&0], Embedding::Shared(values) if values.len() == 8));
        assert!(matches!(&embeddings[&1], Embedding::Shared(values) if values.len() == 8));
        backend.shutdown();
    }

    #[test]
    fn completed_requests_release_admission_permits() {
        let backend = PythonBackend::new(
            Path::new("."),
            "float32",
            ModelType::Embedding(Pool::Mean),
            0,
            config(),
            serving_limits(),
        )
        .unwrap();
        for _ in 0..5 {
            let embeddings = backend.embed(batch()).unwrap();
            assert_eq!(embeddings.len(), 2);
        }
        backend.shutdown();
    }

    #[test]
    fn fake_backend_returns_classifier_rows() {
        let backend = PythonBackend::new(
            Path::new("."),
            "float32",
            ModelType::Classifier,
            0,
            config(),
            serving_limits(),
        )
        .unwrap();
        let predictions = backend.predict(batch()).unwrap();
        assert_eq!(predictions.len(), 2);
        assert_eq!(predictions[&0], vec![1.0, 0.0]);
        assert_eq!(predictions[&1], vec![0.0, 1.0]);
        backend.shutdown();
    }

    #[test]
    fn fake_backend_returns_decision_rows() {
        let backend = PythonBackend::new(
            Path::new("."),
            "float32",
            ModelType::Decision,
            0,
            config(),
            serving_limits(),
        )
        .unwrap();
        let outputs = backend
            .decide(
                batch(),
                vec![
                    DecisionInput::Warmup,
                    DecisionInput::OptionTokens {
                        token_ids: vec![5, 6, 7],
                    },
                ],
            )
            .unwrap();
        assert_eq!(outputs[0].logits, vec![0.0]);
        assert_eq!(outputs[1].logits, vec![0.0, 1.0, 2.0]);
        assert_eq!(outputs[1].action_probability, 1.0);
        backend.shutdown();
    }

    #[test]
    fn plugin_submit_error_completes_and_releases_admission() {
        install_module(
            "_infinity_submit_error_test",
            r#"
PROTOCOL_VERSION = 1
import json

class Executor:
    def __init__(self, memory):
        self.memory = memory
    def submit(self, route, response, payload):
        self.last_response = response
        if self.memory:
            response.set_exception(MemoryError("result budget exhausted"))
            raise RuntimeError("exception after completion")
        else:
            raise RuntimeError("queue is full")
    def healthy(self):
        return True
    def close(self):
        pass

def create_executor(**kwargs):
    return Executor(json.loads(kwargs["config_json"])["memory"])
"#,
        );
        for inline in [false, true] {
            for (memory, expected) in [(false, "queue is full"), (true, "result budget exhausted")]
            {
                let config = serde_json::json!({
                    "backend": "_infinity_submit_error_test:create_executor",
                    "memory": memory,
                });
                let backend = PythonBackend::new_with_dispatch(
                    Path::new("."),
                    "float32",
                    ModelType::Embedding(Pool::Mean),
                    0,
                    PythonBackendConfig {
                        config: Some(config.to_string()),
                    },
                    serving_limits(),
                    inline.then_some(ProcessGroupPosition::SINGLE),
                )
                .unwrap();
                for _ in 0..2 {
                    let result = backend.submit_embed(batch()).unwrap().complete();
                    assert!(matches!(result, Err(BackendError::Overloaded(message))
                    if message.contains(expected)));
                    assert_eq!(backend.admission.available_permits(), 1);
                }
                backend.shutdown();
            }
        }
    }

    const DECIDE_PLUGIN: &str = r#"
PROTOCOL_VERSION = 1
import json
import numpy as np

def ragged(offsets, values, i):
    return values[int(offsets[i]):int(offsets[i + 1])]

def row_values(p, i):
    kind = int(p["kinds"][i])
    if kind == 0:
        qtype = float(p["question_types"][i])
        return [float(m) + 10.0 * qtype for m in ragged(p["marker_offsets"], p["markers"], i)]
    if kind == 1:
        return [float(t) for t in ragged(p["token_offsets"], p["token_ids"], i)]
    if kind == 4:
        base = 100.0 * float(p["prefix_lengths"][i]) + 1000.0 * float(p["groups"][i] + 1)
        return [base + float(t) for t in ragged(p["token_offsets"], p["token_ids"], i)]
    if kind == 5:
        markers = ragged(p["marker_offsets"], p["markers"], i)
        counts = ragged(p["token_offsets"], p["token_ids"], i)
        return [10.0 * float(m) + j for m, c in zip(markers, counts) for j in range(int(c))]
    if kind == 2:
        out = []
        for f in range(int(p["field_offsets"][i]), int(p["field_offsets"][i + 1])):
            q0, q1 = (int(v) for v in p["field_question_spans"][2 * f:2 * f + 2])
            for o in range(int(p["option_offsets"][f]), int(p["option_offsets"][f + 1])):
                s, e = (int(v) for v in p["option_spans"][2 * o:2 * o + 2])
                out.append(float(10000 * int(p["field_kinds"][f]) + 1000 * q0 + 100 * q1 + 10 * s + e))
        return out
    if kind == 3:
        return [0.0]
    raise ValueError(f"unknown kind {kind}")

class Executor:
    def __init__(self, mode):
        self.mode = mode
    def submit(self, route, response, p):
        assert route == "decide", route
        n, length = int(p["batch_size"]), int(p["seq_len"])
        assert len(p["pooled_indices"]) == 0 and len(p["raw_indices"]) == 0
        cumulative, padded = p["cumulative_seq_lengths"], p["input_ids"].reshape(n, length)
        assert len(cumulative) == n + 1
        for i in range(n):
            a, b = int(cumulative[i]), int(cumulative[i + 1])
            assert (p["packed_input_ids"][a:b] == padded[i, :b - a]).all()
            assert len(p["packed_position_ids"]) == len(p["packed_token_type_ids"]) == int(cumulative[n])
        rows = [row_values(p, i) for i in range(n)]
        assert [len(r) for r in rows] == p["output_counts"].tolist()
        width = max(len(r) for r in rows) + (0 if self.mode == "narrow" else 1)
        count = n - 1 if self.mode == "rows" else n
        out = np.zeros((count, width), dtype=np.float32)
        for i in range(count):
            out[i, :len(rows[i])] = rows[i]
            out[i, width - 1] = 0.5 + i
        response.set_result(out)
    def healthy(self):
        return True
    def close(self):
        pass

def create_executor(**kwargs):
    assert kwargs["model_type"] == "decision"
    return Executor(json.loads(kwargs["config_json"]).get("mode", "ok"))
"#;

    fn decision_backend(mode: &str) -> PythonBackend {
        install_module("_infinity_decide_test", DECIDE_PLUGIN);
        let config = serde_json::json!({
            "backend": "_infinity_decide_test:create_executor",
            "mode": mode,
        });
        PythonBackend::new_with_dispatch(
            Path::new("."),
            "float32",
            ModelType::Decision,
            0,
            PythonBackendConfig {
                config: Some(config.to_string()),
            },
            serving_limits(),
            Some(ProcessGroupPosition::SINGLE),
        )
        .unwrap()
    }

    /// Decide the two-sequence test batch and return `(logits, action_probability)` rows.
    fn decide(inputs: Vec<DecisionInput>) -> Vec<(Vec<f32>, f32)> {
        let backend = decision_backend("ok");
        let outputs = backend.decide(batch(), inputs).unwrap();
        backend.shutdown();
        outputs
            .into_iter()
            .map(|output| (output.logits, output.action_probability))
            .collect()
    }

    #[test]
    fn decide_route_passes_images_of_any_kind() {
        install_module(
            "_infinity_decide_images_test",
            r#"
PROTOCOL_VERSION = 1
import numpy as np

class Executor:
    def submit(self, route, response, p):
        refs = p["image_refs"].reshape(-1, 3)
        n = int(p["batch_size"])
        out = np.zeros((n, int(p["output_counts"].max()) + 1), dtype=np.float32)
        for seq, start, image in refs.tolist():
            a, b = int(p["image_pixel_offsets"][image]), int(p["image_pixel_offsets"][image + 1])
            grid = p["image_grids"][3 * image:3 * image + 3].tolist()
            out[seq, 0] = 1000 * start + 100 * len(refs) + grid[1] * grid[2] + float(p["image_pixels"][a:b].sum())
        out[:, -1] = 1.0
        response.set_result(out)
    def healthy(self):
        return True
    def close(self):
        pass

def create_executor(**kwargs):
    return Executor()
"#,
        );
        let backend = PythonBackend::new_with_dispatch(
            Path::new("."),
            "float32",
            ModelType::Decision,
            0,
            PythonBackendConfig {
                config: Some(
                    r#"{"backend":"_infinity_decide_images_test:create_executor"}"#.into(),
                ),
            },
            serving_limits(),
            Some(ProcessGroupPosition::SINGLE),
        )
        .unwrap();
        let patches = Arc::new(infinity_v3_backend_core::ImagePatches {
            pixels: vec![0.5; 4],
            grid_thw: [1, 2, 2],
            patch_dim: 1,
            merge_size: 1,
        });
        let mut batch = batch();
        batch.multimodal = vec![
            None,
            Some(Arc::new(infinity_v3_backend_core::MultimodalEncoding {
                images: vec![(1, patches)],
                audios: vec![],
                position_ids: [vec![], vec![], vec![]],
                memory: None,
            })),
        ];
        let block = DecisionInput::BlockOptionTokens {
            token_ids: vec![0],
            prefix_length: 1,
            group: None,
        };
        let outputs = backend.decide(batch, vec![block.clone(), block]).unwrap();
        backend.shutdown();
        assert_eq!(outputs[0].logits, [0.0]);
        // start 1, one reference, a 2 x 2 grid, pixel sum 2
        assert_eq!(outputs[1].logits, [1000.0 + 100.0 + 4.0 + 2.0]);
    }

    #[test]
    fn decide_route_passes_laya_markers_and_question_types() {
        let rows = decide(vec![
            DecisionInput::Laya {
                question_type: 1,
                markers: vec![1],
            },
            DecisionInput::Laya {
                question_type: 2,
                markers: vec![0, 1],
            },
        ]);
        assert_eq!(rows, vec![(vec![11.0], 0.5), (vec![20.0, 21.0], 1.5)]);
    }

    #[test]
    fn decide_route_passes_option_tokens() {
        let rows = decide(vec![
            DecisionInput::OptionTokens { token_ids: vec![7] },
            DecisionInput::OptionTokens {
                token_ids: vec![3, 4, 5],
            },
        ]);
        assert_eq!(rows, vec![(vec![7.0], 0.5), (vec![3.0, 4.0, 5.0], 1.5)]);
    }

    #[test]
    fn decide_route_passes_block_prefix_lengths_and_groups() {
        let rows = decide(vec![
            DecisionInput::BlockOptionTokens {
                token_ids: vec![0, 1],
                prefix_length: 1,
                group: Some(42),
            },
            DecisionInput::BlockOptionTokens {
                token_ids: vec![0, 1, 2],
                prefix_length: 2,
                group: None,
            },
        ]);
        // 100 * prefix_length + 1000 * (group + 1) + token; group 42 is renumbered to 0.
        assert_eq!(
            rows,
            vec![
                (vec![1100.0, 1101.0], 0.5),
                (vec![200.0, 201.0, 202.0], 1.5)
            ]
        );
    }

    #[test]
    fn decide_route_passes_clef_fields_in_field_and_option_order() {
        let field = |kind, question, options| infinity_v3_backend_core::ClefField {
            kind,
            question,
            options,
        };
        let rows = decide(vec![
            DecisionInput::Clef {
                fields: vec![field(1, (0, 1), vec![(1, 2)])],
            },
            DecisionInput::Clef {
                fields: vec![
                    field(0, (0, 1), vec![(1, 2), (2, 3)]),
                    field(2, (1, 2), vec![(0, 1)]),
                ],
            },
        ]);
        assert_eq!(
            rows,
            vec![(vec![10112.0], 0.5), (vec![112.0, 123.0, 21201.0], 1.5)]
        );
    }

    #[test]
    fn decide_route_passes_inline_markers_and_option_counts() {
        let rows = decide(vec![
            DecisionInput::InlineOptions {
                markers: vec![1],
                option_counts: vec![2],
            },
            DecisionInput::InlineOptions {
                markers: vec![0, 2],
                option_counts: vec![1, 3],
            },
        ]);
        assert_eq!(
            rows,
            vec![(vec![10.0, 11.0], 0.5), (vec![0.0, 20.0, 21.0, 22.0], 1.5)]
        );
    }

    #[test]
    fn decide_route_accepts_mixed_kinds_and_warmup_probes() {
        let rows = decide(vec![
            DecisionInput::Warmup,
            DecisionInput::OptionTokens {
                token_ids: vec![4, 5],
            },
        ]);
        assert_eq!(rows, vec![(vec![0.0], 0.5), (vec![4.0, 5.0], 1.5)]);
        let backend = decision_backend("ok");
        backend.probe(batch(), &ModelType::Decision).unwrap();
        assert!(backend.embed(batch()).is_err());
        backend.shutdown();
    }

    #[test]
    fn decide_route_rejects_malformed_rows_without_panicking() {
        let inputs = || {
            vec![
                DecisionInput::Laya {
                    question_type: 0,
                    markers: vec![1],
                },
                DecisionInput::OptionTokens {
                    token_ids: vec![1, 2],
                },
            ]
        };
        for mode in ["narrow", "rows"] {
            let backend = decision_backend(mode);
            let result = backend.decide(batch(), inputs());
            assert!(
                matches!(result, Err(BackendError::Inference(_))),
                "{mode}: {result:?}"
            );
            // Metadata that does not match the batch is a request error.
            let result = backend.decide(batch(), inputs().into_iter().take(1).collect());
            assert!(matches!(result, Err(BackendError::Inference(_))));
            assert_eq!(backend.admission.available_permits(), 1);
            backend.shutdown();
        }
    }

    #[test]
    fn capability_discovery_uses_defaults_and_plugin_hook() {
        let default = PythonBackend::discover_capabilities(&config()).unwrap();
        assert_eq!(default, (1, false));
        install_module(
            "_infinity_capability_test",
            r#"
PROTOCOL_VERSION = 1
import json

def create_executor(**kwargs):
    pass

def capabilities(config_json):
    config = json.loads(config_json)
    return {
        "visible_device_count": config.get("devices", 1),
        "supports_replication": config.get("replicate", False),
    }
"#,
        );
        let discovered = PythonBackend::discover_capabilities(&PythonBackendConfig {
            config: Some(
                r#"{"backend":"_infinity_capability_test:create_executor","devices":3,"replicate":true}"#
                    .into(),
            ),
        })
        .unwrap();
        assert_eq!(discovered, (3, true));
        for invalid in ["0", "-1", "true"] {
            assert!(PythonBackend::discover_capabilities(&PythonBackendConfig {
                config: Some(format!(r#"{{"backend":"_infinity_capability_test:create_executor","devices":{invalid}}}"#)),
            }).is_err());
        }
        assert!(PythonBackend::discover_capabilities(&PythonBackendConfig {
            config: Some(
                r#"{"backend":"_infinity_capability_test:create_executor","replicate":"yes"}"#
                    .into()
            ),
        })
        .is_err());
    }
}
