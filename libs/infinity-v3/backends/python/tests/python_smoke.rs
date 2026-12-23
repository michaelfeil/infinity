use infinity_v3_backend_core::{Backend, Batch, DecisionInput, Embedding, ModelType, Pool};
use infinity_v3_backend_python::{PythonBackend, PythonBackendConfig};
use serial_test::serial;
use std::path::Path;

fn config() -> PythonBackendConfig {
    PythonBackendConfig {
        config: std::env::var("INFINITY_PYTHON_CONFIG").ok(),
        ..Default::default()
    }
}

fn serving_limits() -> infinity_v3_backend_core::ServingLimits {
    infinity_v3_backend_core::ServingLimits::new(16_384, 512, None).unwrap()
}

fn batch() -> Batch {
    Batch {
        multimodal: vec![],
        input_ids: vec![101, 102, 103, 201, 202],
        token_type_ids: vec![0, 0, 0, 0, 0],
        position_ids: vec![0, 1, 2, 0, 1],
        cumulative_seq_lengths: vec![0, 3, 5],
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
#[serial]
fn configured_backend_returns_embeddings() {
    let Ok(model) = std::env::var("INFINITY_PYTHON_SMOKE_MODEL") else {
        return;
    };
    let backend = PythonBackend::new(
        Path::new(&model),
        "bfloat16",
        ModelType::Embedding(Pool::Mean),
        0,
        config(),
        serving_limits(),
    )
    .unwrap();
    backend.health().unwrap();
    let embeddings = backend.embed(batch()).unwrap();
    assert_eq!(embeddings.len(), 2);
    for index in 0..2 {
        let Embedding::Shared(values) = &embeddings[&index] else {
            panic!("expected pooled embedding for row {index}");
        };
        assert!(!values.is_empty());
        assert!(values.iter().all(|value| value.is_finite()));
    }
    backend.shutdown();
}

#[test]
#[serial]
fn configured_backend_returns_classifier_rows() {
    let Ok(model) = std::env::var("INFINITY_PYTHON_CLASSIFIER_MODEL") else {
        return;
    };
    let backend = PythonBackend::new(
        Path::new(&model),
        "bfloat16",
        ModelType::Classifier,
        0,
        config(),
        serving_limits(),
    )
    .unwrap();
    let predictions = backend.predict(batch()).unwrap();
    assert_eq!(predictions.len(), 2);
    assert!(predictions.values().all(|row| row.len() >= 2));
    backend.shutdown();
}

#[test]
#[serial]
fn configured_backend_returns_decision_rows() {
    let Ok(model) = std::env::var("INFINITY_PYTHON_DECISION_MODEL") else {
        return;
    };
    let backend = PythonBackend::new(
        Path::new(&model),
        "bfloat16",
        ModelType::Decision,
        0,
        config(),
        serving_limits(),
    )
    .unwrap();
    let mut batch = batch();
    batch.pooled_indices.clear();
    let outputs = backend
        .decide(
            batch,
            vec![
                DecisionInput::OptionTokens {
                    token_ids: vec![7, 8, 9],
                },
                DecisionInput::Warmup,
            ],
        )
        .unwrap();
    assert_eq!(outputs.len(), 2);
    assert_eq!(outputs[0].logits.len(), 3);
    assert_eq!(outputs[1].logits.len(), 1);
    assert!(outputs
        .iter()
        .all(|o| o.logits.iter().all(|v| v.is_finite()) && o.action_probability.is_finite()));
    backend.shutdown();
}
