//! strands-decider prefix_bidir (every layer, no window) on LibTorch Gemma4 versus the
//! strands-decider transformers backend's readout logits (scripts/strands-block-reference.py).
use infinity_backend_libtorch::LibtorchBackend;
use serde::Deserialize;
use std::path::Path;
use text_embeddings_backend_core::{Backend, Batch, DecisionInput, ModelType};

#[derive(Deserialize)]
struct Case {
    state_ids: Vec<u32>,
    question_ids: Vec<u32>,
    k: usize,
    /// bf16(W bf16(h_last))[:k] from strands-decider.
    z: Vec<f32>,
}
#[derive(Deserialize)]
struct Reference {
    model: String,
    cases: Vec<Case>,
}

fn batch(cases: &[&Case]) -> Batch {
    let mut batch = Batch {
        input_ids: vec![],
        token_type_ids: vec![],
        position_ids: vec![],
        cumulative_seq_lengths: vec![0],
        max_length: 0,
        pooled_indices: vec![],
        raw_indices: vec![],
        multimodal: vec![],
        compact_input_ids: None,
        compact_position_ids: None,
        scatter_unfold: None,
        fold_gather: None,
        tokens: vec![],
        offsets: vec![],
    };
    for case in cases {
        let n = case.state_ids.len() + case.question_ids.len();
        batch.input_ids.extend(&case.state_ids);
        batch.input_ids.extend(&case.question_ids);
        batch.token_type_ids.extend(vec![0; n]);
        batch.position_ids.extend(0..n as u32);
        batch
            .cumulative_seq_lengths
            .push(batch.input_ids.len() as u32);
        batch.max_length = batch.max_length.max(n as u32);
    }
    batch
}

fn metadata(cases: &[&Case]) -> Vec<DecisionInput> {
    cases
        .iter()
        .map(|c| DecisionInput::BlockOptionTokens {
            token_ids: (0..c.k as u32).collect(),
            prefix_length: c.state_ids.len(),
            group: None,
        })
        .collect()
}

fn probabilities(z: &[f32]) -> Vec<f32> {
    let s: Vec<f32> = z.iter().map(|v| (v / 30.).tanh() * 30. / 1.502).collect();
    let max = s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = s.iter().map(|v| (v - max).exp()).collect();
    let total: f32 = e.iter().sum();
    e.into_iter().map(|v| v / total).collect()
}

#[test]
#[ignore = "Generate with scripts/strands-block-reference.py and set STRANDS_BLOCK_REFERENCE"]
fn strands_blocks_match_strands_decider() -> Result<(), Box<dyn std::error::Error>> {
    let reference: Reference =
        serde_json::from_slice(&std::fs::read(std::env::var("STRANDS_BLOCK_REFERENCE")?)?)?;
    let device = std::env::var("STRANDS_DEVICE").unwrap_or("cuda:0".into());
    let backend = LibtorchBackend::new(
        Path::new(&reference.model),
        "bfloat16",
        ModelType::Decision,
        &device,
        limits(),
    )?;
    let cases: Vec<_> = reference.cases.iter().collect();
    // Requests share their state: group consecutive cases with equal state ids into one batch,
    // as Infinity's decide_group does, and also run each case alone.
    let mut groups: Vec<Vec<&Case>> = vec![];
    for case in &cases {
        match groups.last_mut() {
            Some(g) if g[0].state_ids == case.state_ids => g.push(case),
            _ => groups.push(vec![case]),
        }
    }
    let (mut n, mut agree, mut dp) = (0usize, 0usize, 0f32);
    let (mut batched_dp, mut batched_max, mut worst) = (0f32, 0f32, 0f32);
    for group in &groups {
        let results = backend.decide(batch(group), metadata(group))?;
        for (result, case) in results.iter().zip(group) {
            assert_eq!(result.logits.len(), case.k);
            let single = backend.decide(batch(&[case]), metadata(&[case]))?;
            let (a, b, c) = (
                probabilities(&result.logits),
                probabilities(&case.z),
                probabilities(&single[0].logits),
            );
            let top = |p: &[f32]| (0..p.len()).max_by(|&i, &j| p[i].total_cmp(&p[j])).unwrap();
            n += 1;
            agree += usize::from(top(&a) == top(&b));
            let d = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (x - y).abs())
                .fold(0., f32::max);
            dp += d;
            worst = worst.max(d);
            // bf16 GEMMs of a different batch shape round differently: bound the mean, report the max.
            let batched = a
                .iter()
                .zip(&c)
                .map(|(x, y)| (x - y).abs())
                .fold(0., f32::max);
            batched_dp += batched;
            batched_max = batched_max.max(batched);
        }
    }
    let (top1, mean) = (agree as f32 / n as f32, dp / n as f32);
    let batched_mean = batched_dp / n as f32;
    eprintln!(
        "strands block parity: {n} questions, top-1 {top1:.4}, mean |dp| {mean:.4}, max |dp| {worst:.4}; \
         batched vs alone mean {batched_mean:.4}, max {batched_max:.4}"
    );
    assert!(n >= 1000 && top1 >= 0.98 && mean <= 0.02);
    assert!(batched_mean <= 0.01);
    Ok(())
}

fn limits() -> text_embeddings_backend_core::ServingLimits {
    text_embeddings_backend_core::ServingLimits::new(40_960, 40_960, None).unwrap()
}
