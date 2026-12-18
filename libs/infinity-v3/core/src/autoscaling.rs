//! Load signals for autoscalers that poll every pod frequently, served without rendering the
//! full Prometheus registry.

use std::sync::atomic::{AtomicU64, Ordering};

static INPUT_TOKENS_TOTAL: AtomicU64 = AtomicU64::new(0);

/// Records one tokenized input. The only place input tokens are counted, so the autoscaling
/// counter always equals `infinity_request_input_length_sum`.
pub fn record_input_tokens(tokens: usize) {
    metrics::histogram!("infinity_request_input_length").record(tokens as f64);
    INPUT_TOKENS_TOTAL.fetch_add(tokens as u64, Ordering::Relaxed);
}

/// Cumulative input tokens counted at tokenization since the process started, including inputs
/// of requests that later fail or are dropped. `/tokenize` is not counted.
pub fn input_tokens_total() -> u64 {
    INPUT_TOKENS_TOTAL.load(Ordering::Relaxed)
}
