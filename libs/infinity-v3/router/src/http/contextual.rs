//! Perplexity contextual embeddings (`pplx_contextual_qwen3_5`): each document's chunks are
//! encoded together and pooled per chunk, following the public Perplexity v2 `/v1/embeddings`
//! contract. The backend returns projected token rows; chunk pooling and the model's int8
//! quantization happen here because only the router knows each chunk's token span.
use super::response_format::Json;
use super::types::{
    OpenAICompatErrorResponse, OpenAICompatUsage, OpenAIEncodingFormat, OpenAIInput,
};
use crate::{ErrorResponse, ErrorType, Info, ResponseMetadata};
use anyhow::Context;
use axum::http::{HeaderMap, StatusCode};
use base64::{engine::general_purpose::STANDARD, Engine};
use futures::future::join_all;
use infinity_v3_backend::result_memory::{RequestResults, REQUEST_RESULTS};
use infinity_v3_backend::SharedF32;
use infinity_v3_core::infer::Infer;
use infinity_v3_core::input::EmbeddingInput;
use infinity_v3_core::tokenization::EncodingInput;
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::atomic::AtomicUsize;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokenizers::{Tokenizer, TruncationDirection};
use utoipa::ToSchema;

/// Perplexity serves this model family with a 32K-token document limit.
pub(crate) const MAX_INPUT_LENGTH: usize = 32768;
/// Matryoshka width shared by every model in the family.
const SHARED_WIDTH: usize = 1024;

#[derive(Deserialize)]
struct ContextualConfig {
    query_prefix: String,
    document_prefix: String,
    boundary_marker: String,
    embedding_dim: usize,
}

pub(crate) struct Contextual {
    tokenizer: Tokenizer,
    query_prefix: u32,
    document_prefix: String,
    boundary_marker: String,
    width: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize, ToSchema, Default)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ContextualInputType {
    Query,
    #[default]
    Document,
}

#[derive(Serialize, ToSchema)]
#[serde(untagged)]
pub(crate) enum ContextualVector {
    Float(Vec<f32>),
    Base64(String),
}

#[derive(Serialize, ToSchema)]
pub(crate) struct ContextualChunkEmbedding {
    #[schema(example = "embedding")]
    pub object: &'static str,
    #[schema(example = "0")]
    pub index: usize,
    pub embedding: ContextualVector,
}

/// A chunked document returns one embedding per chunk; a plain string returns one embedding.
#[derive(Serialize, ToSchema)]
#[serde(untagged)]
pub(crate) enum ContextualEmbedding {
    Chunks {
        #[schema(example = "list")]
        object: &'static str,
        #[schema(example = "0")]
        index: usize,
        data: Vec<ContextualChunkEmbedding>,
    },
    Single(ContextualChunkEmbedding),
}

#[derive(Serialize, ToSchema)]
pub(crate) struct ContextualResponse {
    #[schema(example = "list")]
    pub object: &'static str,
    pub data: Vec<ContextualEmbedding>,
    #[schema(example = "perplexity-ai/pplx-embed-v2-context-0.6b")]
    pub model: String,
    pub usage: OpenAICompatUsage,
}

/// Submitted token IDs plus the token span of each chunk. A query pools its whole sequence.
struct Prepared {
    ids: Vec<u32>,
    spans: Vec<(usize, usize)>,
    chunked: bool,
}

fn invalid(message: impl Into<String>) -> ErrorResponse {
    ErrorResponse {
        error: message.into(),
        error_type: ErrorType::Validation,
        available_tiers: None,
    }
}

fn empty(message: impl Into<String>) -> ErrorResponse {
    ErrorResponse {
        error: message.into(),
        error_type: ErrorType::Empty,
        available_tiers: None,
    }
}

impl Contextual {
    /// Return the contextual adapter for a `pplx_contextual_qwen3_5` checkpoint.
    pub(crate) fn load(model_root: &Path, mut tokenizer: Tokenizer) -> anyhow::Result<Self> {
        let config: ContextualConfig = serde_json::from_slice(
            &std::fs::read(model_root.join("config.json")).context("`config.json` not found")?,
        )
        .context("Contextual config requires prefixes, boundary_marker and embedding_dim")?;
        anyhow::ensure!(
            config.embedding_dim >= SHARED_WIDTH,
            "Contextual embedding_dim must be at least {SHARED_WIDTH}"
        );
        // The reference tokenizes with split_special_tokens=True: prefix, separator and any
        // special-token literal in chunk text are encoded as ordinary text.
        tokenizer.set_encode_special_tokens(true);
        tokenizer
            .with_truncation(None)
            .map_err(|error| anyhow::anyhow!("Could not disable truncation: {error}"))?;
        // Only the query prefix enters as its special-token ID.
        let query_prefix = tokenizer
            .token_to_id(&config.query_prefix)
            .context("Contextual query prefix is not a tokenizer token")?;
        Ok(Self {
            tokenizer,
            query_prefix,
            document_prefix: config.document_prefix,
            boundary_marker: config.boundary_marker,
            width: config.embedding_dim,
        })
    }

    fn encode(&self, text: &str) -> Result<tokenizers::Encoding, ErrorResponse> {
        self.tokenizer
            .encode_char_offsets(text, true)
            .map_err(|error| ErrorResponse {
                error: error.to_string(),
                error_type: ErrorType::Tokenizer,
                available_tiers: None,
            })
    }

    fn query(&self, text: &str) -> Result<Prepared, ErrorResponse> {
        if text.is_empty() {
            return Err(empty("Queries cannot be empty"));
        }
        let encoding = self.encode(text)?;
        let mut ids = Vec::with_capacity(encoding.len() + 1);
        ids.push(self.query_prefix);
        ids.extend_from_slice(encoding.get_ids());
        let length = ids.len();
        Ok(Prepared {
            ids,
            spans: vec![(0, length)],
            chunked: false,
        })
    }

    /// Join chunks after the document prefix with the boundary marker, then select each chunk's
    /// tokens as those whose character offsets overlap its text, as the reference does.
    fn document(&self, chunks: &[String], chunked: bool) -> Result<Prepared, ErrorResponse> {
        if chunks.is_empty() {
            return Err(empty("Documents must contain at least one chunk"));
        }
        let capacity = self.document_prefix.len()
            + chunks.iter().map(String::len).sum::<usize>()
            + self.boundary_marker.len() * (chunks.len() - 1);
        let mut text = String::with_capacity(capacity);
        text.push_str(&self.document_prefix);
        let marker = self.boundary_marker.chars().count();
        let mut cursor = self.document_prefix.chars().count();
        let mut characters = Vec::with_capacity(chunks.len());
        for (index, chunk) in chunks.iter().enumerate() {
            if chunk.is_empty() {
                return Err(empty("Chunks cannot be empty"));
            }
            if index > 0 {
                text.push_str(&self.boundary_marker);
                cursor += marker;
            }
            let length = chunk.chars().count();
            characters.push((cursor, cursor + length));
            text.push_str(chunk);
            cursor += length;
        }
        let encoding = self.encode(&text)?;
        // Offsets are monotonic, so each chunk's overlapping tokens form one contiguous range.
        let tokens: Vec<(usize, (usize, usize))> = encoding
            .get_offsets()
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, (start, end))| end > start)
            .collect();
        let mut spans = Vec::with_capacity(chunks.len());
        for (index, (start, end)) in characters.into_iter().enumerate() {
            let first = tokens.partition_point(|(_, (_, token_end))| *token_end <= start);
            let last = tokens.partition_point(|(_, (token_start, _))| *token_start < end);
            if first >= last {
                return Err(invalid(format!("Chunk {index} produced no tokens")));
            }
            spans.push((tokens[first].0, tokens[last - 1].0 + 1));
        }
        Ok(Prepared {
            ids: encoding.get_ids().to_vec(),
            spans,
            chunked,
        })
    }

    fn prepare(
        &self,
        input: OpenAIInput,
        input_type: ContextualInputType,
    ) -> Result<Vec<Prepared>, ErrorResponse> {
        let texts = match input {
            OpenAIInput::Chunks(documents) => {
                if input_type == ContextualInputType::Query {
                    return Err(invalid("Queries must be strings, not chunk lists"));
                }
                return documents
                    .iter()
                    .map(|chunks| self.document(chunks, true))
                    .collect();
            }
            OpenAIInput::Embedding(EmbeddingInput::Text(text)) => vec![text],
            OpenAIInput::Embedding(EmbeddingInput::TextBatch(texts)) => texts,
            // `[[]]` parses as an empty token batch; for this model it is an empty document.
            OpenAIInput::Embedding(EmbeddingInput::TokenIdsBatch(batch))
                if batch.iter().all(Vec::is_empty) =>
            {
                return Err(empty("Documents must contain at least one chunk"))
            }
            OpenAIInput::Embedding(_) => {
                return Err(invalid(
                    "Contextual models accept strings or lists of chunk strings",
                ))
            }
        };
        texts
            .into_iter()
            .map(|text| match input_type {
                ContextualInputType::Query => self.query(&text),
                ContextualInputType::Document => self.document(std::slice::from_ref(&text), false),
            })
            .collect()
    }

    /// Resolve the requested Matryoshka width: the full width or the family's shared width.
    fn dimensions(&self, requested: Option<usize>) -> Result<usize, ErrorResponse> {
        match requested {
            None => Ok(self.width),
            Some(width) if width == self.width || width == SHARED_WIDTH => Ok(width),
            Some(width) if self.width == SHARED_WIDTH => Err(invalid(format!(
                "dimensions must be {SHARED_WIDTH}; got {width}"
            ))),
            Some(width) => Err(invalid(format!(
                "dimensions must be {} or {SHARED_WIDTH}; got {width}",
                self.width
            ))),
        }
    }
}

/// Mean-pool each span in FP32, then apply the checkpoint's `round(tanh(x) * 127)` quantization.
/// The bias-free projection commutes with the mean, so pooling projected rows matches the reference.
fn pool(
    rows: &[SharedF32],
    spans: &[(usize, usize)],
    width: usize,
) -> Result<Vec<Vec<i8>>, ErrorResponse> {
    spans
        .iter()
        .map(|&(start, end)| {
            let span = rows.get(start..end).ok_or_else(|| ErrorResponse {
                error: "Backend returned fewer token rows than submitted".into(),
                error_type: ErrorType::Backend,
                available_tiers: None,
            })?;
            let mut sum = vec![0f32; width];
            for row in span {
                let row = row.get(..width).ok_or_else(|| ErrorResponse {
                    error: "Backend token rows are narrower than embedding_dim".into(),
                    error_type: ErrorType::Backend,
                    available_tiers: None,
                })?;
                for (total, value) in sum.iter_mut().zip(row) {
                    *total += value;
                }
            }
            // A float-to-int cast maps NaN to 0, which would return a plausible vector.
            if sum.iter().any(|total| !total.is_finite()) {
                return Err(ErrorResponse {
                    error: "Backend returned non-finite token embeddings".into(),
                    error_type: ErrorType::Backend,
                    available_tiers: None,
                });
            }
            let count = span.len() as f32;
            // torch.round rounds half to even.
            Ok(sum
                .into_iter()
                .map(|total| {
                    ((total / count).tanh() * 127.0)
                        .round_ties_even()
                        .clamp(-128.0, 127.0) as i8
                })
                .collect())
        })
        .collect()
}

fn encode(vector: &[i8], format: OpenAIEncodingFormat) -> Result<ContextualVector, ErrorResponse> {
    match format {
        OpenAIEncodingFormat::Float => Ok(ContextualVector::Float(
            vector.iter().map(|&value| f32::from(value)).collect(),
        )),
        OpenAIEncodingFormat::Base64Int8 => Ok(ContextualVector::Base64(
            STANDARD.encode(vector.iter().map(|&value| value as u8).collect::<Vec<_>>()),
        )),
        // One bit per dimension, MSB first: positive values are 1.
        OpenAIEncodingFormat::Base64Binary => {
            let mut bits = vec![0u8; vector.len().div_ceil(8)];
            for (index, &value) in vector.iter().enumerate() {
                if value > 0 {
                    bits[index / 8] |= 0x80 >> (index % 8);
                }
            }
            Ok(ContextualVector::Base64(STANDARD.encode(bits)))
        }
        OpenAIEncodingFormat::Base64 | OpenAIEncodingFormat::Tensor => Err(invalid(
            "Contextual models support base64_int8, base64_binary and float encodings",
        )),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn embed(
    contextual: Arc<Contextual>,
    infer: Infer,
    info: Info,
    input: OpenAIInput,
    input_type: Option<ContextualInputType>,
    encoding_format: Option<OpenAIEncodingFormat>,
    dimensions: Option<usize>,
) -> Result<(HeaderMap, Json<ContextualResponse>), (StatusCode, Json<OpenAICompatErrorResponse>)> {
    let start_time = Instant::now();
    let service_tier = infer.service_tier();
    let input_type =
        input_type.ok_or_else(|| invalid("input_type is required: `query` or `document`"))?;
    let format = encoding_format.unwrap_or(OpenAIEncodingFormat::Base64Int8);
    let width = contextual.dimensions(dimensions)?;
    let documents = match &input {
        OpenAIInput::Chunks(documents) => documents.len(),
        OpenAIInput::Embedding(EmbeddingInput::TextBatch(texts)) => texts.len(),
        OpenAIInput::Embedding(_) => 1,
    };
    if documents > info.max_client_batch_size {
        Err(invalid(format!(
            "batch size {documents} > maximum allowed batch size {}",
            info.max_client_batch_size
        )))?;
    }
    let compute_chars = match &input {
        OpenAIInput::Chunks(documents) => documents
            .iter()
            .flatten()
            .map(|chunk| chunk.chars().count())
            .sum(),
        OpenAIInput::Embedding(EmbeddingInput::Text(text)) => text.chars().count(),
        OpenAIInput::Embedding(EmbeddingInput::TextBatch(texts)) => {
            texts.iter().map(|text| text.chars().count()).sum()
        }
        OpenAIInput::Embedding(_) => 0,
    };
    let tokenization_started = Instant::now();
    let prepared = tokio::task::spawn_blocking({
        let contextual = contextual.clone();
        move || contextual.prepare(input, input_type)
    })
    .await
    .map_err(|error| ErrorResponse {
        error: error.to_string(),
        error_type: ErrorType::Tokenizer,
        available_tiers: None,
    })??;
    let tokenization = tokenization_started.elapsed();
    if prepared.is_empty() {
        Err(empty("`input` cannot be empty"))?;
    }
    let batch_counter = (prepared.len() > 1).then(|| Arc::new(AtomicUsize::new(prepared.len())));
    let futures = prepared.iter().map(|item| {
        let infer = infer.clone();
        let batch_counter = batch_counter.clone();
        let ids = item.ids.clone();
        let spans = &item.spans;
        let width = contextual.width;
        async move {
            let permit = infer.acquire_permit().await;
            // A per-document owner takes the native result lease, so each token matrix is
            // released once its chunk means exist rather than when the response is sent.
            let result = REQUEST_RESULTS
                .scope(
                    Arc::new(RequestResults::default()),
                    infer.embed_all(
                        EncodingInput::Ids(ids),
                        false,
                        TruncationDirection::Right,
                        None,
                        permit,
                        batch_counter,
                    ),
                )
                .await
                .map_err(ErrorResponse::from)?;
            Ok::<_, ErrorResponse>((pool(&result.results, spans, width)?, result.metadata))
        }
    });
    let results = join_all(futures)
        .await
        .into_iter()
        .collect::<Result<Vec<_>, ErrorResponse>>()?;

    let (mut queue, mut inference, mut compute_tokens) = (Duration::ZERO, Duration::ZERO, 0);
    let mut data = Vec::with_capacity(results.len());
    for (index, (item, (vectors, metadata))) in prepared.iter().zip(results).enumerate() {
        queue += metadata.queue;
        inference += metadata.inference;
        compute_tokens += metadata.prompt_tokens;
        let mut chunks = vectors
            .iter()
            .enumerate()
            .map(|(chunk, vector)| {
                Ok(ContextualChunkEmbedding {
                    object: "embedding",
                    index: if item.chunked { chunk } else { index },
                    embedding: encode(&vector[..width], format)?,
                })
            })
            .collect::<Result<Vec<_>, ErrorResponse>>()?;
        data.push(if item.chunked {
            ContextualEmbedding::Chunks {
                object: "list",
                index,
                data: chunks,
            }
        } else {
            ContextualEmbedding::Single(chunks.remove(0))
        });
    }
    let count = data.len() as u32;
    let metadata = ResponseMetadata::new(
        compute_chars,
        compute_tokens,
        start_time,
        tokenization,
        queue / count,
        inference / count,
        service_tier,
    );
    metadata.record_span(&tracing::Span::current());
    metadata.record_metrics(&info.model_id);
    Ok((
        HeaderMap::from(metadata),
        Json(ContextualResponse {
            object: "list",
            data,
            model: info.model_id.clone(),
            usage: OpenAICompatUsage {
                prompt_tokens: compute_tokens,
                total_tokens: compute_tokens,
            },
        }),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_finite_token_rows_fail_instead_of_returning_zeros() {
        let rows: Vec<SharedF32> = vec![vec![f32::NAN, 1.0].into(), vec![0.5, 1.0].into()];
        assert!(pool(&rows, &[(0, 2)], 2).is_err());
        let rows: Vec<SharedF32> = vec![vec![0.5, -0.5].into()];
        let Ok(pooled) = pool(&rows, &[(0, 1)], 2) else {
            panic!("finite rows must pool")
        };
        assert_eq!(pooled, vec![vec![59, -59]]);
    }

    #[test]
    fn binary_encoding_packs_sign_bits_msb_first() {
        let Ok(ContextualVector::Base64(encoded)) = encode(
            &[1, -1, 0, 5, -3, 2, 7, -8, 9],
            OpenAIEncodingFormat::Base64Binary,
        ) else {
            panic!("binary encoding must produce base64")
        };
        assert_eq!(
            STANDARD.decode(encoded).unwrap(),
            vec![0b1001_0110, 0b1000_0000]
        );
    }
}
