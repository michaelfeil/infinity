use crate::envelope::OutputSnapshot;
use crate::images::ImageTables;
use infinity_v3_backend_core::{
    result_memory, BackendError, Batch, DecisionInput, DecisionOutput, Embedding, Embeddings,
    Predictions, SharedF32,
};
use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

/// Rectangular input derived from the packed core batch. Accelerator plugins may
/// compile per shape, so one padded width is preferable to ragged rows.
#[derive(Debug, Clone)]
pub(crate) struct PaddedInputs {
    pub batch_size: usize,
    pub seq_len: usize,
    pub input_ids: Vec<i64>,
    pub attention_mask: Vec<i64>,
    pub token_type_ids: Vec<i64>,
    pub position_ids: Vec<i64>,
    pub lengths: Vec<i64>,
    pub pooled_indices: Vec<i64>,
    pub raw_indices: Vec<i64>,
    /// Typed decision metadata and the unpadded token layout; `decide` only.
    pub decision: Option<DecisionPayload>,
}

/// Keeps the Rust input buffers alive while queued numpy views reference them.
#[pyclass]
struct PaddedInputOwner {
    _inputs: Arc<PaddedInputs>,
}

impl PaddedInputs {
    pub(crate) fn to_python<'py>(
        self: &Arc<Self>,
        py: Python<'py>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let owner = Bound::new(
            py,
            PaddedInputOwner {
                _inputs: self.clone(),
            },
        )?
        .into_any();
        let payload = PyDict::new(py);
        payload.set_item("batch_size", self.batch_size)?;
        payload.set_item("seq_len", self.seq_len)?;
        for (name, values) in [
            ("input_ids", &self.input_ids),
            ("attention_mask", &self.attention_mask),
            ("token_type_ids", &self.token_type_ids),
            ("position_ids", &self.position_ids),
            ("lengths", &self.lengths),
            ("pooled_indices", &self.pooled_indices),
            ("raw_indices", &self.raw_indices),
        ] {
            set_view(&payload, &owner, name, values.as_slice())?;
        }
        if let Some(decision) = &self.decision {
            for (name, values) in decision.columns() {
                set_view(&payload, &owner, name, values)?;
            }
            // SAFETY: the NumPy base owns the immutable Rust buffer.
            let pixels = unsafe {
                PyArray1::borrow_from_array(
                    &numpy::ndarray::ArrayView1::from(decision.images.pixels.as_slice()),
                    owner.clone(),
                )
            };
            payload.set_item("image_pixels", pixels)?;
        }
        Ok(payload)
    }

    fn raw_row_count(&self) -> Result<usize, BackendError> {
        self.raw_indices.iter().try_fold(0usize, |total, &index| {
            let index = usize::try_from(index)
                .map_err(|_| BackendError::Inference("raw index is negative".into()))?;
            let length = self
                .lengths
                .get(index)
                .copied()
                .ok_or_else(|| BackendError::Inference("raw index is out of range".into()))?;
            let length = usize::try_from(length)
                .map_err(|_| BackendError::Inference("sequence length is negative".into()))?;
            total
                .checked_add(length)
                .ok_or_else(|| BackendError::Inference("raw output row count overflow".into()))
        })
    }
}

/// Add a read-only numpy view of `values`; `owner` keeps the Rust buffer alive.
fn set_view<'py>(
    payload: &Bound<'py, PyDict>,
    owner: &Bound<'py, PyAny>,
    name: &str,
    values: &[i64],
) -> PyResult<()> {
    // SAFETY: the NumPy base owns the immutable Rust buffers.
    let view = unsafe {
        PyArray1::borrow_from_array(&numpy::ndarray::ArrayView1::from(values), owner.clone())
    };
    payload.set_item(name, view)
}

fn validate_text_layout(batch: &Batch) -> Result<(), BackendError> {
    if batch.multimodal.iter().any(Option::is_some) {
        return Err(BackendError::Inference(
            "Python backend does not support multimodal inputs".into(),
        ));
    }
    if batch.compact_input_ids.is_some()
        || batch.compact_position_ids.is_some()
        || batch.fold_gather.is_some()
        || batch.scatter_unfold.is_some()
    {
        return Err(BackendError::Inference(
            "Python backend does not support folded/compact token layouts".into(),
        ));
    }
    Ok(())
}

/// Text inputs may borrow the local Batch or the aligned request loan.
pub(crate) struct PackedInputs<'a> {
    pub input_ids: &'a [u32],
    pub token_type_ids: &'a [u32],
    pub position_ids: &'a [u32],
    pub cumulative_seq_lengths: &'a [u32],
    pub pooled_indices: &'a [u32],
    pub raw_indices: &'a [u32],
}

impl<'a> PackedInputs<'a> {
    /// Text arrays of a decision batch, whose images travel separately (`ImageTables`).
    pub(crate) fn for_decision(batch: &'a Batch) -> Result<Self, BackendError> {
        if batch.compact_input_ids.is_some()
            || batch.compact_position_ids.is_some()
            || batch.fold_gather.is_some()
            || batch.scatter_unfold.is_some()
        {
            return Err(BackendError::Inference(
                "Python backend does not support folded/compact token layouts".into(),
            ));
        }
        Ok(Self {
            input_ids: &batch.input_ids,
            token_type_ids: &batch.token_type_ids,
            position_ids: &batch.position_ids,
            cumulative_seq_lengths: &batch.cumulative_seq_lengths,
            pooled_indices: &batch.pooled_indices,
            raw_indices: &batch.raw_indices,
        })
    }
}

impl<'a> TryFrom<&'a Batch> for PackedInputs<'a> {
    type Error = BackendError;

    fn try_from(batch: &'a Batch) -> Result<Self, Self::Error> {
        validate_text_layout(batch)?;
        Ok(Self {
            input_ids: &batch.input_ids,
            token_type_ids: &batch.token_type_ids,
            position_ids: &batch.position_ids,
            cumulative_seq_lengths: &batch.cumulative_seq_lengths,
            pooled_indices: &batch.pooled_indices,
            raw_indices: &batch.raw_indices,
        })
    }
}

pub(crate) fn pad_batch(batch: &Batch) -> Result<PaddedInputs, BackendError> {
    PackedInputs::try_from(batch)?.pad()
}

impl PackedInputs<'_> {
    pub(crate) fn pad(self) -> Result<PaddedInputs, BackendError> {
        let Self {
            input_ids,
            token_type_ids,
            position_ids,
            cumulative_seq_lengths: offsets,
            pooled_indices,
            raw_indices,
        } = self;
        let invalid = |message: &str| BackendError::Inference(message.into());
        if offsets.len() < 2 || offsets.first() != Some(&0) {
            return Err(invalid(
                "Python backend requires sequences with offsets starting at zero",
            ));
        }
        let tokens = input_ids.len();
        if token_type_ids.len() != tokens || position_ids.len() != tokens {
            return Err(invalid("Python backend batch tensor lengths disagree"));
        }
        let batch_size = offsets.len() - 1;
        let lengths = offsets
            .windows(2)
            .map(|range| {
                range[1]
                    .checked_sub(range[0])
                    .filter(|_| range[1] as usize <= tokens)
                    .map(i64::from)
                    .ok_or_else(|| invalid("Python backend batch cumulative lengths are invalid"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let seq_len = lengths.iter().copied().max().unwrap_or_default() as usize;
        if seq_len == 0 {
            return Err(invalid("Python backend batch contains an empty sequence"));
        }
        if pooled_indices
            .iter()
            .chain(raw_indices)
            .any(|&index| index as usize >= batch_size)
        {
            return Err(invalid("Python backend output index is out of range"));
        }
        let total = batch_size
            .checked_mul(seq_len)
            .ok_or_else(|| invalid("Python backend padded batch size overflow"))?;
        let [mut ids, mut types, mut positions, mut attention_mask] =
            [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for values in [&mut ids, &mut types, &mut positions, &mut attention_mask] {
            values
                .try_reserve_exact(total)
                .map_err(|error| BackendError::Overloaded(error.to_string()))?;
        }
        for range in offsets.windows(2) {
            let start = range[0] as usize;
            let end = range[1] as usize;
            let row_start = attention_mask.len();
            let row_end = row_start + seq_len;
            // Offsets and all three source lengths were validated above.
            for (src, dst) in [
                (input_ids, &mut ids),
                (token_type_ids, &mut types),
                (position_ids, &mut positions),
            ] {
                dst.extend(src[start..end].iter().copied().map(i64::from));
                dst.resize(row_end, 0);
            }
            attention_mask.resize(row_start + (end - start), 1);
            attention_mask.resize(row_end, 0);
        }
        Ok(PaddedInputs {
            batch_size,
            seq_len,
            input_ids: ids,
            attention_mask,
            token_type_ids: types,
            position_ids: positions,
            lengths,
            pooled_indices: pooled_indices.iter().copied().map(i64::from).collect(),
            raw_indices: raw_indices.iter().copied().map(i64::from).collect(),
            decision: None,
        })
    }

    /// Pad the batch and attach typed-decision metadata plus the unpadded token layout.
    pub(crate) fn pad_decision(self, arrays: DecisionArrays) -> Result<PaddedInputs, BackendError> {
        let (input_ids, token_type_ids, position_ids, offsets) = (
            self.input_ids,
            self.token_type_ids,
            self.position_ids,
            self.cumulative_seq_lengths,
        );
        let mut padded = self.pad()?;
        if arrays.rows() != padded.batch_size {
            return Err(BackendError::Inference(format!(
                "Python backend received {} decision inputs for {} sequences",
                arrays.rows(),
                padded.batch_size
            )));
        }
        let counts = arrays.expected_counts()?;
        let output_counts = counts
            .iter()
            .map(|&count| to_i64(count))
            .collect::<Result<Vec<_>, _>>()?;
        padded.decision = Some(DecisionPayload {
            arrays,
            counts,
            output_counts,
            packed_input_ids: widen(input_ids)?,
            packed_token_type_ids: widen(token_type_ids)?,
            packed_position_ids: widen(position_ids)?,
            cumulative_seq_lengths: widen(offsets)?,
            images: ImageTables::default(),
        });
        Ok(padded)
    }

    /// `pad_decision` plus the batch's images.
    pub(crate) fn pad_decision_with_images(
        self,
        arrays: DecisionArrays,
        images: ImageTables,
    ) -> Result<PaddedInputs, BackendError> {
        let rows = arrays.rows();
        images.validate(rows)?;
        let mut padded = self.pad_decision(arrays)?;
        if let Some(decision) = padded.decision.as_mut() {
            decision.images = images;
        }
        Ok(padded)
    }
}

fn widen(values: &[u32]) -> Result<Vec<i64>, BackendError> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(values.len())
        .map_err(|error| BackendError::Overloaded(error.to_string()))?;
    result.extend(values.iter().copied().map(i64::from));
    Ok(result)
}

fn to_i64(value: usize) -> Result<i64, BackendError> {
    i64::try_from(value)
        .map_err(|_| BackendError::Inference("Python backend decision metadata overflow".into()))
}

/// Number of `DecisionArrays` columns.
pub(crate) const DECISION_COLUMNS: usize = 13;

/// Flat, kind-tagged encoding of a batch of `DecisionInput`s in sequence order.
/// Kind codes match the LibTorch backend. Ragged lists use CSR offsets with
/// `rows + 1` entries; span lists hold `[start, end]` pairs. Groups are
/// renumbered per batch in first-appearance order, with -1 for no group.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct DecisionArrays {
    pub kinds: Vec<i64>,
    /// Laya question type; 0 for other kinds.
    pub question_types: Vec<i64>,
    /// Block prefix length; 0 for other kinds.
    pub prefix_lengths: Vec<i64>,
    pub groups: Vec<i64>,
    pub marker_offsets: Vec<i64>,
    /// Laya and InlineOptions sequence-relative marker positions.
    pub markers: Vec<i64>,
    pub token_offsets: Vec<i64>,
    /// OptionTokens / BlockOptionTokens token IDs; InlineOptions option counts.
    pub token_ids: Vec<i64>,
    /// Clef: per-row offsets into the field table.
    pub field_offsets: Vec<i64>,
    pub field_kinds: Vec<i64>,
    pub field_question_spans: Vec<i64>,
    /// Per-field offsets (in options) into `option_spans`; `fields + 1` entries.
    pub option_offsets: Vec<i64>,
    pub option_spans: Vec<i64>,
}

impl DecisionArrays {
    pub(crate) const LAYA: i64 = 0;
    pub(crate) const OPTION_TOKENS: i64 = 1;
    pub(crate) const CLEF: i64 = 2;
    pub(crate) const WARMUP: i64 = 3;
    pub(crate) const BLOCK_OPTION_TOKENS: i64 = 4;
    pub(crate) const INLINE_OPTIONS: i64 = 5;

    pub(crate) fn new(inputs: &[DecisionInput]) -> Result<Self, BackendError> {
        let mut arrays = Self {
            marker_offsets: vec![0],
            token_offsets: vec![0],
            field_offsets: vec![0],
            option_offsets: vec![0],
            ..Self::default()
        };
        let mut groups = HashMap::new();
        for input in inputs {
            let (mut question_type, mut prefix_length, mut group) = (0, 0, -1);
            let kind = match input {
                DecisionInput::Laya {
                    question_type: value,
                    markers,
                } => {
                    question_type = to_i64(*value)?;
                    arrays.push_markers(markers)?;
                    Self::LAYA
                }
                DecisionInput::OptionTokens { token_ids } => {
                    arrays
                        .token_ids
                        .extend(token_ids.iter().copied().map(i64::from));
                    Self::OPTION_TOKENS
                }
                DecisionInput::Clef { fields } => {
                    for field in fields {
                        arrays.field_kinds.push(to_i64(field.kind)?);
                        arrays.field_question_spans.push(to_i64(field.question.0)?);
                        arrays.field_question_spans.push(to_i64(field.question.1)?);
                        for &(start, end) in &field.options {
                            arrays.option_spans.push(to_i64(start)?);
                            arrays.option_spans.push(to_i64(end)?);
                        }
                        arrays
                            .option_offsets
                            .push(to_i64(arrays.option_spans.len() / 2)?);
                    }
                    Self::CLEF
                }
                DecisionInput::Warmup => Self::WARMUP,
                DecisionInput::BlockOptionTokens {
                    token_ids,
                    prefix_length: value,
                    group: value_group,
                } => {
                    prefix_length = to_i64(*value)?;
                    if let Some(id) = value_group {
                        let next = to_i64(groups.len())?;
                        group = *groups.entry(*id).or_insert(next);
                    }
                    arrays
                        .token_ids
                        .extend(token_ids.iter().copied().map(i64::from));
                    Self::BLOCK_OPTION_TOKENS
                }
                DecisionInput::InlineOptions {
                    markers,
                    option_counts,
                } => {
                    arrays.push_markers(markers)?;
                    for &count in option_counts {
                        arrays.token_ids.push(to_i64(count)?);
                    }
                    Self::INLINE_OPTIONS
                }
            };
            arrays.kinds.push(kind);
            arrays.question_types.push(question_type);
            arrays.prefix_lengths.push(prefix_length);
            arrays.groups.push(group);
            arrays.marker_offsets.push(to_i64(arrays.markers.len())?);
            arrays.token_offsets.push(to_i64(arrays.token_ids.len())?);
            arrays.field_offsets.push(to_i64(arrays.field_kinds.len())?);
        }
        Ok(arrays)
    }

    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(crate) fn warmup(rows: usize) -> Result<Self, BackendError> {
        Self::new(&vec![DecisionInput::Warmup; rows])
    }

    fn push_markers(&mut self, markers: &[usize]) -> Result<(), BackendError> {
        for &marker in markers {
            self.markers.push(to_i64(marker)?);
        }
        Ok(())
    }

    pub(crate) fn rows(&self) -> usize {
        self.kinds.len()
    }

    /// Fixed column order shared by the Python payload and the IPC frame.
    pub(crate) fn columns(&self) -> [(&'static str, &[i64]); DECISION_COLUMNS] {
        [
            ("kinds", self.kinds.as_slice()),
            ("question_types", self.question_types.as_slice()),
            ("prefix_lengths", self.prefix_lengths.as_slice()),
            ("groups", self.groups.as_slice()),
            ("marker_offsets", self.marker_offsets.as_slice()),
            ("markers", self.markers.as_slice()),
            ("token_offsets", self.token_offsets.as_slice()),
            ("token_ids", self.token_ids.as_slice()),
            ("field_offsets", self.field_offsets.as_slice()),
            ("field_kinds", self.field_kinds.as_slice()),
            ("field_question_spans", self.field_question_spans.as_slice()),
            ("option_offsets", self.option_offsets.as_slice()),
            ("option_spans", self.option_spans.as_slice()),
        ]
    }

    /// Inverse of `columns`.
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
    pub(crate) fn from_columns(columns: [Vec<i64>; DECISION_COLUMNS]) -> Self {
        let [kinds, question_types, prefix_lengths, groups, marker_offsets, markers, token_offsets, token_ids, field_offsets, field_kinds, field_question_spans, option_offsets, option_spans] =
            columns;
        Self {
            kinds,
            question_types,
            prefix_lengths,
            groups,
            marker_offsets,
            markers,
            token_offsets,
            token_ids,
            field_offsets,
            field_kinds,
            field_question_spans,
            option_offsets,
            option_spans,
        }
    }

    /// Number of option values each row must return, matching the per-kind
    /// `DecisionOutput.logits` length of the LibTorch heads (warmup rows return
    /// one placeholder value). Also validates every offset, so arrays decoded
    /// from IPC cannot cause out-of-range access.
    pub(crate) fn expected_counts(&self) -> Result<Vec<usize>, BackendError> {
        let invalid = |message: &str| {
            BackendError::Inference(format!("Python backend decision metadata: {message}"))
        };
        let rows = self.rows();
        let fields = self.field_kinds.len();
        let options = self.option_spans.len() / 2;
        if [&self.question_types, &self.prefix_lengths, &self.groups]
            .iter()
            .any(|column| column.len() != rows)
            || [
                &self.marker_offsets,
                &self.token_offsets,
                &self.field_offsets,
            ]
            .iter()
            .any(|offsets| offsets.len() != rows + 1)
            || self.option_offsets.len() != fields + 1
            || self.field_question_spans.len() != fields * 2
            || self.option_spans.len() != options * 2
        {
            return Err(invalid("array lengths disagree"));
        }
        let mut counts = Vec::new();
        counts
            .try_reserve_exact(rows)
            .map_err(|error| BackendError::Overloaded(error.to_string()))?;
        // Every ragged list the plugin may read must be in range, whatever the kind.
        for row in 0..rows {
            span(&self.marker_offsets, row, self.markers.len())?;
            span(&self.token_offsets, row, self.token_ids.len())?;
            span(&self.field_offsets, row, fields)?;
        }
        for field in 0..fields {
            span(&self.option_offsets, field, options)?;
        }
        for (row, &kind) in self.kinds.iter().enumerate() {
            let count = match kind {
                Self::LAYA => span(&self.marker_offsets, row, self.markers.len())?.len(),
                Self::OPTION_TOKENS | Self::BLOCK_OPTION_TOKENS => {
                    span(&self.token_offsets, row, self.token_ids.len())?.len()
                }
                Self::INLINE_OPTIONS => {
                    let tokens = span(&self.token_offsets, row, self.token_ids.len())?;
                    self.token_ids
                        .get(tokens)
                        .unwrap_or_default()
                        .iter()
                        .try_fold(0usize, |total, &count| {
                            usize::try_from(count)
                                .ok()
                                .and_then(|count| total.checked_add(count))
                                .ok_or_else(|| invalid("invalid inline option count"))
                        })?
                }
                Self::CLEF => {
                    span(&self.field_offsets, row, fields)?.try_fold(0usize, |total, field| {
                        let field_options = span(&self.option_offsets, field, options)?;
                        total
                            .checked_add(field_options.len())
                            .ok_or_else(|| invalid("option count overflow"))
                    })?
                }
                Self::WARMUP => 1,
                _ => return Err(invalid("unknown decision kind")),
            };
            counts.push(count);
        }
        Ok(counts)
    }
}

/// Checked `offsets[index]..offsets[index + 1]`, bounded by `limit`.
fn span(offsets: &[i64], index: usize, limit: usize) -> Result<Range<usize>, BackendError> {
    let bound = |position: usize| {
        offsets
            .get(position)
            .and_then(|&value| usize::try_from(value).ok())
    };
    match (bound(index), index.checked_add(1).and_then(bound)) {
        (Some(start), Some(end)) if start <= end && end <= limit => Ok(start..end),
        _ => Err(BackendError::Inference(format!(
            "Python backend decision metadata: invalid offsets at {index}"
        ))),
    }
}

/// Decision metadata, per-row output counts and the unpadded token layout.
#[derive(Debug, Clone)]
pub(crate) struct DecisionPayload {
    pub arrays: DecisionArrays,
    pub counts: Vec<usize>,
    output_counts: Vec<i64>,
    packed_input_ids: Vec<i64>,
    packed_token_type_ids: Vec<i64>,
    packed_position_ids: Vec<i64>,
    cumulative_seq_lengths: Vec<i64>,
    /// Image references and patches; empty for text-only batches.
    pub images: ImageTables,
}

impl DecisionPayload {
    fn columns(&self) -> impl Iterator<Item = (&'static str, &[i64])> + '_ {
        self.arrays
            .columns()
            .into_iter()
            .chain([
                ("output_counts", self.output_counts.as_slice()),
                ("packed_input_ids", self.packed_input_ids.as_slice()),
                (
                    "packed_token_type_ids",
                    self.packed_token_type_ids.as_slice(),
                ),
                ("packed_position_ids", self.packed_position_ids.as_slice()),
                (
                    "cumulative_seq_lengths",
                    self.cumulative_seq_lengths.as_slice(),
                ),
            ])
            .chain(ImageTables::COLUMNS.into_iter().zip(self.images.columns()))
    }
}

/// Decision results: one row per sequence, `[values..., padding..., action_probability]`.
/// Row `i` carries `counts[i]` values; the width must exceed every count.
pub(crate) fn pack_decisions(
    output: OutputSnapshot,
    inputs: &PaddedInputs,
    pool: &Arc<result_memory::ResultPool>,
) -> Result<Vec<DecisionOutput>, BackendError> {
    let OutputSnapshot {
        values,
        rows,
        width,
        memory: _snapshot,
    } = output;
    let invalid = BackendError::Inference;
    let counts = &inputs
        .decision
        .as_ref()
        .ok_or_else(|| invalid("Python backend decision metadata is missing".into()))?
        .counts;
    if rows != counts.len() {
        return Err(invalid(format!(
            "Python backend returned {rows} decision rows; expected {}",
            counts.len()
        )));
    }
    let total = counts
        .iter()
        .try_fold(0usize, |total, &count| total.checked_add(count))
        .and_then(|total| total.checked_mul(std::mem::size_of::<f32>()))
        .ok_or_else(|| invalid("Python backend decision output size overflow".into()))?;
    // The snapshot remains live while values are copied; admit the overlap first.
    let memory = pool.reserve(total)?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(rows)
        .map_err(|error| BackendError::Overloaded(error.to_string()))?;
    for (index, &count) in counts.iter().enumerate() {
        if count >= width {
            return Err(invalid(format!(
                "Python backend decision row {index} has width {width}; expected more than {count}"
            )));
        }
        let row = index
            .checked_mul(width)
            .and_then(|start| Some(start..start.checked_add(width)?))
            .and_then(|range| values.get(range));
        let Some((Some(head), Some(&action_probability))) =
            row.map(|row| (row.get(..count), row.last()))
        else {
            return Err(invalid(format!(
                "Python backend decision output is missing row {index}"
            )));
        };
        let mut logits = Vec::new();
        logits
            .try_reserve_exact(count)
            .map_err(|error| BackendError::Overloaded(error.to_string()))?;
        logits.extend_from_slice(head);
        result.push(DecisionOutput {
            logits,
            action_probability,
            memory: Some(memory.clone()),
        });
    }
    Ok(result)
}

/// Private, immutable Rust allocation backing shared float rows.
struct FloatOwner(Vec<f32>);

impl AsRef<[u8]> for FloatOwner {
    fn as_ref(&self) -> &[u8] {
        // SAFETY: f32 values are initialized and the private owner never mutates
        // or resizes the allocation after it is handed to Bytes.
        unsafe {
            std::slice::from_raw_parts(
                self.0.as_ptr().cast::<u8>(),
                std::mem::size_of_val(self.0.as_slice()),
            )
        }
    }
}

pub(crate) fn pack_embeddings(
    output: OutputSnapshot,
    inputs: &PaddedInputs,
) -> Result<Embeddings, BackendError> {
    let OutputSnapshot {
        values,
        rows,
        width,
        memory,
    } = output;
    let expected = inputs
        .pooled_indices
        .len()
        .checked_add(inputs.raw_row_count()?)
        .ok_or_else(|| {
            BackendError::Inference("Python backend output row count overflow".into())
        })?;
    if rows != expected {
        return Err(BackendError::Inference(format!(
            "Python backend returned {rows} rows; expected {expected}"
        )));
    }
    let bytes = bytes::Bytes::from_owner(FloatOwner(values));
    let element_size = std::mem::size_of::<f32>();
    let mut result = Embeddings::default();
    result
        .try_reserve(inputs.pooled_indices.len() + inputs.raw_indices.len())
        .map_err(|error| BackendError::Overloaded(error.to_string()))?;
    let mut row = 0usize;
    for &index in &inputs.pooled_indices {
        let offset = row
            .checked_mul(width)
            .and_then(|value| value.checked_mul(element_size))
            .ok_or_else(|| BackendError::Inference("Python backend row offset overflow".into()))?;
        let shared = SharedF32::shared(bytes.clone(), offset, width)
            .map_err(|error| BackendError::Inference(format!("Python backend {error}")))?;
        let index = usize::try_from(index)
            .map_err(|_| BackendError::Inference("pooled index is negative".into()))?;
        result.insert(index, Embedding::Shared(shared));
        row += 1;
    }
    for &index in &inputs.raw_indices {
        let index = usize::try_from(index)
            .map_err(|_| BackendError::Inference("raw index is negative".into()))?;
        let length = *inputs
            .lengths
            .get(index)
            .ok_or_else(|| BackendError::Inference("raw index is out of range".into()))?
            as usize;
        let mut token_rows = Vec::new();
        token_rows
            .try_reserve_exact(length)
            .map_err(|error| BackendError::Overloaded(error.to_string()))?;
        for _ in 0..length {
            let offset = row
                .checked_mul(width)
                .and_then(|value| value.checked_mul(element_size))
                .ok_or_else(|| {
                    BackendError::Inference("Python backend row offset overflow".into())
                })?;
            token_rows.push(
                SharedF32::shared(bytes.clone(), offset, width)
                    .map_err(|error| BackendError::Inference(format!("Python backend {error}")))?,
            );
            row += 1;
        }
        result.insert(index, Embedding::SharedAll(token_rows));
    }
    result.memory = Some(memory);
    Ok(result)
}

pub(crate) fn pack_predictions(
    output: OutputSnapshot,
    inputs: &PaddedInputs,
    pool: &Arc<result_memory::ResultPool>,
) -> Result<Predictions, BackendError> {
    let OutputSnapshot {
        values,
        rows,
        width,
        memory: snapshot_memory,
    } = output;
    if rows != inputs.batch_size {
        return Err(BackendError::Inference(format!(
            "Python backend returned {rows} prediction rows; expected {}",
            inputs.batch_size
        )));
    }
    let bytes = values
        .len()
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| BackendError::Inference("Python backend result size overflow".into()))?;
    // The snapshot remains live while score rows are copied. Admit that overlap
    // before allocating; transfer only the new reservation to the result.
    let memory = pool.reserve(bytes)?;
    let mut result = Predictions::default();
    result
        .try_reserve(inputs.batch_size)
        .map_err(|error| BackendError::Overloaded(error.to_string()))?;
    for index in 0..inputs.batch_size {
        let start = index.checked_mul(width).ok_or_else(|| {
            BackendError::Inference("Python backend prediction offset overflow".into())
        })?;
        let end = start.checked_add(width).ok_or_else(|| {
            BackendError::Inference("Python backend prediction offset overflow".into())
        })?;
        let row_values = values.get(start..end).ok_or_else(|| {
            BackendError::Inference("Python backend prediction row is missing".into())
        })?;
        let mut scores = Vec::new();
        scores
            .try_reserve_exact(width)
            .map_err(|error| BackendError::Overloaded(error.to_string()))?;
        scores.extend_from_slice(row_values);
        result.insert(index, scores);
    }
    drop(values);
    drop(snapshot_memory);
    result.memory = Some(memory);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use numpy::PyArrayMethods;

    fn batch() -> Batch {
        Batch {
            multimodal: vec![],
            input_ids: vec![10, 11, 20, 21, 22],
            token_type_ids: vec![0, 0, 1, 1, 1],
            position_ids: vec![0, 1, 0, 1, 2],
            cumulative_seq_lengths: vec![0, 2, 5],
            max_length: 3,
            pooled_indices: vec![0],
            raw_indices: vec![1],
            compact_input_ids: None,
            compact_position_ids: None,
            fold_gather: None,
            scatter_unfold: None,
            tokens: vec![],
            offsets: vec![],
        }
    }

    #[test]
    fn pads_ragged_batches_and_builds_masks() {
        let padded = pad_batch(&batch()).unwrap();
        assert_eq!((padded.batch_size, padded.seq_len), (2, 3));
        assert_eq!(padded.input_ids, vec![10, 11, 0, 20, 21, 22]);
        assert_eq!(padded.attention_mask, vec![1, 1, 0, 1, 1, 1]);
        assert_eq!(padded.token_type_ids, vec![0, 0, 0, 1, 1, 1]);
        assert_eq!(padded.position_ids, vec![0, 1, 0, 0, 1, 2]);
        assert_eq!(padded.lengths, vec![2, 3]);
        assert_eq!(padded.pooled_indices, vec![0]);
        assert_eq!(padded.raw_indices, vec![1]);
    }

    #[test]
    fn rejects_inconsistent_cumulative_lengths() {
        let mut batch = batch();
        batch.cumulative_seq_lengths = vec![0, 2, 9];
        assert!(pad_batch(&batch).is_err());
    }

    #[test]
    fn input_arrays_borrow_rust_buffers_without_copying() {
        Python::initialize();
        let inputs = Arc::new(pad_batch(&batch()).unwrap());
        let input_ptr = inputs.input_ids.as_ptr();
        Python::attach(|py| {
            let payload = inputs.to_python(py).unwrap();
            let array = payload
                .get_item("input_ids")
                .unwrap()
                .unwrap()
                .extract::<Bound<'_, PyArray1<i64>>>()
                .unwrap();
            assert_eq!(array.readonly().as_slice().unwrap().as_ptr(), input_ptr);
        });
    }

    #[test]
    fn packs_pooled_and_raw_rows_in_request_order() {
        let padded = pad_batch(&batch()).unwrap();
        let values = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let output = OutputSnapshot {
            memory: result_memory::global_pool()
                .unwrap()
                .reserve(values.len() * 4)
                .unwrap(),
            values,
            rows: 4,
            width: 2,
        };
        let embeddings = pack_embeddings(output, &padded).unwrap();
        let Embedding::Shared(pooled) = &embeddings[&0] else {
            panic!("expected pooled output");
        };
        assert_eq!(pooled.as_ref(), &[1.0, 2.0]);
        let Embedding::SharedAll(raw) = &embeddings[&1] else {
            panic!("expected raw output");
        };
        assert_eq!(raw.len(), 3);
        assert_eq!(raw[0].as_ref(), &[3.0, 4.0]);
        assert_eq!(raw[1].as_ref(), &[5.0, 6.0]);
        assert_eq!(raw[2].as_ref(), &[7.0, 8.0]);
    }
    fn prediction_snapshot(pool: &Arc<result_memory::ResultPool>) -> OutputSnapshot {
        OutputSnapshot {
            values: vec![1.0, 2.0, 3.0, 4.0],
            rows: 2,
            width: 2,
            memory: pool.reserve(16).unwrap(),
        }
    }

    #[test]
    fn predictions_reject_unfunded_copy_and_release_the_snapshot() {
        let pool = result_memory::ResultPool::new(16).unwrap();
        let output = prediction_snapshot(&pool);
        let result = pack_predictions(output, &pad_batch(&batch()).unwrap(), &pool);
        assert!(matches!(result, Err(BackendError::Overloaded(_))));
        assert_eq!(pool.used(), 0);
    }

    #[test]
    fn predictions_transfer_the_reservation_after_copying() {
        let pool = result_memory::ResultPool::new(32).unwrap();
        let output = prediction_snapshot(&pool);
        let result = pack_predictions(output, &pad_batch(&batch()).unwrap(), &pool).unwrap();
        assert_eq!(result[&0], [1.0, 2.0]);
        assert_eq!(result[&1], [3.0, 4.0]);
        assert_eq!(pool.used(), 16);
        drop(result);
        assert_eq!(pool.used(), 0);
    }
}
