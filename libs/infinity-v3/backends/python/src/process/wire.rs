//! Local protocol for two fresh copies of the same Rust executable.
use super::transport_error;
use crate::batch::{DecisionArrays, PackedInputs, DECISION_COLUMNS};
use crate::images::ImageTables;
use bytemuck::{cast_slice, Pod};
use infinity_v3_backend_core::{
    result_memory::{global_pool, ResultLease},
    BackendError, DecisionOutput, Embedding, Embeddings, ModelType, Predictions, ServingLimits,
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::borrow::Cow;
use std::mem::MaybeUninit;
use std::path::PathBuf;

const MAX_REQUEST_BYTES: usize = 64 * 1024 * 1024;
const MAX_RESPONSE_BYTES: usize = 256 * 1024 * 1024;
const CONTROL: u32 = 0;
const ERROR: u32 = 1;
const PROBE: u32 = 2;
const EMBED: u32 = 3;
const PREDICT: u32 = 4;
const DECIDE: u32 = 5;
const POOLED: u32 = 0;
const ALL_TOKENS: u32 = 1;

#[derive(Serialize, Deserialize)]
pub(super) enum Request<'a> {
    Discover {
        config: Option<String>,
        devices: Option<Vec<usize>>,
        position: crate::ProcessGroupPosition,
    },
    Initialize {
        path: PathBuf,
        dtype: String,
        model: ModelType,
        config: Option<String>,
        limits: ServingLimits,
    },
    Health,
    #[serde(skip)]
    Probe(PackedInputs<'a>),
    #[serde(skip)]
    Embed(PackedInputs<'a>),
    #[serde(skip)]
    Predict(PackedInputs<'a>),
    /// Packed batch, the decision columns as i64 arrays, then the image tables.
    #[serde(skip)]
    Decide(
        PackedInputs<'a>,
        Box<Cow<'a, DecisionArrays>>,
        Box<Cow<'a, ImageTables>>,
    ),
}

#[derive(Serialize, Deserialize)]
pub(super) enum Response {
    Devices(Vec<usize>, bool),
    Ready,
    #[serde(skip)]
    Embeddings(Embeddings),
    #[serde(skip)]
    Predictions(Predictions),
    #[serde(skip)]
    Decisions(Vec<DecisionOutput>),
}

enum Part<'a> {
    Word([u8; 4]),
    Array(&'a [u8]),
    Control(Vec<u8>),
}

impl Part<'_> {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Word(bytes) => bytes,
            Self::Array(bytes) => bytes,
            Self::Control(bytes) => bytes,
        }
    }
}

/// Prepared numeric arrays borrow their inputs until copied into the IPC loan.
pub(super) struct Frame<'a> {
    size: usize,
    limit: usize,
    parts: Vec<Part<'a>>,
}

impl<'a> Frame<'a> {
    fn new(tag: u32, limit: usize) -> Self {
        Self {
            size: 4,
            limit,
            parts: vec![Part::Word(tag.to_ne_bytes())],
        }
    }

    fn control(tag: u32, limit: usize, value: &impl Serialize) -> Result<Self, BackendError> {
        let mut frame = Self::new(tag, limit);
        frame.push(Part::Control(
            rmp_serde::to_vec(value).map_err(transport_error)?,
        ))?;
        Ok(frame)
    }

    fn push(&mut self, part: Part<'a>) -> Result<(), BackendError> {
        let size = part.bytes().len();
        if size > self.limit - self.size {
            return Err(BackendError::Overloaded(format!(
                "Python process IPC frame exceeds {} MiB",
                self.limit / (1024 * 1024)
            )));
        }
        self.size += size;
        self.parts.push(part);
        Ok(())
    }

    fn word(&mut self, word: u32) -> Result<(), BackendError> {
        self.push(Part::Word(word.to_ne_bytes()))
    }

    fn count(&mut self, count: usize) -> Result<(), BackendError> {
        self.word(u32::try_from(count).map_err(transport_error)?)
    }

    fn array<T: Pod>(&mut self, array: &'a [T]) -> Result<(), BackendError> {
        self.count(array.len())?;
        self.push(Part::Array(cast_slice(array)))
    }

    fn rows<T: AsRef<[f32]>>(&mut self, rows: &'a [T]) -> Result<(), BackendError> {
        self.word(ALL_TOKENS)?;
        self.count(rows.len())?;
        for row in rows {
            self.array(row.as_ref())?;
        }
        Ok(())
    }

    fn pooled(&mut self, row: &'a [f32]) -> Result<(), BackendError> {
        self.word(POOLED)?;
        self.array(row)
    }

    pub(super) fn len(&self) -> usize {
        self.size
    }

    pub(super) fn write_to(&self, mut tail: &mut [MaybeUninit<u8>]) -> Result<(), BackendError> {
        for part in &self.parts {
            let bytes = part.bytes();
            let (slot, rest) = tail
                .split_at_mut_checked(bytes.len())
                .ok_or_else(|| transport_error("IPC frame exceeds loan"))?;
            slot.write_copy_of_slice(bytes);
            tail = rest;
        }
        if !tail.is_empty() {
            return Err(transport_error("IPC frame did not fill loan"));
        }
        Ok(())
    }
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8], limit: usize) -> Result<Self, BackendError> {
        if bytes.len() > limit {
            return Err(transport_error("IPC frame exceeds its size limit"));
        }
        Ok(Self(bytes))
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8], BackendError> {
        let (bytes, rest) = self
            .0
            .split_at_checked(count)
            .ok_or_else(|| transport_error("truncated IPC array or header"))?;
        self.0 = rest;
        Ok(bytes)
    }

    fn word(&mut self) -> Result<u32, BackendError> {
        Ok(u32::from_ne_bytes(
            self.take(4)?.try_into().map_err(transport_error)?,
        ))
    }

    fn count(&mut self) -> Result<usize, BackendError> {
        let count = self.word()? as usize;
        if count > self.0.len() / 4 {
            return Err(transport_error("invalid IPC array count"));
        }
        Ok(count)
    }

    fn array<T: Pod>(&mut self) -> Result<&'a [T], BackendError> {
        let count = self.count()?;
        let bytes = self.take(count * size_of::<T>())?;
        bytemuck::try_cast_slice(bytes).map_err(transport_error)
    }

    fn result_entry(&mut self, tag: u32) -> Result<(usize, Option<usize>), BackendError> {
        let id = self.word()? as usize;
        let rows = if tag == PREDICT {
            None
        } else {
            match self.word()? {
                POOLED => None,
                ALL_TOKENS => Some(self.count()?),
                _ => return Err(transport_error("invalid IPC embedding type")),
            }
        };
        Ok((id, rows))
    }

    /// i64 arrays are only 4-byte aligned in the frame, so they are copied out.
    fn i64_array(&mut self) -> Result<Vec<i64>, BackendError> {
        let count = self.count()?;
        let bytes = count
            .checked_mul(size_of::<i64>())
            .ok_or_else(|| transport_error("invalid IPC array count"))
            .and_then(|size| self.take(size))?;
        let mut values = Vec::new();
        values.try_reserve_exact(count).map_err(transport_error)?;
        for chunk in bytes.chunks_exact(size_of::<i64>()) {
            values.push(i64::from_ne_bytes(
                chunk.try_into().map_err(transport_error)?,
            ));
        }
        Ok(values)
    }

    fn float_row(&mut self) -> Result<Vec<f32>, BackendError> {
        let row = self.array()?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(row.len())
            .map_err(transport_error)?;
        values.extend_from_slice(row);
        Ok(values)
    }

    fn control<T: DeserializeOwned>(self) -> Result<T, BackendError> {
        let mut decoder = rmp_serde::Deserializer::from_read_ref(self.0);
        decoder.set_max_depth(32);
        T::deserialize(&mut decoder).map_err(transport_error)
    }

    fn finish(self) -> Result<(), BackendError> {
        if !self.0.is_empty() {
            return Err(transport_error("extra data after IPC frame"));
        }
        Ok(())
    }
}

impl<'a> Request<'a> {
    pub(super) fn encode(&self) -> Result<Frame<'_>, BackendError> {
        let (tag, batch, decision) = match self {
            Self::Probe(batch) => (PROBE, batch, None),
            Self::Embed(batch) => (EMBED, batch, None),
            Self::Predict(batch) => (PREDICT, batch, None),
            Self::Decide(batch, arrays, images) => (DECIDE, batch, Some((&***arrays, &***images))),
            _ => return Frame::control(CONTROL, MAX_REQUEST_BYTES, self),
        };
        let mut frame = Frame::new(tag, MAX_REQUEST_BYTES);
        for array in [
            batch.input_ids,
            batch.token_type_ids,
            batch.position_ids,
            batch.cumulative_seq_lengths,
            batch.pooled_indices,
            batch.raw_indices,
        ] {
            frame.array(array)?;
        }
        if let Some((arrays, images)) = decision {
            for (_, column) in arrays.columns() {
                frame.array(column)?;
            }
            for column in images.columns() {
                frame.array(column)?;
            }
            frame.array(images.pixels.as_slice())?;
        }
        Ok(frame)
    }

    pub(super) fn decode(bytes: &'a [u8]) -> Result<Self, BackendError> {
        let mut reader = Reader::new(bytes, MAX_REQUEST_BYTES)?;
        let tag = reader.word()?;
        if tag == CONTROL {
            return reader.control();
        }
        let batch = PackedInputs {
            input_ids: reader.array()?,
            token_type_ids: reader.array()?,
            position_ids: reader.array()?,
            cumulative_seq_lengths: reader.array()?,
            pooled_indices: reader.array()?,
            raw_indices: reader.array()?,
        };
        if tag == DECIDE {
            let mut columns: [Vec<i64>; DECISION_COLUMNS] = Default::default();
            for column in &mut columns {
                *column = reader.i64_array()?;
            }
            let mut image_columns: [Vec<i64>; 5] = Default::default();
            for column in &mut image_columns {
                *column = reader.i64_array()?;
            }
            let pixels = reader.array::<f32>()?.to_vec();
            reader.finish()?;
            let arrays = DecisionArrays::from_columns(columns);
            let images = ImageTables::from_columns(image_columns, pixels);
            return Ok(Self::Decide(
                batch,
                Box::new(Cow::Owned(arrays)),
                Box::new(Cow::Owned(images)),
            ));
        }
        reader.finish()?;
        match tag {
            PROBE => Ok(Self::Probe(batch)),
            EMBED => Ok(Self::Embed(batch)),
            PREDICT => Ok(Self::Predict(batch)),
            _ => Err(transport_error("unknown IPC request")),
        }
    }
}

pub(super) fn encode_result(
    result: &Result<Response, BackendError>,
) -> Result<Frame<'_>, BackendError> {
    match result {
        Err(error) => Frame::control(ERROR, MAX_RESPONSE_BYTES, error),
        Ok(Response::Embeddings(values)) => {
            let mut frame = Frame::new(EMBED, MAX_RESPONSE_BYTES);
            frame.count(values.len())?;
            for (&id, value) in values.iter() {
                frame.count(id)?;
                match value {
                    Embedding::Pooled(row) => frame.pooled(row)?,
                    Embedding::Shared(row) => frame.pooled(row.as_slice())?,
                    Embedding::All(rows) => frame.rows(rows)?,
                    Embedding::SharedAll(rows) => frame.rows(rows)?,
                }
            }
            Ok(frame)
        }
        Ok(Response::Predictions(values)) => {
            let mut frame = Frame::new(PREDICT, MAX_RESPONSE_BYTES);
            frame.count(values.len())?;
            for (&id, row) in values.iter() {
                frame.count(id)?;
                frame.array(row)?;
            }
            Ok(frame)
        }
        Ok(Response::Decisions(values)) => {
            // Per sequence: the logits array, then a one-element action probability array.
            let mut frame = Frame::new(DECIDE, MAX_RESPONSE_BYTES);
            frame.count(values.len())?;
            for value in values {
                frame.array(value.logits.as_slice())?;
                frame.array(std::slice::from_ref(&value.action_probability))?;
            }
            Ok(frame)
        }
        Ok(control) => Frame::control(CONTROL, MAX_RESPONSE_BYTES, control),
    }
}

impl Response {
    pub(super) fn decode(bytes: &[u8]) -> Result<Self, BackendError> {
        Self::decode_with_reservation(bytes, |size| global_pool()?.reserve(size))
    }

    fn decode_with_reservation(
        bytes: &[u8],
        reserve: impl FnOnce(usize) -> Result<ResultLease, BackendError>,
    ) -> Result<Self, BackendError> {
        let mut wire = Reader::new(bytes, MAX_RESPONSE_BYTES)?;
        let tag = wire.word()?;
        match tag {
            CONTROL => return wire.control(),
            ERROR => return Err(wire.control()?),
            EMBED | PREDICT => {}
            DECIDE => return Self::decode_decisions(wire, reserve),
            _ => return Err(transport_error("unknown IPC response")),
        }
        let count = wire.count()?;
        // Validate the borrowed frame and account for its numeric data before
        // allocating any result rows. This pass only reads row headers.
        let mut scan = Reader(wire.0);
        let mut size = 0;
        for _ in 0..count {
            let (_, rows) = scan.result_entry(tag)?;
            for _ in 0..rows.unwrap_or(1) {
                size += std::mem::size_of_val(scan.array::<f32>()?);
            }
        }
        scan.finish()?;
        let memory = Some(reserve(size)?);

        if tag == EMBED {
            let mut result = Embeddings::default();
            for _ in 0..count {
                let (id, rows) = wire.result_entry(tag)?;
                let value = if let Some(rows) = rows {
                    Embedding::All(
                        (0..rows)
                            .map(|_| wire.float_row())
                            .collect::<Result<_, _>>()?,
                    )
                } else {
                    Embedding::Pooled(wire.float_row()?)
                };
                result.insert(id, value);
            }
            result.memory = memory;
            Ok(Self::Embeddings(result))
        } else {
            let mut result = Predictions::default();
            for _ in 0..count {
                let (id, _) = wire.result_entry(tag)?;
                result.insert(id, wire.float_row()?);
            }
            result.memory = memory;
            Ok(Self::Predictions(result))
        }
    }

    fn decode_decisions(
        mut wire: Reader<'_>,
        reserve: impl FnOnce(usize) -> Result<ResultLease, BackendError>,
    ) -> Result<Self, BackendError> {
        let count = wire.count()?;
        // Validate the frame and admit the logits before allocating any rows.
        let mut scan = Reader(wire.0);
        let mut size = 0usize;
        for _ in 0..count {
            size = size
                .checked_add(std::mem::size_of_val(scan.array::<f32>()?))
                .ok_or_else(|| transport_error("decision response size overflow"))?;
            if scan.array::<f32>()?.len() != 1 {
                return Err(transport_error("invalid decision action probability"));
            }
        }
        scan.finish()?;
        let memory = reserve(size)?;
        let mut result = Vec::new();
        result.try_reserve_exact(count).map_err(transport_error)?;
        for _ in 0..count {
            let logits = wire.float_row()?;
            let action_probability = *wire
                .array::<f32>()?
                .first()
                .ok_or_else(|| transport_error("missing decision action probability"))?;
            result.push(DecisionOutput {
                logits,
                action_probability,
                memory: Some(memory.clone()),
            });
        }
        wire.finish()?;
        Ok(Self::Decisions(result))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn borrows_packed_input_columns_and_rejects_unaligned_frames() {
        let words = [
            EMBED, 2, 17, 23, // token IDs
            2, 0, 1, // types
            2, 4, 5, // positions
            2, 0, 2, // offsets
            1, 0, // pooled indices
            0, // raw indices
        ];
        let frame = cast_slice(&words);
        let Request::Embed(batch) = Request::decode(frame).unwrap() else {
            panic!("expected an embedding batch");
        };
        assert_eq!(batch.input_ids.as_ptr(), words[2..].as_ptr());
        let padded = batch.pad().unwrap();
        assert_eq!(padded.input_ids, [17, 23]);
        assert_eq!(padded.token_type_ids, [0, 1]);
        assert_eq!(padded.position_ids, [4, 5]);

        let mut aligned = [0u32; 20];
        let storage = bytemuck::cast_slice_mut::<u32, u8>(&mut aligned);
        storage[1..1 + frame.len()].copy_from_slice(frame);
        assert!(Request::decode(&storage[1..1 + frame.len()]).is_err());
    }

    #[test]
    fn admits_numeric_results_before_copying_rows() {
        use infinity_v3_backend_core::result_memory::ResultPool;

        let words = [
            EMBED,
            2,
            0,
            POOLED,
            1,
            7.0_f32.to_bits(),
            1,
            ALL_TOKENS,
            2,
            2,
            8.0_f32.to_bits(),
            9.0_f32.to_bits(),
            1,
            10.0_f32.to_bits(),
        ];
        let bytes = cast_slice(&words);
        let pool = ResultPool::new(16).unwrap();
        let existing = pool.reserve(1).unwrap();
        assert!(matches!(
            Response::decode_with_reservation(bytes, |size| pool.reserve(size)),
            Err(BackendError::Overloaded(_))
        ));
        drop(existing);
        assert!(
            Response::decode_with_reservation(&bytes[..bytes.len() - 4], |_| {
                panic!("malformed frames must fail before reserving memory")
            })
            .is_err()
        );
        let response = Response::decode_with_reservation(bytes, |size| pool.reserve(size)).unwrap();
        let Response::Embeddings(embeddings) = response else {
            panic!("expected embeddings");
        };
        assert_eq!(pool.used(), 16);
        assert!(matches!(&embeddings[&0], Embedding::Pooled(row) if row == &[7.0]));
        assert!(
            matches!(&embeddings[&1], Embedding::All(rows) if rows == &[vec![8.0, 9.0], vec![10.0]])
        );
        drop(embeddings);
        assert_eq!(pool.used(), 0);
    }

    #[test]
    fn rejects_truncated_numeric_arrays() {
        let header = [EMBED, 3, 7];
        // Three input IDs declared, but the frame has only one.
        assert!(Request::decode(cast_slice(&header)).is_err());
    }

    /// Copy an encoded frame into u32-aligned storage, as the IPC loan is.
    fn aligned(frame: &Frame<'_>) -> Vec<u32> {
        let bytes: Vec<u8> = frame
            .parts
            .iter()
            .flat_map(|part| part.bytes().iter().copied())
            .collect();
        let mut storage = vec![0u32; bytes.len() / 4];
        bytemuck::cast_slice_mut::<u32, u8>(&mut storage).copy_from_slice(&bytes);
        storage
    }

    #[test]
    fn decision_frames_round_trip() {
        use infinity_v3_backend_core::{result_memory::ResultPool, DecisionInput};

        let arrays = DecisionArrays::new(&[
            DecisionInput::BlockOptionTokens {
                token_ids: vec![0, 1],
                prefix_length: 1,
                group: Some(-5),
            },
            DecisionInput::Warmup,
        ])
        .unwrap();
        assert_eq!(arrays.groups, [0, -1]);
        let (ids, zeros, offsets) = ([17u32, 23, 31], [0u32; 3], [0u32, 2, 3]);
        let batch = PackedInputs {
            input_ids: &ids,
            token_type_ids: &zeros,
            position_ids: &zeros,
            cumulative_seq_lengths: &offsets,
            pooled_indices: &[],
            raw_indices: &[],
        };
        let images = ImageTables::from_columns(
            [vec![0, 0, 0], vec![1, 3, 3], vec![3], vec![768], vec![0, 4]],
            vec![0.0, 0.25, 0.5, 1.0],
        );
        let request = Request::Decide(
            batch,
            Box::new(Cow::Borrowed(&arrays)),
            Box::new(Cow::Borrowed(&images)),
        );
        let storage = aligned(&request.encode().unwrap());
        let Request::Decide(decoded, decoded_arrays, decoded_images) =
            Request::decode(cast_slice(storage.as_slice())).unwrap()
        else {
            panic!("expected a decision batch");
        };
        assert_eq!(decoded.input_ids, &ids[..]);
        assert_eq!(**decoded_arrays, arrays);
        assert_eq!(**decoded_images, images);

        let result = Ok(Response::Decisions(vec![DecisionOutput {
            logits: vec![1.0, 2.0],
            action_probability: 0.5,
            memory: None,
        }]));
        let storage = aligned(&encode_result(&result).unwrap());
        let pool = ResultPool::new(64).unwrap();
        let Response::Decisions(values) =
            Response::decode_with_reservation(cast_slice(storage.as_slice()), |size| {
                pool.reserve(size)
            })
            .unwrap()
        else {
            panic!("expected decisions");
        };
        assert_eq!(values.len(), 1);
        assert_eq!(values[0].logits, [1.0, 2.0]);
        assert_eq!(values[0].action_probability, 0.5);
        assert_eq!(pool.used(), 8);
    }
}
