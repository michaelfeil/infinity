//! Local protocol for two fresh copies of the same Rust executable.
use super::transport_error;
use crate::batch::{validate_text_layout, PackedInputs, PaddedInputs};
use bytemuck::{cast_slice, Pod};
use infinity_v3_backend_core::{
    result_memory::{global_pool, ResultLease},
    BackendError, Batch, Embedding, Embeddings, ModelType, Predictions, ServingLimits,
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::mem::MaybeUninit;
use std::path::PathBuf;

const MAX_REQUEST_BYTES: usize = 64 * 1024 * 1024;
// A 16,384-token result at width 1,024 needs 64 MiB before row headers.
const MAX_RESPONSE_BYTES: usize = 128 * 1024 * 1024;
const CONTROL: u32 = 0;
const ERROR: u32 = 1;
const PROBE: u32 = 2;
const EMBED: u32 = 3;
const PREDICT: u32 = 4;
const POOLED: u32 = 0;
const ALL_TOKENS: u32 = 1;

#[derive(Serialize, Deserialize)]
pub(super) enum Request<'a> {
    Discover {
        config: Option<String>,
        devices: Option<Vec<usize>>,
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
    Probe(WireBatch<'a>),
    #[serde(skip)]
    Embed(WireBatch<'a>),
    #[serde(skip)]
    Predict(WireBatch<'a>),
}

pub(super) struct WireBatch<'a> {
    inputs: PackedInputs<'a>,
    max_length: u32,
}

impl<'a> WireBatch<'a> {
    fn write(&self, frame: &mut Frame<'a>) -> Result<(), BackendError> {
        frame.word(self.max_length)?;
        for array in [
            self.inputs.input_ids,
            self.inputs.token_type_ids,
            self.inputs.position_ids,
            self.inputs.cumulative_seq_lengths,
            self.inputs.pooled_indices,
            self.inputs.raw_indices,
        ] {
            frame.array(array)?;
        }
        Ok(())
    }

    fn read(wire: &mut Reader<'a>) -> Result<Self, BackendError> {
        Ok(Self {
            max_length: wire.word()?,
            inputs: PackedInputs {
                input_ids: wire.slice()?,
                token_type_ids: wire.slice()?,
                position_ids: wire.slice()?,
                cumulative_seq_lengths: wire.slice()?,
                pooled_indices: wire.slice()?,
                raw_indices: wire.slice()?,
            },
        })
    }

    pub(super) fn pad(self) -> Result<PaddedInputs, BackendError> {
        self.inputs.pad()
    }
}

impl<'a> TryFrom<&'a Batch> for WireBatch<'a> {
    type Error = BackendError;

    fn try_from(batch: &'a Batch) -> Result<Self, Self::Error> {
        validate_text_layout(batch)?;
        Ok(Self {
            inputs: batch.into(),
            max_length: batch.max_length,
        })
    }
}

#[derive(Serialize, Deserialize)]
pub(super) enum Response {
    Devices(Vec<usize>, bool),
    Ready,
    #[serde(skip)]
    Embeddings(Embeddings),
    #[serde(skip)]
    Predictions(Predictions),
}

enum Part<'a> {
    Word([u8; 4]),
    Array(&'a [u8]),
    Control(Vec<u8>),
}

/// Holds headers and borrows the numeric arrays until they are copied into the IPC loan.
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

    fn append(&mut self, size: usize, part: Part<'a>) -> Result<(), BackendError> {
        if size > self.limit.saturating_sub(self.size) {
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
        self.append(4, Part::Word(word.to_ne_bytes()))
    }

    fn count(&mut self, count: usize) -> Result<(), BackendError> {
        self.word(u32::try_from(count).map_err(transport_error)?)
    }

    fn array<T: Pod>(&mut self, array: &'a [T]) -> Result<(), BackendError> {
        let bytes = cast_slice(array);
        self.count(array.len())?;
        self.append(bytes.len(), Part::Array(bytes))
    }

    fn control(&mut self, value: &impl Serialize) -> Result<(), BackendError> {
        let bytes = rmp_serde::to_vec(value).map_err(transport_error)?;
        self.append(bytes.len(), Part::Control(bytes))
    }

    pub(super) fn len(&self) -> usize {
        self.size
    }

    pub(super) fn write_to(&self, dst: &mut [MaybeUninit<u8>]) -> Result<(), BackendError> {
        if dst.len() != self.size {
            return Err(transport_error("IPC loan length disagrees with frame"));
        }
        let mut tail = dst;
        for part in &self.parts {
            let bytes: &[u8] = match part {
                Part::Word(bytes) => bytes,
                Part::Array(bytes) => bytes,
                Part::Control(bytes) => bytes,
            };
            let (slot, rest) = tail
                .split_at_mut_checked(bytes.len())
                .ok_or_else(|| transport_error("IPC frame exceeds loan"))?;
            // SAFETY: the destination is a disjoint loan region with exactly
            // the source length. Writing bytes fully initializes that region.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    slot.as_mut_ptr().cast(),
                    bytes.len(),
                );
            }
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

    fn slice(&mut self) -> Result<&'a [u32], BackendError> {
        let count = self.count()?;
        let bytes = self.take(count * size_of::<u32>())?;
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

    fn float_bytes(&mut self) -> Result<&'a [u8], BackendError> {
        let count = self.count()?;
        self.take(count * size_of::<f32>())
    }

    fn float_row(&mut self) -> Result<Vec<f32>, BackendError> {
        let bytes = self.float_bytes()?;
        let count = bytes.len() / size_of::<f32>();
        let mut values = Vec::<f32>::new();
        values.try_reserve_exact(count).map_err(transport_error)?;
        // SAFETY: every f32 bit pattern is valid. The byte copy supports
        // unaligned IPC responses and initializes every allocated element.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), values.as_mut_ptr().cast(), bytes.len());
            values.set_len(count);
        }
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
        let (tag, batch) = match self {
            Self::Probe(batch) => (PROBE, batch),
            Self::Embed(batch) => (EMBED, batch),
            Self::Predict(batch) => (PREDICT, batch),
            _ => {
                let mut frame = Frame::new(CONTROL, MAX_REQUEST_BYTES);
                frame.control(self)?;
                return Ok(frame);
            }
        };
        let mut frame = Frame::new(tag, MAX_REQUEST_BYTES);
        batch.write(&mut frame)?;
        Ok(frame)
    }

    pub(super) fn decode(bytes: &'a [u8]) -> Result<Self, BackendError> {
        let mut reader = Reader::new(bytes, MAX_REQUEST_BYTES)?;
        let request = match reader.word()? {
            CONTROL => return reader.control(),
            PROBE => Self::Probe(WireBatch::read(&mut reader)?),
            EMBED => Self::Embed(WireBatch::read(&mut reader)?),
            PREDICT => Self::Predict(WireBatch::read(&mut reader)?),
            _ => return Err(transport_error("unknown IPC request")),
        };
        reader.finish()?;
        Ok(request)
    }
}

pub(super) fn encode_result(
    result: &Result<Response, BackendError>,
) -> Result<Frame<'_>, BackendError> {
    let mut frame;
    match result {
        Err(error) => {
            frame = Frame::new(ERROR, MAX_RESPONSE_BYTES);
            frame.control(error)?;
        }
        Ok(Response::Embeddings(values)) => {
            frame = Frame::new(EMBED, MAX_RESPONSE_BYTES);
            frame.count(values.len())?;
            for (&id, value) in values.iter() {
                frame.count(id)?;
                match value {
                    Embedding::Pooled(row) => {
                        frame.word(POOLED)?;
                        frame.array(row)?;
                    }
                    Embedding::Shared(row) => {
                        frame.word(POOLED)?;
                        frame.array(row.as_slice())?;
                    }
                    Embedding::All(rows) => {
                        frame.word(ALL_TOKENS)?;
                        frame.count(rows.len())?;
                        for row in rows {
                            frame.array(row)?;
                        }
                    }
                    Embedding::SharedAll(rows) => {
                        frame.word(ALL_TOKENS)?;
                        frame.count(rows.len())?;
                        for row in rows {
                            frame.array(row.as_slice())?;
                        }
                    }
                }
            }
        }
        Ok(Response::Predictions(values)) => {
            frame = Frame::new(PREDICT, MAX_RESPONSE_BYTES);
            frame.count(values.len())?;
            for (&id, row) in values.iter() {
                frame.count(id)?;
                frame.array(row)?;
            }
        }
        Ok(control) => {
            frame = Frame::new(CONTROL, MAX_RESPONSE_BYTES);
            frame.control(control)?;
        }
    }
    Ok(frame)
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
                size += scan.float_bytes()?.len();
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn borrows_packed_input_columns_and_rejects_unaligned_frames() {
        let words = [
            EMBED, 2, 2, 17, 23, // token IDs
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
        assert_eq!(batch.inputs.input_ids.as_ptr(), words[3..].as_ptr());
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
        let header = [EMBED, 1, 3, 7];
        // Three input IDs declared, but the frame has only one.
        assert!(Request::decode(cast_slice(&header)).is_err());
    }
}
