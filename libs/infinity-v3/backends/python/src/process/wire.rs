//! Local protocol for two fresh copies of the same Rust executable.
use super::transport_error;
use crate::batch::{validate_text_layout, PackedInputs, PaddedInputs};
use bytemuck::{cast_slice, Pod};
use infinity_v3_backend_core::{
    result_memory::global_pool, BackendError, Batch, Embedding, Embeddings, ModelType, Predictions,
    ServingLimits,
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::mem::MaybeUninit;
use std::path::PathBuf;

const MAX_MESSAGE: usize = 64 * 1024 * 1024;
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
    parts: Vec<Part<'a>>,
}

impl<'a> Frame<'a> {
    fn new(tag: u32) -> Self {
        Self {
            size: 4,
            parts: vec![Part::Word(tag.to_ne_bytes())],
        }
    }

    fn append(&mut self, size: usize, part: Part<'a>) -> Result<(), BackendError> {
        if size > MAX_MESSAGE.saturating_sub(self.size) {
            return Err(transport_error("message exceeds 64 MiB"));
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
    fn new(bytes: &'a [u8]) -> Result<Self, BackendError> {
        if bytes.len() > MAX_MESSAGE {
            return Err(transport_error("message exceeds 64 MiB"));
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

    fn array<T: Pod>(&mut self) -> Result<Vec<T>, BackendError> {
        let count = self.count()?;
        let size = count
            .checked_mul(size_of::<T>())
            .ok_or_else(|| transport_error("invalid IPC array length"))?;
        let bytes = self.take(size)?;
        let mut values = Vec::<T>::new();
        values.try_reserve_exact(count).map_err(transport_error)?;
        // SAFETY: the vector has space for count values, the frame contains
        // exactly count times size_of::<T>() bytes, and Pod permits all bit patterns.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), values.as_mut_ptr().cast(), size);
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
                let mut frame = Frame::new(CONTROL);
                frame.control(self)?;
                return Ok(frame);
            }
        };
        let mut frame = Frame::new(tag);
        batch.write(&mut frame)?;
        Ok(frame)
    }

    pub(super) fn decode(bytes: &'a [u8]) -> Result<Self, BackendError> {
        let mut reader = Reader::new(bytes)?;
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
            frame = Frame::new(ERROR);
            frame.control(error)?;
        }
        Ok(Response::Embeddings(values)) => {
            frame = Frame::new(EMBED);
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
            frame = Frame::new(PREDICT);
            frame.count(values.len())?;
            for (&id, row) in values.iter() {
                frame.count(id)?;
                frame.array(row)?;
            }
        }
        Ok(control) => {
            frame = Frame::new(CONTROL);
            frame.control(control)?;
        }
    }
    Ok(frame)
}

impl Response {
    pub(super) fn decode(bytes: &[u8]) -> Result<Self, BackendError> {
        let mut wire = Reader::new(bytes)?;
        let result = match wire.word()? {
            CONTROL => return wire.control(),
            ERROR => return Err(wire.control()?),
            EMBED => {
                let mut result = Embeddings::default();
                let mut floats = 0;
                for _ in 0..wire.count()? {
                    let id = wire.word()? as usize;
                    let value = match wire.word()? {
                        POOLED => {
                            let row = wire.array::<f32>()?;
                            floats += row.len();
                            Embedding::Pooled(row)
                        }
                        ALL_TOKENS => {
                            let mut rows = Vec::new();
                            for _ in 0..wire.count()? {
                                let row = wire.array::<f32>()?;
                                floats += row.len();
                                rows.push(row);
                            }
                            Embedding::All(rows)
                        }
                        _ => return Err(transport_error("invalid IPC embedding type")),
                    };
                    result.insert(id, value);
                }
                result.memory = Some(global_pool()?.reserve(floats * size_of::<f32>())?);
                Self::Embeddings(result)
            }
            PREDICT => {
                let mut result = Predictions::default();
                let mut floats = 0;
                for _ in 0..wire.count()? {
                    let id = wire.word()? as usize;
                    let row = wire.array::<f32>()?;
                    floats += row.len();
                    result.insert(id, row);
                }
                result.memory = Some(global_pool()?.reserve(floats * size_of::<f32>())?);
                Self::Predictions(result)
            }
            _ => return Err(transport_error("unknown IPC response")),
        };
        wire.finish()?;
        Ok(result)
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
    fn rejects_truncated_numeric_arrays() {
        let header = [EMBED, 1, 3, 7];
        // Three input IDs declared, but the frame has only one.
        assert!(Request::decode(cast_slice(&header)).is_err());
    }
}
