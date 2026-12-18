//! Images of a typed-decision batch for the Python backend's `decide` route.
//!
//! The router prepares image patches (`ImagePatches`) and their placeholder positions per
//! sequence (`MultimodalEncoding`). This module flattens them, kind-independently, into arrays
//! the plugin receives next to the decision columns. Each distinct patch set is sent once.
use infinity_v3_backend_core::{BackendError, MultimodalEncoding};
use std::sync::Arc;

/// `refs`: `(sequence, first placeholder token, image)` triples in sequence order.
/// Image `j` has grid `grids[3j..3j + 3]` (`grid_thw`), merge size `merge_sizes[j]`, patch
/// width `patch_dims[j]` and patches `pixels[pixel_offsets[j]..pixel_offsets[j + 1]]`.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct ImageTables {
    pub refs: Vec<i64>,
    pub grids: Vec<i64>,
    pub merge_sizes: Vec<i64>,
    pub patch_dims: Vec<i64>,
    pub pixel_offsets: Vec<i64>,
    pub pixels: Vec<f32>,
}

fn to_i64(value: usize) -> Result<i64, BackendError> {
    i64::try_from(value)
        .map_err(|_| BackendError::Inference("Python backend image metadata overflow".into()))
}

impl ImageTables {
    /// The integer columns in their fixed payload and IPC order.
    pub(crate) const COLUMNS: [&'static str; 5] = [
        "image_refs",
        "image_grids",
        "image_merge_sizes",
        "image_patch_dims",
        "image_pixel_offsets",
    ];

    pub(crate) fn columns(&self) -> [&[i64]; 5] {
        [
            &self.refs,
            &self.grids,
            &self.merge_sizes,
            &self.patch_dims,
            &self.pixel_offsets,
        ]
    }

    pub(crate) fn from_columns(columns: [Vec<i64>; 5], pixels: Vec<f32>) -> Self {
        let [refs, grids, merge_sizes, patch_dims, pixel_offsets] = columns;
        Self {
            refs,
            grids,
            merge_sizes,
            patch_dims,
            pixel_offsets,
            pixels,
        }
    }

    /// Flatten a batch's media. Audio is refused; sequences without media add nothing.
    pub(crate) fn from_batch(
        multimodal: &[Option<Arc<MultimodalEncoding>>],
    ) -> Result<Self, BackendError> {
        let mut tables = Self::default();
        let mut seen: Vec<usize> = Vec::new();
        for (sequence, media) in multimodal.iter().enumerate() {
            let Some(media) = media else { continue };
            if !media.audios.is_empty() {
                return Err(BackendError::Inference(
                    "Python backend decisions do not support audio inputs".into(),
                ));
            }
            for (start, patches) in &media.images {
                let key = Arc::as_ptr(patches) as usize;
                let index = match seen.iter().position(|&k| k == key) {
                    Some(index) => index,
                    None => {
                        if tables.pixel_offsets.is_empty() {
                            tables.pixel_offsets.push(0);
                        }
                        for &axis in &patches.grid_thw {
                            tables.grids.push(to_i64(axis)?);
                        }
                        tables.merge_sizes.push(to_i64(patches.merge_size)?);
                        tables.patch_dims.push(to_i64(patches.patch_dim)?);
                        tables
                            .pixels
                            .try_reserve(patches.pixels.len())
                            .map_err(|e| BackendError::Overloaded(e.to_string()))?;
                        tables.pixels.extend_from_slice(&patches.pixels);
                        tables.pixel_offsets.push(to_i64(tables.pixels.len())?);
                        seen.push(key);
                        seen.len() - 1
                    }
                };
                tables
                    .refs
                    .extend([to_i64(sequence)?, to_i64(*start)?, to_i64(index)?]);
            }
        }
        Ok(tables)
    }

    /// Checks that decoded tables are self-consistent for `rows` sequences.
    pub(crate) fn validate(&self, rows: usize) -> Result<(), BackendError> {
        let invalid = |message: &str| {
            BackendError::Inference(format!("Python backend image metadata: {message}"))
        };
        let images = self.merge_sizes.len();
        if !self.refs.len().is_multiple_of(3)
            || self.grids.len() != 3 * images
            || self.patch_dims.len() != images
            || self.pixel_offsets.len() != if images == 0 { 0 } else { images + 1 }
        {
            return Err(invalid("inconsistent array lengths"));
        }
        if self
            .pixel_offsets
            .windows(2)
            .any(|w| w[0] < 0 || w[1] < w[0])
            || self
                .pixel_offsets
                .last()
                .is_some_and(|&end| end as usize != self.pixels.len())
        {
            return Err(invalid("invalid pixel offsets"));
        }
        for triple in self.refs.chunks_exact(3) {
            if triple[0] < 0
                || triple[0] as usize >= rows
                || triple[1] < 0
                || triple[2] < 0
                || triple[2] as usize >= images
            {
                return Err(invalid("image reference out of range"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use infinity_v3_backend_core::ImagePatches;

    fn patches(value: f32) -> Arc<ImagePatches> {
        Arc::new(ImagePatches {
            pixels: vec![value; 9 * 768],
            grid_thw: [1, 3, 3],
            patch_dim: 768,
            merge_size: 3,
        })
    }

    fn media(images: Vec<(usize, Arc<ImagePatches>)>) -> Option<Arc<MultimodalEncoding>> {
        Some(Arc::new(MultimodalEncoding {
            images,
            audios: vec![],
            position_ids: [vec![], vec![], vec![]],
            memory: None,
        }))
    }

    #[test]
    fn shared_patches_are_sent_once_and_referenced_per_sequence() {
        let (a, b) = (patches(0.25), patches(0.5));
        let batch = vec![
            media(vec![(2, a.clone())]),
            None,
            media(vec![(2, a.clone()), (7, b.clone())]),
        ];
        let tables = ImageTables::from_batch(&batch).unwrap();
        assert_eq!(tables.refs, vec![0, 2, 0, 2, 2, 0, 2, 7, 1]);
        assert_eq!(tables.grids, vec![1, 3, 3, 1, 3, 3]);
        assert_eq!(tables.merge_sizes, vec![3, 3]);
        assert_eq!(tables.patch_dims, vec![768, 768]);
        assert_eq!(tables.pixel_offsets, vec![0, 9 * 768, 18 * 768]);
        assert_eq!(tables.pixels[9 * 768], 0.5);
        tables.validate(3).unwrap();
        assert!(tables.validate(2).is_err());
        assert!(ImageTables::from_batch(&[None, None])
            .unwrap()
            .refs
            .is_empty());
    }

    #[test]
    fn malformed_tables_are_rejected() {
        let tables = ImageTables::from_batch(&[media(vec![(1, patches(1.0))])]).unwrap();
        let mut bad = tables.clone();
        bad.pixels.pop();
        assert!(bad.validate(1).is_err());
        let mut bad = tables.clone();
        bad.refs[2] = 4;
        assert!(bad.validate(1).is_err());
        let mut bad = tables;
        bad.grids.pop();
        assert!(bad.validate(1).is_err());
    }
}
