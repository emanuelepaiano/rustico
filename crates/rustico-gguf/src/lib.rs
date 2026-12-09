//! GGUF v2/v3 parser: header, typed metadata, tensor index, mmap.
//!
//! Format reference: `ggml/include/gguf.h` and `docs/gguf.md` in llama.cpp. Only little-endian
//! files are supported (big-endian GGUF is detected and rejected).
//!
//! ```text
//! magic "GGUF" | u32 version | u64 n_tensors | u64 n_kv
//! n_kv × (string key, u32 type, value)
//! n_tensors × (string name, u32 n_dims, u64 ne[n_dims], u32 ggml_type, u64 offset)
//! padding to `general.alignment` (default 32)
//! tensor data (offsets are relative to here, each aligned)
//! ```

pub mod split;
mod types;
mod value;
pub mod writer;

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

pub use split::GgufModel;
pub use types::GgmlType;
pub use value::{Value, ValueType};

/// File magic.
pub const MAGIC: &[u8; 4] = b"GGUF";
/// Alignment used when `general.alignment` is absent.
pub const DEFAULT_ALIGNMENT: u64 = 32;
/// Maximum tensor rank in ggml.
pub const MAX_DIMS: usize = 4;
/// Maximum nesting of arrays inside metadata values (GGUF writers never nest; guard only).
const MAX_ARRAY_DEPTH: usize = 2;

#[derive(Debug, thiserror::Error)]
pub enum GgufError {
    #[error("I/O error on {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("not a GGUF file (bad magic {0:02x?})")]
    BadMagic([u8; 4]),
    #[error("big-endian GGUF files are not supported")]
    BigEndian,
    #[error("unsupported GGUF version {0} (need 2 or 3)")]
    UnsupportedVersion(u32),
    #[error("unexpected end of file at offset {offset} (need {need} bytes)")]
    Truncated { offset: u64, need: u64 },
    #[error("invalid UTF-8 in string at offset {0}")]
    BadUtf8(u64),
    #[error("unknown metadata value type {0}")]
    BadValueType(u32),
    #[error("array nesting too deep")]
    ArrayTooDeep,
    #[error("duplicate metadata key {0:?}")]
    DuplicateKey(String),
    #[error("duplicate tensor name {0:?}")]
    DuplicateTensor(String),
    #[error("metadata key {key:?}: {msg}")]
    BadMetadata { key: String, msg: String },
    #[error("tensor {name:?}: {msg}")]
    BadTensor { name: String, msg: String },
}

pub type Result<T> = std::result::Result<T, GgufError>;

/// Description of one tensor in the file.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: `dims[0]` is the contiguous (row) dimension.
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// Offset relative to the start of the data section.
    pub offset: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }

    /// Size in bytes of the tensor data.
    pub fn n_bytes(&self) -> u64 {
        // Validated at parse time: dims[0] is a multiple of the block size and nothing overflows.
        let row = self.ty.row_bytes(self.dims[0]).unwrap_or(0);
        self.dims[1..].iter().product::<u64>() * row
    }
}

/// Parsed header (metadata + tensor index); owns its data and does not borrow the file.
#[derive(Debug, Clone)]
pub struct GgufHeader {
    pub version: u32,
    metadata: Vec<(String, Value)>,
    meta_index: HashMap<String, usize>,
    tensors: Vec<TensorInfo>,
    tensor_index: HashMap<String, usize>,
    pub alignment: u64,
    /// Absolute file offset of the data section.
    pub data_offset: u64,
}

impl GgufHeader {
    /// Parse the header from the start of a GGUF file. `bytes` must contain at least the whole
    /// header; when it is the whole file (`file_len == bytes.len()`) tensor bounds are checked too.
    pub fn parse(bytes: &[u8], file_len: u64) -> Result<Self> {
        let mut r = Reader { buf: bytes, pos: 0 };
        let magic: [u8; 4] = r.take(4)?.try_into().unwrap();
        if &magic != MAGIC {
            return Err(GgufError::BadMagic(magic));
        }
        let version = r.u32()?;
        if version & 0xFFFF == 0 && version != 0 {
            // A small version number read with the wrong byte order.
            return Err(GgufError::BigEndian);
        }
        if !(2..=3).contains(&version) {
            return Err(GgufError::UnsupportedVersion(version));
        }
        let n_tensors = r.u64()?;
        let n_kv = r.u64()?;

        let mut metadata = Vec::new();
        let mut meta_index = HashMap::new();
        for _ in 0..n_kv {
            let key = r.string()?;
            let ty = r.u32()?;
            let ty = ValueType::from_u32(ty).ok_or(GgufError::BadValueType(ty))?;
            let val = r.value(ty, 0)?;
            if meta_index.insert(key.clone(), metadata.len()).is_some() {
                return Err(GgufError::DuplicateKey(key));
            }
            metadata.push((key, val));
        }

        let alignment = match metadata.get(
            meta_index
                .get("general.alignment")
                .copied()
                .unwrap_or(usize::MAX),
        ) {
            None => DEFAULT_ALIGNMENT,
            Some((k, v)) => match v {
                Value::U32(a) if *a != 0 && a.is_power_of_two() => *a as u64,
                _ => {
                    return Err(GgufError::BadMetadata {
                        key: k.clone(),
                        msg: format!("must be a non-zero power-of-two u32, got {v:?}"),
                    });
                }
            },
        };

        let mut tensors = Vec::new();
        let mut tensor_index = HashMap::new();
        for _ in 0..n_tensors {
            let name = r.string()?;
            let bad = |msg: String| GgufError::BadTensor {
                name: name.clone(),
                msg,
            };
            let n_dims = r.u32()? as usize;
            if n_dims == 0 || n_dims > MAX_DIMS {
                return Err(bad(format!("invalid rank {n_dims}")));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(r.u64()?);
            }
            let ty_id = r.u32()?;
            let ty = GgmlType::from_id(ty_id)
                .ok_or_else(|| bad(format!("unknown ggml type {ty_id}")))?;
            let offset = r.u64()?;
            if dims.contains(&0) {
                return Err(bad(format!("zero dimension in {dims:?}")));
            }
            let row = ty.row_bytes(dims[0]).ok_or_else(|| {
                bad(format!(
                    "ne[0]={} not a multiple of {} block size {}",
                    dims[0],
                    ty,
                    ty.block_size()
                ))
            })?;
            dims[1..]
                .iter()
                .try_fold(row, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| bad(format!("size overflow for {dims:?}")))?;
            if offset % alignment != 0 {
                return Err(bad(format!("offset {offset} not aligned to {alignment}")));
            }
            if tensor_index.insert(name.clone(), tensors.len()).is_some() {
                return Err(GgufError::DuplicateTensor(name));
            }
            tensors.push(TensorInfo {
                name,
                dims,
                ty,
                offset,
            });
        }

        let data_offset = r.pos.next_multiple_of(alignment);
        let h = GgufHeader {
            version,
            metadata,
            meta_index,
            tensors,
            tensor_index,
            alignment,
            data_offset,
        };
        h.check_bounds(file_len)?;
        Ok(h)
    }

    fn check_bounds(&self, file_len: u64) -> Result<()> {
        // Sort by offset to detect overlaps.
        let mut spans: Vec<(u64, u64, &str)> = self
            .tensors
            .iter()
            .map(|t| (t.offset, t.n_bytes(), t.name.as_str()))
            .collect();
        spans.sort_unstable();
        let mut prev_end = 0u64;
        let mut prev_name = "";
        for (off, len, name) in spans {
            let bad = |msg: String| GgufError::BadTensor {
                name: name.to_string(),
                msg,
            };
            if off < prev_end {
                return Err(bad(format!("overlaps tensor {prev_name:?}")));
            }
            let end = off
                .checked_add(len)
                .ok_or_else(|| bad("offset overflow".into()))?;
            let abs_end = self
                .data_offset
                .checked_add(end)
                .ok_or_else(|| bad("offset overflow".into()))?;
            if abs_end > file_len {
                return Err(bad(format!(
                    "data ends at {abs_end}, past end of file ({file_len})"
                )));
            }
            prev_end = end;
            prev_name = name;
        }
        Ok(())
    }

    /// Metadata in file order.
    pub fn metadata(&self) -> &[(String, Value)] {
        &self.metadata
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.meta_index.get(key).map(|&i| &self.metadata[i].1)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key)?.as_str()
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key)?.as_u64()
    }

    pub fn get_f64(&self, key: &str) -> Option<f64> {
        self.get(key)?.as_f64()
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.get(key)?.as_bool()
    }

    /// `general.architecture`, the prefix of architecture-specific keys.
    pub fn architecture(&self) -> Option<&str> {
        self.get_str("general.architecture")
    }

    /// Tensors in file (index) order.
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index.get(name).map(|&i| &self.tensors[i])
    }

    /// Total bytes of tensor data.
    pub fn tensor_data_bytes(&self) -> u64 {
        self.tensors.iter().map(TensorInfo::n_bytes).sum()
    }
}

/// A GGUF file mapped in memory (read-only, zero-copy tensor access).
pub struct GgufFile {
    pub path: PathBuf,
    pub header: GgufHeader,
    map: memmap2::Mmap,
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let io = |source| GgufError::Io {
            path: path.clone(),
            source,
        };
        let file = File::open(&path).map_err(io)?;
        // SAFETY: the mapping is read-only and private to this process. Model files are not
        // expected to be modified while loaded; if they are truncated concurrently, reads may
        // fault (SIGBUS), which is the same contract as llama.cpp's mmap loader.
        let map = unsafe { memmap2::MmapOptions::new().map(&file) }.map_err(io)?;
        let header = GgufHeader::parse(&map, map.len() as u64)?;
        Ok(Self { path, header, map })
    }

    /// The raw bytes of a tensor (quantized blocks exactly as stored in the file).
    pub fn tensor_data(&self, t: &TensorInfo) -> &[u8] {
        // Bounds were validated in GgufHeader::parse against the mapped length.
        let start = (self.header.data_offset + t.offset) as usize;
        &self.map[start..start + t.n_bytes() as usize]
    }

    /// Whole mapped file.
    pub fn bytes(&self) -> &[u8] {
        &self.map
    }

    pub fn file_len(&self) -> u64 {
        self.map.len() as u64
    }
}

impl std::ops::Deref for GgufFile {
    type Target = GgufHeader;
    fn deref(&self) -> &GgufHeader {
        &self.header
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: u64,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: u64) -> Result<&'a [u8]> {
        let start = self.pos as usize;
        let avail = self.buf.len().saturating_sub(start) as u64;
        if n > avail {
            return Err(GgufError::Truncated {
                offset: self.pos,
                need: n,
            });
        }
        self.pos += n;
        Ok(&self.buf[start..start + n as usize])
    }

    fn arr<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.take(N as u64)?.try_into().unwrap())
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.arr()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.arr()?))
    }

    fn string(&mut self) -> Result<String> {
        let len = self.u64()?;
        let at = self.pos;
        let b = self.take(len)?;
        std::str::from_utf8(b)
            .map(str::to_owned)
            .map_err(|_| GgufError::BadUtf8(at))
    }

    fn value(&mut self, ty: ValueType, depth: usize) -> Result<Value> {
        Ok(match ty {
            ValueType::U8 => Value::U8(self.arr::<1>()?[0]),
            ValueType::I8 => Value::I8(self.arr::<1>()?[0] as i8),
            ValueType::U16 => Value::U16(u16::from_le_bytes(self.arr()?)),
            ValueType::I16 => Value::I16(i16::from_le_bytes(self.arr()?)),
            ValueType::U32 => Value::U32(self.u32()?),
            ValueType::I32 => Value::I32(i32::from_le_bytes(self.arr()?)),
            ValueType::F32 => Value::F32(f32::from_le_bytes(self.arr()?)),
            ValueType::Bool => Value::Bool(self.arr::<1>()?[0] != 0),
            ValueType::String => Value::String(self.string()?),
            ValueType::U64 => Value::U64(self.u64()?),
            ValueType::I64 => Value::I64(i64::from_le_bytes(self.arr()?)),
            ValueType::F64 => Value::F64(f64::from_le_bytes(self.arr()?)),
            ValueType::Array => {
                if depth >= MAX_ARRAY_DEPTH {
                    return Err(GgufError::ArrayTooDeep);
                }
                let et = self.u32()?;
                let et = ValueType::from_u32(et).ok_or(GgufError::BadValueType(et))?;
                let n = self.u64()?;
                // Every element takes at least one byte: bound the allocation by what is left.
                let left = (self.buf.len() as u64).saturating_sub(self.pos);
                if n > left {
                    return Err(GgufError::Truncated {
                        offset: self.pos,
                        need: n,
                    });
                }
                let mut v = Vec::with_capacity(n as usize);
                for _ in 0..n {
                    v.push(self.value(et, depth + 1)?);
                }
                Value::Array(et, v)
            }
        })
    }
}

#[cfg(test)]
mod tests;
