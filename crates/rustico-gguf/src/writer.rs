//! Minimal in-memory GGUF v3 writer, used by tests and small tools (e.g. static n-gram caches).
//! Not meant for multi-GB files: everything is buffered.

use crate::{DEFAULT_ALIGNMENT, GgmlType, GgufError, MAGIC, Result, Value};

struct PendingTensor {
    name: String,
    dims: Vec<u64>,
    ty: GgmlType,
    data: Vec<u8>,
}

#[derive(Default)]
pub struct GgufWriter {
    kv: Vec<(String, Value)>,
    tensors: Vec<PendingTensor>,
}

impl GgufWriter {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_kv(&mut self, key: impl Into<String>, value: Value) -> &mut Self {
        self.kv.push((key.into(), value));
        self
    }

    /// Add a tensor; `data` must be exactly the bytes for `dims` in type `ty`.
    pub fn add_tensor(
        &mut self,
        name: impl Into<String>,
        dims: &[u64],
        ty: GgmlType,
        data: Vec<u8>,
    ) -> Result<&mut Self> {
        let name = name.into();
        let expected = dims
            .first()
            .and_then(|&d0| ty.row_bytes(d0))
            .map(|row| row * dims[1..].iter().product::<u64>());
        if expected != Some(data.len() as u64) {
            return Err(GgufError::BadTensor {
                name,
                msg: format!("data is {} bytes, expected {expected:?}", data.len()),
            });
        }
        self.tensors.push(PendingTensor {
            name,
            dims: dims.to_vec(),
            ty,
            data,
        });
        Ok(self)
    }

    fn alignment(&self) -> u64 {
        self.kv
            .iter()
            .find(|(k, _)| k == "general.alignment")
            .and_then(|(_, v)| v.as_u64())
            .unwrap_or(DEFAULT_ALIGNMENT)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let align = self.alignment();
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kv.len() as u64).to_le_bytes());
        for (k, v) in &self.kv {
            put_str(&mut out, k);
            out.extend_from_slice(&(v.value_type() as u32).to_le_bytes());
            put_value(&mut out, v);
        }
        let mut offset = 0u64;
        let mut offsets = Vec::with_capacity(self.tensors.len());
        for t in &self.tensors {
            put_str(&mut out, &t.name);
            out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for d in &t.dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&t.ty.id().to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
            offsets.push(offset);
            offset = (offset + t.data.len() as u64).next_multiple_of(align);
        }
        let data_start = (out.len() as u64).next_multiple_of(align);
        out.resize(data_start as usize, 0);
        for (t, off) in self.tensors.iter().zip(offsets) {
            out.resize((data_start + off) as usize, 0);
            out.extend_from_slice(&t.data);
        }
        out
    }
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn put_value(out: &mut Vec<u8>, v: &Value) {
    match v {
        Value::U8(x) => out.push(*x),
        Value::I8(x) => out.push(*x as u8),
        Value::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::Bool(x) => out.push(*x as u8),
        Value::String(s) => put_str(out, s),
        Value::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
        Value::Array(et, items) => {
            debug_assert!(items.iter().all(|i| i.value_type() == *et));
            out.extend_from_slice(&(*et as u32).to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for i in items {
                put_value(out, i);
            }
        }
    }
}

/// GGUF writer for files too big to buffer: the header (metadata and the tensor index) is
/// written first, then the tensors' bytes one after the other, in the order declared.
pub struct StreamWriter<W: std::io::Write> {
    out: W,
    align: u64,
    pos: u64,
    data_start: u64,
    /// (name, bytes) of the tensors still to write, in order.
    pending: std::collections::VecDeque<(String, u64)>,
    /// Offset (relative to the data section) at which the next tensor starts.
    next_offset: u64,
}

impl<W: std::io::Write> StreamWriter<W> {
    /// `tensors`: name, dims (ggml order) and type of every tensor, in the order they will be written.
    pub fn new(
        mut out: W,
        kv: &[(String, Value)],
        tensors: &[(String, Vec<u64>, GgmlType)],
    ) -> Result<Self> {
        let align = kv
            .iter()
            .find(|(k, _)| k == "general.alignment")
            .and_then(|(_, v)| v.as_u64())
            .unwrap_or(DEFAULT_ALIGNMENT);
        let mut head = Vec::new();
        head.extend_from_slice(MAGIC);
        head.extend_from_slice(&3u32.to_le_bytes());
        head.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        head.extend_from_slice(&(kv.len() as u64).to_le_bytes());
        for (k, v) in kv {
            put_str(&mut head, k);
            head.extend_from_slice(&(v.value_type() as u32).to_le_bytes());
            put_value(&mut head, v);
        }
        let mut offset = 0u64;
        let mut pending = std::collections::VecDeque::new();
        for (name, dims, ty) in tensors {
            let bytes = dims
                .first()
                .and_then(|&d0| ty.row_bytes(d0))
                .map(|row| row * dims[1..].iter().product::<u64>())
                .ok_or_else(|| GgufError::BadTensor {
                    name: name.clone(),
                    msg: format!("dims {dims:?} do not fit {ty}"),
                })?;
            put_str(&mut head, name);
            head.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                head.extend_from_slice(&d.to_le_bytes());
            }
            head.extend_from_slice(&ty.id().to_le_bytes());
            head.extend_from_slice(&offset.to_le_bytes());
            pending.push_back((name.clone(), bytes));
            offset = (offset + bytes).next_multiple_of(align);
        }
        let data_start = (head.len() as u64).next_multiple_of(align);
        head.resize(data_start as usize, 0);
        let io = |source| GgufError::Io {
            path: "<output>".into(),
            source,
        };
        out.write_all(&head).map_err(io)?;
        Ok(Self {
            out,
            align,
            pos: data_start,
            data_start,
            pending,
            next_offset: 0,
        })
    }

    /// Writes the next tensor; `data` must have exactly the size declared for it.
    pub fn write_tensor(&mut self, data: &[u8]) -> Result<()> {
        let io = |source| GgufError::Io {
            path: "<output>".into(),
            source,
        };
        let (name, bytes) = self
            .pending
            .pop_front()
            .ok_or_else(|| GgufError::BadTensor {
                name: String::new(),
                msg: "more tensors written than declared".into(),
            })?;
        if data.len() as u64 != bytes {
            return Err(GgufError::BadTensor {
                name,
                msg: format!("{} bytes written, {bytes} declared", data.len()),
            });
        }
        let want = self.data_start + self.next_offset;
        if want > self.pos {
            self.out
                .write_all(&vec![0u8; (want - self.pos) as usize])
                .map_err(io)?;
            self.pos = want;
        }
        self.out.write_all(data).map_err(io)?;
        self.pos += bytes;
        self.next_offset = (self.next_offset + bytes).next_multiple_of(self.align);
        Ok(())
    }

    /// Flushes and checks that every declared tensor was written.
    pub fn finish(mut self) -> Result<W> {
        if let Some((name, _)) = self.pending.front() {
            return Err(GgufError::BadTensor {
                name: name.clone(),
                msg: "declared but never written".into(),
            });
        }
        self.out.flush().map_err(|source| GgufError::Io {
            path: "<output>".into(),
            source,
        })?;
        Ok(self.out)
    }
}

#[cfg(test)]
mod stream_tests {
    use super::*;
    use crate::GgufHeader;

    #[test]
    fn streamed_file_equals_the_buffered_one() {
        let a: Vec<u8> = (0..8).collect(); // 2 f32
        let b: Vec<u8> = (0..16).collect(); // 4 f32
        let kv = vec![(
            "general.architecture".to_string(),
            Value::String("x".into()),
        )];
        let mut w = GgufWriter::new();
        w.add_kv("general.architecture", Value::String("x".into()));
        w.add_tensor("a", &[2], GgmlType::F32, a.clone()).unwrap();
        w.add_tensor("b", &[4], GgmlType::F32, b.clone()).unwrap();
        let want = w.to_bytes();
        let mut s = StreamWriter::new(
            Vec::new(),
            &kv,
            &[
                ("a".into(), vec![2], GgmlType::F32),
                ("b".into(), vec![4], GgmlType::F32),
            ],
        )
        .unwrap();
        s.write_tensor(&a).unwrap();
        s.write_tensor(&b).unwrap();
        let got = s.finish().unwrap();
        assert_eq!(got, want);
        let h = GgufHeader::parse(&got, got.len() as u64).unwrap();
        assert_eq!(h.tensors().len(), 2);
    }

    #[test]
    fn wrong_sizes_and_missing_tensors_are_refused() {
        let t = [("a".to_string(), vec![2u64], GgmlType::F32)];
        let mut s = StreamWriter::new(Vec::new(), &[], &t).unwrap();
        assert!(s.write_tensor(&[0u8; 4]).is_err());
        let s = StreamWriter::new(Vec::new(), &[], &t).unwrap();
        assert!(s.finish().is_err());
    }
}
