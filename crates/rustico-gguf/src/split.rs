//! Models stored in several GGUF files (`<prefix>-0000N-of-0000M.gguf`, llama.cpp `gguf-split`).
//!
//! Split metadata (`split.no`, `split.count`, `split.tensors.count`) lives in every file; the model
//! metadata is in the first one. Tensors are spread across files with unique names.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::{GgufError, GgufFile, GgufHeader, Result, TensorInfo, Value};

pub const KEY_SPLIT_NO: &str = "split.no";
pub const KEY_SPLIT_COUNT: &str = "split.count";
pub const KEY_SPLIT_TENSORS: &str = "split.tensors.count";

/// One logical model made of one or more GGUF files.
pub struct GgufModel {
    files: Vec<GgufFile>,
    /// tensor name -> (file index, index in that file's tensor list)
    index: HashMap<String, (usize, usize)>,
}

/// `dir/name-00001-of-00003.gguf` -> (`dir/name`, 1, 3).
pub fn parse_split_path(path: &Path) -> Option<(PathBuf, u32, u32)> {
    let name = path.file_name()?.to_str()?;
    let stem = name.strip_suffix(".gguf")?;
    let (rest, count) = stem.rsplit_once("-of-")?;
    let (prefix, no) = rest.rsplit_once('-')?;
    if no.len() != 5 || count.len() != 5 {
        return None;
    }
    let (no, count) = (no.parse().ok()?, count.parse().ok()?);
    Some((path.with_file_name(prefix), no, count))
}

/// llama.cpp's `llama_split_path`: `prefix-%05d-of-%05d.gguf` with a 1-based index.
pub fn split_path(prefix: &Path, no: u32, count: u32) -> PathBuf {
    let mut s = prefix.as_os_str().to_owned();
    s.push(format!("-{no:05}-of-{count:05}.gguf"));
    PathBuf::from(s)
}

fn split_u64(h: &GgufHeader, key: &str) -> Option<u64> {
    h.get(key).and_then(Value::as_u64)
}

impl GgufModel {
    /// Open a model from its first file. Further splits are found with the standard naming.
    pub fn open(first: impl AsRef<Path>) -> Result<Self> {
        let first = first.as_ref();
        let f0 = GgufFile::open(first)?;
        let count = split_u64(&f0.header, KEY_SPLIT_COUNT).unwrap_or(1);
        if count <= 1 {
            return Self::from_files(vec![f0]);
        }
        let Some((prefix, no, n)) = parse_split_path(first) else {
            return Err(split_err(
                first,
                format!(
                    "file declares {count} splits but its name does not follow \
                     <prefix>-0000N-of-0000M.gguf; pass every file explicitly"
                ),
            ));
        };
        if no != 1 || n as u64 != count {
            return Err(split_err(
                first,
                format!("open the first split (name says {no} of {n}, metadata {count})"),
            ));
        }
        let mut files = vec![f0];
        for i in 2..=n {
            files.push(GgufFile::open(split_path(&prefix, i, n))?);
        }
        Self::from_files(files)
    }

    /// Open a model from an explicit list of files, in any order (e.g. splits with custom names).
    pub fn open_files<P: AsRef<Path>>(paths: &[P]) -> Result<Self> {
        let files = paths
            .iter()
            .map(GgufFile::open)
            .collect::<Result<Vec<_>>>()?;
        Self::from_files(files)
    }

    fn from_files(mut files: Vec<GgufFile>) -> Result<Self> {
        let n = files.len();
        if n > 1 {
            // Order by split.no and check the set is complete and consistent.
            let mut keyed = Vec::with_capacity(n);
            for f in files {
                let no = split_u64(&f.header, KEY_SPLIT_NO)
                    .ok_or_else(|| split_err(&f.path, format!("missing {KEY_SPLIT_NO}")))?;
                let count = split_u64(&f.header, KEY_SPLIT_COUNT)
                    .ok_or_else(|| split_err(&f.path, format!("missing {KEY_SPLIT_COUNT}")))?;
                if count != n as u64 {
                    return Err(split_err(
                        &f.path,
                        format!("{KEY_SPLIT_COUNT} = {count}, but {n} files were given"),
                    ));
                }
                keyed.push((no, f));
            }
            keyed.sort_by_key(|(no, _)| *no);
            for (i, (no, f)) in keyed.iter().enumerate() {
                if *no != i as u64 {
                    return Err(split_err(
                        &f.path,
                        format!("expected {KEY_SPLIT_NO} = {i}, found {no}"),
                    ));
                }
            }
            files = keyed.into_iter().map(|(_, f)| f).collect();
        }

        let mut index = HashMap::new();
        for (fi, f) in files.iter().enumerate() {
            for (ti, t) in f.header.tensors().iter().enumerate() {
                if index.insert(t.name.clone(), (fi, ti)).is_some() {
                    return Err(GgufError::DuplicateTensor(t.name.clone()));
                }
            }
        }
        if let Some(expected) = split_u64(&files[0].header, KEY_SPLIT_TENSORS)
            && expected != index.len() as u64
        {
            return Err(split_err(
                &files[0].path,
                format!(
                    "{KEY_SPLIT_TENSORS} = {expected}, found {} tensors",
                    index.len()
                ),
            ));
        }
        Ok(Self { files, index })
    }

    /// Model metadata (from the first file).
    pub fn header(&self) -> &GgufHeader {
        &self.files[0].header
    }

    pub fn files(&self) -> &[GgufFile] {
        &self.files
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        let &(fi, ti) = self.index.get(name)?;
        Some(&self.files[fi].header.tensors()[ti])
    }

    /// Raw bytes of a tensor, from whichever file holds it.
    pub fn tensor_data(&self, name: &str) -> Option<&[u8]> {
        let &(fi, ti) = self.index.get(name)?;
        let f = &self.files[fi];
        Some(f.tensor_data(&f.header.tensors()[ti]))
    }

    /// All tensors, file by file in split order.
    pub fn tensors(&self) -> impl Iterator<Item = &TensorInfo> {
        self.files.iter().flat_map(|f| f.header.tensors())
    }

    pub fn n_tensors(&self) -> usize {
        self.index.len()
    }
}

fn split_err(path: &Path, msg: String) -> GgufError {
    GgufError::BadMetadata {
        key: format!("split ({})", path.display()),
        msg,
    }
}
