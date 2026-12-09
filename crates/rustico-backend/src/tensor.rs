use rustico_gguf::{GgmlType, GgufModel};

#[derive(Debug, thiserror::Error)]
pub enum ViewError {
    #[error("tensor {0} not found")]
    Missing(String),
    #[error("tensor {name}: {msg}")]
    Shape { name: String, msg: String },
}

/// A GGUF tensor as stored (any block type), borrowed from the model's mmap: `n` matrices of
/// `rows × cols` (ggml order `[cols, rows, n]`; 1-D tensors are one row, 2-D ones have `n = 1`).
#[derive(Clone, Copy, Debug)]
pub struct QTensor<'m> {
    pub name: &'m str,
    pub ty: GgmlType,
    pub cols: usize,
    pub rows: usize,
    pub n: usize,
    data: &'m [u8],
    row_bytes: usize,
}

impl<'m> QTensor<'m> {
    /// A view over `data` (`n × rows × row_bytes(cols)` bytes).
    pub fn new(
        name: &'m str,
        ty: GgmlType,
        [cols, rows, n]: [usize; 3],
        data: &'m [u8],
    ) -> Result<Self, ViewError> {
        let shape = |msg: String| ViewError::Shape {
            name: name.into(),
            msg,
        };
        let row_bytes = ty.row_bytes(cols as u64).ok_or_else(|| {
            shape(format!(
                "{cols} columns not a multiple of the {} block",
                ty.name()
            ))
        })? as usize;
        if data.len() != row_bytes * rows * n {
            return Err(shape(format!(
                "{} bytes for {n}×{rows}×{row_bytes}",
                data.len()
            )));
        }
        Ok(Self {
            name,
            ty,
            cols,
            rows,
            n,
            data,
            row_bytes,
        })
    }

    /// The tensor `name` of `model` (1 to 3 dimensions).
    pub fn from_model(model: &'m GgufModel, name: &str) -> Result<Self, ViewError> {
        let missing = || ViewError::Missing(name.into());
        let t = model.tensor(name).ok_or_else(missing)?;
        let data = model.tensor_data(name).ok_or_else(missing)?;
        let d: Vec<usize> = t.dims.iter().map(|&v| v as usize).collect();
        let shape = match d.as_slice() {
            [c] => [*c, 1, 1],
            [c, r] => [*c, *r, 1],
            [c, r, n] => [*c, *r, *n],
            _ => {
                return Err(ViewError::Shape {
                    name: name.into(),
                    msg: format!("expected 1 to 3 dims, got {d:?}"),
                });
            }
        };
        Self::new(&t.name, t.ty, shape, data)
    }

    /// Elements of the whole tensor.
    pub fn len(&self) -> usize {
        self.cols * self.rows * self.n
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// All the bytes, as stored.
    pub fn data(&self) -> &'m [u8] {
        self.data
    }

    /// Matrix `i` of a 3-D tensor (e.g. one routed expert), as a 2-D view.
    pub fn matrix(&self, i: usize) -> Self {
        assert!(i < self.n);
        let stride = self.row_bytes * self.rows;
        Self {
            n: 1,
            data: &self.data[i * stride..(i + 1) * stride],
            ..*self
        }
    }

    /// Whether the shape is exactly `[cols, rows, n]`.
    pub fn has_shape(&self, cols: usize, rows: usize, n: usize) -> bool {
        (self.cols, self.rows, self.n) == (cols, rows, n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn views_check_sizes_and_split_matrices() {
        let data: Vec<u8> = (0..2 * 3 * 4 * 4).map(|i| i as u8).collect();
        let t = QTensor::new("x", GgmlType::F32, [4, 3, 2], &data).unwrap();
        assert_eq!((t.len(), t.row_bytes()), (24, 16));
        let m1 = t.matrix(1);
        assert!(m1.has_shape(4, 3, 1));
        assert_eq!(m1.data()[0], 48);
        assert!(QTensor::new("x", GgmlType::F32, [4, 3, 3], &data).is_err());
        assert!(QTensor::new("x", GgmlType::Q8_0, [4, 1, 1], &data[..4]).is_err());
    }
}
