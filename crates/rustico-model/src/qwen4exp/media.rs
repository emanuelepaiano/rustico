//! Images inside a sequence (M15): where their embeddings go and which RoPE positions the tokens
//! get. Qwen3-VL style mRoPE: an image of `gh × gw` merged tokens starting at rope position `p`
//! has token `(y, x)` at `(t, h, w) = (p, p + y, p + x)`, and the text after it continues at
//! `p + max(gh, gw)`, so the position of a text token is its row minus the rows the images before
//! it saved.

use std::sync::Arc;

/// The embeddings of one image, to replace those of the `n` placeholder tokens at row `start`
/// (absolute: the index of the token in the sequence).
#[derive(Debug, Clone)]
pub struct Media {
    pub start: usize,
    /// Merged grid: `n = gh · gw` tokens, row-major.
    pub gh: usize,
    pub gw: usize,
    /// `n × n_embd` f32.
    pub embeds: Arc<Vec<f32>>,
    /// Hash of the image's content (0: unknown). With it the prefix cache can key the rows of the
    /// image: the same picture at the same place of the same text gives the same keys and rows.
    pub hash: u64,
}

impl Media {
    pub fn n(&self) -> usize {
        self.gh * self.gw
    }

    pub fn end(&self) -> usize {
        self.start + self.n()
    }

    /// Rope positions the image saves: its rows minus the span it takes in position space.
    fn saved(&self) -> usize {
        self.n() - self.gh.max(self.gw)
    }
}

/// `(t, h, w, e)` for the tokens at rows `a .. a + n`, or `None` when they are all plain text
/// before any image (the default positions then apply). `media` is sorted by `start` and does
/// not overlap.
pub fn rope_positions(media: &[Media], a: usize, n: usize) -> Option<Vec<i32>> {
    if media.first().is_none_or(|m| m.start >= a + n) {
        return None;
    }
    let mut out = Vec::with_capacity(4 * n);
    let mut saved = 0usize; // positions saved by the images that end before the current row
    let mut mi = 0;
    // Skip the images that end before `a`.
    while mi < media.len() && media[mi].end() <= a {
        saved += media[mi].saved();
        mi += 1;
    }
    for row in a..a + n {
        while mi < media.len() && media[mi].end() <= row {
            saved += media[mi].saved();
            mi += 1;
        }
        match media.get(mi) {
            Some(m) if m.start <= row => {
                let p = (m.start - saved) as i32;
                let i = row - m.start;
                out.extend([p, p + (i / m.gw) as i32, p + (i % m.gw) as i32, 0]);
            }
            _ => {
                let p = (row - saved) as i32;
                out.extend([p, p, p, 0]);
            }
        }
    }
    Some(out)
}

/// The images that overlap rows `a .. a + n`: `(media, first row of it inside the range, first
/// row of its embeddings to take, rows)`.
pub fn overlaps(media: &[Media], a: usize, n: usize) -> Vec<(&Media, usize, usize, usize)> {
    media
        .iter()
        .filter_map(|m| {
            let (lo, hi) = (m.start.max(a), m.end().min(a + n));
            (lo < hi).then(|| (m, lo - a, lo - m.start, hi - lo))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn img(start: usize, gh: usize, gw: usize) -> Media {
        Media {
            hash: 0,
            start,
            gh,
            gw,
            embeds: Arc::new(vec![0.0; gh * gw * 2]),
        }
    }

    #[test]
    fn text_before_images_keeps_default_positions() {
        assert_eq!(rope_positions(&[], 0, 4), None);
        assert_eq!(rope_positions(&[img(10, 2, 3)], 0, 10), None);
    }

    #[test]
    fn image_tokens_and_text_after_them() {
        // 3 text tokens, an image of 2×3 tokens at row 3, then text.
        let m = [img(3, 2, 3)];
        let p = rope_positions(&m, 0, 11).unwrap();
        let tok = |i: usize| &p[4 * i..4 * i + 4];
        assert_eq!(tok(2), &[2, 2, 2, 0]);
        assert_eq!(tok(3), &[3, 3, 3, 0]); // (y 0, x 0)
        assert_eq!(tok(5), &[3, 3, 5, 0]); // (0, 2)
        assert_eq!(tok(6), &[3, 4, 3, 0]); // (1, 0)
        assert_eq!(tok(8), &[3, 4, 5, 0]); // (1, 2)
        // The image took max(2, 3) = 3 positions: row 9 is position 6.
        assert_eq!(tok(9), &[6, 6, 6, 0]);
        assert_eq!(tok(10), &[7, 7, 7, 0]);
    }

    #[test]
    fn chunks_agree_with_the_whole() {
        let m = [img(2, 2, 2), img(9, 1, 3)];
        let whole = rope_positions(&m, 0, 16).unwrap();
        let mut parts = Vec::new();
        for (a, n) in [(0, 3), (3, 4), (7, 5), (12, 4)] {
            if let Some(p) = rope_positions(&m, a, n) {
                parts.extend(p);
            } else {
                parts.extend((a..a + n).flat_map(|r| [r as i32, r as i32, r as i32, 0]));
            }
        }
        assert_eq!(whole, parts);
        // Second image: saved 4 − 2 = 2 before it; starts at row 9 → position 7.
        assert_eq!(&whole[4 * 9..4 * 9 + 4], &[7, 7, 7, 0]);
        // After both: saved 2 + (3 − 3) = 2.
        assert_eq!(&whole[4 * 15..4 * 15 + 4], &[13, 13, 13, 0]);
    }

    #[test]
    fn overlaps_slice_the_embeddings() {
        let m = [img(4, 2, 2)];
        assert_eq!(overlaps(&m, 0, 4).len(), 0);
        let o = overlaps(&m, 5, 10);
        assert_eq!((o[0].1, o[0].2, o[0].3), (0, 1, 3));
        let o = overlaps(&m, 0, 6);
        assert_eq!((o[0].1, o[0].2, o[0].3), (4, 0, 2));
    }
}
