//! Stop sequences on the generated text.
//!
//! Text arrives piece by piece (one token's worth at a time); a stop string may span several
//! pieces. [`StopMatcher::push`] releases only the text that cannot be the start of a stop
//! string, holds back the rest, and reports a match: the text before it is released and the stop
//! string itself is not (as llama.cpp's server and the OpenAI API do).

/// Outcome of [`StopMatcher::push`].
#[derive(Debug, PartialEq, Eq)]
pub struct Released {
    /// Text safe to send.
    pub text: String,
    /// The index of the stop string that matched, if one did (the generation should end).
    pub stop: Option<usize>,
}

#[derive(Clone, Debug, Default)]
pub struct StopMatcher {
    stops: Vec<String>,
    held: String,
}

impl StopMatcher {
    /// Empty stop strings are ignored.
    pub fn new(stops: Vec<String>) -> Self {
        Self {
            stops: stops.into_iter().filter(|s| !s.is_empty()).collect(),
            held: String::new(),
        }
    }

    pub fn push(&mut self, piece: &str) -> Released {
        self.held.push_str(piece);
        // Earliest match; among those starting at the same byte, the first stop string.
        let hit = self
            .stops
            .iter()
            .enumerate()
            .filter_map(|(k, s)| self.held.find(s.as_str()).map(|i| (i, k)))
            .min();
        if let Some((i, k)) = hit {
            let text = self.held[..i].to_string();
            self.held.clear();
            return Released {
                text,
                stop: Some(k),
            };
        }
        // Hold back the longest suffix that is a proper prefix of a stop string.
        let keep = self
            .stops
            .iter()
            .map(|s| {
                (1..s.len().min(self.held.len() + 1))
                    .rev()
                    .find(|&n| {
                        s.is_char_boundary(n)
                            && self.held.is_char_boundary(self.held.len() - n)
                            && self.held.ends_with(&s[..n])
                    })
                    .unwrap_or(0)
            })
            .max()
            .unwrap_or(0);
        let cut = self.held.len() - keep;
        let text = self.held[..cut].to_string();
        self.held.drain(..cut);
        Released { text, stop: None }
    }

    /// The generation ended without a stop: the held-back text is released.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(stops: &[&str], pieces: &[&str]) -> (String, Option<usize>) {
        let mut m = StopMatcher::new(stops.iter().map(|s| s.to_string()).collect());
        let mut out = String::new();
        for p in pieces {
            let r = m.push(p);
            out += &r.text;
            if r.stop.is_some() {
                return (out, r.stop);
            }
        }
        out += &m.finish();
        (out, None)
    }

    #[test]
    fn stops_across_pieces_and_holds_partial_matches() {
        assert_eq!(
            run(&["</s>"], &["ab", "c<", "/", "s>tail"]),
            ("abc".into(), Some(0))
        );
        assert_eq!(run(&["</s>"], &["ab<", "x"]), ("ab<x".into(), None));
        assert_eq!(
            run(&["\n\n", "END"], &["a\n", "E", "ND"]),
            ("a\n".into(), Some(1))
        );
        assert_eq!(run(&[], &["a", "b"]), ("ab".into(), None));
        // multi-byte characters are never split
        assert_eq!(run(&["àb"], &["xà", "c"]), ("xàc".into(), None));
        assert_eq!(run(&["àb"], &["xà", "b"]), ("x".into(), Some(0)));
    }

    #[test]
    fn released_text_never_contains_a_held_prefix_too_early() {
        let mut m = StopMatcher::new(vec!["STOP".into()]);
        assert_eq!(m.push("aST").text, "a");
        assert_eq!(m.push("O").text, "");
        assert_eq!(m.push("x").text, "STOx");
    }
}
