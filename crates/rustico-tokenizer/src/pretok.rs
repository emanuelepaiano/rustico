//! Pre-tokenizer splitting text into words before BPE.
//!
//! Port of `unicode_regex_split_custom_qwen35` from llama.cpp `src/unicode.cpp` (MIT, commit
//! 5c28615b8), a hand-written matcher for the Qwen3.5 regex
//! `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`.
//! The control flow mirrors the C++ (including its quirks) so the words are identical.

use crate::unicode::{Flags, letter_case};

/// Splits `text` into words; returns byte ranges covering the whole input.
pub fn split_qwen35(text: &str) -> Vec<std::ops::Range<usize>> {
    let cpts: Vec<(usize, char)> = text.char_indices().collect();
    let n = cpts.len();
    let byte_at = |p: usize| if p < n { cpts[p].0 } else { text.len() };
    let cpt = |p: usize| if p < n { Some(cpts[p].1) } else { None };
    let fl = |p: usize| {
        if p < n {
            Flags::of(cpts[p].1)
        } else {
            Flags::default()
        }
    };
    let is_rn = |c: Option<char>| matches!(c, Some('\r' | '\n'));

    let mut words = Vec::new();
    let mut prev = 0usize;
    let mut add = |end: usize, words: &mut Vec<std::ops::Range<usize>>| {
        if end > prev {
            words.push(byte_at(prev)..byte_at(end));
        }
        prev = end;
    };

    let mut pos = 0;
    while pos < n {
        let c = cpts[pos].1;
        let flags = fl(pos);

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if c == '\'' && pos + 1 < n {
            let next = cpt(pos + 1).unwrap().to_ascii_lowercase();
            if matches!(next, 's' | 't' | 'm' | 'd') {
                pos += 2;
                add(pos, &mut words);
                continue;
            }
            if pos + 2 < n {
                let nn = cpt(pos + 2).unwrap().to_ascii_lowercase();
                if matches!((next, nn), ('r', 'e') | ('v', 'e') | ('l', 'l')) {
                    pos += 3;
                    add(pos, &mut words);
                    continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if !(c == '\r' || c == '\n' || flags.is_number())
            && (flags.is_letter()
                || flags.is_mark()
                || fl(pos + 1).is_mark()
                || fl(pos + 1).is_letter())
        {
            pos += 1;
            while fl(pos).is_letter() || fl(pos).is_mark() {
                pos += 1;
            }
            add(pos, &mut words);
            continue;
        }

        // \p{N}
        if flags.is_number() {
            pos += 1;
            add(pos, &mut words);
            continue;
        }

        // <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        let other = |f: Flags| {
            !(f.is_whitespace() || f.is_letter() || f.is_mark() || f.is_number()) && f.is_defined()
        };
        let mut flags2 = if c == ' ' { fl(pos + 1) } else { flags };
        if other(flags2) && flags.is_defined() {
            if c == ' ' {
                pos += 1;
            }
            while other(flags2) {
                pos += 1;
                flags2 = fl(pos);
            }
            while is_rn(cpt(pos)) {
                pos += 1;
            }
            add(pos, &mut words);
            continue;
        }

        let mut num_ws = 0;
        let mut last_rn_end = 0;
        while fl(pos + num_ws).is_whitespace() {
            if is_rn(cpt(pos + num_ws)) {
                last_rn_end = pos + num_ws + 1;
            }
            num_ws += 1;
        }

        // \s*[\r\n]+
        if last_rn_end > 0 {
            pos = last_rn_end;
            add(pos, &mut words);
            continue;
        }

        // \s+(?!\S)
        if num_ws > 1 && cpt(pos + num_ws).is_some() {
            pos += num_ws - 1;
            add(pos, &mut words);
            continue;
        }

        // \s+
        if num_ws > 0 {
            pos += num_ws;
            add(pos, &mut words);
            continue;
        }

        // no match
        pos += 1;
        add(pos, &mut words);
    }
    words
}

/// Splits `text` as llama.cpp's `tekken-num3` regex does (`llama-vocab.cpp`, commit 71cc0a444):
///
/// 1. `[^\r\n\p{L}\p{N}]?U*W+` then `[^\r\n\p{L}\p{N}]?U+W*`, with `U` = `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]`
///    and `W` = `[\p{Ll}\p{Lm}\p{Lo}\p{M}]`;
/// 2. digits in groups of three aligned to the right of their run;
/// 3. ` ?[^\s\p{L}\p{N}]+[\r\n/]*`;
/// 4. `\s*[\r\n]+|\s+(?!\S)|\s+`.
pub fn split_tekken_num3(text: &str) -> Vec<std::ops::Range<usize>> {
    let cpts: Vec<(usize, char)> = text.char_indices().collect();
    let n = cpts.len();
    let byte_at = |p: usize| if p < n { cpts[p].0 } else { text.len() };
    let fl = |p: usize| {
        if p < n {
            Flags::of(cpts[p].1)
        } else {
            Flags::default()
        }
    };
    let is_rn = |p: usize| p < n && matches!(cpts[p].1, '\r' | '\n');
    // Membership in `U` and `W`: a letter of the other case is excluded.
    let cased = |p: usize, other: u8| {
        p < n && (fl(p).is_mark() || (fl(p).is_letter() && letter_case(cpts[p].1) != other))
    };
    let upper = |p: usize| cased(p, 1);
    let lower = |p: usize| cased(p, 2);
    let punct = |p: usize| {
        let f = fl(p);
        p < n && !(f.is_whitespace() || f.is_letter() || f.is_number())
    };
    // End of the run of `class` that starts at `p`.
    let run = |mut p: usize, class: &dyn Fn(usize) -> bool| {
        while class(p) {
            p += 1;
        }
        p
    };

    // Alternative 1. The optional prefix is tried first, then left out.
    let word = |pos: usize| -> Option<usize> {
        let prefix = !(is_rn(pos) || fl(pos).is_letter() || fl(pos).is_number());
        let starts = [prefix.then_some(pos + 1), Some(pos)];
        // `U*W+`: the last place of the `U` run (or just after it) where `W+` can begin.
        let mixed = starts.into_iter().flatten().find_map(|s| {
            let end = run(s, &upper);
            (s..=end).rev().find(|&i| lower(i)).map(|i| run(i, &lower))
        });
        // `U+W*`
        mixed.or_else(|| {
            starts
                .into_iter()
                .flatten()
                .find(|&s| upper(s))
                .map(|s| run(run(s, &upper), &lower))
        })
    };

    let mut words = Vec::new();
    let mut pos = 0;
    while pos < n {
        let number = |p: usize| fl(p).is_number();
        let end = if let Some(end) = word(pos) {
            end
        } else if number(pos) {
            let len = run(pos, &number) - pos;
            pos + (len - 1) % 3 + 1
        } else if punct(pos) || (cpts[pos].1 == ' ' && punct(pos + 1)) {
            let first = if punct(pos) { pos } else { pos + 1 };
            run(run(first, &punct), &|p| {
                is_rn(p) || (p < n && cpts[p].1 == '/')
            })
        } else {
            // Only whitespace is left: every other character matched above.
            let end = run(pos, &|p| fl(p).is_whitespace()).max(pos + 1);
            match (pos..end).rev().find(|&p| is_rn(p)) {
                Some(last) => last + 1,
                None if end < n && end - pos > 1 => end - 1,
                None => end,
            }
        };
        words.push(byte_at(pos)..byte_at(end));
        pos = end;
    }
    words
}
