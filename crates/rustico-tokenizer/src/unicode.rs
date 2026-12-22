//! Codepoint classes and the GPT-2 byte ↔ unicode mapping, matching llama.cpp's `unicode.cpp`.

use crate::unicode_tables::{CASE_RANGES, CATEGORY_RANGES, WHITESPACE};

/// Letter case of `c`: 1 for `\p{Ll}`, 2 for `\p{Lu}`/`\p{Lt}`, 0 otherwise.
pub fn letter_case(c: char) -> u8 {
    let i = CASE_RANGES.partition_point(|&(start, _)| start <= c as u32) - 1;
    CASE_RANGES[i].1
}

/// Codepoint classes used by the pre-tokenizer. `0` means "outside the fragment".
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Flags(u8);

impl Flags {
    const NUMBER: u8 = 1;
    const LETTER: u8 = 2;
    const MARK: u8 = 4;
    const WHITESPACE: u8 = 8;
    /// Set for every codepoint (llama.cpp's `as_uint() != 0`).
    const DEFINED: u8 = 16;

    pub fn of(c: char) -> Self {
        let cp = c as u32;
        let i = CATEGORY_RANGES.partition_point(|&(start, _)| start <= cp) - 1;
        let mut f = CATEGORY_RANGES[i].1 | Self::DEFINED;
        if WHITESPACE.binary_search(&cp).is_ok() {
            f |= Self::WHITESPACE;
        }
        Flags(f)
    }
    pub fn is_number(self) -> bool {
        self.0 & Self::NUMBER != 0
    }
    pub fn is_letter(self) -> bool {
        self.0 & Self::LETTER != 0
    }
    pub fn is_mark(self) -> bool {
        self.0 & Self::MARK != 0
    }
    pub fn is_whitespace(self) -> bool {
        self.0 & Self::WHITESPACE != 0
    }
    pub fn is_defined(self) -> bool {
        self.0 != 0
    }
}

/// GPT-2 `bytes_to_unicode`: printable bytes map to themselves, the rest to U+0100….
pub fn byte_to_char_table() -> [char; 256] {
    let mut map = ['\0'; 256];
    let mut set = [false; 256];
    for b in (0x21..=0x7e).chain(0xa1..=0xac).chain(0xae..=0xff) {
        map[b] = char::from_u32(b as u32).unwrap();
        set[b] = true;
    }
    let mut n = 0;
    for b in 0..256 {
        if !set[b] {
            map[b] = char::from_u32(256 + n).unwrap();
            n += 1;
        }
    }
    map
}
