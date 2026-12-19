//! Images in chat requests (M15): `{"type": "image_url", "image_url": {"url": "data:…;base64,…"}}`
//! parts. Only `data:` URLs are accepted (the server fetches nothing). Each image goes through the
//! [`ImageEncoder`]; its tokens replace one `<|image_pad|>` of the prompt.

use serde_json::{Value, json};

/// An image as the model takes it: `gh × gw` merged tokens, `gh · gw × n_embd` values.
pub struct EncodedImage {
    pub gh: usize,
    pub gw: usize,
    pub embeds: Vec<f32>,
    /// Hash of the file's content (0: unknown), for the prefix cache.
    pub hash: u64,
}

/// Turns the bytes of a PNG or JPEG file into embeddings (blocking, may take seconds).
pub trait ImageEncoder: Send + Sync {
    fn encode(&self, bytes: &[u8]) -> Result<EncodedImage, String>;
}

/// Most bytes of one decoded image.
pub const MAX_IMAGE_BYTES: usize = 20 << 20;

/// Standard-alphabet base64, whitespace ignored, padding optional.
pub fn base64_decode(s: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in s.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return Err(format!("invalid base64 byte {c:#04x}")),
        };
        acc = (acc << 6) | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
        if out.len() > MAX_IMAGE_BYTES {
            return Err(format!("image larger than {MAX_IMAGE_BYTES} bytes"));
        }
    }
    Ok(out)
}

/// The bytes of a `data:` URL.
fn data_url(url: &str) -> Result<Vec<u8>, String> {
    let rest = url
        .strip_prefix("data:")
        .ok_or("only data: URLs are accepted for images")?;
    let (meta, data) = rest.split_once(',').ok_or("malformed data: URL")?;
    if !meta.ends_with(";base64") {
        return Err("image data: URLs must be base64".into());
    }
    base64_decode(data)
}

/// Takes the images out of `messages`: every `image_url` part becomes `{"type": "image"}` (what
/// the chat template turns into one placeholder), and the decoded files are returned in order.
pub fn extract_images(messages: &mut [Value]) -> Result<Vec<Vec<u8>>, String> {
    let mut images = Vec::new();
    for m in messages {
        let Some(parts) = m.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        for part in parts {
            if part.get("type").and_then(Value::as_str) != Some("image_url") {
                continue;
            }
            let url = match &part["image_url"] {
                Value::String(s) => s.as_str(),
                v => v
                    .get("url")
                    .and_then(Value::as_str)
                    .ok_or("image_url without url")?,
            };
            images.push(data_url(url)?);
            *part = json!({"type": "image"});
        }
    }
    Ok(images)
}

/// Replaces each `pad` of `tokens` by as many copies as the image it stands for has tokens;
/// returns the tokens and, per image, the row of its first token.
pub fn expand_pads(
    tokens: &[u32],
    pad: u32,
    counts: &[usize],
) -> Result<(Vec<u32>, Vec<usize>), String> {
    let mut out = Vec::with_capacity(tokens.len() + counts.iter().sum::<usize>());
    let mut starts = Vec::new();
    for &t in tokens {
        if t == pad {
            let n = *counts.get(starts.len()).ok_or_else(|| {
                format!(
                    "the prompt has more image placeholders than the {} images sent",
                    counts.len()
                )
            })?;
            starts.push(out.len());
            out.extend(std::iter::repeat_n(pad, n));
        } else {
            out.push(t);
        }
    }
    if starts.len() != counts.len() {
        return Err(format!(
            "{} images sent but the prompt has {} placeholders",
            counts.len(),
            starts.len()
        ));
    }
    Ok((out, starts))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_decodes_with_and_without_padding() {
        assert_eq!(base64_decode("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64_decode("aGVsbG8").unwrap(), b"hello");
        assert_eq!(base64_decode("aGVs\nbG8h").unwrap(), b"hello!");
        assert_eq!(base64_decode("").unwrap(), b"");
        assert!(base64_decode("a$b").is_err());
    }

    #[test]
    fn extracts_data_urls_and_rejects_others() {
        let mut m = vec![json!({"role": "user", "content": [
            {"type": "text", "text": "what?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}},
            {"type": "image_url", "image_url": "data:image/jpeg;base64,aGk="},
        ]})];
        let imgs = extract_images(&mut m).unwrap();
        assert_eq!(imgs, vec![b"hi".to_vec(), b"hi".to_vec()]);
        assert_eq!(m[0]["content"][1], json!({"type": "image"}));
        assert_eq!(m[0]["content"][0]["text"], "what?");
        let mut bad = vec![json!({"content": [
            {"type": "image_url", "image_url": {"url": "http://example.com/a.png"}}]})];
        assert!(extract_images(&mut bad).unwrap_err().contains("data:"));
        let mut plain = vec![json!({"role": "user", "content": "text only"})];
        assert!(extract_images(&mut plain).unwrap().is_empty());
    }

    #[test]
    fn pads_expand_in_order() {
        let (t, s) = expand_pads(&[1, 9, 2, 9, 3], 9, &[2, 3]).unwrap();
        assert_eq!(t, vec![1, 9, 9, 2, 9, 9, 9, 3]);
        assert_eq!(s, vec![1, 4]);
        assert!(expand_pads(&[1, 9], 9, &[]).is_err());
        assert!(expand_pads(&[1], 9, &[2]).is_err());
    }
}
