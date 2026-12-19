//! Images in chat requests (M15): `{"type": "image_url", "image_url": {"url": "data:…;base64,…"}}`
//! parts. `data:` URLs always; `http://` URLs only with `--allow-remote-media` (see [`fetch`]: public
//! addresses only, no redirects, size and time bounds; `https://` needs a TLS client this build
//! does not have). Each image goes through the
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

/// Most frames of one `video` part (each one costs as many tokens as an image).
pub const MAX_VIDEO_FRAMES: usize = 32;

/// Turns the `{"type": "video", "frames": [url, …], "fps": n}` parts of `content` into what they
/// stand for: for each frame an optional text part with its time (`fps` given: `<1.5 seconds>`)
/// and an `image_url` part. The model sees a sequence of images; the container is not decoded.
fn expand_videos(parts: &mut Vec<Value>) -> Result<(), String> {
    if !parts
        .iter()
        .any(|p| p.get("type").and_then(Value::as_str) == Some("video"))
    {
        return Ok(());
    }
    let mut out = Vec::with_capacity(parts.len());
    for part in parts.drain(..) {
        if part.get("type").and_then(Value::as_str) != Some("video") {
            out.push(part);
            continue;
        }
        let frames = part
            .get("frames")
            .and_then(Value::as_array)
            .ok_or("a video part needs a `frames` array of image URLs")?;
        if frames.is_empty() || frames.len() > MAX_VIDEO_FRAMES {
            return Err(format!(
                "a video part takes 1 to {MAX_VIDEO_FRAMES} frames, got {}",
                frames.len()
            ));
        }
        let fps = part.get("fps").and_then(Value::as_f64).filter(|f| *f > 0.0);
        for (i, f) in frames.iter().enumerate() {
            if let Some(fps) = fps {
                out.push(
                    json!({"type": "text", "text": format!("<{:.1} seconds>", i as f64 / fps)}),
                );
            }
            let url = f
                .as_str()
                .or_else(|| f.get("url").and_then(Value::as_str))
                .ok_or("every frame of a video is an image URL")?;
            out.push(json!({"type": "image_url", "image_url": {"url": url}}));
        }
    }
    *parts = out;
    Ok(())
}

/// Where an image of a request comes from.
#[derive(Debug, PartialEq, Eq)]
pub enum ImageRef {
    /// A `data:` URL, already decoded.
    Data(Vec<u8>),
    /// An `http://` URL, to fetch (only when the server allows remote media).
    Url(String),
}

/// Takes the images out of `messages`: every `image_url` part becomes `{"type": "image"}` (what
/// the chat template turns into one placeholder), and the references are returned in order.
pub fn extract_images(messages: &mut [Value]) -> Result<Vec<ImageRef>, String> {
    let mut images = Vec::new();
    for m in messages {
        let Some(parts) = m.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        expand_videos(parts)?;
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
            images.push(if url.starts_with("http://") {
                ImageRef::Url(url.to_string())
            } else if url.starts_with("https://") {
                return Err(
                    "https:// images need a TLS client, which this build does not have; \
                            send a data: URL or an http:// one"
                        .into(),
                );
            } else {
                ImageRef::Data(data_url(url)?)
            });
            *part = json!({"type": "image"});
        }
    }
    Ok(images)
}

/// Whether `ip` is an address a server may fetch from on a client's behalf: not loopback, private,
/// link-local, shared (CGNAT), multicast, unspecified or documentation space, and for IPv6 not
/// unique-local; an IPv4-mapped IPv6 address is judged as the IPv4 address it wraps.
pub fn is_public_ip(ip: std::net::IpAddr) -> bool {
    use std::net::IpAddr;
    match ip {
        IpAddr::V4(v) => {
            let o = v.octets();
            !(v.is_loopback()
                || v.is_private()
                || v.is_link_local()
                || v.is_unspecified()
                || v.is_broadcast()
                || v.is_multicast()
                || v.is_documentation()
                || o[0] == 0
                || (o[0] == 100 && (64..128).contains(&o[1]))
                || o[0] >= 240)
        }
        IpAddr::V6(v) => match v.to_ipv4_mapped() {
            Some(m) => is_public_ip(IpAddr::V4(m)),
            None => {
                let s = v.segments();
                !(v.is_loopback()
                    || v.is_unspecified()
                    || v.is_multicast()
                    || (s[0] & 0xfe00) == 0xfc00
                    || (s[0] & 0xffc0) == 0xfe80
                    || (s[0] == 0x2001 && s[1] == 0x0db8))
            }
        },
    }
}

/// `http://host[:port]/path?query` → (host, port, path); no credentials, no fragments.
fn parse_http_url(url: &str) -> Result<(String, u16, String), String> {
    let rest = url.strip_prefix("http://").ok_or("not an http:// URL")?;
    let (auth, path) = match rest.find(['/', '?']) {
        Some(i) if rest.as_bytes()[i] == b'/' => (&rest[..i], rest[i..].to_string()),
        Some(i) => (&rest[..i], format!("/{}", &rest[i..])),
        None => (rest, "/".to_string()),
    };
    if auth.contains('@') {
        return Err("URLs with credentials are not accepted".into());
    }
    if path.bytes().any(|b| b <= b' ' || b == b'#') {
        return Err("malformed URL".into());
    }
    let (host, port) = match auth.rsplit_once(':') {
        Some((h, p)) if !h.ends_with(']') || h.starts_with('[') => (
            h,
            p.parse::<u16>().map_err(|_| "malformed port in the URL")?,
        ),
        _ => (auth, 80),
    };
    let host = host.trim_start_matches('[').trim_end_matches(']');
    if host.is_empty() {
        return Err("URL without host".into());
    }
    Ok((host.to_string(), port, path))
}

/// Most time a remote image may take, connection and body together.
pub const FETCH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// Fetches an `http://` image on behalf of a request. The host is resolved here, every address must
/// be public (unless `allow_private`, for tests), and the connection goes to the address checked, so
/// a second DNS answer cannot move it elsewhere. HTTP/1.0 (no chunked bodies), no redirects,
/// status 200 only, at most [`MAX_IMAGE_BYTES`], at most [`FETCH_TIMEOUT`].
pub async fn fetch(url: &str, allow_private: bool) -> Result<Vec<u8>, String> {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let (host, port, path) = parse_http_url(url)?;
    let work = async {
        let addrs: Vec<std::net::SocketAddr> = tokio::net::lookup_host((host.as_str(), port))
            .await
            .map_err(|e| format!("cannot resolve {host}: {e}"))?
            .collect();
        if addrs.is_empty() {
            return Err(format!("{host} has no address"));
        }
        if !allow_private && let Some(a) = addrs.iter().find(|a| !is_public_ip(a.ip())) {
            return Err(format!(
                "{host} resolves to {}, which is not a public address",
                a.ip()
            ));
        }
        let mut s = tokio::net::TcpStream::connect(addrs[0])
            .await
            .map_err(|e| format!("cannot connect to {host}: {e}"))?;
        let hostport = if port == 80 {
            host.clone()
        } else {
            format!("{host}:{port}")
        };
        let req = format!(
            "GET {path} HTTP/1.0\r\nHost: {hostport}\r\nAccept: image/*\r\nUser-Agent: rustico\r\nConnection: close\r\n\r\n"
        );
        s.write_all(req.as_bytes())
            .await
            .map_err(|e| e.to_string())?;
        let mut buf = Vec::new();
        let mut chunk = [0u8; 16 << 10];
        loop {
            let n = s.read(&mut chunk).await.map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&chunk[..n]);
            if buf.len() > MAX_IMAGE_BYTES + (64 << 10) {
                return Err(format!("image larger than {MAX_IMAGE_BYTES} bytes"));
            }
        }
        let end = buf
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .ok_or("malformed HTTP response")?;
        let head = String::from_utf8_lossy(&buf[..end]);
        let status = head.lines().next().unwrap_or("");
        if status.split_whitespace().nth(1) != Some("200") {
            return Err(format!(
                "the server answered `{status}` (redirects are not followed)"
            ));
        }
        let body = buf.split_off(end + 4);
        if body.len() > MAX_IMAGE_BYTES {
            return Err(format!("image larger than {MAX_IMAGE_BYTES} bytes"));
        }
        Ok(body)
    };
    tokio::time::timeout(FETCH_TIMEOUT, work)
        .await
        .map_err(|_| {
            format!(
                "fetching {host} took more than {} s",
                FETCH_TIMEOUT.as_secs()
            )
        })?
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
        assert_eq!(
            imgs,
            vec![
                ImageRef::Data(b"hi".to_vec()),
                ImageRef::Data(b"hi".to_vec())
            ]
        );
        assert_eq!(m[0]["content"][1], json!({"type": "image"}));
        assert_eq!(m[0]["content"][0]["text"], "what?");
        let mut bad = vec![json!({"content": [
            {"type": "image_url", "image_url": {"url": "http://example.com/a.png"}}]})];
        assert_eq!(
            extract_images(&mut bad).unwrap(),
            vec![ImageRef::Url("http://example.com/a.png".into())]
        );
        let mut tls = vec![json!({"content": [
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]})];
        assert!(extract_images(&mut tls).unwrap_err().contains("TLS"));
        let mut other = vec![json!({"content": [
            {"type": "image_url", "image_url": {"url": "file:///etc/passwd"}}]})];
        assert!(extract_images(&mut other).unwrap_err().contains("data:"));
        let mut plain = vec![json!({"role": "user", "content": "text only"})];
        assert!(extract_images(&mut plain).unwrap().is_empty());
    }

    #[test]
    fn only_public_addresses_are_fetched() {
        let ok = |s: &str| is_public_ip(s.parse().unwrap());
        for a in ["8.8.8.8", "93.184.216.34", "2606:4700::1111"] {
            assert!(ok(a), "{a}");
        }
        for a in [
            "127.0.0.1",
            "10.1.2.3",
            "172.16.0.1",
            "172.31.255.255",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "0.0.0.0",
            "255.255.255.255",
            "224.0.0.1",
            "240.0.0.1",
            "192.0.2.1",
            "::1",
            "::",
            "fc00::1",
            "fd12::1",
            "fe80::1",
            "ff02::1",
            "::ffff:127.0.0.1",
            "::ffff:10.0.0.1",
            "2001:db8::1",
        ] {
            assert!(!ok(a), "{a}");
        }
        assert!(ok("172.32.0.1") && ok("100.128.0.1"));
    }

    #[test]
    fn http_urls_are_parsed_strictly() {
        assert_eq!(
            parse_http_url("http://example.com/a/b.png?x=1").unwrap(),
            ("example.com".into(), 80, "/a/b.png?x=1".into())
        );
        assert_eq!(
            parse_http_url("http://example.com:8080").unwrap(),
            ("example.com".into(), 8080, "/".into())
        );
        assert_eq!(
            parse_http_url("http://[::1]:9/x").unwrap(),
            ("::1".into(), 9, "/x".into())
        );
        for bad in [
            "http://user:pw@example.com/a",
            "http://example.com/a b",
            "http://example.com/a#f",
            "http://:80/a",
            "http://example.com:99999/a",
            "ftp://example.com/a",
        ] {
            assert!(parse_http_url(bad).is_err(), "{bad}");
        }
    }

    /// A tiny HTTP/1.0 server on the loopback answering with `reply`.
    async fn serve_once(reply: Vec<u8>) -> u16 {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = l.local_addr().unwrap().port();
        tokio::spawn(async move {
            let (mut s, _) = l.accept().await.unwrap();
            let mut b = [0u8; 1024];
            let _ = s.read(&mut b).await;
            s.write_all(&reply).await.unwrap();
        });
        port
    }

    #[tokio::test]
    async fn fetch_refuses_private_hosts_and_reads_a_plain_answer() {
        // The default policy refuses the loopback before connecting.
        let e = fetch("http://127.0.0.1:1/a.png", false).await.unwrap_err();
        assert!(e.contains("not a public address"), "{e}");
        let e = fetch("http://localhost:1/a.png", false).await.unwrap_err();
        assert!(e.contains("not a public address"), "{e}");
        // With the check off (tests only) a 200 gives the body, a redirect or an error does not.
        let port =
            serve_once(b"HTTP/1.0 200 OK\r\nContent-Type: image/png\r\n\r\nPNGDATA".to_vec()).await;
        let got = fetch(&format!("http://127.0.0.1:{port}/a.png"), true)
            .await
            .unwrap();
        assert_eq!(got, b"PNGDATA");
        let port =
            serve_once(b"HTTP/1.0 302 Found\r\nLocation: http://10.0.0.1/\r\n\r\n".to_vec()).await;
        let e = fetch(&format!("http://127.0.0.1:{port}/a.png"), true)
            .await
            .unwrap_err();
        assert!(e.contains("302"), "{e}");
    }

    #[test]
    fn a_video_is_a_sequence_of_frames_with_their_times() {
        let mut m = vec![json!({"role": "user", "content": [
            {"type": "video", "frames": ["data:image/png;base64,aGk=", {"url": "http://example.com/b.png"}], "fps": 2},
            {"type": "text", "text": "what happens?"},
        ]})];
        let imgs = extract_images(&mut m).unwrap();
        assert_eq!(
            imgs,
            vec![
                ImageRef::Data(b"hi".to_vec()),
                ImageRef::Url("http://example.com/b.png".into())
            ]
        );
        let c = m[0]["content"].as_array().unwrap();
        assert_eq!(c.len(), 5);
        assert_eq!(c[0]["text"], "<0.0 seconds>");
        assert_eq!(c[1], json!({"type": "image"}));
        assert_eq!(c[2]["text"], "<0.5 seconds>");
        assert_eq!(c[4]["text"], "what happens?");
        // Without fps there are no time marks; no frames, too many frames or a bad frame is refused.
        let mut m =
            vec![json!({"content": [{"type": "video", "frames": ["data:image/png;base64,aGk="]}]})];
        extract_images(&mut m).unwrap();
        assert_eq!(m[0]["content"].as_array().unwrap().len(), 1);
        for bad in [
            json!([]),
            json!(vec!["data:image/png;base64,aGk="; MAX_VIDEO_FRAMES + 1]),
            json!([5]),
        ] {
            let mut m = vec![json!({"content": [{"type": "video", "frames": bad}]})];
            assert!(extract_images(&mut m).is_err());
        }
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
