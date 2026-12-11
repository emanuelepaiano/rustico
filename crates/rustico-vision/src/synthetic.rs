//! The synthetic images of llama.cpp's `llama-mtmd-debug -p encode` (values fed to the encoder
//! as they are, no normalization), for golden tests.

use crate::PreprocessedImage;

fn pixel(kind: &str, x: usize, y: usize, n: usize) -> [f32; 3] {
    match kind {
        "gray" => [0.5; 3],
        "white" => [1.0; 3],
        "black" => [0.0; 3],
        "cb" => [if (x + y) % 2 == 1 { 0.0 } else { 1.0 }; 3],
        "rainbow" => {
            let (cx, cy) = (n as f32 / 2.0, n as f32 / 2.0);
            let maxd = (cx * cx + cy * cy).sqrt();
            let (dx, dy) = (x as f32 - cx, y as f32 - cy);
            let mut hue = dy.atan2(dx) / (2.0 * std::f32::consts::PI);
            if hue < 0.0 {
                hue += 1.0;
            }
            let sat = ((dx * dx + dy * dy).sqrt() / maxd).min(1.0);
            let h6 = hue * 6.0;
            let i6 = h6 as i32;
            let f = h6 - i6 as f32;
            let (p, q, t) = (1.0 - sat, 1.0 - sat * f, 1.0 - sat * (1.0 - f));
            match i6 % 6 {
                0 => [1.0, t, p],
                1 => [q, 1.0, p],
                2 => [p, 1.0, t],
                3 => [p, q, 1.0],
                4 => [t, p, 1.0],
                _ => [1.0, p, q],
            }
        }
        _ => panic!("unknown image {kind}"),
    }
}

/// `kind`: gray, white, black, cb (checkerboard) or rainbow; a square image of `n` pixels.
pub fn synthetic(kind: &str, n: usize) -> PreprocessedImage {
    let mut data = vec![0f32; 3 * n * n];
    for y in 0..n {
        for x in 0..n {
            let px = pixel(kind, x, y, n);
            for c in 0..3 {
                data[c * n * n + y * n + x] = px[c];
            }
        }
    }
    PreprocessedImage { w: n, h: n, data }
}
