//! `cargo run --release -p rustico-vision --example resize -- in.png W H out.rgb`
//! Bicubic-resizes with the engine's code (for comparison with Pillow).
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let img = rustico_vision::decode(&std::fs::read(&a[1]).unwrap()).unwrap();
    let out = rustico_vision::resize_bicubic(&img, a[2].parse().unwrap(), a[3].parse().unwrap());
    std::fs::write(&a[4], out.data).unwrap();
}
