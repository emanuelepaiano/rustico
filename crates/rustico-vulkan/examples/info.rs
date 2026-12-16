fn main() {
    match rustico_vulkan::enumerate() {
        Ok(v) => {
            for d in v {
                println!("{d:#?}");
            }
        }
        Err(e) => eprintln!("{e}"),
    }
}
