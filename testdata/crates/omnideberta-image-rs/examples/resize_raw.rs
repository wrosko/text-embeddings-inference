fn main() {
    let a: Vec<String> = std::env::args().collect();
    let src = std::fs::read(&a[1]).unwrap();
    let (w, h): (usize, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    let out = omnideberta_image::resize_rgb(
        &src, w, h, 256, 256, omnideberta_image::ResizeBackend::Exact,
    ).unwrap();
    std::fs::write(&a[4], &out).unwrap();
    eprintln!("{}x{} -> 256x256, {} bytes", w, h, out.len());
}
