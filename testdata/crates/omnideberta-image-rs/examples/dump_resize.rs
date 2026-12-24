// usage: dump_resize <raw_rgb_in> <sw> <sh> <dw> <dh> <out_prefix>
use omnideberta_image::{resize_rgb, ResizeBackend};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let src = std::fs::read(&a[1]).unwrap();
    let (sw, sh, dw, dh): (usize, usize, usize, usize) = (
        a[2].parse().unwrap(),
        a[3].parse().unwrap(),
        a[4].parse().unwrap(),
        a[5].parse().unwrap(),
    );
    for (tag, b) in [
        ("exact", ResizeBackend::Exact),
        ("fir", ResizeBackend::FastImageResize),
        ("imagecrate", ResizeBackend::ImageCrate),
    ] {
        let out = resize_rgb(&src, sw, sh, dw, dh, b).unwrap();
        std::fs::write(format!("{}.{}.bin", a[6], tag), &out).unwrap();
    }
}
