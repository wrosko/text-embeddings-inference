fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).unwrap();
    let px = omnideberta_image::preprocess_image(&bytes).unwrap();
    eprintln!("elems={}", px.len());
    let mut out = Vec::with_capacity(px.len() * 4);
    for v in &px { out.extend_from_slice(&v.to_le_bytes()); }
    std::fs::write(&a[2], &out).unwrap();
}
