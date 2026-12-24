fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).unwrap();
    let w = omnideberta_audio::decode_wav(&bytes).unwrap();
    let (feats, mask, n) = omnideberta_audio::log_mel(&w.samples, w.sample_rate).unwrap();
    eprintln!("frames={} feats={} mask_len={}", n, feats.len(), mask.len());
    let mut out = Vec::with_capacity(feats.len() * 4);
    for v in &feats { out.extend_from_slice(&v.to_le_bytes()); }
    std::fs::write(&a[2], &out).unwrap();
    let m: Vec<u8> = mask.iter().map(|b| *b as u8).collect();
    std::fs::write(&a[3], &m).unwrap();
}
