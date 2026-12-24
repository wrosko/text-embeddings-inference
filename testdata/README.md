# Ground truth for the multimodal work

Everything in `backends/media` is validated against the files here. They were generated
by running the **real Hugging Face processors** (`OmniDebertaProcessor`,
`EmbeddingGemma2Processor`) and the vendors' own ONNX graphs, then checksummed — so
"bit-exact" in this repo means bit-exact against these, not against a reimplementation.

## `fixtures/`

| | `omnideberta/` | `embeddinggemma2/` |
|---|---|---|
| input image | 384x256 RGB PNG, procedural (4 colour quadrants + sinusoidal stripes), no RNG | same file |
| input audio | 2.00 s mono 16 kHz PCM16: 1 s 440 Hz tone, 1 s 300→3000 Hz chirp, 5 ms fades | same file |
| token ids | 261: `[CLS] [EMBED] [IMG] [IMG_PATCH]x256 [/IMG] [SEP]` | 264: `[bos] [boi] [image]x260 [eoi] [eos]` |
| audio ids | 55: `[CLS] [EMBED] [AUD] [AUD_FRAME]x50 [/AUD] [SEP]` | 54 |
| pixels | `[1,3,256,256]` NCHW, fixed square | `[1,2520,768]` pre-flattened patches |
| positions | n/a (graph patchifies) | `[1,2520,2]`, 60x39 real grid padded with `(-1,-1)` |
| mel | `[1,199,128]` + mask | identical shape and mask |
| reference embedding | `*_sentence_embedding.bin`, f32[768], L2-normalised | same |

`manifest.json` in each directory gives shape, dtype and filename for every file, plus
sha256 for the two media inputs. All floats are f32 little-endian, ids i64, masks u8.

**These references were produced on CPU.** A GPU run legitimately differs: expect
~2e-08 for OmniDeBERTa, ~2e-07 for EmbeddingGemma 2 audio and ~3.19e-06 for its image.
The last figure is reproduced by stock onnxruntime outside this repo, so it is
arithmetic, not a defect — do not chase it.

## `crates/`

The three preprocessors as standalone crates, which is how they were developed before
being vendored into `backends/media`. Kept because each carries its own parity harness
and the reasoning that produced it:

- `omnideberta-image-rs` — Lanczos3, 15-bit fixed point, f64-then-round-once. Also holds
  **real torchvision references for six geometries** under `tests/data/`, which is what
  caught `fast_image_resize` agreeing on the one fixture by accident (384x256→256x256
  resamples width only; the vertical pass is an identity).
- `gemma2-image-rs` — bicubic A=-0.5, dynamically chosen 14-bit precision, horizontal
  pass first, **single f32 multiply**. Note this is the opposite rounding to the crate
  above; using either model's on the other corrupts 111,629 of 200,000 samples.
- `omnideberta-audio-rs` — periodic Hann, left-pad only, magnitude (not power) rfft,
  `ln(mel + 1e-3)`. Carries the float64 oracle used to prove the residual against the
  OmniDeBERTa fixture is in the fixture, not the port.


## The `[EMBED]` token — read this before using the text path

OmniDeBERTa sets `embed_token_pooling: true` / `embed_token_id: 128009`. The sentence
embedding is the final hidden state **at the `[EMBED]` token**, which the HF
`OmniDebertaProcessor` inserts at position 1 (`[CLS] [EMBED] ...`).

A plain `tokenizer.json` encode does **not** insert it. When it is absent,
`(input_ids == 128009).argmax(1)` returns 0 and the model silently pools `[CLS]`
instead — no error, finite vector, wrong answer. Measured cost: **cos 0.826-0.894**
against the correct embedding, confirmed against PyTorch to six decimals.

The media sequences here are unaffected: they carry `[EMBED]` explicitly.
`ref_text.json` in this directory was regenerated **with** the token.

Workaround for a server that tokenizes plainly: `--default-prompt "[EMBED]"` —
`[EMBED]` is a vocab special token, so a literal prefix encodes to 128009.

## Regenerating

The fixtures need `transformers>=5.14`, `torch`, `onnxruntime` and network access to the
model repos. They are committed rather than generated because the parity tests are
meaningless without them and regeneration depends on an upstream processor that can change.
