# How image and audio get "tokenized" — EmbeddingGemma 2 vs OmniDeBERTa

Both models turn non-text media into a run of *soft tokens* spliced into an ordinary
token sequence. Neither has an image or audio "tokenizer" in the vocabulary sense:
there is no codebook and no discrete ids for content. What exists is
(a) a deterministic signal-processing front end producing a dense tensor, and
(b) a reserved placeholder token id repeated once per soft token, which the encoder's
output overwrites inside the embedding sequence.

## Audio — the DSP constants are IDENTICAL across both models

| | EmbeddingGemma 2 (`Gemma4AudioFeatureExtractor`) | OmniDeBERTa (`OmniDebertaFeatureExtractor`) |
|---|---|---|
| sampling rate | 16000 mono | 16000 mono |
| mel bins (`feature_size`) | 128 | 128 |
| `frame_length` | 320 (20 ms) | 320 (20 ms) |
| `hop_length` | 160 (10 ms) | 160 (10 ms) |
| `fft_length` | 512 | 512 |
| `max_frequency` | 8000.0 | 8000.0 |
| `mel_floor` | 0.001 | 0.001 |
| mel scale | htk | htk, `norm=None` |
| spectrum | magnitude | magnitude (`.abs()`, not power) |
| log | `ln(mel + floor)` | `ln(mel + floor)` |
| preemphasis | 0.0, `preemphasis_htk_flavor: true` | (absent) |
| `fft_overdrive` | false | (absent) |
| tokens/second | `audio_ms_per_token: 40` -> 25 tok/s | same rate via SSCP, see below |

That is not a coincidence — a student distilled into the teacher's vector space is far
easier to train if it sees the same features. The only substantive divergence is
preemphasis, which Gemma exposes and sets to 0.0 (i.e. disabled) while OmniDeBERTa
simply has no such parameter. Functionally equivalent.

### The frame -> token reduction is the same in both
Mel frames are downsampled by a 2-layer stride-2/kernel-3/pad-1 convolutional stack
("SSCP" in Gemma's naming), so

    tokens = ceil(ceil(n_frames / 2) / 2)

Measured, both models: 2.00 s @ 16 kHz -> 199 mel frames -> 100 -> **50 tokens**.
Note `ceil(2000 ms / 40)` also equals 50, which is why a naive division looks correct
on round durations. It drifts by +/-1 elsewhere. Use the recurrence.

### OmniDeBERTa's framing is unusual and easy to get wrong
Left-pad by `frame_length//2 = 160` ONLY (no right pad, no librosa-style centering),
then `unfold` with window `frame_length + 1 = 321` and hop 160, then drop the last
sample of each frame to get 320. A frame counts as real audio when
`i*160 + 320 < n_samples + 160`. Hann is **periodic**, not symmetric.

## Image — this is where they genuinely differ

| | EmbeddingGemma 2 (`Gemma4ImageProcessor`) | OmniDeBERTa (`OmniDebertaImageProcessor`) |
|---|---|---|
| resize | aspect-ratio **preserving** (`get_aspect_ratio_preserving_size`) | fixed **256x256 square** |
| resample | 3 = bicubic | 1 = LANCZOS |
| rescale | 1/255 | 1/255 |
| normalize | **false** — mean [0,0,0], std [1,1,1] | **true** — mean/std 0.5 (JSON overrides the class's IMAGENET constants) |
| patch size | 16 | 16 |
| extra pooling | `pooling_kernel_size: 3` | none |
| soft tokens | **variable**, capped at `vision_soft_tokens_per_image: 280` | **fixed 256** = (256/16)^2 |
| position ids | 2D axial RoPE, `position_embedding_size: 10240`, `rope_theta: 100.0` | handled inside the graph |

The consequence that matters for serving: **Gemma's image token count is not knowable
from the file header** without replicating the resize math, because it depends on the
aspect-ratio-preserving output size (measured: 384x256 -> 2520 patches -> 260 soft
tokens, under the 280 cap). OmniDeBERTa's is always 256. That single difference is why
a media admission gate can be exact for OmniDeBERTa and can only be an upper bound for
EmbeddingGemma 2.

## Placeholder token layouts (verified by running the real processors)

OmniDeBERTa, one 256x256 image -> 261 ids:

    [CLS]=1  [EMBED]=128009  [IMG]=128001  [IMG_PATCH]=128011 x256  [/IMG]=128002  [SEP]=2

OmniDeBERTa, 2.0 s audio -> 55 ids:

    [CLS]=1  [EMBED]=128009  [AUD]=128003  [AUD_FRAME]=128012 x50  [/AUD]=128004  [SEP]=2

`[EMBED]`'s final hidden state IS the sequence embedding (`embed_token_pooling: true`,
`embed_token_id: 128009`) — a learned pooling token rather than mean pooling.
Task-prefixed variants swap `[EMBED]` for `[DESCRIBE]` / `[TRANSCRIBE]` / `[SEGMENT]`.

EmbeddingGemma 2 uses the same idea with its own ids: `image_token_id: 258880`,
`audio_token_id: 258881`, bracketed by `boi 255999 / eoi 258882` and
`boa 256000 / eoa 258883`, with pooling by mean + L2 rather than a pooling token.

## ONNX packaging differs, and it decides how much work a Rust port is

- **EmbeddingGemma 2** (`onnx-community/embeddinggemma-2-ONNX`): three graphs.
  `vision_encoder.onnx` takes **pre-flattened patches** `pixel_values [n_img, n_patches, 768]`
  plus `pixel_position_ids [n_img, n_patches, 2]` and emits `image_features [tokens, 512]`;
  `audio_encoder.onnx` takes the log-mel and emits `audio_features [tokens, 512]`; those
  feature tensors are then genuine *graph inputs* to `model.onnx`. So the caller must do
  patchification and 2D position ids itself.
- **OmniDeBERTa**: one graph per modality, each taking `input_ids` + `attention_mask`
  **plus raw** `pixel_values [images, 3, 256, 256]` (NCHW) or
  `input_features [clips, frames, 128]` + `input_features_mask`. Patchification happens
  inside the graph. Less work for the caller: decode, resize, normalize, hand over NCHW.

Net: OmniDeBERTa's media preprocessing is a decode + resize + normalize for images and a
log-mel for audio. Nothing exotic, and both are a few hundred lines of Rust.
