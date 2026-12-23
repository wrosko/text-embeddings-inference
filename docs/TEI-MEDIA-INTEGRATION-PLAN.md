# Plan: OmniDeBERTa image + audio inside TEI

## Why this shape
OmniDeBERTa's media graphs take `input_ids` + `attention_mask` + a raw media tensor.
The placeholder run is FIXED (256 image tokens; audio tokens = ceil(ceil(frames/2)/2)),
so the exact soft-token count is computable BEFORE touching the model — unlike
EmbeddingGemma 2, where the aspect-ratio-preserving resize makes it header-unknowable.
That removes the bound-vs-exact problem entirely for this model, so the TEI seam can be
simpler here than the general RFC requires.

## Backend changes (backends/ort)
Today:
    pub struct OrtBackend { session: Mutex<Session>, config, tokenizer_config,
                            token_type_ids, token_type_ids_key, position_ids,
                            past_key_values, pool }
`onnx_path` is picked at `lib.rs:140-146` as `model.onnx` else `onnx/model.onnx`.

Add, additively:
    vision_session: Option<Mutex<Session>>,   // onnx/vision_model.onnx if present
    audio_session:  Option<Mutex<Session>>,   // onnx/audio_model.onnx  if present
    media_tokens: MediaTokenIds,              // from tokenizer_config.json, not hardcoded

Discovery is presence-based: probe the two paths next to the text graph; a model
without them behaves exactly as today. No config flag, no new CLI arg for loading.

`MediaTokenIds` must be READ from `tokenizer_config.json`'s `model_specific_special_tokens`
(`image_token`, `boi_token`, `eoi_token`, `audio_token`, `boa_token`, `eoa_token`,
`embed_token`) and resolved through the tokenizer — NOT hardcoded to 128011/128001/...
Those ids are model-specific and hardcoding them is how this silently breaks on the
170M/300M variants or a future revision.

## Trait surface
Reuse the seam already prototyped on `media-seam-proto`:
  - `Backend::embed_media(&self, batch: MediaBatch) -> Result<Embeddings, BackendError>`
    with a default impl returning `BackendError::Unsupported`.
  - `Backend::supports_media(&self) -> bool { false }`; ORT returns true only when at
    least one media session loaded.
Nothing in candle/python/other backends changes.

## Preprocessing (Rust, validated against fixtures-rs)
  - image: decode -> RGB -> resize 256x256 LANCZOS -> *1/255 -> (x-0.5)/0.5 -> NCHW f32
  - audio: decode -> mono f32 @16k -> periodic Hann 320 / hop 160 / rfft 512 ->
           |.| -> @ mel(257x128, htk, norm=None) -> ln(x + 1e-3) -> mask
Both are being built as standalone crates first and will be vendored in, so parity is
proven before any TEI wiring exists.

## Token budgeting — exact, not a bound
  image: 256 tokens + 5 framing tokens = 261, independent of input resolution
  audio: ceil(ceil(n_frames/2)/2) + 5, where n_frames = floor((n_samples+160-321)/160)+1
Both computable from the declared dimensions/duration, so admission control can gate on
the EXACT count. Still enforce a byte-size ceiling before decode.

## Route
`/embed_media` (prototype already has the handler + 501 path). Accepts
`{"type":"image"|"audio","source":{"kind":"bytes","b64":...}}`. Keeps the existing text
routes untouched.

## Open questions to resolve during implementation
1. Batch shape mismatch: `pixel_values` is `[images,3,256,256]` while `input_ids` is
   `[batch,length]`. For one image per request these agree; for multiple images in one
   sequence they do not. Start with one media item per request and reject >1.
2. `--pooling`: the graph emits `sentence_embedding` directly and TEI prefers that
   output, so the CLI pooling arg is effectively ignored for this model. Worth a warning
   rather than silently accepting a flag that does nothing.
3. The warm-up path in `backends/src/lib.rs` builds a text `Batch`; it must not try to
   warm a media session with text-shaped inputs.
4. `max_batch_requests` was clamped to 8 by TEI's probe on the text graph. Check what the
   media graphs report before assuming the same.
