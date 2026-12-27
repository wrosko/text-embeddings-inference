# RFC: a minimal additive seam for multimodal embeddings in TEI

**Status:** request for a decision on interface shape, before any implementation work.
**Scope of the ask:** yes/no on three interface questions (end of document). Not a request to merge code.

## Problem

TEI's request pipeline is denominated in `Vec<u32>` from the HTTP handler to the backend, and the
contract that fixes it is `Batch`:

```rust
// backends/core/src/lib.rs
#[derive(Debug)]
pub struct Batch {
    pub input_ids: Vec<u32>,
    pub token_type_ids: Vec<u32>,
    pub position_ids: Vec<u32>,
    pub cumulative_seq_lengths: Vec<u32>,
    pub max_length: u32,
    pub pooled_indices: Vec<u32>,
    pub raw_indices: Vec<u32>,
}

pub trait Backend {
    fn embed(&self, batch: Batch) -> Result<Embeddings, BackendError>;
    fn predict(&self, batch: Batch) -> Result<Predictions, BackendError>;
}
```

Because there is no way to hand a backend anything that is not a token id, every multimodal
contribution to TEI has been forced to ship text-tower-only and then stall on an unanswered
interface question rather than on model code — #333, #456, #521, #669, #822 are all still open,
PR #903 (SigLIP) has been open roughly three months at ~15,320 lines, and PR #959
(EmbeddingGemma 2) has been mergeable and unreviewed for seven weeks. The question this RFC asks
is narrow: what shape should the seam take, so that the next contributor builds against something
instead of guessing.

## Why this is cheaper than it looks

EmbeddingGemma 2 is a useful forcing function because it makes the required change small and
visible. `google/embeddinggemma-2` ships vision and audio towers in the same checkpoint as the
text tower, all modalities land in one shared 768-d space, and the encoders emit **soft tokens**
that are substituted into the text sequence at `image_token_id: 258880` and
`audio_token_id: 258881`. After substitution the existing bidirectional backbone, mean pool, and
L2 normalize run completely unchanged.

A note on where pooling lives, since the two published repos differ and it matters for which
backend can host which modality. The sentence-transformers repo `google/embeddinggemma-2` carries a
`1_Pooling/config.json`, so pooling is configuration that TEI reads. The ONNX repo
`onnx-community/embeddinggemma-2-ONNX` has **no** `1_Pooling/config.json` at all — mean pooling and
L2 normalization are baked into `model.onnx` as the `sentence_embedding` graph output (verified:
the L2 norm of that output is exactly 1.0 for text, image and audio inputs alike). Only the
sentence-transformers repo should be cited for pooling config.

In this repo that substitution point is exactly one line. In
`backends/candle/src/models/embedding_gemma2.rs`, `EmbeddingGemma2Model::forward` does:

```rust
let inputs_embeds = (self.embed_tokens.forward(&input_ids)? * self.embed_scale)?;
let mut hidden_states = inputs_embeds.clone();
```

Everything downstream of that line — PLE, the sliding/full attention plan, `self.norm`,
`embedding_projection`, the `Pool::Mean` branch, `pooled_indices`/`raw_indices` handling — is
modality-agnostic already. A multimodal path is a `slice_assign` into `inputs_embeds` before the
layer loop. The model is not the blocker; the pipeline's type is.

That also means the soft tokens never need to cross the `Backend` trait boundary. If the backend
performs its own substitution, nothing in the plumbing has to learn how to carry `f32` activations,
and no backend that cannot do substitution needs to change at all.

## Proposed API

Three additions to `backends/core/src/lib.rs`, one field on `Batch`, one field on `Entry`, one
variant each at the HTTP and tokenization layers. Nothing is removed and nothing changes meaning.

### 1. A declarative capability and an `Unsupported` error

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    Image,
    Audio,
}

#[derive(Debug, Error, Clone)]
pub enum BackendError {
    // ... existing variants unchanged ...
    #[error("{0}")]
    Unsupported(String),
}

pub trait Backend {
    fn health(&self) -> Result<(), BackendError>;
    fn max_batch_size(&self) -> Option<usize> { None }
    fn is_padded(&self) -> bool;
    fn supports_token_embeddings(&self) -> bool { true }

    /// Non-text modalities this backend can turn into soft tokens.
    /// The default is text-only, which is every backend that exists today.
    fn supported_modalities(&self) -> &'static [Modality] {
        &[]
    }

    fn embed(&self, batch: Batch) -> Result<Embeddings, BackendError>;
    fn predict(&self, batch: Batch) -> Result<Predictions, BackendError>;
}
```

`supported_modalities()` is the whole compatibility story: it defaults to `&[]`, so no existing
`impl Backend` breaks, and the router can reject a multimodal request at admission with a precise
error instead of failing deep in a model.

### 2. Media rides on `Batch` as placeholder-aligned payloads

```rust
/// One decoded media item, occupying a contiguous run of placeholder ids
/// already present in `Batch::input_ids`.
#[derive(Debug, Clone)]
pub struct MediaItem {
    /// Index of the owning request within the batch, i.e. `0..batch.len()`.
    pub request_index: u32,
    /// Offset of the first placeholder id inside that request's sequence.
    pub token_offset: u32,
    /// Number of placeholder ids this item fills. The backend must assert that
    /// `input_ids[abs_offset .. abs_offset + soft_tokens]` are all the expected
    /// placeholder id before substituting.
    pub soft_tokens: u32,
    pub payload: MediaPayload,
}

#[derive(Debug, Clone)]
pub enum MediaPayload {
    /// Row-major RGB8, exactly `height * width * 3` bytes.
    Image {
        data: Arc<[u8]>,
        height: u32,
        width: u32,
    },
    /// Mono PCM, normalized to `[-1.0, 1.0]`.
    Audio {
        samples: Arc<[f32]>,
        sample_rate: u32,
    },
}

#[derive(Debug, Default)]
pub struct Batch {
    pub input_ids: Vec<u32>,
    pub token_type_ids: Vec<u32>,
    pub position_ids: Vec<u32>,
    pub cumulative_seq_lengths: Vec<u32>,
    pub max_length: u32,
    pub pooled_indices: Vec<u32>,
    pub raw_indices: Vec<u32>,
    /// Empty for every text-only request, which is every request today.
    pub media: Vec<MediaItem>,
}
```

The key property: because the placeholder ids are already materialized in `input_ids` by the time
the entry reaches the queue, **`max_batch_tokens` accounting needs no change at all**.
`core/src/queue.rs` gates on `entry.encoding.input_ids.len()`, and that length already counts every
image and audio placeholder. This holds only if the run was sized with the *exact* soft-token count
rather than an estimate — see "Token accounting" below, where that turns out to be the one genuinely
delicate part of the design.  The batcher change itself is a one-line `media` extend with a
`request_index` rebase, not new accounting:

```rust
// core/src/queue.rs, inside QueueCommand::NextBatch
for mut item in entry.media {
    item.request_index = entry_index;
    media.push(item);
}
```

`Batch` gaining a field does touch its struct-literal construction sites — about 15 of them, all
in `backends/src/lib.rs` warmup paths, `backends/candle/tests/`, `backends/ort/src/tests.rs`, and
`core/src/queue.rs`. Deriving `Default` lets those become `..Default::default()`; it is mechanical,
but it is a real diff and I am not pretending otherwise.

### 3. Queue entry

```rust
// core/src/queue.rs
#[derive(Debug)]
pub struct Entry {
    pub encoding: ValidEncoding,
    /// Request-local; `request_index` is rebased when the entry joins a batch.
    pub media: Vec<MediaItem>,
    pub metadata: Metadata,
}
```

### 4. Input variants

At the HTTP layer the request body grows one variant. Because `Input` is `#[serde(untagged)]`, both
`Input::Single` and `Input::Batch` pick it up for free:

```rust
// router/src/http/types.rs
#[derive(Deserialize, ToSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum ContentPart {
    Text { text: String },
    ImageUrl { image_url: MediaRef },
    InputAudio { input_audio: MediaRef },
}

#[derive(Deserialize, ToSchema)]
pub(crate) struct MediaRef {
    /// A `data:` URI, a bare base64 payload, or an http(s) URL if
    /// `--allow-remote-media` is set (default: off).
    pub url: String,
    /// Client-declared duration for audio. Checked against the container header.
    #[serde(default)]
    pub duration_ms: Option<u32>,
}

pub(crate) enum InputType {
    String(String),
    Ids(Vec<u32>),
    Parts(Vec<ContentPart>),   // new
}
```

and at the core layer:

```rust
// core/src/tokenization.rs
pub enum EncodingInput {
    Single(String),
    Dual(String, String),
    Ids(Vec<u32>),
    /// Interleaved text and media. Resolves to token ids plus placeholder runs.
    Parts(Vec<InputPart>),     // new
}

pub enum InputPart {
    Text(String),
    Media(MediaPayload),
}
```

I am proposing a content-parts list on the **existing** `/embed` and `/v1/embeddings` routes rather
than a new `/embed_image` route. The reason is specific to how EmbeddingGemma 2 works: text and
media share one sequence and one pooling pass, so a route that accepts only an image cannot express
`["describe this:", <image>]`. The parts list subsumes the image-only case as a one-element list,
which is exactly what #903's SigLIP path needs. If you would rather have a separate route, that is
question 2 below — it is a real fork and I would rather be told than guess.

## What does not change

- **The text path.** `EncodingInput::Single`/`Dual`/`Ids`, `ValidEncoding`, `Entry.encoding`, the
  `max_batch_tokens` gate, and the `Pool` variants are untouched. A text request produces
  `media: vec![]` and executes the identical code path it does today.
- **The ORT backend.** No change in this proposal. It inherits
  `supported_modalities() -> &[]`, so the router rejects multimodal requests before they reach it.
  Worth noting for later, though: `onnx-community/embeddinggemma-2-ONNX` ships
  `vision_encoder.onnx` and `audio_encoder.onnx` as separate graphs beside `model.onnx`, so the
  seam proposed here would let ORT opt in by overriding `supported_modalities()` without any
  further interface work. That is explicitly out of scope and is not part of the ask.
- **The Python backend.** No change required, and `backends/proto/embed.proto` does not need a new
  field in the minimal variant. The existing guard pattern already covers it — `PythonBackend::embed`
  returns an error when `!batch.raw_indices.is_empty()`; the same clause on `!batch.media.is_empty()`
  is two lines and belongs in PR 1 as a safety net behind `supported_modalities()`.
- **Existing routes.** `/embed`, `/embed_all`, `/embed_sparse`, `/predict`, `/rerank`,
  `/similarity`, `/tokenize`, `/decode`, `/embeddings`, `/v1/embeddings`, `/vertex`. No route is
  added, removed, or renamed in the minimal variant.
- **`proto/tei.proto`.** The public gRPC surface stays text-only to start. Parity is PR 7 and is
  explicitly optional.
- **The `candle::Model` trait.** Because media rides on `Batch`, `fn embed(&self, batch: Batch)`
  already has the right signature; only `EmbeddingGemma2Model` learns to look at `batch.media`.
- **The tokenizer requirement.** `Tokenization::new` keeps a non-optional `Tokenizer`, and
  `router/src/lib.rs` keeps requiring `tokenizer.json`. EmbeddingGemma 2 needs the text tokenizer
  regardless, so making it optional is a separate problem and not in scope here.

## Token accounting, and why it has to come before decode

This is the part I would most like reviewed, because it is where a naive implementation becomes a
denial-of-service vector.

Today admission control is denominated in characters. `core/src/tokenization.rs` has
`static MAX_CHAR_MULTIPLIER: usize = 250` and gates with
`inputs.count_chars() > max_input_length * MAX_CHAR_MULTIPLIER`, where `max_input_length` is
derived in `router/src/lib.rs` from the model's `max_seq_length` (falling back to
`max_position_embeddings - position_offset`) and then capped at `--max-batch-tokens`. That is a
coarse ceiling, and deliberately so: it exists to bound tokenizer work, not to be exact.
`router/src/http/server.rs` separately sums `input.count_chars()` purely for the `compute_chars`
metric. Media has no character count, so dropping it into `count_chars()` either returns 0 (no gate
at all) or returns a byte count (meaningless against a character budget).

### Media cost is not a constant, and this is the crux

My first draft of this RFC stated that an image is a flat 280 soft tokens and audio is
`ceil(duration_ms / 40)`. Both are wrong, and the way they are wrong is load-bearing for the
design. Measured against the real ONNX graphs of `onnx-community/embeddinggemma-2-ONNX` (revision
`daa72c51`, fixtures and digests at the end of this section):

- **Image.** `vision_soft_tokens_per_image: 280` is a **ceiling, not a count**. The real count
  follows an aspect-ratio-preserving resize (`get_aspect_ratio_preserving_size`) and then the
  encoder's own patch-to-token compression. A 384x256 RGB input produced `pixel_values` of shape
  `[1, 2520, 768]` — 2520 patches — and `image_features` of shape `[260, 512]`, i.e. **260 soft
  tokens**, not 280.
- **Audio.** The count is not a division. It is a two-layer stride-2 / kernel-3 / pad-1 "SSCP"
  convolution over the mel-frame count (`processing_embedding_gemma2.py::compute_sscp`), i.e.
  `ceil(ceil(mel_frames / 2) / 2)`. A 2.0 s mono 16 kHz clip produced `input_features` of shape
  `[1, 199, 128]` — 199 mel frames — then `ceil(199/2) = 100`, `ceil(100/2) = 50`, and
  `audio_features` of shape `[50, 512]`: **50 soft tokens**. `ceil(2000 / 40) = 50` happens to
  agree here because 40 ms is four 10 ms hops, but it is an approximation of the conv chain and
  drifts by a token on non-round durations and at the mel-framing edges.

The consequence for this proposal is specific and uncomfortable: **a header-only probe cannot
produce the exact count.** For images the header does carry width and height, so in principle the
exact count is computable from the header alone — but only by reimplementing
`get_aspect_ratio_preserving_size` and the encoder's compression ratio in the admission layer,
which creates two independent implementations of a number that must agree *exactly* or the
placeholder run desynchronizes from the payload. For audio it is worse: a WAV header's declared
duration can disagree with the actual sample count in a truncated file, and compressed containers
give an estimate at best, so the mel-frame count is genuinely not knowable before decode.

So the honest position is that there are two numbers, not one, and the design has to name which
gate uses which.

### Two numbers, and which gate uses which

**(a) An admission-time upper bound.** Cheap, header-only, pure, allowed to over-count, never
allowed to under-count. **(b) The exact count.** Produced by the resize/conv math, which
realistically means it comes out of the decode step alongside the payload itself.

The API is shaped so the two cannot be confused, because the probe returns a distinct type that
cannot be assigned into a `MediaItem`:

```rust
// core/src/media.rs

pub struct MediaBudget {
    /// Ceiling from the model config, NOT a per-image count.
    pub max_vision_soft_tokens_per_image: u32,   // 280 for embeddinggemma-2
    /// Mel hop, used only to bound the frame count from a duration.
    pub audio_hop_ms: u32,                       // 10
    /// Number of stride-2 SSCP layers the frame count passes through.
    pub audio_sscp_layers: u32,                  // 2
    pub max_audio_ms: u32,
}

/// An upper bound on soft-token cost. Deliberately a distinct type: it must never
/// reach `MediaItem::soft_tokens`, size a placeholder run, or inform truncation.
#[derive(Debug, Clone, Copy)]
pub struct SoftTokenBound(pub u32);

/// Parses container headers only; never decodes pixels or samples. Pure, cheap,
/// unit-testable with no model present. Over-counts at the margin by construction.
pub fn probe_soft_tokens_upper_bound(
    part: &InputPart,
    budget: &MediaBudget,
) -> Result<SoftTokenBound, TextEmbeddingsError>;

/// The decoded payload and its EXACT soft-token count, from the same pass.
/// This is the single source of truth for sizing the placeholder run.
pub struct DecodedMedia {
    pub payload: MediaPayload,
    pub soft_tokens: u32,
}

pub fn decode_media(
    part: &InputPart,
    budget: &MediaBudget,
) -> Result<DecodedMedia, TextEmbeddingsError>;
```

The bound is `max_vision_soft_tokens_per_image` per image (280, flat — the ceiling is exactly what
a bound wants) and, for audio, the conv chain applied to a frame count bounded from the declared
duration: `ceil(duration_ms / audio_hop_ms) + 1` frames, halved `audio_sscp_layers` times. On the
measured fixture that yields 51 against an exact 50.

Proposed placement, three gates, cheapest first:

1. **Byte gate, before any parse.** In the HTTP handler, against a new `--max-media-bytes`
   (per item) and `--max-media-items-per-request`. `--payload-limit` defaults to 2 MB today
   (`DefaultBodyLimit::max(payload_limit)` in `router/src/http/server.rs`), which is already a
   backstop but is a single global number and not per-item. Uses no token count at all.
2. **Soft-token gate, on the bound.** The handler sums `probe_soft_tokens_upper_bound` over media
   parts plus the text parts' existing character estimate and rejects against `max_input_length`
   **before** calling into `Infer`. A 600-image request is rejected by arithmetic alone —
   `600 * 280 = 168,000` soft tokens against an `max_input_length` that is at most
   `--max-batch-tokens` (16,384 by default) — without a single byte being decoded. This gate exists
   to stop a large upload from reaching the decoder; it is a DoS gate, not an accounting gate.
3. **Full decode, inside the permit, on `spawn_blocking`.** Only requests that passed (1) and (2)
   get decoded. `decode_media` returns the exact count, the placeholder run is materialized from
   that count, and `max_input_length` is re-checked on the exact total. `Infer::try_acquire_permit`
   is already taken before tokenization in every handler (`router/src/http/server.rs`), so putting
   decode after it means total in-flight decode work is bounded by `--max-concurrent-requests` for
   free.

**`max_batch_tokens` is enforced on the exact count, never the bound.** This falls out for free:
by the time the entry reaches `core/src/queue.rs`, the placeholder run is already in
`input_ids`, sized by `DecodedMedia::soft_tokens`, so the existing
`entry.encoding.input_ids.len()` gate is exact without knowing anything about media. The bound
never travels past the HTTP handler.

### What happens when the bound over-counts

It rejects. A request whose bound exceeds `max_input_length` but whose exact count would have fitted
is refused at the margin, and I am choosing that deliberately rather than papering over it:

- **The band is narrow and measured.** 280 against an exact 260 is a 7.7% over-count; 51 against an
  exact 50 is 2%. The set of requests that fit exactly but not by the bound is a thin sliver right
  at the ceiling, and `max_input_length` is already a coarse derived number (see above), not a
  contract anyone tunes to the token.
- **It fails in the safe direction.** The bound may only over-count, so it can never let a request
  through that the exact count would refuse. A false reject costs one client one retry; a false
  accept is the DoS vector the gate exists to close.
- **The alternative is the vector itself.** "Decode first, count exactly, then reject" does
  unbounded work on behalf of a request that is going to be refused, which is precisely what
  gate 2 is for.
- **It is made visible, not mysterious.** The 413/400 body should report both numbers — "request
  may require up to N soft tokens, limit is M" — with the word *up to* doing real work, and
  `/info` should publish `max_vision_soft_tokens_per_image`, `audio_hop_ms`, `audio_sscp_layers`
  and `max_audio_ms` so a client can compute the same bound before sending.

The rule that keeps this from rotting: **the exact count is produced exactly once, by
`decode_media`, and the placeholder run is materialized from its return value.** It is never
recomputed at the router, never recomputed in the backend, and never derived from the bound. The
backend's only job is to assert that the run it received is `soft_tokens` long and consists of the
expected placeholder id — which turns any future drift between the two implementations into a loud
test failure instead of a silently wrong embedding.

### Measured fixtures

Reproducible, procedurally generated, no RNG, against `onnx-community/embeddinggemma-2-ONNX`
revision `daa72c51243991dfcaf9f9137d2c573d8f7790c0`:

| Input | Intermediate | Soft tokens | Config ceiling / naive formula |
|-------|--------------|-------------|-------------------------------|
| 384x256 RGB PNG (`sha256:1ccd6f17…`) | `pixel_values [1, 2520, 768]` | `image_features [260, 512]` -> **260** | `vision_soft_tokens_per_image: 280` |
| 2.0 s mono 16 kHz WAV (`sha256:41746423…`) | `input_features [1, 199, 128]` | `audio_features [50, 512]` -> **50** | `ceil(2000/40) = 50` (agrees by coincidence) |

Both encoders emit 512-d features that are projected to the backbone width before substitution, so
PR 5 and PR 6 each carry a small projection alongside the tower.

Three accounting details worth fixing in the same stroke:

- **`EncodingInput::Parts::count_chars()` must count only text segments.** The media contribution
  is a soft-token count — the bound at admission, the exact count after decode — and must never be
  folded into the character total, which would silently reapply the 250x multiplier to media.
- **`apply_limit` must never split a placeholder run.** Truncating into the middle of a
  260-token image span desynchronizes `token_offset`/`soft_tokens` from `input_ids` and produces a
  wrong embedding rather than an error. The rule should be: media items are dropped whole or the
  request errors; `auto_truncate` never cuts inside one. The backend should then `debug_assert`
  that every id in the run is the expected placeholder id, so a plumbing bug fails loudly in tests.
- **Truncation must never see the bound.** This is where the two numbers would otherwise bite: if
  `auto_truncate` ran on the admission-time bound it would have a different length to be wrong
  about than the run actually in `input_ids`, and dropping "enough" items by the bound could still
  leave the exact total over the limit, or drop one more item than necessary. So truncation of a
  parts input happens strictly **after** decode, on exact counts only, and drops whole items from
  the truncation direction until the exact total fits. The bound's only job is to decide whether
  the request is allowed to reach the decoder at all.

Optionally, a `--max-batch-media-items` gate in the batcher bounds encoder-side VRAM, which
`max_batch_tokens` does not capture (260 tokens is cheap for the backbone and a full vision tower
forward over 2520 patches is not). I would default it generously and treat it as an escape hatch, not a core
mechanism.

## Staged PR plan

PRs 1-3 are the seam and ship no new capability — they are the part that needs a ruling. PRs 4-7
are consumers and can be reordered, deferred, or dropped without stranding anything.

| PR | Content | Approx. LOC | Changes existing behavior? |
|----|---------|-------------|----------------------------|
| 1 | `Modality`, `BackendError::Unsupported`, `MediaItem`/`MediaPayload`, `Batch::media` + `derive(Default)`, `supported_modalities()` default `&[]`, `Entry::media`, queue rebase, Python/ORT guard clauses, `..Default::default()` at ~15 literal sites | ~150 plus mechanical | No. Dead code behind a default-empty vec. |
| 2 | `core/src/media.rs`: `MediaBudget`, `SoftTokenBound`, `probe_soft_tokens_upper_bound`, `--max-media-bytes`, `--max-media-items-per-request`, `/info` exposure of `supported_modalities` and the bound constants. Pure functions, full unit coverage against the measured fixtures, no decode. | ~200 | No. |
| 3 | `ContentPart`/`MediaRef`, `InputType::Parts`, `EncodingInput::Parts`, `InputPart`, placeholder materialization, the truncation rule, the three gates wired up, 415/400 on an unsupporting backend. | ~300 | No. Multimodal requests are now *validated* and then cleanly rejected as `Unsupported`. End-to-end testable against a stub backend. |
| 4 | Image decode behind an `image` cargo feature: fetch/base64, `spawn_blocking`, `get_aspect_ratio_preserving_size` resize and normalize, and `decode_media` returning the exact soft-token count. Still no tower. | ~250 | No. |
| 5 | EmbeddingGemma 2 vision tower in Candle plus the `slice_assign` into `inputs_embeds`, gated on `vision_config` being present. First working image path. | ~400-600 | No. Gated on config. |
| 6 | Audio decode (mel framing plus the SSCP conv count) and the EmbeddingGemma 2 audio tower. | ~400 | No. |
| 7 | `proto/tei.proto` parity and docs. Optional. | ~200 | No. |

Total lands around 1,900-2,100 LOC, which brackets m-toman's own estimate on #903: "A full version
is about 2,300 LOC of production Rust, split over roughly 7 PRs. A minimal variant is about 760
LOC." That convergence is reassuring rather than coincidental — two people sizing the same seam
independently got the same answer. m-toman's framing of the shape matches too: "Core changes are
small and can be additive. About 40 LOC change existing router and backend startup code, and the
ORT and Python backends need no changes."

The one place I differ from m-toman is the route and trait shape. #903's proposal was "a separate
route, queue and batch type, plus a `Backend::embed_image` trait method whose default returns
'unsupported'". That is the right shape for a two-tower model like SigLIP where the image encoder
produces a finished embedding on its own. It is the wrong shape for EmbeddingGemma 2, where the
image encoder produces soft tokens that must be pooled jointly with text in a single sequence — a
separate queue and batch type cannot express an interleaved request. The proposal here keeps the
defaulted-to-unsupported trait method (as `supported_modalities`), keeps one queue, and makes
`embed_image` expressible as a degenerate case. If the maintainers prefer #903's split instead, I
would rather implement that than have two half-seams.

## First consumer

EmbeddingGemma 2. PR #959 already implements the text tower — it is mergeable, 0 commits behind
main, and `backends/candle/src/models/embedding_gemma2.rs` carries the explicit note "Only the text
tower is loaded, the vision and audio towers are ignored." Issue #947 asks for exactly this model
and has no other activity. @alvarobartt's position on #959 is that "the EmbeddingGemma 2
implementation stays here unchanged and will be a starting point for the 2.0 rewrite and broader
multimodal coverage," which I read as agreement on direction; this RFC is an attempt to make the
seam reviewable independently of a 2.0 timeline, so the text half can land on its own merits and
the multimodal half has something to build against whenever 2.0 happens.

Concretely, PRs 1-3 land with no consumer at all; PR 5 then makes #959's model multimodal in a diff
that is mostly tower weights, because the integration point is the one `inputs_embeds` line quoted
above.

## The cost, stated honestly

@tomaarsen's caution on #903 is the strongest argument against this and I do not think it is
answerable with more design: "extending TEI to fully multimodal might be a very big step. For ST,
it ended up taking me a few months to iron out the interface correctly." That is lived experience
on the same problem and the estimate above does not refute it. What the staging does is bound which
part of that cost is irreversible.

- PRs 1-2 are internal and revertible in a single commit. If the seam turns out wrong, the cost is
  a deleted struct.
- PR 5 onward is model code. Wrong model code is a bug, not a commitment.
- **PR 3 is the irreversible one**, because the public JSON shape becomes a compatibility promise
  the moment it ships in a release. That is precisely the decision I am asking for a ruling on,
  and the reason I would rather ask now than ship 2,000 lines against a guess.

Other costs I will not argue away: `Batch` gaining a field touches ~15 construction sites; image
and audio decoding add dependencies (`image`, and something for audio) that need to be
feature-gated so the default build does not grow; media decode is CPU work colocated with
tokenization workers and will need its own thread budget under load; and the soft-token contract
means a placeholder/payload mismatch is a silent correctness bug unless it is asserted, which is
why the assertion is specified above rather than left to the implementer.

The one I would most want a second opinion on is the two-number problem. Admission control wants a
number before decode; correctness wants a number only decode can produce. Every way of closing that
gap costs something — the bound rejects at the margin, an exact router-side computation duplicates
model math, and a separate media budget gives up on a single sequence-length limit. I have picked
the bound and justified it above, but it is a judgement call and the kind of thing that is cheap to
change now and expensive to change after it ships in a release.

For completeness and so nobody wastes time pointing at it: `michaelfeil/text-embeddings-inference`
PR #111 implements essentially this, which is a useful existence proof that the approach works.
Its code cannot be used here. That fork is relicensed off Apache-2.0 to a dual
Infinity-License / PolyForm-Noncommercial arrangement, and the PR body itself says "Do not merge
any of these PRs." Nothing in this RFC derives from it and nothing should be lifted from it.

## The ask

A yes/no on the seam shape, before any of this is written. Three questions:

1. **Does media belong on `Batch`, with the backend performing soft-token substitution** (this
   proposal), or as a separate `Backend::embed_image` returning finished embeddings with its own
   queue and batch type (#903's proposal)? These are mutually exclusive and only the first supports
   interleaved text-and-image sequences.
2. **Is `InputType::Parts` on the existing `/embed` and `/v1/embeddings` acceptable**, or do you
   want a new route? If a new route, should it also accept interleaved text, or image-only?
3. **Is the bound/exact split acceptable** — an over-counting header-only bound gating admission,
   with `max_input_length` and `max_batch_tokens` enforced later on the exact post-decode count —
   and is rejecting at the margin (280 bound vs 260 exact) the right trade? The alternative shapes
   are charging media against a separate budget entirely rather than against `max_input_length`, or
   reimplementing `get_aspect_ratio_preserving_size` in the router to make the bound exact for
   images, which buys precision at the cost of a second implementation of a number that must agree
   bit-for-bit with the decoder.

A "no, wait for the 2.0 rewrite" is a perfectly good answer and more useful than silence — it tells
contributors to stop opening multimodal PRs until there is a branch to target. What I am trying to
avoid is #903's outcome: ~15,320 lines, three months open, stalled on an interface question nobody
answered. If the answer to all three is "yes, as proposed," I will open PR 1 against this document
and nothing else until it is reviewed.
