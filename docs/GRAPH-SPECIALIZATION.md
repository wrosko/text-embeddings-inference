# Specializing a media graph

`OmniDeBERTa-*-Embedder`'s published media graphs spend a large share of their CUDA kernel
time rediscovering a constant. This document explains what is removed, why it is sound, and
how to regenerate the result. `tools/specialize_graph.py --modality {vision,audio}` produces
both; the ORT backend prefers a `*_specialized.onnx` sibling for either modality when the
model directory ships one.

## Vision

### What the published graph does per request

The image prompt is a fixed template, always 261 tokens:

```
[CLS]=1  [EMBED]=128009  [IMG]=128001  [IMG_PATCH]=128011 x256  [/IMG]=128002  [SEP]=2
```

The 256 patch placeholders are therefore **always at indices 3..258**, whatever the source
image resolution — the preprocessor resizes every input to a fixed 256x256 square before
the graph sees it. The graph nonetheless recomputes their location on every request:
`Equal(input_ids, 128011)` -> `Expand` to `(batch, 261, 768)` -> `NonZero` over that ->
`ScatterND`.

The `Equal` is cheap. The cost is `Expand` materialising a `(batch, 261, 768)` boolean and
`NonZero` scanning it. Measured on CUDA, `NonZero` alone is 35-39% of kernel time at
batch 1 and **50.8%** at batch 8, because its cost scales with `batch x length x hidden`.

The same graph also carries a per-layer modal-expert router. For an image-only request
**every token routes to the image expert** — including the five structural wrapper tokens.
The text expert's group is provably empty; the published graph's `Gather_3` has shape
`(0, 768)` at runtime.

### What the tool removes

`--modality vision` produces `vision_model_specialized.onnx`:

- **the placeholder scatter** -> `Slice(0:3)` / `Slice(259:261)` / `Concat`, no
  data-dependent ops;
- **the per-layer expert router** -> each layer flattens, runs the image FFN directly
  (reusing the original Gemm/LayerNorm nodes, rewired), and reshapes back;
- **a validity guard** is added: a cheap `Equal` of `input_ids` against the expected
  template collapses to a scalar that multiplies both outputs. Correct input is untouched;
  wrong *content* poisons the output with `inf`; a wrong *sequence length* raises a genuine
  ONNX Runtime shape exception. It never returns a plausible wrong vector.

```
                    nodes   NonZero   ScatterND   Equal
published            1124         3           9      26
specialized           815         0           0      13
```

### Soundness

Output is **bit-identical**, not merely close. Verified against the unmodified graph on
the same execution provider across the canonical fixture plus six further source
geometries (384x256, 256x384, 640x480, 100x100, 513x97, 1024x768) at batch 1, 2 and 8:
`maxdiff = 0.0` on both `sentence_embedding` and `token_embeddings` in every case.

It is **not** a per-shape artifact. One specialized file serves any batch size and any
source resolution, because the template length is fixed by the prompt, not by the input.

### Effect

Measured under GPU contention, so treat the ratios rather than the absolutes:

| | latency | NonZero share |
|---|---|---|
| published | 18.8 ms | 35-39% |
| specialized | 8.7 ms | **0%** |

Roughly **-54%** at batch 1 and **-20%** at batch 8 (where MatMul and Conv dominate once
the scatter is gone). Total summed kernel time fell ~34%.

A side effect worth knowing: TensorRT-RTX 1.4 refuses the published graph outright
(`NonZero has no runners that implement it`, after a 46-58 s build attempt), but accepts
**all 815 nodes** of the specialized one and builds in 4-5 s. It was not faster than the
CUDA EP in our measurements, but the op was the wall, not a general coverage ceiling.

## Audio

### Why it is a different problem

The audio prompt is the same shape of template, but its length tracks clip duration:

```
[CLS]=1  [EMBED]=128009  [AUD]=128003  [AUD_FRAME]=128012 x n  [/AUD]=128004  [SEP]=2
```

`n` is 8 for a 300 ms clip and 125 for a 5 s one, so vision's "slice at compile-time
constants" does not apply. Batched audio is right-padded with id 0 to a common length, so
`n` differs **per row** within one call — which also rules out one shared `Slice` across a
batch, and with it the `ArgMax`(first index)/`ReduceSum`(count) design that an earlier pass
sketched for batch 1 only.

### What the tool removes

`--modality audio` produces `audio_model_specialized.onnx`. The two halves differ in kind,
which matters for the contract:

**A — the placeholder scatter, rewritten rather than specialized.** `Equal(modality_ids,
AUDIO)` -> `Expand` to `(batch, length, 768)` -> `NonZero` -> `ScatterND` becomes index
arithmetic:

```
pos_in_row = CumSum(mask, axis=1) - 1            # rank within the row
row_offset = CumSum(count, axis=0, exclusive)    # rows consumed by earlier batch rows
rank       = pos_in_row + row_offset             # global row-major rank
out        = Where(mask, Gather(stem_rows, rank, axis=0), text_embeddings)
```

`rank` is each placeholder's row-major position among all placeholders in the batch, which
is exactly the stem row that `ScatterND` would have written there — ONNX `NonZero`
enumerates in row-major order and the stem compacted its frames in that same order. This is
an **unconditional algebraic identity**, not a specialization: it needs no fixed length, no
batch restriction, and it is still correct for rows with no placeholders at all (whose junk
`rank` the `Where` discards; it is clamped to >= 0 only so that no execution provider sees
an out-of-range gather index). Confirmed: an A-only graph is bit-identical to the published
one even on the out-of-contract inputs listed below.

**B — the per-layer modal-expert router**, as in vision but keyed on the audio expert, and
unflattening through the encoder's own dynamic `Shape` rather than a constant. This half
**is** a specialization. It assumes every token routes to the audio expert, which holds iff
each row carries at least one placeholder (making that row's `medium` = AUDIO) and carries
no ordinary text token — every structural id, padding id 0 included, is in the graph's own
`expert_routed_token_ids` set and so defers to `medium`.

**The guard is therefore not optional here.** Unguarded, target B returns a *plausible wrong
vector* out of contract rather than failing:

| out-of-contract input | B-only, unguarded | shipped graph |
|---|---|---|
| a row of ordinary text | cosine 0.618 vs published | `inf` |
| audio row + one ordinary word | maxdiff 1.0e-02 | `inf` |
| image placeholders instead | maxdiff 2.9e-01 | `inf` |
| mixed audio row + text row | maxdiff 2.1e-01 | `inf` |
| a batch row with no placeholder | maxdiff 1.5e-01 | `inf` |

The guard reuses two masks the published graph already computes — its "token id is
structural" `Or` chain and its per-row "has an audio placeholder" `Greater` — so it costs a
handful of `(batch, length)` reductions, and it is wired in before dead-code elimination
precisely because target B was those masks' only other consumer.

```
                    nodes   NonZero   ScatterND   Equal
published            1077         4           9      25
specialized           818         1           0      21
```

The one surviving `NonZero` is out of scope; see below. `Equal` stays high because the
guard deliberately keeps the `expert_routed_token_ids` comparisons alive.

### Soundness

**Bit-identical**, on both CPU and CUDA execution providers, against the unmodified graph
on the same provider. Verified on **real decoded clips**, not synthetic features: the
canonical 2.00 s fixture plus 300 ms / 1000 ms / 2000 ms / 5000 ms clips at batch 1, and
ragged multi-clip batches at batch 2, 3, 4 and 8 — `maxdiff = 0.0` on both
`sentence_embedding` and `token_embeddings` in all ten cases.

The chain is closed end to end: the Rust front end in `backends/media/src/audio.rs`
produces byte-identical `input_features` to the `AutoProcessor` log-mel path, and feeding
its own fixture bytes through the specialized graph reproduces the published reference
embedding exactly (`maxdiff = 0.0` on CPU; the published graph shows the same 3.0e-05
CPU-vs-CUDA drift as the specialized one, so none of it comes from the surgery).

### Contract

Bit-identical for **every prompt this backend can build** — `[CLS] [EMBED] [AUD]
[AUD_FRAME] x n [/AUD] [SEP]` for any `n >= 1`, at any batch size, right-padded with id 0.
There is **no batch-1 restriction**. Anything else poisons both outputs with `inf`.

### Effect

Measured under GPU contention (an unrelated 4.5 GB job resident throughout), so treat the
ratios rather than the absolutes. Medians of 60 iterations, real decoded clips:

| case | published | specialized | |
|---|---|---|---|
| 2.00 s clip, batch 1 | 5.24 ms | 4.10 ms | **-22%** |
| 5 s clip, batch 1 | 5.29 ms | 4.16 ms | **-21%** |
| ragged batch of 4 | 7.34 ms | 5.73 ms | **-22%** |
| batch of 8 x 5 s | 11.18 ms | 9.58 ms | **-14%** |

Attributing the two halves separately, at batch 1 on the canonical clip:

| variant | latency | vs published |
|---|---|---|
| published | 5.24 ms | — |
| target A only | 5.18 ms | -1% |
| target B + guard | 4.14 ms | -21% |
| both + guard (shipped) | 4.10 ms | -22% |

**Target B is the entire win; target A is worth about 1%.** That is worth stating plainly,
because it is the opposite of the vision result. The audio placeholder mask is
`(batch, length, 768)` with `length <= 130` for real clips, so the `NonZero` target A
removes is only 0.7-0.8% of kernel time; its replacement adds eight small kernels back into
a graph that is launch-bound at batch 1. A is shipped because it is free in contract terms —
it is an identity, not an assumption — and because it removes the last `ScatterND`, not
because it is fast.

## Not done

**The audio stem's `NonZero` is inherent and remains.** `OmniDebertaAudioStem` ends in
`hidden[valid]`, a boolean-mask compaction for ragged multi-clip handling; no amount of
index arithmetic removes a genuinely data-dependent output size. It is the single
`NonZero` the specialized graph keeps, and per-node profiling says it accounts for
essentially all of the remaining `NonZero` cost:

| | `/m/embeddings/audio_stem/NonZero` | all other `NonZero` |
|---|---|---|
| batch 1, 55 tokens | 0.4-0.7% | ~1.1% |
| ragged batch of 4 | 12.6-14.5% | ~1.2% |
| batch of 8 x 5 s | **24.6%** | 0% (removed) |

So at the concurrency the media-batching path uses, roughly a quarter of audio kernel time
is one unavoidable op. Shrinking it means changing the export (a fixed-capacity stem output
with a padded mask would trade the `NonZero` for wasted compute), not more graph surgery.

A consequence: unlike vision, the specialized audio graph is still **not** TensorRT-RTX
eligible, because that one `NonZero` is exactly the op TRT refuses.

## Regenerating

```sh
python tools/specialize_graph.py --modality vision \
    --input  /path/to/onnx/vision_model.onnx \
    --output /path/to/onnx/vision_model_specialized.onnx

python tools/specialize_graph.py --modality audio \
    --input  /path/to/onnx/audio_model.onnx \
    --output /path/to/onnx/audio_model_specialized.onnx
```

Needs `onnx`; `onnxruntime` as well if you use the built-in verification. Output is
deterministic — regenerating reproduces the same bytes. Drop the result next to the
original; the backend prefers it automatically and logs which file it opened, per modality.
`TEI_ORT_NO_SPECIALIZED=1` forces the published graphs.
