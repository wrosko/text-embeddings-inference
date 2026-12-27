# Specializing a media graph

`OmniDeBERTa-*-Embedder`'s published `vision_model.onnx` spends roughly **35% of its CUDA
kernel time** rediscovering a constant. This document explains what is removed, why it is
sound, and how to regenerate the result.

## What the published graph does per request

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

## What the tool removes

`tools/specialize_graph.py` produces `vision_model_specialized.onnx`:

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

## Soundness

Output is **bit-identical**, not merely close. Verified against the unmodified graph on
the same execution provider across the canonical fixture plus six further source
geometries (384x256, 256x384, 640x480, 100x100, 513x97, 1024x768) at batch 1, 2 and 8:
`maxdiff = 0.0` on both `sentence_embedding` and `token_embeddings` in every case.

It is **not** a per-shape artifact. One specialized file serves any batch size and any
source resolution, because the template length is fixed by the prompt, not by the input.

## Effect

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

## Regenerating

```sh
python tools/specialize_graph.py \
    --input  /path/to/onnx/vision_model.onnx \
    --output /path/to/onnx/vision_model_specialized.onnx
```

Needs `onnx`; `onnxruntime` as well if you use the built-in verification. Drop the result
next to the original — the backend prefers it automatically and logs which file it opened.
`TEI_ORT_NO_SPECIALIZED=1` forces the published graph.

## Not done

**Audio is not specialized here.** The placeholder count varies with clip length, so the
static-slice trick does not apply, and `OmniDebertaAudioStem` carries a second, unrelated
`NonZero` for ragged multi-clip handling that this technique cannot remove at all. A
prototype exists for the routing half (~28%, `NonZero` 32.5% -> 22%), but its correctness
was only checked against synthetic features rather than real decoded clips, so it is
deliberately not shipped.
