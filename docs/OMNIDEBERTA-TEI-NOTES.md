# OmniDeBERTa on TEI — working notes (pop-os, RTX 5060 Ti sm_120)

## Established facts

### Text embeddings work on TEI today, zero model code
- `onnx/text_model.onnx` IO: in `input_ids` i64[b,l], `attention_mask` i64[b,l];
  out `sentence_embedding` f32[b,768], `token_embeddings` f32[b,l,768].
- TEI's ORT backend already matches both output names:
  `backends/ort/src/lib.rs:19  TOKEN_EMBEDDING_OUTPUTS = ["last_hidden_state","token_embeddings"]`
  `backends/ort/src/lib.rs:513 outputs.get("sentence_embedding")`
- Only blocker from the Hub: `download_onnx()` (backends/src/lib.rs:731) hardcodes
  `model.onnx` / `onnx/model.onnx`. Worked around locally by staging the file.
- Validated: TEI(ort,cpu) vs direct onnxruntime = 1-cos ~7e-13, max|diff| 2e-7.
- Prompt templates are byte-identical to EmbeddingGemma 2 ("task: search result | query: ").

### Shared vector space with EmbeddingGemma 2 — reproduced
Same 4 texts, teacher(740M) vs student(100M) cosine: 0.804 / 0.856 / 0.844 / 0.858,
off-diagonal 0.54-0.62. Cross-encoder retrieval (media by teacher, captions by student)
picks the right caption for both image and audio.

### GPU speed (onnxruntime-gpu 1.32.0, CUDA EP, outside TEI)
            short1(15)  long1(609)  short8   short32            long8
  GPU          1.27 ms     7.80 ms  1.87 ms  3.99 ms (8020/s)  49.4 ms (162/s)
  CPU          3.60 ms   112.88 ms 14.82 ms 53.27 ms ( 601/s) 1330.2 ms (  6/s)
  speedup        2.8x       14.5x    7.9x     13.4x             26.9x
Correctness GPU vs CPU: 1-cos ~1e-7, max|diff| 5e-5.
NOTE: ORT inserts 4 Memcpy nodes and warns ScatterND reduction=='none'
(DeBERTa disentangled attention) -> partial CPU fallback inside the graph.

## The sm_120 problem (TEI side)
- TEI pins `ort = 2.0.0-rc.10` (released 2025-06-01).
- rc.10's cu12 prebuilt = ONNX Runtime 1.22.0, archive dated 2025-05-31.
- Its libonnxruntime_providers_cuda.so fatbin contains SASS sm_70/75/80/86/89/90a
  and PTX topping out at sm_90a. `sm_90a` is arch-SPECIFIC PTX -> no forward JIT.
  => no Blackwell (sm_120) code path at all.
- pyke/ort-artifacts PR #9 "Add sm_120 to CUDA architectures for Blackwell GPUs"
  merged 2026-09-23 — AFTER rc.10.
- Newer crate versions exist: rc.11 (2026-01-07) ... rc.15 (2026-10-19).
  rc.15 postdates the sm_120 fix.
- Empirical contrast: pip onnxruntime-gpu 1.32.0 (CUDA 13 + cuDNN 9) DOES run this
  graph on sm_120 correctly. So the model/graph is fine; the pinned runtime is not.

## Runtime library requirements
rc.10 cu12 `libonnxruntime_providers_cuda.so` NEEDED:
  libcublasLt.so.12 libcublas.so.12 libcufft.so.11 libcudart.so.12 libcudnn.so.9
Supplied from pip wheels at $S/cu12libs (nvidia-{cuda-runtime,cublas,cudnn,cufft}-cu12).
Host has NO CUDA toolkit; driver 580.173.02 (supports CUDA 12 and 13).

## Patch in progress (branch `ort-cuda`)
- backends/ort/Cargo.toml: new `cuda = ["ort/cuda"]` feature
- backends/Cargo.toml:     `ort-cuda = ["ort", "text-embeddings-backend-ort?/cuda"]`
- router/Cargo.toml:       `ort-cuda = ["ort", "text-embeddings-backend/ort-cuda"]`
- backends/ort/src/lib.rs: register CUDAExecutionProvider, device id via
  ORT_CUDA_DEVICE_ID, warn loudly when EP is unavailable (ORT falls back silently).
- TODO: switch the availability probe to `.error_on_failure()` on the dispatch —
  `is_available()` only reports compile-time support, and neither catches a
  kernel-launch failure, which is how sm_120 will actually fail.

## Media: graphs, ground truth, and measured ceiling (2026-12-23)

### Graph IO — NOT pixel-only (earlier claim corrected)
    vision_model.onnx: input_ids i64[b,l], attention_mask i64[b,l], pixel_values f32[images,3,256,256]
                    -> sentence_embedding f32[b,768], token_embeddings f32[b,l,768]
    audio_model.onnx : input_ids i64[b,l], attention_mask i64[b,l],
                       input_features f32[clips,frames,128], input_features_mask bool[clips,frames]
                    -> sentence_embedding f32[b,768], token_embeddings f32[b,l,768]
Media features are spliced into a placeholder token run, same idea as EmbeddingGemma 2.
Easier than Gemma in two ways: pixel_values is raw NCHW (graph patchifies internally),
and the token count is FIXED (256 image tokens) rather than aspect-ratio dependent.

### Verified placeholder layouts (from running the real HF processor)
  image 261 ids: [CLS]1 [EMBED]128009 [IMG]128001 [IMG_PATCH]128011 x256 [/IMG]128002 [SEP]2
  audio  55 ids: [CLS]1 [EMBED]128009 [AUD]128003 [AUD_FRAME]128012 x50 [/AUD]128004 [SEP]2
2.00 s @ 16 kHz -> 199 mel frames -> 50 tokens = ceil(ceil(199/2)/2).

### Measured ceiling on RTX 5060 Ti (onnxruntime 1.32, CUDA EP, fp32)
  graph          EP    1x        8x        throughput    cos vs ref
  vision_model   GPU   3.33 ms   17.17 ms   466.0 img/s  1.000000
  vision_model   CPU  63.93 ms  549.49 ms    14.6 img/s  1.000000
  audio_model    GPU   1.77 ms    4.85 ms  1648.3 clip/s 1.000000
  audio_model    CPU  14.91 ms  106.25 ms    75.3 clip/s 1.000000

### Cross-modal retrieval, OmniDeBERTa's own text vs its own media
  image [0.714, 0.635, 0.577, 0.604] -> argmax text0 (correct)
  audio [0.634, 0.657, 0.601, 0.631] -> argmax text1 (correct, narrow margin over text0)

### Ground-truth fixtures for the Rust port
  scratchpad/fixtures-rs/{manifest.json, image.png, audio.wav,
    image_{input_ids,attention_mask,pixel_values}.bin,
    audio_{input_ids,attention_mask,input_features,input_features_mask}.bin,
    {image,audio}_sentence_embedding.bin}

## Rust preprocessors — DONE and end-to-end validated (2026-12-23)

### omnideberta-image-rs  (deps: image 0.25 only; fast_image_resize is test-only)
Parity vs HF fixture: **bit-exact, 196608/196608 f32 elements**.
Pipeline: RGB -> Lanczos3 resize 256x256 (own 15-fractional-bit fixed-point kernel matching
torchvision's u8 round-trip) -> *1/255 -> (x-0.5)/0.5, rescale+normalize in f64 rounded to f32 ONCE.
Forensics: fixture is quantised in u8 space; 15 bits round-half-up is the UNIQUE precision with zero
mismatches (Pillow's 22 bits misses 3 pixels on a hard colour edge); f32 normalize double-rounds and
shifts 52737 elements by 1 ULP.
GENERALISATION CAVEAT (found by recording real torchvision 0.29.2 refs for 6 geometries):
  geometry      exact  fast_image_resize  image-crate   (max u8 level error)
  384x256 1-axis    0          0               1
  640x480           1         16               9
  513x97            1         34              20
  100x100           2         45              45
fast_image_resize only ties on 384x256 because that geometry resamples WIDTH ONLY (vertical taps are
an identity [0,0,32768,0,0,0]); once both axes resample it keeps a high-precision intermediate while
torchvision round-trips through u8. Exact kernel is the default; fir is 5.6x faster (0.40 vs 2.19 ms).

### omnideberta-audio-rs  (deps: rustfft 6.4, hound 3.5)
Parity: frame count 199 exact, mask bool-exact, input_ids exact.
input_features max abs diff 3.74e-3, CONFINED TO NEAR-SILENT BINS. Residual proven to be in the
FIXTURE not the port: an independent numpy float64 oracle lands on the same residual at the same
element (165,115); f32<->f64 internally moves those values by 2.31e-3, same order as the residual.
Where signal exists: 5.84e-6 (mel>0.1), 1.20e-6 (mel>1). Pre-log mel energies agree to 3.51e-5 with
zero-mean error. Mel channel 0 is bit-exactly ln(1e-3) in all 199 frames (lowest filter spans
0-27.9 Hz, falls between FFT bins 0 and 1, norm=None) — pins natural log + additive floor + HTK.

### END-TO-END: the residuals do not reach the embedding
  audio: features maxdiff 3.741e-3 -> embedding cos 0.999999940 (1-cos 5.96e-8), ranking identical
  image: fixture bit-exact        -> 1-cos 0.000e+00
         two-axis geoms off 1-2 u8 levels -> 1-cos 0.000e+00, max elem diff <= 2.5e-5
Both are production-equivalent.

## VRAM: all three graphs coexist
  text session   716 MiB
  + vision      1302 MiB
  + audio       1888 MiB
  after one inference on each: 2110 MiB total, one process, shared CUDA arena.
The earlier warmup OOM was arena sizing from --max-batch-tokens 16384, not model footprint.

## EmbeddingGemma 2 multimodal — confirmed working (Python/ONNX), 2026-12-23

Chain: vision_encoder.onnx -> image_features[260,512] -> model.onnx (features are graph INPUTS).
                audio_encoder.onnx -> audio_features[50,512] -> model.onnx
model.onnx inputs: input_ids, attention_mask, image_features, video_features, audio_features
(pass zero-length [0,512] f32 for unused modalities).

Verified placeholder layouts (real HF EmbeddingGemma2Processor):
  image 264 ids: [2]bos [255999]boi [258880]x260 [258882]eoi [1]eos
  audio  54 ids: [2]bos [256000]boa [258881]x50  [258883]eoa [1]eos

Image preprocessing contract (measured from the produced tensors):
  pixel_values (1,2520,768) f32  -- PRE-FLATTENED patches, 768 = 16*16*3
  image_position_ids (1,2520,2) i64, min [-1,-1] max [59,38]
  real patch grid 60 x 39 = 2340, padded to 2520 with position id -1 (180 padding patches)
  soft tokens = 2340 / (3x3 pooling) = 260  (cap is vision_soft_tokens_per_image: 280)
  384x256 source -> 960x624 px grid, i.e. the aspect-preserving rule UPSCALES here
  pixel_values in [0,1], x*255 integral to 1.5e-5 -> rescale 1/255 only, NO normalization
  first 8 position ids [[0,0],[1,0],...,[7,0]] -> first index varies fastest, NOT plain row-major

AUDIO IS SHARED. Gemma's input_features for the same clip are (1,199,128) with an identical mask,
and our Rust mel front end is CLOSER to Gemma's output (max 4.196e-4) than OmniDeBERTa's own HF
extractor is (3.817e-3) -- ~9x closer. The Rust audio preprocessor is a drop-in for BOTH models.
That also independently confirms the audio residual was the OmniDeBERTa fixture's f32 FFT noise.

### Measured ceiling, RTX 5060 Ti, onnxruntime 1.32 CUDA EP, fp32
  modality   GPU         CPU          cos vs ref
  image      129.00 ms   2170.21 ms   0.9999969
  audio       11.93 ms    107.95 ms   0.9999996
  3 sessions resident: 6726 MiB GPU

### Teacher vs student on identical hardware and inputs
                 EmbeddingGemma 2 (740M)   OmniDeBERTa (100M/A30M)   ratio
  image                  129.00 ms                  3.33 ms          39x
  audio                   11.93 ms                  1.77 ms          6.7x
  VRAM (3 sessions)       6726 MiB                 2110 MiB          3.2x
The image gap is largely the aspect-preserving upscale: Gemma pushes a 2520x768 patch tensor
(960x624 grid) where OmniDeBERTa pushes a fixed 256x256.

### Remaining work for TEI
  audio: DONE in principle -- existing Rust mel + audio_encoder session + placeholder ids.
  image: needs aspect-preserving bicubic resize + patchify to [n,768] + 2D position ids with
         -1 padding. That is the only genuinely new Rust. In progress.
