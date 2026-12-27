# Candle gemma4 towers for EmbeddingGemma 2: bump candle (A) or vendor (B)?

Scoping report, 2026-12-22. Read-only research; nothing in this repo was changed except adding this file.
Every claim below was checked against the actual sources (candle git history, crates.io API, the
checkpoint's safetensors header, `gh pr view`). Items I could not confirm are marked **UNVERIFIED**.

## TL;DR

**Recommendation: route B (vendor `vision.rs` + `audio.rs` into `backends/candle/src/models/`, on the existing candle 0.8 pin).**

Decisive reason: **route A does not deliver working EmbeddingGemma 2 towers "for free" anyway.** Upstream
`candle-transformers` 0.11.1's `gemma4` module cannot load the released `google/embeddinggemma-2`
checkpoint (vision *and* audio linears are stored as nested `*.linear.weight`, audio linears carry four
clipping scalars, and the SSCP `norm.weight` tensors are ignored), and its soft-token injection is
single-sequence only. So after a bump you would still have to patch the model code - meaning carrying a
candle fork, exactly the maintenance burden the bump was supposed to avoid - *and* pay the full cost of
porting four CUDA kernel crates that have no cudarc-0.19 release anywhere. Vendoring, by contrast, needs
**two one-line edits** to compile the upstream files against candle 0.8 (`cudnn_fwd_algo: None` in two
`Conv*Config` literals), all other APIs are identical, and the audio fixes in michaelfeil/candle PR #9 are
MIT/Apache-licensed and apply cleanly.

Rough effort: **B = roughly 1.5-2k vendored LOC with under ~150 LOC of real edits, ~2-4 engineer-days for
the candle side.** **A = ~1.1k LOC of Rust kernel-wrapper porting across 4 crates plus a cudarc 0.13 -> 0.19
migration, feature renames, re-validation of all ~28 model files on CPU/CUDA/Metal, then still the same
gemma4 patches as B; 2-4 weeks and an ongoing candle fork.** Preprocessing (image patching, 128-bin mel
spectrogram) and router/API plumbing are identical for both routes and are *not* included in those numbers.

---

## 0. The pins, verified

`/home/klistertips/projects/text-embeddings-inference/Cargo.toml` (workspace):

| Dependency | Declared | `[patch.crates-io]` | Resolved in `Cargo.lock` |
|---|---|---|---|
| `candle-core` / `candle-nn` / `candle-transformers` / `candle-flash-attn` | `0.8` | `huggingface/candle` rev `6381023982251959a2c9bab7378b3013304e192b` | `0.8.4` |
| `cudarc` | `0.13`, features `cuda-12020` | `Narsil/cudarc` rev `8b4f18b4bcd5e4b1a9daf40abc3a2e27f83f06e9` | `0.13.5` |
| `candle-cublaslt`, `candle-layer-norm`, `candle-rotary`, `candle-flash-attn-v1` | `0.0.1` | (none - crates.io) | `0.0.1` (published 2025-04-15 from `huggingface/candle-extensions`) |
| `candle-index-select-cu` | `0.0.1`, features `cuda-11`, no default | (none) | `0.0.1` (published 2025-12-10 from `michaelfeil/candle-index-select-cu`) |
| `half` | `2.3.1` | | `2.7.1` |
| `safetensors` (backends/candle) | `^0.4` | | `0.4.5` |

- The pinned rev is dated **2025-04-15**, commit message "Adding `cuda` feature for easier integration with
  extensions." It is the commit that introduced the `_cuda` / `_mkl` underscore features that
  `backends/candle/Cargo.toml` enables (`cuda = ["candle/_cuda", "candle-nn/_cuda", ...]`,
  `mkl = ["candle/_mkl"]`). Those features **do not exist in candle 0.11** (only `cuda`, `cudnn`, `mkl`).
- `gemma4` landed in `huggingface/candle` as commit `097655a2` on **2026-04-02** (PR #3443), last touched
  `cce79018` 2026-04-16 (#3472, fmt/clippy only). `git tag --contains 097655a2` -> first release tag is
  **0.11.0**; 0.10.2 was cut 2026-04-01, the day before. So the minimum bump is 0.11.x, not 0.9/0.10.
- crates.io: `candle-transformers` max is **0.11.1** (2026-10-31); 0.11.0 2026-06-26; 0.10.0-0.10.2
  2026-03-31..04-01; 0.9.2 2026-01-24. candle `main` is at version 0.11.1 (HEAD `e3e84bdd`, 2026-12-12).
- Upstream `huggingface/text-embeddings-inference` `main` has the **identical** candle 0.8 / cudarc 0.13
  pins today (checked via the GitHub API); nobody upstream has done the bump either.
- File sizes of the gemma4 module match the ones quoted in the brief exactly:
  `audio.rs` 32,895 B / 891 LOC; `vision.rs` 19,778 B / 552 LOC; `config.rs` 12,615 B / 399 LOC;
  `multimodal_embedding.rs` 1,731 B / 60 LOC; `mod.rs` 8,086 B / 214 LOC; plus `text.rs` 21,534 B (not needed - TEI has its own text model).

---

## 1. API surface: what gemma4 `vision.rs` / `audio.rs` use vs. what candle 0.8 has

Method: extracted every `.method(` call, every `candle::`/`candle_nn::`/`crate::` path and every `use`
line from `vision.rs`, `audio.rs`, `multimodal_embedding.rs`, `mod.rs`, and grepped for the definitions in
the 0.8 worktree (`candle-core/src`, `candle-nn/src`, `candle-transformers/src/utils.rs`) and in main.

### 1.1 Present in 0.8 with identical signatures (no port needed)

Tensor ops: `affine`, `apply`, `broadcast_as`, `broadcast_add/sub/mul/div`, `clamp` (both tensor and scalar
bounds, incl. `clamp(0i64, i64::MAX)` on an I64 tensor), `contiguous`, `dim`/`dims`/`dims2..5`, `eq`,
`flatten_all`, `index_select`, `matmul`, `max_keepdim`, `mean_keepdim`, `narrow`, `pad_with_zeros`,
`permute`, `powf`, `rank`, `reshape`, `scatter_add(indexes, source, dim)` (same signature at
`tensor.rs:1352` in 0.8 and `:1714` in main), `squeeze`/`unsqueeze`, `sum_all`, `sum_keepdim`, `to_device`,
`to_dtype`, `to_scalar`, `to_vec*`, `transpose`, `where_cond`, `Tensor::{cat, stack, from_vec, new, zeros,
ones, zeros_like, ones_like}`, and the macro-generated unaries `neg, exp, log, sin, cos, tanh, sqr, sqrt,
relu, silu, floor` (`tensor.rs:564-579` in 0.8). `IndexOp` (`.i((.., .., d))`) exists.

candle-nn: `Linear`, `linear`, `linear_no_bias`, `Linear::weight()`, `Conv1d`, `Conv2d`, `conv1d_no_bias`,
`conv2d_no_bias`, `Activation` (incl. `GeluPytorchTanh` with serde alias `gelu_pytorch_tanh`, so the HF
`hidden_activation` string deserialises), `ops::{softmax_last_dim, silu, sigmoid}`, `VarBuilder::{get, pp,
dtype, device, contains_tensor, to_dtype, get_with_hints_dtype, from_tensors}`, `Shape: From<()>` (for the
scalar `vb.get((), "input_min")` reads in PR #9).

candle-transformers: `crate::utils::repeat_kv` -> available to TEI as
`candle_transformers::utils::repeat_kv` (0.8 `utils.rs:28`), or inline it (5 lines).

Grouped `conv1d` (the depthwise `groups = hidden_size = 1024` conv in `ConformerLightConv1d`) is implemented
identically in 0.8 and main: chunk input and kernel into `groups` pieces, run `conv1d_single_group` per
chunk, `cat` (`conv.rs:178-188` vs `:193-201`). Same semantics, same (poor - 1024 tiny convs per layer)
performance in both. Not a differentiator, but worth knowing for later optimisation.

### 1.2 Call sites that DO need porting to 0.8 (complete list)

| File | Site | 0.11 code | 0.8 fix |
|---|---|---|---|
| `audio.rs` `SSCPConvBlock::new` | `Conv2dConfig { stride, padding: 0, dilation: 1, groups: 1, cudnn_fwd_algo: None }` | field added after 0.8 | drop the field or write `..Default::default()` |
| `audio.rs` `ConformerLightConv1d::new` | `candle_nn::Conv1dConfig { ..., cudnn_fwd_algo: None }` | same | same |
| `vision.rs` `VisionAttention::forward` (x2) | `crate::utils::repeat_kv` | path is crate-internal | `candle_transformers::utils::repeat_kv` or local fn |

That is the entire list. `vision.rs`, `multimodal_embedding.rs` and `mod.rs` otherwise compile unchanged
against 0.8. `Conv2dConfig`/`Conv1dConfig` in 0.8 are `{padding, stride, dilation, groups}`
(`candle-nn/src/conv.rs:6-11, 145-150`).

### 1.3 Semantics worth double-checking (not compile breaks)

- CUDA conv on BF16 without cuDNN: 0.8's `candle-kernels/src/conv.cu:702-703` has `im2col_bf16` /
  `im2col1d_bf16`, and TEI does not enable candle's `cudnn` feature, so the im2col path is used. With
  `cudnn`, 0.8 supports BF16 via `PSEUDO_BFLOAT16_CONFIG` (`cuda_backend/mod.rs:1535-1538`). PR #9's
  statement that the shared encoder "cannot run its BF16 convolutions on CUDA" is therefore
  **UNVERIFIED** as a hard failure in 0.8 - it may refer to the 0.11 fork's build, or to numerical
  mismatch rather than a crash. Either way PR #9's fix (run both convs in F32 and cast back) is
  trivially portable and is what you want for parity with Transformers anyway.

---

## 2. Custom kernel crates and the real cost of route A

`backends/candle/Cargo.toml` depends (all optional, behind `cuda`/`flash-attn*`) on:
`candle-cublaslt`, `candle-layer-norm`, `candle-rotary`, `candle-index-select-cu`, `candle-flash-attn-v1`
(all crates.io `0.0.1`), plus `candle-flash-attn` from the candle git rev.

### 2.1 Version requirements vs. actual API compatibility

All five crates.io `0.0.1` crates declare `candle-core = "0.*"` (index-select-cu: `>= 0.1`) and
`cudarc = "0.*"` where used. **Cargo would therefore happily resolve them against candle 0.11 / cudarc
0.19 - and then they would fail to compile**, because they are written against the cudarc 0.13 driver
API. Confirmed by reading the sources (`huggingface/candle-extensions` HEAD `e287dd09`, 2025-05-07;
`michaelfeil/candle-index-select-cu` HEAD `8289aff6`):

| Crate | Rust LOC (src) | build.rs | CUDA src LOC | cudarc-0.13-era API it uses | Status for candle 0.11 |
|---|---|---|---|---|---|
| `candle-cublaslt` | 940 | - | - | `cudarc::cublaslt::*` directly, `cuda_backend::WrapErr`, `CudaStorage::as_cuda_slice` (x24), `CustomOp2/3::cuda_fwd` | **breaks** (cudarc cublaslt API changed with the 0.14-0.16 `CudaContext`/stream redesign) |
| `candle-layer-norm` | 538 | 258 | 1,663 | `DevicePtr::device_ptr()` (x8), `get_or_load_func(name, ptx)`, `CudaDType`, `DeviceRepr`, `CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT` | **breaks** |
| `candle-rotary` | 197 | 59 | 159 | `device_ptr()` (x4), `as_cuda_slice`, `CudaDType` | **breaks** |
| `candle-flash-attn-v1` | 313 | 293 | 6,221 | `device_ptr()` (x8), `alloc_zeros`, `get_or_load_func`, `CustomOp3` | **breaks** |
| `candle-index-select-cu` | 442 | - | - | has **both** `cuda-11` (old API, what TEI selects) and `cuda-12` ("for candle 0.9+ with cudarc 0.16+") feature paths | probably OK via `cuda-12`; **UNVERIFIED** against cudarc 0.19 specifically (the comment says 0.16+) |

What changed: candle 0.9.0 moved to cudarc 0.16 (#2858 "Update to cudarc 0.14 (breaking change)", #2896,
#2900 "Use cudarc 0.16", #2915), 0.10.0 to cudarc 0.19.4, 0.11.0 to 0.19.8, main to 0.19.10. In cudarc >=
0.16, `CudaDevice` became `CudaContext` + `CudaStream`, `DevicePtr::device_ptr()` takes a stream and
returns a guard, `LaunchAsync::launch` became `launch_builder`, and candle's
`CudaDevice::get_or_load_func` now takes a `&kernels::Module` instead of a `&'static str` PTX
(`cuda_backend/device.rs:147` in 0.8 vs `:339` in main). The candle-side pieces these crates use that did
**not** change: `candle::cuda_backend::WrapErr`, `CudaStorage::as_cuda_slice`, `CudaDType`, `Map1/Map2`
traits and the `CustomOp{1,2,3}::cuda_fwd` signatures (verified identical in `custom_op.rs`). So the
porting work is concentrated in the launch/pointer plumbing, not in the CustomOp scaffolding.

### 2.2 Is there a ready-made port anywhere OSS?

- `huggingface/candle-extensions`: **no merged port**. Last commit 2025-05-07. Two open PRs:
  **#3** (zackangelo, 2025-08-06, "Upgrade candle and cudarc versions", +105/-78, 5 files, self-described
  WIP: "new cudarc version makes it difficult to deal with optional tensors and device pointers") targeting
  candle 0.9.1 / cudarc 0.16.6; **#6** (vrdn-23, 2025-11-07, "Update code to latest cudarc and candle
  versions", +343/-297, 7 files) whose lockfile diff shows cudarc 0.16.6/0.17.7 - i.e. the candle 0.9 era,
  **not** the cudarc 0.19 that 0.11 needs. Both are MIT/Apache (repo carries `LICENSE-APACHE` +
  `LICENSE-MIT`, `license.workspace = true`) so they are usable starting points, but neither is finished
  nor at the right cudarc version.
- `michaelfeil/text-embeddings-inference` branch `mf/faster-tei` vendors ported copies at
  `backends/candle/extensions/{candle-cublaslt,candle-layer-norm,candle-index-select-cu,candle-rotary,candle-flash-attn-v1}`
  (path deps, comment "CUDA extensions ported from huggingface/candle-extensions at ..."). That repo is
  under the non-OSS dual license (section 3.3). Its `LICENSE` says "separately licensed Candle extensions
  ... retain their own licenses", but the *port modifications* were authored in that repo; treat as
  **not liftable without legal review**.
- `candle-flash-attn` (v2) itself is fine: it ships inside candle and its `flash_attn_varlen`,
  `flash_attn_varlen_windowed`, `flash_attn_varlen_alibi_windowed` signatures are byte-identical in 0.8
  and 0.11 (verified), so `backends/candle/src/flash_attn.rs` needs no change for v2.

### 2.3 TEI's own code that breaks on a bump

Small but non-zero:
- `backends/candle/src/compute_cap.rs`: `cudarc::driver::CudaDevice::new(0)` + `.attribute(...)` ->
  `CudaContext::new(0)` in cudarc 0.19 (candle main itself uses `CudaContext::new(ordinal)` at
  `device.rs:366`).
- `backends/candle/src/layers/cublaslt.rs`: `driver::result::init()` still exists; the `CublasLt::new(&device)`
  wrapper comes from the broken crate above.
- `backends/candle/Cargo.toml` features: `candle/_cuda`, `candle-nn/_cuda`, `candle/_mkl` -> `cuda`, `mkl`.
- Workspace `Cargo.toml`: drop the `Narsil/cudarc` patch; `cudarc` 0.13 -> 0.19 with
  `cuda-version-from-build-system` or an explicit `cuda-12090` feature (Dockerfile-cuda is on
  `nvidia/cuda:12.9.1`). `safetensors ^0.4` vs candle 0.11's `0.8` would coexist (compiles) but should be
  aligned.
- Everything else TEI touches in candle exists unchanged in 0.11 (spot-checked: `candle::bail!`,
  `candle_nn::ops::{softmax_last_dim, swiglu}`, `VarBuilder::{from_mmaped_safetensors, from_pth, zeros}`,
  `Device::cuda_if_available`, `utils::{cuda_is_available, metal_is_available}`,
  `candle_transformers::models::deepseek2::{BincountOp, NonZeroOp, TopKLastDimOp, TopKOutput}` used by `nomic.rs`).
- Unknown unknowns: 20 months of candle changes to kernels, reductions, matmul striding rules, Metal
  backend. TEI has snapshot tests under `backends/candle/tests/` that would catch drift, but every model
  (28 files in `models/`) has to be re-validated on CPU, CUDA and Metal. michaelfeil's fork needed candle
  patches "Fix Turing kernel builds with CUDA 12.9" and "Avoid duplicate half helpers on Turing with CUDA
  12.9", suggesting sm75 + CUDA 12.9 builds of candle 0.11 are not clean out of the box (**UNVERIFIED**
  against today's upstream main).

**Bottom line for A:** the risk is real, not hypothetical. Four of the five kernel crates are
unmaintained upstream and have no cudarc-0.19 release; the only OSS ports are two unfinished PRs at the
wrong cudarc version. You would be writing and owning ~1.1k LOC of CUDA-wrapper Rust (plus build scripts)
before touching a single gemma4 line.

---

## 3. `michaelfeil/candle` PR #9

### 3.1 Facts (from `gh pr view 9 -R michaelfeil/candle` and the git branches)

- Title: "Fix shared Gemma 4 audio encoder for EmbeddingGemma 2". Author `michaelfeil`. State **MERGED**
  2026-10-07T18:10Z into base branch `codex/gemma4-vision-rope-kernel` from head
  `codex/embeddinggemma2-audio-compat`. Single commit **`036f39e44015e78ba18d716d73dfdc2e78730c44`**
  ("Fix shared Gemma4 audio encoder for clipped checkpoints and BF16 CUDA").
- **Exactly one file, `candle-transformers/src/models/gemma4/audio.rs`, +163 / -43** - confirmed by both
  `gh` (`changedFiles: 1, additions: 163, deletions: 43`) and `git diff --stat` (891 -> 1,011 LOC).
- The PR body says "This PR targets TEI's currently pinned Candle branch to keep the diff to one file. Do
  not merge." - i.e. it was never intended for upstream. The base branch is candle **0.11.0**
  (workspace `version = "0.11.0"`, cudarc `0.19.8`), merge-base with upstream main `ddf1b879` 2026-09-04.
- Upstream `huggingface/candle` has **no** PR mentioning EmbeddingGemma or fixing gemma4 audio (searched
  `gemma4 audio`, `embeddinggemma`), and `gemma4/` is untouched upstream since 2026-04-16. These fixes
  live only in the fork.

### 3.2 What the diff does, precisely (all checked against the checkpoint header, section 4.1)

1. **`ClippableLinear`** (new, ~45 LOC). Loads `linear.weight` if `vb.contains_tensor("linear.weight")`,
   else legacy `weight`; if `input_min` exists, reads the four BF16 scalars `input_min/input_max/
   output_min/output_max` via `vb.get((), name)` and `forward` does `clamp(in) -> linear -> clamp(out)`.
   Replaces `candle_nn::Linear` at 10 sites: `self_attn.{q,k,v}_proj`, `self_attn.post`,
   `feed_forward{1,2}.ffw_layer_{1,2}`, `lconv1d.linear_{start,end}`. Deliberately *not* applied to
   `relative_k_proj`, `input_proj_linear`, `output_proj`, which are plain `weight` in the checkpoint.
   This is the "clipped nested linears" part.
2. **SSCP `LayerNorm` gains a learned `weight`** loaded from `layer{0,1}.norm.weight` with an identity
   (`Tensor::ones`) fallback when absent; applied after normalisation. The upstream struct had no
   parameters at all and silently ignored those tensors. This is the "weighted SSCP normalization" part.
3. **Convs in F32**: SSCP `conv2d` and the depthwise `conv1d` weights are loaded with
   `vb.pp(..).to_dtype(F32)`, inputs cast to F32, outputs cast back to the activation dtype.
4. **Relative-position table**: positions become `(0..=context_size/2).rev()` with
   `context_size = chunk + max_backward + max_forward` instead of `(-max_forward..=max_backward).rev()`.
   For this checkpoint (chunk 12, left 13, right 0) both give `12..=0`, so numerically a no-op here; the
   timing signal is now computed in the projection weight's dtype and cast to the query dtype after.
5. **Strictly narrower local-causal mask**: valid iff `0 <= distance < max_past_horizon` or
   `0 < -distance < max_future_horizon` (distance = `i + past - j`), replacing the inclusive
   `j >= i && j <= i + past + future`. For this config the old mask admitted 13 keys per query (distance
   0..=12), the new one 12 (0..=11). The body calls this "align ... strict attention horizons with
   Transformers". This *does* change outputs.
6. **F32 numerics**: `RmsNorm` weight held in F32, normalise via `powf(-0.5)` multiply, multiply by weight
   in F32 *before* the final cast; `per_dim_scale_softplus` round-tripped through the checkpoint dtype;
   `silu_reference` and the GLU `x1 * sigmoid(x2)` evaluated in F32 then cast ("PyTorch evaluates the SiLU
   formula in FP32 and rounds only the output"); attention `context_vectors` cast back to `x.dtype()`
   before `post`.
7. A CPU unit test covering the legacy and clipped linear layouts.

Every API used by the diff (`contains_tensor`, `VarBuilder::to_dtype`, `get(())`, `to_scalar`, `powf`,
`silu`, `Tensor::ones`, `from_tensors`) exists in candle 0.8 with the same signature. **The PR applies to a
0.8-vendored `audio.rs` with only the two `cudnn_fwd_algo` edits from section 1.2.**

### 3.3 License - which repo is which

**`michaelfeil/candle` (the candle fork) - liftable.**
- Root carries `LICENSE-APACHE` and `LICENSE-MIT`, unchanged since upstream candle commit `e72ba0b9`
  "Add the license files (#335)"; both files are present in the trees of the PR's base *and* head
  branches (`git ls-tree`). Workspace `Cargo.toml` says `license = "MIT OR Apache-2.0"`;
  `candle-transformers/Cargo.toml` has `license.workspace = true`.
- `git log up/main..codex/gemma4-vision-rope-kernel -- LICENSE-APACHE LICENSE-MIT README.md NOTICE` is
  empty: no relicensing, no NOTICE, no CLA text added on the fork branch. The PR #9 diff adds no license
  header to `audio.rs`.
- Under the usual inbound=outbound convention (and GitHub ToS D.6 for contributions to a public repo
  without a stated contrary license), the fork's changes are offered under the repo's declared
  `MIT OR Apache-2.0`. Keep attribution when lifting (a header comment naming the origin commit
  `036f39e4` and the Apache/MIT terms is enough). Caveat: this is an engineering reading of the repo
  metadata, not legal advice; there is no explicit DCO sign-off in the commit.

**`michaelfeil/text-embeddings-inference` (the TEI fork) - NOT liftable.**
- Its default branch `main` is pristine upstream (Apache-2.0 `LICENSE`, candle 0.8 pins) - do not be
  fooled by that. The integration branch is **`mf/faster-tei`**, the base of PR #111 ("Support
  EmbeddingGemma 2 text, image, video, and audio embeddings", MERGED 2026-10-07T20:13Z, +1,924/-70,
  31 files). On that branch `LICENSE` is an "infinity_v3 Dual-License Adoption Notice": covered fork
  contributions are offered under **PolyForm Noncommercial 1.0.0 OR "Infinity License 1.0 for Commercial
  Use"** (the latter with a platform blacklist, a rewrite restriction and source-disclosure requirements),
  with earlier fork work under "INFOIL-1.0"; only *inherited* HF code stays Apache-2.0. `LICENSES/`,
  `LICENSING.md`, `NOTICE`, `THIRD_PARTY_NOTICES.md` are present. The branch's
  `backends/candle/src/models/{embedding_gemma2.rs,gemma4.rs,gemma4_vision.rs}`,
  `layers/gemma_rms_norm.rs`, the vendored `backends/candle/extensions/*`, and any preprocessing code are
  covered by that notice. **Do not copy from this repo.**
- That branch pins candle 0.11 to `michaelfeil/candle` rev `036f39e4` (the PR #9 head) and `cudarc = "=0.19.8"`.

### 3.4 Other things in the fork branch that are OSS and relevant

The `codex/gemma4-vision-rope-kernel` branch also carries (vs. upstream main) `vision.rs` +217/-?,
a new `gemma4/precise_rope.rs` (106 LOC, CUDA-only `CustomOp3` fused 2D RoPE), `candle-nn/src/ops.rs`
+68 (`rms_norm_f32`, a fused F32-math RMSNorm CustomOp), and changes to `candle-kernels/src/*.cu`.
These are performance/precision fusions written against the 0.11 cudarc API; **not** portable to 0.8
without redoing the kernels, and not needed for correctness - the upstream `vision.rs` is pure tensor
ops. PR #8 ("batch equal-resolution images in the vision tower") is **not** an ancestor of the branch
PR #9 was merged into. Importantly, **neither upstream nor the fork's `vision.rs` handles the nested
`*.linear.weight` layout** (grep for `contains_tensor` / `"linear"` returns nothing in either), see 4.1.

---

## 4. The checkpoint, and `broadcast_embed_to_mask`

### 4.1 Actual weight names in `google/embeddinggemma-2/model.safetensors`

Read from the safetensors header (171,296-byte header, 1,376 tensors; the repo is not gated; there is no
`model.safetensors.index.json`, it is a single file). There is **no `model.` prefix** - top-level
prefixes are `audio_tower.*`, `vision_tower.*`, `language_model.*`, `embed_audio.*`, `embed_vision.*`
(upstream `mod.rs` does `vb.pp("model")`; TEI's own `embedding_gemma2.rs` already uses
`vb.pp("language_model")` directly, so this is consistent with how TEI loads).

Audio (751 tensors), `config.audio_config.use_clipped_linears: true`:
```
audio_tower.layers.0.self_attn.q_proj.linear.weight        [1024, 1024] BF16   (+ k, v, post)
audio_tower.layers.0.self_attn.q_proj.input_min/input_max/output_min/output_max   [] BF16
audio_tower.layers.0.self_attn.relative_k_proj.weight      [1024, 1024]        (NOT nested)
audio_tower.layers.0.self_attn.per_dim_scale               [128]
audio_tower.layers.0.feed_forward1.ffw_layer_1.linear.weight [4096, 1024] + 4 scalars (same for ffw_layer_2, feed_forward2)
audio_tower.layers.0.lconv1d.linear_start.linear.weight    [2048, 1024] + 4 scalars; linear_end likewise
audio_tower.layers.0.lconv1d.depthwise_conv1d.weight       [1024, 1, 5]
audio_tower.layers.0.{norm_pre_attn,norm_post_attn,norm_out,...pre/post_layer_norm,conv_norm}.weight
audio_tower.subsample_conv_projection.layer0.conv.weight   [128, 1, 3, 3];  layer0.norm.weight [128]
audio_tower.subsample_conv_projection.layer1.conv.weight   [32, 128, 3, 3]; layer1.norm.weight [32]
audio_tower.subsample_conv_projection.input_proj_linear.weight [1024, 1024]
audio_tower.output_proj.{weight [1536,1024], bias [1536]}
embed_audio.embedding_projection.weight                    [512, 1536]
```
Vision (210 tensors), `use_clipped_linears: false`, `standardize: false`:
```
vision_tower.encoder.layers.0.self_attn.{q,k,v,o}_proj.linear.weight   [768, 768]   <- nested, NO scalars
vision_tower.encoder.layers.0.mlp.{gate,up}_proj.linear.weight [3072, 768]; down_proj.linear.weight [768, 3072]
vision_tower.encoder.layers.0.self_attn.{q_norm,k_norm}.weight [64]
vision_tower.encoder.layers.0.{input_layernorm,post_attention_layernorm,pre_feedforward_layernorm,post_feedforward_layernorm}.weight [768]
vision_tower.patch_embedder.input_proj.weight              [768, 768]   (NOT nested)
vision_tower.patch_embedder.position_embedding_table       [2, 10240, 768]
embed_vision.embedding_projection.weight                   [512, 768]
```
Consequences:
- Upstream `vision.rs` does `linear_no_bias(.., vb.pp("q_proj"))` -> looks for `...q_proj.weight` ->
  **cannot load this checkpoint**. Fix is ~15 LOC: a `linear_maybe_nested(vb)` helper that uses
  `vb.pp("linear")` when `vb.contains_tensor("linear.weight")`, applied to the 7 projections per layer.
  Whether the generative `google/gemma-4-*` checkpoints use the flat layout (which would explain why
  upstream was written that way) is **UNVERIFIED** - those repos are gated (404 on the index).
- Upstream `audio.rs` fails for the same reason plus ignores the clipping scalars and the SSCP norm
  weights - exactly what PR #9 fixes.
- `embedding_pre_projection_norm` has no parameters (matches `BareRmsNorm` in `multimodal_embedding.rs`).
- Config field names: `audio_config` uses `attention_chunk_size`, `attention_context_left/right`,
  `conv_kernel_size`, `num_attention_heads`, `num_hidden_layers`, `residual_weight`,
  `subsampling_conv_channels`, `output_proj_dims: 1536` - all covered by the serde `alias`es in
  upstream `config.rs`. `vision_config.rope_parameters = {rope_theta: 100.0, rope_type: "axial"}` is
  handled by `Gemma4VisionConfig::rope_theta()`. Token ids: `image_token_id 258880`, `audio_token_id
  258881`, `boi 255999`, `eoi 258882`, `boa 256000`, `eoa 258883`, `vision_soft_tokens_per_image 280`.
  `preprocessor_config.json`: `Gemma4AudioFeatureExtractor`, 128 mel bins, 16 kHz, frame 320, hop 160,
  FFT 512, `mel_floor 0.001`, `preemphasis 0.0`, right padding.

### 4.2 `broadcast_embed_to_mask` (verified in `gemma4/mod.rs:171-214`)

```rust
fn broadcast_embed_to_mask(embeds: &Tensor, mask: &Tensor) -> Result<Tensor> {
    let (b_sz, seq_len) = mask.dims2()?;
    ...
    let zeros = Tensor::zeros((b_sz, seq_len, hidden), embeds.dtype(), embeds.device())?;
    if b_sz == 1 {
        let num_tokens = mask_f32.sum_all()?.to_scalar::<f32>()? as usize;
        if num_tokens == 0 { return Ok(zeros); }
        let embed_len = embeds.dim(0)?;
        if embed_len >= seq_len { return embeds.narrow(0, 0, seq_len)?.unsqueeze(0); }
        let padded = Tensor::cat(&[embeds, &padding], 0)?;   // zero-pad to seq_len
        return padded.unsqueeze(0);
    }
    Ok(zeros)
}
```
Confirmed: **for `b_sz != 1` it returns all-zeros, silently** (no error), so every soft token in a batch
of 2+ becomes a zero vector. The comment in the source even says "Since candle doesn't have cumsum..."
(it does, `Tensor::cumsum` exists in 0.8 - the author just did not use it).

There is a second, worse problem the brief did not mention: **even for `b_sz == 1` it is positionally
wrong unless the soft tokens are the first tokens of the sequence.** The function returns `embeds[j]`
at sequence position `j` (zero-padded to `seq_len`); the caller then does
`mask * broadcast + (1 - mask) * text_embeds`. So position `j` receives `embeds[j]`, not
`embeds[rank of j among masked positions]`. If the prompt is `<bos> task: ... <start_of_image> <img>x280
<end_of_image> ...` the image tokens start at some offset `k > 0` and the model gets soft tokens shifted
by `k` (and the last `k` soft tokens are dropped). Nothing in-tree exercises this: `candle-examples/
examples/gemma4/main.rs` is text-only and `forward_multimodal` has no callers in the candle repo.
The audio branch has the same structure plus the assumption that valid frames are a contiguous prefix
per batch element (true for right-padded mel input).

**Rewriting for TEI's ragged batching.** TEI's `Batch` (`core/src/lib.rs:9-17`) is flat:
`input_ids: Vec<u32>`, `position_ids`, `cumulative_seq_lengths`, `max_length`, `pooled_indices`,
`raw_indices`. The padded model (`embedding_gemma2.rs:804-851`) re-packs to `(batch, max_length)` and
does `inputs_embeds = embed_tokens(input_ids) * embed_scale`; the flash model works on the flat
`(total_tokens, hidden)` layout. The correct replacement is a scatter, not a broadcast:

1. On the CPU side, while building the padded/flat `input_ids`, collect `soft_idx: Vec<u32>` = the flat
   indices (row-major into `(B*L)` or into `total_tokens`) where `id == 258880` (and separately for
   `258881`), in sequence order. Also collect per-request counts and assert they equal
   `280 * n_images` / the audio tower's valid-frame counts - fail the request otherwise rather than
   silently misalign.
2. Run the towers over all images/clips of the batch in that same order; `VisionTower::forward(&[..])`
   already returns `(1, sum_i tokens_i, hidden)` concatenated in input order; `embed_vision` ->
   `(N, text_hidden)`.
3. Inject with one op on the flattened embeddings: either
   `flat.index_add(&soft_idx, &(soft_embeds - flat.index_select(&soft_idx, 0)?)?, 0)` or, cleaner,
   zero the rows with `where_cond` then `index_add` the soft rows. `index_add`, `index_select`,
   `where_cond` all exist in 0.8 with CUDA kernels. Then `reshape` back to `(B, L, H)` for the padded
   path (the flash path is already flat).
4. Check the scaling convention against Transformers: Gemma text embeddings are multiplied by
   `sqrt(hidden)`; in HF's Gemma 3n/4 code the soft tokens are `masked_scatter`ed into the already
   scaled `inputs_embeds` and are **not** re-scaled. **UNVERIFIED** for EmbeddingGemma 2 specifically -
   read `modeling_embedding_gemma2.py` / `modeling_gemma4.py` before deciding.
5. Per-layer-input (`language_model.ple`) lookups are keyed on `input_ids` and are unaffected by the
   injection (they see the placeholder id, same as in HF).

This is ~60-100 LOC in TEI and removes `broadcast_embed_to_mask` and the `mask_expanded` arithmetic
entirely. It is needed regardless of route A or B.

---

## 5. Recommendation and estimates

### Route B (vendor) - recommended

| Piece | Source | LOC | Real edits |
|---|---|---|---|
| `models/gemma4_vision.rs` | upstream `vision.rs` @ `cce79018` | 552 | `repeat_kv` path (2 sites); add nested-`linear` loader (~15 LOC, 7 sites/layer) |
| `models/gemma4_audio.rs` | michaelfeil/candle `audio.rs` @ `036f39e4` (MIT/Apache) | 1,011 | 2x `cudnn_fwd_algo` removal; attribution header |
| config structs | upstream `config.rs` (vision + audio parts only) | ~250 of 399 | add to TEI's `EmbeddingGemma2Config` as `vision_config` / `audio_config: Option<..>` |
| `MultimodalEmbedder` | upstream `multimodal_embedding.rs` | 60 | none |
| injection | rewrite of `forward_multimodal` for ragged batches (4.2) | ~80 new | replaces upstream logic |
| tests | reuse PR #9's CPU unit test; add a soft-token scatter test | ~80 | |

Roughly **1.9k vendored LOC, well under 150 LOC of actual edits; 2-4 engineer-days** for the candle-side
model code including wiring into `embedding_gemma2.rs` / `flash_embedding_gemma2.rs` and `lib.rs`
model selection. It matches how this codebase already works (every file in `backends/candle/src/models/`
is TEI's own implementation, not a `candle_transformers` import). No change to `Cargo.toml`, no CUDA
rebuilds, no re-validation of the other 27 models. Future upstream gemma4 fixes can be cherry-picked by
diff because the API surface used is 100% stable across 0.8..0.11.

Not included in the estimate, identical for A and B, and in practice the bigger job: image decoding +
resize/crop to a patch grid + `[0,1]` normalisation; a Rust 128-bin log-mel front end matching
`Gemma4AudioFeatureExtractor` (frame 320 / hop 160 / FFT 512 / 16 kHz / `mel_floor 1e-3`); request
schema and tokenizer-side placeholder expansion (280 `<image_soft_token>` per image, variable per clip
for audio); memory budgeting for the towers. The candle gemma4 module contains none of this.

### Route A (bump to 0.11.x) - not recommended now

- Mandatory before anything else: port `candle-cublaslt` (940 LOC), `candle-layer-norm` (538 + build),
  `candle-rotary` (197 + build), `candle-flash-attn-v1` (313 + build) to cudarc 0.19 / candle 0.11
  (section 2); switch `candle-index-select-cu` to `cuda-12` and verify; fix `compute_cap.rs`, feature
  names, drop the `Narsil/cudarc` patch; rebuild the CUDA Docker images; re-run every snapshot test on
  CPU/CUDA/Metal and chase numeric drift.
- Then you still have to: add the nested-linear loader to `vision.rs`, apply PR #9 to `audio.rs`,
  and rewrite the injection - i.e. patch candle-transformers, which means pinning a fork of candle
  (exactly what michaelfeil ended up doing). At that point "gets gemma4 for free" has evaporated.
- Estimate: 2-4 weeks, high variance, plus an indefinite fork of candle. The only benefit over B is
  general modernisation (newer kernels, cudarc 0.19, Metal BF16 work), which is a worthwhile *separate*
  project and one upstream TEI has not undertaken either.

### Suggested follow-ups (optional)
- Upstream the two correctness pieces to `huggingface/candle` (nested-linear loading in `vision.rs`,
  PR #9's loader/fidelity fixes in `audio.rs`, a batch-safe scatter in `mod.rs`): the fork author
  explicitly declined to, and nobody else has. It costs little and keeps the vendored copy diffable.
- Keep the vendored files byte-close to their origin (same struct names, same `vb.pp(..)` paths) and
  record the origin commit hashes at the top of each file so future upstream diffs apply mechanically.

---

## Appendix: what was checked and how

- Local: `Cargo.toml`, `Cargo.lock`, `backends/candle/Cargo.toml`, `backends/candle/src/{compute_cap.rs,
  flash_attn.rs,lib.rs,layers/*,models/embedding_gemma2.rs}`, `core/src/lib.rs`, `Dockerfile*`.
- `huggingface/candle` clone with a worktree at `6381023982251959a2c9bab7378b3013304e192b` (0.8.4) and
  main at `e3e84bdd` (0.11.1): full read of `gemma4/{mod,multimodal_embedding,vision,audio,config}.rs`;
  grep-based presence/signature comparison of every method/path they use; `conv.rs`, `custom_op.rs`,
  `cuda_backend/{mod,device,utils}.rs`, `candle-nn/src/{conv,var_builder,linear,activation}.rs`,
  `candle-flash-attn/src/lib.rs`, `candle-kernels/src/conv.cu`, `candle-examples/examples/gemma4/main.rs`;
  `git tag --contains`, `git log 0.8.4..0.9.0 --grep cudarc`, per-tag `cudarc` versions.
- `michaelfeil/candle`: branches `codex/gemma4-vision-rope-kernel` and `codex/embeddinggemma2-audio-compat`;
  `gh pr view 9`, `gh pr list`; `git diff` of the PR; `git ls-tree` of license files on both branches;
  `git log` of LICENSE/README/NOTICE paths; diffstat vs upstream main.
- `michaelfeil/text-embeddings-inference`: `gh pr view 111` (base `mf/faster-tei`); `LICENSE`,
  `LICENSES/`, `LICENSING.md`, `README.md`, `Cargo.toml`, model file listing on that branch.
- `huggingface/candle-extensions` (HEAD, PRs #3/#6 via `gh pr view/diff`) and
  `michaelfeil/candle-index-select-cu` sources; crates.io API for versions and dependency requirements.
- Hugging Face: `google/embeddinggemma-2` `config.json`, `preprocessor_config.json`, repo file list, and
  the safetensors header via HTTP range request; `google/gemma-4-E2B-it` index (404/gated - unverified).
- Not done: no compilation of either route was attempted; no numerical validation; no legal review.
