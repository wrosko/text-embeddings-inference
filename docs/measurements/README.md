# Raw measurements

The data behind the performance claims elsewhere in these docs. Kept because it
cost GPU hours and is not cheaply reproducible — several of these are *negative*
results, which are the ones most likely to be re-attempted by someone who does
not know they were already tried.

All taken on one machine: RTX 5060 Ti, sm_120, 16 GB, driver 580.173.02.
**Many runs shared the GPU with another tenant** — individual files note it where
it applies. Treat ratios as the signal and absolute milliseconds as directional.

| directory | what it answers |
|---|---|
| `flashdeberta/` | Can flash-style attention help OmniDeBERTa? Length sweeps 64→8192, fp32/bf16, three routes (FlashDeBERTa Triton, PyTorch FlexAttention, folding the bias into K/V), plus cold-start traces framed as a server would see them. |
| `launchopt/` | Where the per-request time actually goes. Op-dispatch counts, the modal-expert fastpath, `torch.compile` modes, CUDA-graph capture with length bucketing. |
| `graphsurgery/` | Op-type kernel-time breakdowns before and after specializing the vision and audio graphs. |
| `trt/` | TensorRT-RTX: version probing, the segfault, op-coverage failures, and the one case that worked after surgery. |
| `int8/` | INT8 sweep across variant × provider × batch. Incomplete — the agent never produced a final table, so read the log rather than trusting a summary. |

## The short version of each

**flashdeberta** — flash attention cannot help this model at the lengths it runs.
`sdpa` was never using flash to begin with (the `[B,H,L,L]` disentangled-attention
bias forces PyTorch onto the mem-efficient backend; asking for FLASH_ATTENTION
raises "No available kernel"). FlashDeBERTa is numerically exact but **6-11% slower**
below ~850 tokens, and real workloads here are 15-22 (text), 55 (audio), 261 (image).
It wins big at 8192 — 2.6x faster, 5.4x less memory — so it matters only if long
context is on the menu. FlexAttention is slower everywhere with multi-second
recompiles. Folding the bias into extended K/V is provably impossible: measured
rank 511/512.

**launchopt** — the model is **launch-bound, not compute-bound** at batch 1. `sdpa`
bf16 is flat at 3.1→3.2 ms from L=64 to L=512, and `8x64` costs the same as `1x64`.
About a third of the overhead was dead routing code: the modal-expert router does
`argsort` + `bincount` + a **device→host sync per layer** to compute a no-op for
single-modality requests. Removing it is bit-exact and worth 1.3-2.2x. CUDA graphs
add 1.7-1.9x on top for image and text; audio cannot be soundly bucketed, for an
architectural reason recorded in the notes. Also: **bf16 fails a 0.9999 cosine bar
on the untouched model** (text 0.9983), while fp16 passes (0.9999) — unrelated to
any optimisation.

**graphsurgery** — the vision graph spent 35-39% of kernel time (50.8% at batch 8)
rediscovering a constant. Specialized: `NonZero` 3→0, `ScatterND` 9→0, nodes
1124→815, output bit-identical, ~54% faster at batch 1.

**trt** — not viable as shipped. The provider binary is ABI-locked to a TensorRT-RTX
release old enough to lack `NonZero`/`ScatterElements`; the three newer PyPI releases
**segfault inside the NVIDIA driver** at session creation. After graph surgery removed
`NonZero`, TRT accepted all 815 nodes and built in 4-5 s — but was *not* faster than
the CUDA EP.

**int8** — incomplete. What it established: the published `_int8` is weight-only
(`MatMulNBits`) while `_quantized` is full dynamic (`DynamicQuantizeLinear` +
`MatMulInteger`), and the latter is markedly **slower** on CUDA (93.9 ms vs 19.5 fp32
at batch 32), consistent with those ops falling back to the CPU provider and forcing
device round-trips. Not confirmed with placement logging; treat as a lead.

Separately and verified: the vendor's published **fp16 ONNX exports return 768 NaNs
on CUDA** for all three graphs, finite on x86 CPU only because ORT computes fp16 in
fp32 there. First non-finite node is `/m/encoder/layer.2/attention/self/MatMul`.
