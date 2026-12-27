"""Graph surgery for OmniDeBERTa's media graphs (`vision_model.onnx`, `audio_model.onnx`).

Both published graphs spend much of their kernel time rediscovering a constant with
`Expand` -> `NonZero` -> `ScatterND`. The two modalities need different surgery because
the image prompt has a fixed length and the audio prompt does not; pick with `--modality`.

================================ VISION =========================================

Specializes the graph for the fixed, canonical single-image layout:
    [CLS]=1 [EMBED]=128009 [IMG]=128001 [IMG_PATCH]=128011 x256 [/IMG]=128002 [SEP]=2
i.e. shape (batch, 261), image placeholders always at positions 3..258 (0-indexed),
structural/text tokens always at positions {0,1,2,259,260}, for ANY batch size.

Two removals:
  A) the Equal/Expand/NonZero/ScatterND machinery that locates [IMG_PATCH] placeholders
     and scatters the vision stem's patch embeddings into them -> replaced with a
     static Slice/Concat (positions are compile-time constants).
  B) the per-layer modal-expert routing (Equal/NonZero/Gather/ScatterND, computed once
     and reused by all 4 layers) -> replaced with static Slice/Concat per layer, since
     for this fixed layout ALL non-placeholder tokens route to one expert (text) and
     ALL placeholder tokens route to the other (image) -- there is no data-dependent
     decision left to make.

A validity guard is added: a cheap Equal over input_ids against the expected pattern,
collapsed to a scalar; on mismatch the scalar poisons (multiplies by 1/0 = inf) both
outputs instead of silently returning a wrong vector. See `add_validity_guard`.

================================= AUDIO =========================================

The audio prompt is the same shape of template but a *variable* length, because the
placeholder count tracks clip duration:
    [CLS]=1 [EMBED]=128009 [AUD]=128003 [AUD_FRAME]=128012 x n [/AUD]=128004 [SEP]=2
so the vision trick of slicing at compile-time constants does not apply. Batched audio is
right-padded with id 0 to a common length, so `n` differs *per row*.

  A) the placeholder scatter -- `Equal(modality_ids, AUDIO)` -> `Expand` to
     `(batch, length, 768)` -> `NonZero` -> `ScatterND` -- is replaced by an index
     arithmetic identity that needs no data-dependent op and no fixed length:

         rank  = (CumSum(mask, axis=1) - 1) + CumSum_exclusive(count, axis=0)
         out   = Where(mask, Gather(stem_rows, rank, axis=0), text_embeddings)

     `rank` is each placeholder's row-major position among all placeholders in the batch,
     which is exactly the row of the stem's compacted output that `ScatterND` would have
     written there (ONNX `NonZero` enumerates in row-major order). Non-placeholder
     positions compute a junk `rank` that `Where` discards; it is clamped to >= 0 only so
     that no execution provider ever sees an out-of-range gather index.

     This is an unconditional algebraic rewrite, not a specialization: it holds for any
     batch size, any per-row placeholder count, and rows with no placeholders at all. See
     `specialize_audio_embedding_scatter`.

  B) the per-layer modal-expert router, exactly as in vision but keyed on the audio
     expert. This half *is* a specialization: it assumes every token routes to the audio
     expert, which holds iff every row carries at least one placeholder (making that row's
     `medium` = AUDIO) and carries no ordinary text token (every structural id, padding id
     0 included, is in the graph's own `expert_routed_token_ids` set and so defers to
     `medium`). A row of ordinary text silently returns a *plausible* wrong vector
     (measured cosine 0.618 against the published graph), hence the guard below is not
     optional. See `specialize_audio_layer_routing`.

The audio validity guard reuses two masks the published graph already computes -- its
"token id is structural" `Or` chain and its per-row "has an audio placeholder" `Greater`
-- so it costs a handful of `(batch, length)` ops. See `add_audio_validity_guard`.
"""

import copy

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

CLS, EMBED, BOI, PATCH, EOI, SEP = 1, 128009, 128001, 128011, 128002, 2
HIDDEN = 768
N_LAYERS = 4
SEQ = 261
IMG_START, IMG_END = 3, 259  # [3, 259) are IMG_PATCH, length 256


def find_node(graph, name):
    for n in graph.node:
        if n.name == name:
            return n
    raise KeyError(name)


def remove_node(graph, name):
    n = find_node(graph, name)
    graph.node.remove(n)


_const_cache = {}


def const1d_i64(graph, values, tag):
    key = ("i64", tuple(values))
    if key in _const_cache:
        return _const_cache[key]
    name = f"/gs/const/{tag}"
    t = numpy_helper.from_array(np.array(values, dtype=np.int64), name=name)
    graph.initializer.append(t)
    _const_cache[key] = name
    return name


def add_slice(graph, data, start, end, axis, out_name, node_name):
    starts = const1d_i64(graph, [start], f"starts_{start}_{axis}")
    ends = const1d_i64(graph, [end], f"ends_{end}_{axis}")
    axes = const1d_i64(graph, [axis], f"axes_{axis}")
    node = helper.make_node("Slice", [data, starts, ends, axes], [out_name], name=node_name)
    graph.node.append(node)
    return out_name


def add_reshape(graph, data, shape, out_name, node_name, tag):
    shape_name = const1d_i64(graph, shape, f"shape_{tag}")
    node = helper.make_node("Reshape", [data, shape_name], [out_name], name=node_name)
    graph.node.append(node)
    return out_name


def add_concat(graph, inputs, axis, out_name, node_name):
    node = helper.make_node("Concat", list(inputs), [out_name], axis=axis, name=node_name)
    graph.node.append(node)
    return out_name


def rewire_input(graph, node_name, input_index, new_name):
    n = find_node(graph, node_name)
    n.input[input_index] = new_name


def specialize_embedding_scatter(graph):
    """Target A: replace the image-patch masked_scatter with a static slice/concat."""
    textemb = "/m/embeddings/LayerNorm/LayerNormalization_output_0"
    patches_flat = "/m/embeddings/Cast_output_0"  # (num_images*256, 768), already cast to emb dtype
    out_name = "/m/embeddings/ScatterND_output_0"  # keep exact name: downstream (modality Add) untouched

    remove_node(graph, "/m/embeddings/ScatterND")

    patches3d = add_reshape(
        graph, patches_flat, [-1, 256, HIDDEN], "/gs/embscatter/patches3d", "/gs/embscatter/Reshape", "patches3d"
    )
    head = add_slice(graph, textemb, 0, IMG_START, 1, "/gs/embscatter/head", "/gs/embscatter/Slice_head")
    tail = add_slice(graph, textemb, IMG_END, SEQ, 1, "/gs/embscatter/tail", "/gs/embscatter/Slice_tail")
    add_concat(graph, [head, patches3d, tail], 1, out_name, "/gs/embscatter/Concat")


def specialize_layer_routing(graph, layer_idx):
    """Target B: replace one layer's expert-routing scatter with a direct expert call.

    Empirically verified (see report): for this fixed image-only 261-token layout,
    `get_expert_routing` sends *every* token -- the 256 [IMG_PATCH] placeholders AND
    the 5 structural tokens alike -- to the IMAGE expert. The TEXT expert's group is
    always empty (`expert_routed_token_ids` makes every structural token "special",
    and `medium` resolves to IMAGE whenever any image placeholder is present in the
    row). So there is no split left to do: the whole sequence goes through
    image_intermediate/image_output, uniformly.
    """
    p = f"/m/encoder/layer.{layer_idx}"
    attn_out = f"{p}/attention/output/LayerNorm/LayerNormalization_output_0"
    out_name = "token_embeddings" if layer_idx == N_LAYERS - 1 else f"{p}/Reshape_3_output_0"

    remove_node(graph, f"{p}/Reshape_3")

    flat = add_reshape(graph, attn_out, [-1, HIDDEN], f"/gs/l{layer_idx}/flat", f"/gs/l{layer_idx}/Reshape_flat", f"l{layer_idx}_flat")

    # rewire the *existing* image-expert FFN nodes (same weights, same Gelu expansion,
    # bit-identical arithmetic) to take the whole flattened sequence instead of a gathered subset.
    rewire_input(graph, f"{p}/image_intermediate/dense/Gemm", 0, flat)
    rewire_input(graph, f"{p}/image_output/Add", 1, flat)

    out_flat = f"{p}/image_output/LayerNorm/LayerNormalization_output_0"
    add_reshape(graph, out_flat, [-1, SEQ, HIDDEN], out_name, f"/gs/l{layer_idx}/Reshape_out", f"l{layer_idx}_out")


def topo_sort(model):
    graph = model.graph
    available = {i.name for i in graph.input} | {i.name for i in graph.initializer}
    available.add("")  # optional inputs
    remaining = list(graph.node)
    ordered = []
    while remaining:
        progressed = False
        still = []
        for n in remaining:
            if all((inp in available) for inp in n.input):
                ordered.append(n)
                available.update(n.output)
                progressed = True
            else:
                still.append(n)
        remaining = still
        if not progressed:
            missing = [(n.name, [i for i in n.input if i not in available]) for n in remaining]
            raise RuntimeError(f"cycle or missing producer: {missing[:5]}")
    del graph.node[:]
    graph.node.extend(ordered)
    return model


def dce(model):
    """Drop nodes/initializers not reachable (backward) from the graph outputs."""
    graph = model.graph
    needed = {o.name for o in graph.output}
    keep_nodes = []
    changed = True
    node_by_out = {}
    for n in graph.node:
        for o in n.output:
            if o:
                node_by_out[o] = n
    # backward reachability
    seen_nodes = set()
    frontier = list(needed)
    while frontier:
        name = frontier.pop()
        n = node_by_out.get(name)
        if n is None or id(n) in seen_nodes:
            continue
        seen_nodes.add(id(n))
        for i in n.input:
            if i:
                frontier.append(i)
    new_nodes = [n for n in graph.node if id(n) in seen_nodes]
    # preserve original topological order among kept nodes
    order = {id(n): idx for idx, n in enumerate(graph.node)}
    new_nodes.sort(key=lambda n: order[id(n)])
    del graph.node[:]
    graph.node.extend(new_nodes)

    used_inits = set()
    for n in graph.node:
        for i in n.input:
            used_inits.add(i)
    new_inits = [t for t in graph.initializer if t.name in used_inits]
    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    return model


def add_validity_guard(model):
    """Fail loudly (poison outputs with inf) if input_ids isn't the canonical 261-token layout."""
    graph = model.graph
    row = [CLS, EMBED, BOI] + [PATCH] * 256 + [EOI, SEP]
    expected = numpy_helper.from_array(np.array([row], dtype=np.int64), name="/gs/guard/expected_pattern")
    graph.initializer.append(expected)

    # shape check: input_ids.shape[1] == 261
    shape = helper.make_node("Shape", ["input_ids"], ["/gs/guard/shape"], name="/gs/guard/Shape")
    dim1 = helper.make_node(
        "Gather", ["/gs/guard/shape", const1d_i64(graph, [1], "guard_dim1")], ["/gs/guard/len"], name="/gs/guard/Gather_len"
    )
    len_ok = helper.make_node(
        "Equal", ["/gs/guard/len", const1d_i64(graph, [SEQ], "guard_seq")], ["/gs/guard/len_ok"], name="/gs/guard/Equal_len"
    )

    # content check: every token matches the expected pattern (broadcasts over batch)
    content_eq = helper.make_node(
        "Equal", ["input_ids", "/gs/guard/expected_pattern"], ["/gs/guard/content_eq"], name="/gs/guard/Equal_content"
    )
    content_ok = helper.make_node(
        "ReduceMin",
        ["/gs/guard/content_eq_f"],
        ["/gs/guard/content_ok"],
        name="/gs/guard/ReduceMin_content",
        keepdims=0,
    )
    cast_content = helper.make_node(
        "Cast", ["/gs/guard/content_eq"], ["/gs/guard/content_eq_f"], to=TensorProto.FLOAT, name="/gs/guard/Cast_content"
    )
    cast_len = helper.make_node(
        "Cast", ["/gs/guard/len_ok"], ["/gs/guard/len_ok_f"], to=TensorProto.FLOAT, name="/gs/guard/Cast_len"
    )

    combine = helper.make_node(
        "Mul", ["/gs/guard/content_ok", "/gs/guard/len_ok_f"], ["/gs/guard/ok"], name="/gs/guard/Mul_combine"
    )

    for n in [shape, dim1, len_ok, content_eq, cast_content, cast_len, content_ok, combine]:
        graph.node.append(n)
    poison_outputs(graph, "/gs/guard/ok")
    return model


def poison_outputs(graph, ok_name):
    """Multiply every graph output by `1.0 / ok`, where `ok` is a float32 scalar in {0.0, 1.0}.

    `ok == 1` leaves a correct result untouched; `ok == 0` yields `inf`, which propagates
    into every output element instead of letting the graph return a plausible wrong vector.
    """
    one = numpy_helper.from_array(np.array(1.0, dtype=np.float32), name="/gs/guard/one")
    graph.initializer.append(one)
    graph.node.append(
        helper.make_node("Div", ["/gs/guard/one", ok_name], ["/gs/guard/poison_scale"], name="/gs/guard/Div_poison")
    )

    # apply poison to both outputs by multiplying with the (broadcastable) scalar
    for out in list(graph.output):
        orig_name = out.name
        renamed = f"/gs/guard/pre_{orig_name}"
        for n in graph.node:
            for i, o in enumerate(n.output):
                if o == orig_name:
                    n.output[i] = renamed
            for i, inp in enumerate(n.input):
                if inp == orig_name:
                    n.input[i] = renamed
        mulnode = helper.make_node("Mul", [renamed, "/gs/guard/poison_scale"], [orig_name], name=f"/gs/guard/Mul_{orig_name}")
        graph.node.append(mulnode)


# ----------------------------------------------------------------------------------
# Audio
# ----------------------------------------------------------------------------------

# Names the published audio graph already computes, reused rather than rebuilt.
AUDIO_MASK = "/m/embeddings/Equal_output_0"  # (batch, length) bool: modality_ids == AUDIO
AUDIO_MASK_3D = "/m/embeddings/Unsqueeze_output_0"  # (batch, length, 1) bool, same mask
STEM_ROWS = "/m/embeddings/Cast_output_0"  # (rows, 768) compacted audio stem output
TEXT_EMB = "/m/embeddings/LayerNorm/LayerNormalization_output_0"  # (batch, length, 768)
IS_STRUCTURAL = "/m/Or_11_output_0"  # (batch, length) bool: id in expert_routed_token_ids
ROW_HAS_AUDIO = "/m/Greater_1_output_0"  # (batch,) bool: row carries >=1 audio placeholder


def scalar_i64(graph, value, tag):
    name = f"/gs/const/{tag}"
    graph.initializer.append(numpy_helper.from_array(np.array(value, dtype=np.int64), name=name))
    return name


def specialize_audio_embedding_scatter(graph):
    """Target A: replace the placeholder masked_scatter with index arithmetic.

    The published graph materialises a `(batch, length, 768)` boolean, scans it with
    `NonZero`, and `ScatterND`s the stem rows into the resulting element indices. All of
    that recomputes something expressible in closed form: the k-th placeholder in
    row-major order takes the k-th row of the stem output, because that is the order
    `NonZero` enumerates in and the order the stem compacted its frames in.

        pos_in_row = CumSum(mask, axis=1) - 1          # rank within the row
        row_offset = CumSum(count, axis=0, exclusive)  # rows contributed by earlier rows
        rank       = pos_in_row + row_offset           # global row-major rank
        out        = Where(mask, Gather(stem_rows, rank), text_emb)

    Unconditional: correct for any batch size, any per-row placeholder count, any
    padding, and rows with no placeholders at all (whose junk `rank` `Where` discards).
    Verified bit-identical against `ScatterND` on real decoded clips, batch 1 to 4.
    """
    out_name = "/m/embeddings/ScatterND_output_0"  # keep the name: downstream stays untouched
    remove_node(graph, "/m/embeddings/ScatterND")

    axis1 = scalar_i64(graph, 1, "audio_axis1")
    axis0 = scalar_i64(graph, 0, "audio_axis0")

    def node(op, inputs, out, name, **kw):
        graph.node.append(helper.make_node(op, list(inputs), [out], name=name, **kw))
        return out

    mask_i64 = node("Cast", [AUDIO_MASK], "/gs/audioscatter/mask_i64", "/gs/audioscatter/Cast_mask", to=TensorProto.INT64)

    # rank of each placeholder within its own row: inclusive cumsum minus one.
    cum = node("CumSum", [mask_i64, axis1], "/gs/audioscatter/cum", "/gs/audioscatter/CumSum_row")
    pos_in_row = node(
        "Sub", [cum, const1d_i64(graph, [1], "audio_one")], "/gs/audioscatter/pos_in_row", "/gs/audioscatter/Sub_one"
    )

    # how many stem rows each earlier batch row consumed: exclusive cumsum of the counts.
    # `const1d_i64` is value-keyed, so the `[1]` below is the same initializer as the `Sub`
    # operand above -- here it is read as ReduceSum's `axes`, there as the subtrahend.
    count = node(
        "ReduceSum", [mask_i64, const1d_i64(graph, [1], "audio_one")], "/gs/audioscatter/count",
        "/gs/audioscatter/ReduceSum_count", keepdims=1,
    )
    row_offset = node(
        "CumSum", [count, axis0], "/gs/audioscatter/row_offset", "/gs/audioscatter/CumSum_batch", exclusive=1
    )

    rank = node("Add", [pos_in_row, row_offset], "/gs/audioscatter/rank", "/gs/audioscatter/Add_rank")
    # Non-placeholder positions produce a rank of -1 at the start of a row. `Where` discards
    # them, but clamping keeps every execution provider's Gather in range regardless of how it
    # treats negative indices.
    rank_ok = node(
        "Max", [rank, const1d_i64(graph, [0], "audio_zero")], "/gs/audioscatter/rank_ok", "/gs/audioscatter/Max_clamp"
    )

    gathered = node("Gather", [STEM_ROWS, rank_ok], "/gs/audioscatter/gathered", "/gs/audioscatter/Gather", axis=0)
    node("Where", [AUDIO_MASK_3D, gathered, TEXT_EMB], out_name, "/gs/audioscatter/Where")


def specialize_audio_layer_routing(graph, layer_idx):
    """Target B: replace one layer's expert-routing scatter with a direct audio-expert call.

    Same argument as `specialize_layer_routing`, keyed on the audio expert. For an
    audio-only request every token routes to AUDIO: the placeholders carry
    `modality_ids == AUDIO` directly, and every structural id -- including the padding id
    0 that a batched request right-pads with -- is in `expert_routed_token_ids`, so it
    takes the row's `medium`, which is AUDIO whenever the row holds a placeholder. The
    text expert's group is therefore always empty and no split is left to make.

    Unlike vision this needs no fixed sequence length: the unflatten uses the encoder's
    own dynamic `Shape`, so it is correct for every clip length and batch size.
    """
    p = f"/m/encoder/layer.{layer_idx}"
    attn_out = f"{p}/attention/output/LayerNorm/LayerNormalization_output_0"
    out_name = "token_embeddings" if layer_idx == N_LAYERS - 1 else f"{p}/Reshape_3_output_0"

    remove_node(graph, f"{p}/Reshape_3")

    flat = add_reshape(
        graph, attn_out, [-1, HIDDEN], f"/gs/l{layer_idx}/flat", f"/gs/l{layer_idx}/Reshape_flat", f"l{layer_idx}_flat"
    )

    # rewire the *existing* audio-expert FFN nodes (same weights, same Gelu expansion,
    # bit-identical arithmetic) to take the whole flattened sequence instead of a gathered subset.
    rewire_input(graph, f"{p}/audio_intermediate/dense/Gemm", 0, flat)
    rewire_input(graph, f"{p}/audio_output/Add", 1, flat)

    out_flat = f"{p}/audio_output/LayerNorm/LayerNormalization_output_0"
    shape_out = f"/gs/l{layer_idx}/attn_shape"
    graph.node.append(helper.make_node("Shape", [attn_out], [shape_out], name=f"/gs/l{layer_idx}/Shape_attn"))
    graph.node.append(helper.make_node("Reshape", [out_flat, shape_out], [out_name], name=f"/gs/l{layer_idx}/Reshape_out"))


def add_audio_validity_guard(model):
    """Fail loudly (poison outputs with inf) if the request is not audio-only.

    Target A is unconditional, but Target B assumes every token routes to the audio
    expert. That premise is exactly:

      * every row carries at least one audio placeholder -- otherwise the row's `medium`
        is TEXT (or IMAGE) and the structural tokens route to the wrong expert; and
      * no token is ordinary text -- an id outside `expert_routed_token_ids` and outside
        the placeholder set keeps `modality_ids == TEXT` and routes to the text expert.

    Both masks are already computed by the published graph (`/m/Or_11` and
    `/m/Greater_1`), so the guard is a few `(batch, length)` reductions. Keeping them
    alive also keeps them out of the dead-code pass.

    Out of contract the outputs become `inf`, never a plausible wrong vector: an
    all-text row measures cosine 0.618 against the published graph unguarded.
    """
    graph = model.graph

    def node(op, inputs, out, name, **kw):
        graph.node.append(helper.make_node(op, list(inputs), [out], name=name, **kw))
        return out

    # (1) every token is structural or an audio placeholder.
    allowed = node("Or", [IS_STRUCTURAL, AUDIO_MASK], "/gs/guard/token_allowed", "/gs/guard/Or_allowed")
    allowed_f = node("Cast", [allowed], "/gs/guard/token_allowed_f", "/gs/guard/Cast_allowed", to=TensorProto.FLOAT)
    tokens_ok = node("ReduceMin", [allowed_f], "/gs/guard/tokens_ok", "/gs/guard/ReduceMin_tokens", keepdims=0)

    # (2) every row carries at least one audio placeholder.
    rows_f = node("Cast", [ROW_HAS_AUDIO], "/gs/guard/rows_f", "/gs/guard/Cast_rows", to=TensorProto.FLOAT)
    rows_ok = node("ReduceMin", [rows_f], "/gs/guard/rows_ok", "/gs/guard/ReduceMin_rows", keepdims=0)

    node("Mul", [tokens_ok, rows_ok], "/gs/guard/ok", "/gs/guard/Mul_combine")
    poison_outputs(graph, "/gs/guard/ok")
    return model


def specialize_vision(model):
    """Vision surgery, in the order the graph must see it. Unchanged since it shipped."""
    graph = model.graph
    specialize_embedding_scatter(graph)
    for i in range(N_LAYERS):
        specialize_layer_routing(graph, i)

    topo_sort(model)
    dce(model)
    add_validity_guard(model)
    topo_sort(model)
    dce(model)
    return model


def specialize_audio(model):
    """Audio surgery: unconditional scatter rewrite (A) plus guarded expert routing (B).

    The guard is wired in *before* dead-code elimination, unlike vision's: it reuses two
    masks (`/m/Or_11`, `/m/Greater_1`) whose only other consumer was the router that
    Target B just removed, so running `dce` first would delete them.
    """
    graph = model.graph
    specialize_audio_embedding_scatter(graph)
    for i in range(N_LAYERS):
        specialize_audio_layer_routing(graph, i)
    add_audio_validity_guard(model)

    topo_sort(model)
    dce(model)
    return model


MODALITIES = {"vision": specialize_vision, "audio": specialize_audio}


def main():
    import argparse

    ap = argparse.ArgumentParser(
        description="Specialize one of OmniDeBERTa's media graphs by removing the "
        "data-dependent scatter machinery it rebuilds on every request. Output is "
        "bit-identical to the input for the prompt template the server actually builds: "
        "for vision, any batch size and any source resolution; for audio, any batch size "
        "and any clip length.",
    )
    ap.add_argument(
        "--modality",
        choices=sorted(MODALITIES),
        default="vision",
        help="which media graph is being specialized (default: vision)",
    )
    ap.add_argument("--input", required=True, help="path to the published <modality>_model.onnx")
    ap.add_argument(
        "--output",
        required=True,
        help="where to write <modality>_model_specialized.onnx; drop it beside the input and "
        "the ORT backend prefers it automatically",
    )
    args = ap.parse_args()
    src, dst = args.input, args.output

    model = onnx.load(src, load_external_data=False)
    MODALITIES[args.modality](model)

    onnx.checker.check_model(model, full_check=False)
    before = onnx.load(src, load_external_data=False).graph
    after = model.graph
    print(f"nodes before: {len(before.node)}, after: {len(after.node)}")
    for op in ("NonZero", "ScatterND", "Equal"):
        b = sum(1 for n in before.node if n.op_type == op)
        a = sum(1 for n in after.node if n.op_type == op)
        print(f"  {op:10s} {b:4d} -> {a:4d}")
    onnx.save(model, dst)
    print("saved", dst)


if __name__ == "__main__":
    main()
