"""Graph surgery for OmniDeBERTa's vision_model.onnx.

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
    # poison_scale = 1.0 / ok  (ok in {0.0, 1.0} -> {inf, 1.0}); multiplying outputs by it
    # leaves a correct result untouched and poisons a wrong-layout result with inf/nan.
    one = numpy_helper.from_array(np.array(1.0, dtype=np.float32), name="/gs/guard/one")
    graph.initializer.append(one)
    poison_scale = helper.make_node("Div", ["/gs/guard/one", "/gs/guard/ok"], ["/gs/guard/poison_scale"], name="/gs/guard/Div_poison")

    for n in [shape, dim1, len_ok, content_eq, cast_content, cast_len, content_ok, combine, poison_scale]:
        graph.node.append(n)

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
    return model


def main():
    import argparse

    ap = argparse.ArgumentParser(
        description="Specialize OmniDeBERTa's vision_model.onnx for the fixed 261-token "
        "single-image prompt template. Output is bit-identical to the input for that "
        "template, at any batch size and any source resolution.",
    )
    ap.add_argument("--input", required=True, help="path to the published vision_model.onnx")
    ap.add_argument(
        "--output",
        required=True,
        help="where to write vision_model_specialized.onnx; drop it beside the input and "
        "the ORT backend prefers it automatically",
    )
    args = ap.parse_args()
    src, dst = args.input, args.output

    model = onnx.load(src, load_external_data=False)
    graph = model.graph

    specialize_embedding_scatter(graph)
    for i in range(N_LAYERS):
        specialize_layer_routing(graph, i)

    topo_sort(model)
    dce(model)
    add_validity_guard(model)
    topo_sort(model)
    dce(model)

    onnx.checker.check_model(model, full_check=False)
    before = len(onnx.load(src, load_external_data=False).graph.node)
    print(f"nodes before: {before}, after: {len(model.graph.node)}")
    onnx.save(model, dst)
    print("saved", dst)


if __name__ == "__main__":
    main()
