import numpy as np, onnxruntime as ort, os
R="gemma2-image-rs/e2e/"; F="fixtures-gemma2/"; M="onnx-oracle/model_repo/onnx/"
pv  = np.fromfile(R+"rs_pixel_values.bin", dtype="<f4").reshape(1,2520,768)
pos = np.fromfile(R+"rs_position_ids.bin", dtype="<i8").reshape(1,2520,2)
ids = np.fromfile(R+"rs_input_ids.bin", dtype="<i8").reshape(1,-1)
am  = np.fromfile(R+"rs_attention_mask.bin", dtype="<i8").reshape(1,-1)
ref = np.fromfile(F+"image_sentence_embedding.bin", dtype="<f4")
print("rust inputs:", pv.shape, pos.shape, ids.shape, am.shape)

so = ort.SessionOptions(); so.log_severity_level = 3
ve = ort.InferenceSession(M+"vision_encoder.onnx", so, providers=["CPUExecutionProvider"])
print("ve in:", [(i.name,i.shape,i.type) for i in ve.get_inputs()])
print("ve out:", [(o.name,o.shape) for o in ve.get_outputs()])
feats = ve.run(None, {"pixel_values": pv, "pixel_position_ids": pos})[0]
print("image_features:", feats.shape, feats.dtype)

mm = ort.InferenceSession(M+"model.onnx", so, providers=["CPUExecutionProvider"])
print("model in:", [(i.name,i.shape) for i in mm.get_inputs()])
print("model out:", [(o.name,o.shape) for o in mm.get_outputs()])
zero = np.zeros((0,512), dtype=np.float32)
feed = {"input_ids": ids, "attention_mask": am, "image_features": feats.astype(np.float32),
        "video_features": zero, "audio_features": zero}
outs = mm.run(None, feed)
names = [o.name for o in mm.get_outputs()]
emb = None
for n,o in zip(names, outs):
    arr = np.asarray(o)
    print(" out", n, arr.shape)
    if arr.size == 768 and arr.dtype==np.float32: emb = arr.reshape(-1)
if emb is None: emb = np.asarray(outs[-1]).reshape(-1)[:768]
cos = float(np.dot(emb, ref)/(np.linalg.norm(emb)*np.linalg.norm(ref)))
d = np.abs(emb-ref)
print("=== END TO END ===")
print("cosine            = %.12f" % cos)
print("max abs diff      = %.3e" % d.max())
print("mean abs diff     = %.3e" % d.mean())
print("L2 of difference  = %.3e   |ref|=%.6f |got|=%.6f" % (np.linalg.norm(emb-ref), np.linalg.norm(ref), np.linalg.norm(emb)))
print("bit-identical     = %d/768" % int((emb.view(np.uint32)==ref.view(np.uint32)).sum()))

# also run the fixture's own pixel_values through, as a control
pvr = np.fromfile(F+"image_pixel_values.bin", dtype="<f4").reshape(1,2520,768)
posr= np.fromfile(F+"image_image_position_ids.bin", dtype="<i8").reshape(1,2520,2)
print("rust==fixture pixel_values bitwise:", bool((pv.view(np.uint32)==pvr.view(np.uint32)).all()),
      " position_ids:", bool((pos==posr).all()))

# Run from the scratchpad root with:
#   onnx-oracle/venv/bin/python gemma2-image-rs/tests/e2e_onnx.py
# after:
#   cd gemma2-image-rs && cargo run --release --example dump -- ../fixtures-gemma2/image.png ./e2e
