#!/usr/bin/env python3
"""Convert the official Supertonic ONNX graphs into the MLX graph format read by mlx_supertonic.graph.

Per component: graph.json (nodes/inputs/outputs) + weights.npz (initializers and Constant values).
"""
import argparse, json, shutil
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper, helper

COMPONENTS = ["duration_predictor", "text_encoder", "vector_estimator", "vocoder"]


def convert(onnx_path: Path, out: Path) -> None:
    model = onnx.load(str(onnx_path))
    g = model.graph
    weights = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    nodes = []
    for idx, n in enumerate(g.node):
        attrs = {}
        for a in n.attribute:
            v = helper.get_attribute_value(a)
            if isinstance(v, bytes):
                v = v.decode()
            elif isinstance(v, onnx.TensorProto):
                key = f"{n.name or idx}:{a.name}"
                weights[key] = numpy_helper.to_array(v)
                v = key
                if n.op_type == "ConstantOfShape":
                    attrs["value_ref"] = key
                    continue
                if n.op_type != "Constant":
                    v = weights[key].tolist()
            elif isinstance(v, (list, tuple)):
                v = [x.decode() if isinstance(x, bytes) else x for x in v]
            attrs[a.name] = v
        if n.op_type == "Constant":
            if "value" in attrs:
                attrs["value_ref"] = attrs.pop("value")
            else:  # value_float / value_int / value_floats / value_ints
                k, v = next(iter(attrs.items()))
                key = f"{n.name or idx}:{k}"
                weights[key] = np.array(v)
                attrs = {"value_ref": key}
        nodes.append({"op_type": n.op_type, "name": n.name or f"node_{idx}",
                      "inputs": list(n.input), "outputs": list(n.output), "attrs": attrs})
    out.mkdir(parents=True, exist_ok=True)
    init_names = set(weights)
    inputs = [i.name for i in g.input if i.name not in init_names]
    (out / "graph.json").write_text(json.dumps({"inputs": inputs, "outputs": [o.name for o in g.output], "nodes": nodes}))
    np.savez(out / "weights.npz", **weights)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="models/supertonic-3-onnx")
    ap.add_argument("--out", default="assets/mlx")
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    for c in COMPONENTS:
        convert(src / "onnx" / f"{c}.onnx", out / c)
        print("converted", c)
    for f in ("tts.json", "unicode_indexer.json"):
        shutil.copy2(src / "onnx" / f, out / f)
    vs = Path(out).parent / "voice_styles"
    if not vs.exists():
        shutil.copytree(src / "voice_styles", vs)


if __name__ == "__main__":
    main()
