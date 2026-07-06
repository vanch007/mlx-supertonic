from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np


def _as_list(value: Any) -> list[int]:
    if isinstance(value, mx.array):
        return [int(x) for x in np.array(value).reshape(-1)]
    if isinstance(value, np.ndarray):
        return [int(x) for x in value.reshape(-1)]
    if isinstance(value, (list, tuple)):
        return [int(x) for x in value]
    return [int(value)]


def _as_scalar(value: Any) -> int | float | bool:
    if isinstance(value, mx.array):
        return np.array(value).reshape(-1)[0].item()
    if isinstance(value, np.ndarray):
        return value.reshape(-1)[0].item()
    return value


@dataclass(frozen=True)
class Node:
    op_type: str
    name: str
    inputs: list[str]
    outputs: list[str]
    attrs: dict[str, Any]


@dataclass
class MlxGraph:
    path: Path
    inputs: list[str]
    outputs: list[str]
    weights: dict[str, mx.array]
    nodes: list[Node]

    @classmethod
    def load(cls, path: str | Path) -> "MlxGraph":
        model_dir = Path(path)
        with open(model_dir / "graph.json", "r") as f:
            graph = json.load(f)
        weights = mx.load(str(model_dir / "weights.npz"))
        nodes = [Node(**node) for node in graph["nodes"]]
        return cls(model_dir, graph["inputs"], graph["outputs"], weights, nodes)

    def __call__(self, **feeds: Any) -> list[mx.array]:
        env: dict[str, mx.array] = dict(self.weights)
        for name, value in feeds.items():
            env[name] = value if isinstance(value, mx.array) else mx.array(value)

        for node in self.nodes:
            values = [env[name] for name in node.inputs if name]
            result = self._run_node(node, values)
            if not isinstance(result, tuple):
                result = (result,)
            for name, value in zip(node.outputs, result):
                if name:
                    env[name] = value
        return [env[name] for name in self.outputs]

    def _run_node(self, node: Node, x: list[mx.array]) -> mx.array | tuple:
        op = node.op_type
        attrs = node.attrs
        if op == "Constant":
            return self.weights[attrs["value_ref"]]
        if op == "Identity":
            return x[0]
        if op == "Add":
            return x[0] + x[1]
        if op == "Sub":
            return x[0] - x[1]
        if op == "Mul":
            return x[0] * x[1]
        if op == "Div":
            return x[0] / x[1]
        if op == "Pow":
            return mx.power(x[0], x[1])
        if op == "Exp":
            return mx.exp(x[0])
        if op == "Sin":
            return mx.sin(x[0])
        if op == "Cos":
            return mx.cos(x[0])
        if op == "Tanh":
            return mx.tanh(x[0])
        if op == "Relu":
            return mx.maximum(x[0], 0)
        if op == "Erf":
            return mx.erf(x[0])
        if op == "Softplus":
            return mx.logaddexp(x[0], mx.zeros_like(x[0]))
        if op == "Reciprocal":
            return 1 / x[0]
        if op == "Equal":
            return x[0] == x[1]
        if op == "Where":
            return mx.where(x[0], x[1], x[2])
        if op == "Cast":
            dtype_map = {1: mx.float32, 6: mx.int32, 7: mx.int64, 9: mx.bool_, 11: mx.float32}
            return x[0].astype(dtype_map[int(attrs["to"])])
        if op == "Shape":
            start = int(attrs.get("start", 0))
            end = attrs.get("end")
            return mx.array(x[0].shape[start:end], dtype=mx.int64)
        if op == "Gather":
            return mx.take(x[0], x[1].astype(mx.int32), axis=int(attrs.get("axis", 0)))
        if op == "Unsqueeze":
            axes = _as_list(x[1]) if len(x) > 1 else _as_list(attrs["axes"])
            out = x[0]
            for axis in sorted(axis if axis >= 0 else axis + out.ndim + 1 for axis in axes):
                out = mx.expand_dims(out, axis)
            return out
        if op == "Squeeze":
            axes = _as_list(x[1]) if len(x) > 1 else attrs.get("axes")
            return mx.squeeze(x[0]) if axes is None else mx.squeeze(x[0], axis=tuple(_as_list(axes)))
        if op == "Concat":
            return mx.concatenate(x, axis=int(attrs.get("axis", 0)))
        if op == "Transpose":
            perm = attrs.get("perm")
            return mx.transpose(x[0], axes=None if perm is None else tuple(perm))
        if op == "Reshape":
            raw_shape = _as_list(x[1])
            input_shape = list(x[0].shape)
            allowzero = int(attrs.get("allowzero", 0))
            shape = [input_shape[i] if dim == 0 and not allowzero else dim for i, dim in enumerate(raw_shape)]
            return mx.reshape(x[0], tuple(shape))
        if op == "Expand":
            target = _as_list(x[1])
            input_shape = list(x[0].shape)
            rank = max(len(input_shape), len(target))
            input_padded = [1] * (rank - len(input_shape)) + input_shape
            target_padded = [1] * (rank - len(target)) + target
            shape = []
            for have, want in zip(input_padded, target_padded):
                if have == want or have == 1 or want == 1:
                    shape.append(max(have, want))
                else:
                    raise ValueError(f"Cannot expand shape {input_shape} to {target}")
            return mx.broadcast_to(x[0], tuple(shape))
        if op == "Tile":
            return mx.tile(x[0], tuple(_as_list(x[1])))
        if op == "Slice":
            starts = _as_list(x[1])
            ends = _as_list(x[2])
            axes = _as_list(x[3]) if len(x) > 3 else list(range(len(starts)))
            steps = _as_list(x[4]) if len(x) > 4 else [1] * len(starts)
            slices: list[slice] = [slice(None)] * x[0].ndim
            for start, end, axis, step in zip(starts, ends, axes, steps):
                dim = x[0].shape[axis]
                if step > 0:
                    if start < 0:
                        start += dim
                    if end < 0:
                        end += dim
                    slices[axis] = slice(max(0, min(start, dim)), max(0, min(end, dim)), step)
                else:
                    if start < 0:
                        start += dim
                    if end < 0:
                        end += dim
                    start = max(-1, min(start, dim - 1))
                    stop = None if end < 0 else max(-1, min(end, dim - 1))
                    slices[axis] = slice(start, stop, step)
            return x[0][tuple(slices)]
        if op == "Pad":
            pads = _as_list(x[1])
            rank = x[0].ndim
            pairs = [(pads[i], pads[i + rank]) for i in range(rank)]
            if attrs.get("mode", "constant") == "edge":
                return mx.pad(x[0], pairs, mode="edge")
            value = _as_scalar(x[2]) if len(x) > 2 else 0
            return mx.pad(x[0], pairs, mode="constant", constant_values=value)
        if op == "ConstantOfShape":
            value_ref = attrs.get("value_ref")
            value = 0
            dtype = mx.float32
            if value_ref:
                arr = self.weights[value_ref]
                value = _as_scalar(arr)
                dtype = arr.dtype
            return mx.full(tuple(_as_list(x[0])), value, dtype=dtype)
        if op == "Clip":
            out = x[0]
            if len(x) > 1:
                out = mx.maximum(out, _as_scalar(x[1]))
            if len(x) > 2:
                out = mx.minimum(out, _as_scalar(x[2]))
            return out
        if op == "MatMul":
            return mx.matmul(x[0], x[1])
        if op == "Gemm":
            alpha = float(attrs.get("alpha", 1.0))
            beta = float(attrs.get("beta", 1.0))
            a = mx.transpose(x[0]) if int(attrs.get("transA", 0)) else x[0]
            b = mx.transpose(x[1]) if int(attrs.get("transB", 0)) else x[1]
            y = alpha * mx.matmul(a, b)
            return y + beta * x[2] if len(x) > 2 else y
        if op == "Conv":
            pads = attrs.get("pads", [0, 0])
            strides = attrs.get("strides", [1])
            dilations = attrs.get("dilations", [1])
            groups = int(attrs.get("group", 1))
            data = x[0]
            if pads and (pads[0] or pads[1]):
                data = mx.pad(data, [(0, 0), (0, 0), (pads[0], pads[1])])
            out = mx.conv1d(
                mx.transpose(data, (0, 2, 1)),
                mx.transpose(x[1], (0, 2, 1)),
                stride=int(strides[0]),
                padding=0,
                dilation=int(dilations[0]),
                groups=groups,
            )
            out = mx.transpose(out, (0, 2, 1))
            return out + x[2].reshape(1, -1, 1) if len(x) > 2 else out
        if op == "LayerNormalization":
            axis = int(attrs.get("axis", -1))
            eps = float(attrs.get("epsilon", 1e-5))
            axis = axis if axis >= 0 else x[0].ndim + axis
            axes = tuple(range(axis, x[0].ndim))
            mean = mx.mean(x[0], axis=axes, keepdims=True)
            var = mx.mean(mx.square(x[0] - mean), axis=axes, keepdims=True)
            out = (x[0] - mean) / mx.sqrt(var + eps)
            shape = [1] * x[0].ndim
            for i, dim in enumerate(x[1].shape):
                shape[axis + i] = dim
            out = out * x[1].reshape(shape)
            return out + x[2].reshape(shape) if len(x) > 2 else out
        if op == "Softmax":
            return mx.softmax(x[0], axis=int(attrs.get("axis", -1)))
        if op == "Split":
            axis = int(attrs.get("axis", 0))
            sizes = _as_list(x[1]) if len(x) > 1 else attrs.get("split")
            if sizes is None:
                return tuple(mx.split(x[0], len(node.outputs), axis=axis))
            return tuple(mx.split(x[0], np.cumsum(sizes)[:-1].tolist(), axis=axis))
        if op == "ReduceSum":
            axes = _as_list(x[1]) if len(x) > 1 else attrs.get("axes")
            return mx.sum(x[0], axis=None if axes is None else tuple(axes), keepdims=bool(attrs.get("keepdims", 1)))
        if op == "PRelu":
            return mx.where(x[0] >= 0, x[0], x[0] * x[1])
        if op == "BatchNormalization":
            eps = float(attrs.get("epsilon", 1e-5))
            scale, bias, mean, var = x[1], x[2], x[3], x[4]
            shape = (1, -1) + (1,) * (x[0].ndim - 2)
            return (x[0] - mean.reshape(shape)) / mx.sqrt(var.reshape(shape) + eps) * scale.reshape(shape) + bias.reshape(shape)
        raise NotImplementedError(f"{self.path}: unsupported MLX graph op {op} ({node.name})")
