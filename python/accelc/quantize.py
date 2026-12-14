"""Post-training quantization for Linear/ReLU chains, plus an integer reference.

Everything is symmetric and per tensor (zero point 0). A real value v is stored
as round(v / s). The accelerator sums products in a 32-bit accumulator, so the
ranges below are picked so that sum(|x| * |w|) over K inputs cannot overflow it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .isa import DType

ACC_LIMIT = 2**30  # leave half of int32 for the bias


@dataclass
class FloatLayer:
    weight: np.ndarray  # [N, K], like torch.nn.Linear
    bias: np.ndarray  # [N]
    relu: bool


@dataclass
class QuantLayer:
    weight: np.ndarray  # [K, N] integers, so y = x @ weight
    bias: np.ndarray  # [N] int32, already in accumulator units
    relu: bool
    in_scale: float
    weight_scale: float
    # Set on every layer but the last: the accumulator is scaled by
    # requant_scale / 2**requant_shift into the next layer's input type.
    out_scale: float | None = None
    requant_scale: int = 0
    requant_shift: int = 0

    @property
    def k(self) -> int:
        return self.weight.shape[0]

    @property
    def n(self) -> int:
        return self.weight.shape[1]

    @property
    def final(self) -> bool:
        return self.out_scale is None


@dataclass
class QuantModel:
    dtype: DType
    input_scale: float
    layers: list[QuantLayer] = field(default_factory=list)

    @property
    def np_dtype(self):
        return {DType.I8: np.int8, DType.I16: np.int16}[self.dtype]

    def quantize_input(self, x: np.ndarray) -> np.ndarray:
        x = x.reshape(x.shape[0], -1)
        q = np.round(x / self.input_scale)
        limit = act_qmax(self.dtype)
        return np.clip(q, -limit, limit).astype(self.np_dtype)

    def reference(self, x_q: np.ndarray) -> np.ndarray:
        """Bit-exact integer model of what the accelerator computes. Returns int32 logits."""
        act = x_q.astype(np.int64)
        for layer in self.layers:
            acc = wrap32(act @ layer.weight.astype(np.int64))
            acc = wrap32(acc + layer.bias.astype(np.int64))
            if layer.relu:
                acc = np.maximum(acc, 0)
            if layer.final:
                return acc.astype(np.int32)
            act = requantize(acc, layer.requant_scale, layer.requant_shift, self.dtype)
        raise ValueError("model has no layers")

    def dequantize_logits(self, logits: np.ndarray) -> np.ndarray:
        last = self.layers[-1]
        return logits.astype(np.float64) * last.in_scale * last.weight_scale


def act_qmax(dtype: DType) -> int:
    # int16 activations use 11 bits so that a 784-wide layer can keep wide weights.
    return {DType.I8: 127, DType.I16: 2047}[dtype]


def weight_qmax(dtype: DType, k: int) -> int:
    if dtype == DType.I8:
        return 127
    return int(min(32767, ACC_LIMIT // (k * act_qmax(dtype))))


def wrap32(values: np.ndarray) -> np.ndarray:
    return ((values + 2**31) % 2**32) - 2**31


def requantize(acc: np.ndarray, scale: int, shift: int, dtype: DType, relu=False) -> np.ndarray:
    product = acc.astype(np.int64) * scale
    if shift > 0:
        product = (product + (1 << (shift - 1))) >> shift
    if relu:
        product = np.maximum(product, 0)
    info = np.iinfo({DType.I8: np.int8, DType.I16: np.int16}[dtype])
    return np.clip(product, info.min, info.max)


def fixed_point(multiplier: float) -> tuple[int, int]:
    """multiplier ~= scale / 2**shift with scale in [16384, 32767]."""
    if not 0 < multiplier < 1:
        raise ValueError(f"requant multiplier {multiplier} must be in (0, 1)")
    shift = 14 - math.floor(math.log2(multiplier))
    scale = round(multiplier * 2**shift)
    if scale == 32768:
        scale, shift = 16384, shift - 1
    if shift > 62:
        raise ValueError(f"requant multiplier {multiplier} is too small")
    return scale, shift


def _float_forward(layers: list[FloatLayer], x: np.ndarray) -> list[np.ndarray]:
    outputs = []
    act = x
    for layer in layers:
        act = act @ layer.weight.T + layer.bias
        if layer.relu:
            act = np.maximum(act, 0)
        outputs.append(act)
    return outputs


def quantize_model(layers: list[FloatLayer], calibration: np.ndarray,
                   dtype: DType = DType.I16) -> QuantModel:
    """Pick scales from the weights and from activations seen on calibration data."""
    calibration = calibration.reshape(calibration.shape[0], -1).astype(np.float64)
    outputs = _float_forward(layers, calibration)
    a_max = act_qmax(dtype)

    in_range = float(np.abs(calibration).max()) or 1.0
    model = QuantModel(dtype=dtype, input_scale=in_range / a_max)
    in_scale = model.input_scale
    for index, layer in enumerate(layers):
        k = layer.weight.shape[1]
        w_max = weight_qmax(dtype, k)
        w_scale = (float(np.abs(layer.weight).max()) or 1.0) / w_max
        weight = np.clip(np.round(layer.weight.T / w_scale), -w_max, w_max).astype(np.int32)
        bias = np.round(layer.bias / (in_scale * w_scale)).astype(np.int64)
        if np.abs(bias).max(initial=0) >= ACC_LIMIT:
            raise ValueError(f"layer {index}: bias does not fit the accumulator headroom")
        q = QuantLayer(weight=weight, bias=bias.astype(np.int32), relu=layer.relu,
                       in_scale=in_scale, weight_scale=w_scale)
        if index + 1 < len(layers):
            out_range = float(np.abs(outputs[index]).max()) or 1.0
            q.out_scale = out_range / a_max
            q.requant_scale, q.requant_shift = fixed_point(in_scale * w_scale / q.out_scale)
            in_scale = q.out_scale
        model.layers.append(q)
    return model
