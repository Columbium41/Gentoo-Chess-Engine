"""PyTorch model for NNUE weight format v3 (``docs/nnue-v3-format.md`` section 3).

HalfKAv2_hm features feed one feature transformer shared by both
perspectives (the indices are already perspective-relative). Each
accumulator goes through the pairwise clipped-ReLU product, the side to move
first, and the result runs through the stack of the position's output
bucket: ``fc0`` (L -> 16, output 15 is a skip to the output),
``z = [clamp(h)^2 * 127/128, clamp(h)]`` (30 values), ``fc1`` (30 -> 32,
clipped) and ``fc2`` (32 -> 1).

The pairwise product is scaled by 127/128 (like the squared term), because
the integer path ``(a * b) >> 7`` with ``a, b`` at scale 127 represents
``a * b * 127/128`` at scale 127. Without the factor the float model would be
0.8% off the quantized network on every fc0 input.

``clamp_weights`` keeps the parameters in the ranges that make the quantized
network overflow-free; the trainer calls it after every optimizer step.

Quantization-aware mode (``set_quantization_aware(True)``, or
``"quantization_aware": true`` in the config) makes ``forward_bags`` compute
exactly the integer inference of section 5 on the weights the exporter would
write: every value is held as an integer-valued float32 at its integer scale
(127 for the accumulator and stack inputs, 8128 for fc0/fc1 sums), so the
returned ``y`` times 8128 is the file's ``out``. Rounding and flooring use
straight-through estimators (forward: the exact integer; backward: identity),
written ``exact.detach() + (t - t.detach())`` so the forward value is the
integer bit for bit; clamps keep their ordinary gradient. Quantization-aware
training needs a model without a factorizer: fold it first
(``fold_factorizer``), because the exporter quantizes the folded rows.
"""

from __future__ import annotations

import torch
from torch import nn

from .features_v3 import HALFKA_FEATURE_COUNT, HALFKA_FEATURES_PER_BUCKET, HALFKA_KING_BUCKETS
from .spec import validate_output_buckets

V3_ARCHITECTURE = "halfka_v3"
FC0_OUTPUTS = 16
FC1_INPUTS = 30
FC1_OUTPUTS = 32
MIN_ACCUMULATOR_SIZE = 16
MAX_ACCUMULATOR_SIZE = 1024
TRANSFORMER_CLAMP = 2.0
DENSE_WEIGHT_CLAMP = 127.0 / 64.0
PRODUCT_SCALE = 127.0 / 128.0
# Folded transformer rows (transformer + factorizer) lie within [-4, 4].
FOLDED_TRANSFORMER_CLAMP = 2 * TRANSFORMER_CLAMP
STATE_KEYS = ("transformer.weight", "bias", "fc0.weight", "fc0.bias", "fc1.weight",
              "fc1.bias", "fc2.weight", "fc2.bias")


def validate_v3_accumulator(accumulator_size: int) -> int:
    if isinstance(accumulator_size, bool) or not isinstance(accumulator_size, int):
        raise ValueError("accumulator_size must be an integer")
    if (accumulator_size % 2 or
            not MIN_ACCUMULATOR_SIZE <= accumulator_size <= MAX_ACCUMULATOR_SIZE):
        raise ValueError(f"v3 accumulator_size must be even and in "
                         f"[{MIN_ACCUMULATOR_SIZE}, {MAX_ACCUMULATOR_SIZE}]")
    return accumulator_size


class NnueModelV3(nn.Module):
    """HalfKAv2_hm network with pairwise activation and per-bucket stacks.

    The dense stacks are stored bucket-major (``fc0`` has ``16 * N`` outputs,
    ``fc1`` ``32 * N`` and ``fc2`` ``N``), which is the v3 payload order.
    """

    def __init__(self, accumulator_size: int = 512, *, output_buckets: int = 1,
                 factorizer: bool = False) -> None:
        validate_v3_accumulator(accumulator_size)
        validate_output_buckets(output_buckets)
        super().__init__()
        self.accumulator_size = accumulator_size
        self.output_buckets = output_buckets
        self.quantization_aware = False
        # Raised to FOLDED_TRANSFORMER_CLAMP when the transformer holds folded rows.
        self.transformer_clamp = TRANSFORMER_CLAMP
        self.transformer = nn.Embedding(HALFKA_FEATURE_COUNT, accumulator_size)
        # Accumulators start near 0.5, so both halves of every pairwise product
        # are inside the clipped range and receive gradient.
        self.bias = nn.Parameter(torch.full((accumulator_size,), 0.5))
        self.fc0 = nn.Linear(accumulator_size, FC0_OUTPUTS * output_buckets)
        self.fc1 = nn.Linear(FC1_INPUTS, FC1_OUTPUTS * output_buckets)
        self.fc2 = nn.Linear(FC1_OUTPUTS, output_buckets)
        # Up to 32 active features must sum inside the clipped range.
        nn.init.uniform_(self.transformer.weight, -0.01, 0.01)
        self.factor_transformer = None
        if factorizer:
            # Training-only rows indexed by plane * 64 + square, folded into
            # every king bucket at export (fold_factorizer).
            self.factor_transformer = nn.Embedding(HALFKA_FEATURES_PER_BUCKET,
                                                   accumulator_size)
            nn.init.zeros_(self.factor_transformer.weight)

    def accumulate(self, indices, offsets):
        """Pre-activation accumulators ``b + sum W[f]`` (plus factorizer rows)."""
        accumulated = nn.functional.embedding_bag(indices, self.transformer.weight, offsets,
                                                  mode="sum")
        if self.factor_transformer is not None:
            accumulated = accumulated + nn.functional.embedding_bag(
                indices % HALFKA_FEATURES_PER_BUCKET, self.factor_transformer.weight,
                offsets, mode="sum")
        return accumulated + self.bias

    def pairwise(self, accumulated):
        half = self.accumulator_size // 2
        first = torch.clamp(accumulated[:, :half], 0.0, 1.0)
        second = torch.clamp(accumulated[:, half:], 0.0, 1.0)
        return first * second * PRODUCT_SCALE

    def buckets_from_counts(self, counts):
        """Per-row bucket from the bag size (all pieces, kings included)."""
        non_king = counts.to(torch.long) - 2
        return torch.clamp((non_king + 1) * self.output_buckets // 32,
                           max=self.output_buckets - 1)

    def dense(self, values, buckets=None):
        rows = values.shape[0]
        if buckets is None:
            buckets = torch.zeros(rows, dtype=torch.long, device=values.device)
        buckets = buckets.to(device=values.device, dtype=torch.long).reshape(-1)
        index = torch.arange(rows, device=values.device)
        hidden = self.fc0(values).reshape(rows, self.output_buckets, FC0_OUTPUTS)[index, buckets]
        skip = hidden[:, FC0_OUTPUTS - 1:]
        clipped = torch.clamp(hidden[:, :FC0_OUTPUTS - 1], 0.0, 1.0)
        z = torch.cat((clipped * clipped * PRODUCT_SCALE, clipped), dim=1)
        g = torch.clamp(self.fc1(z).reshape(rows, self.output_buckets, FC1_OUTPUTS)[index, buckets],
                        0.0, 1.0)
        return self.fc2(g).gather(1, buckets.reshape(-1, 1)) + skip

    def set_quantization_aware(self, enabled: bool = True) -> "NnueModelV3":
        """Switch ``forward_bags`` to the exact integer path (see the module docstring)."""
        if enabled and self.factor_transformer is not None:
            raise ValueError("quantization-aware mode needs a folded transformer: fold the "
                             "factorizer first (fold_factorizer)")
        self.quantization_aware = bool(enabled)
        return self

    def _quantized_parameters(self):
        """STE-quantized parameters as integer-valued tensors at their integer scales.

        FT weight and bias at 127 (int16 in the file), fc weights at 64 clamped
        to [-127, 127] (int8), fc biases at 8128 (int32), with the exporter's
        rounding (``format_v3.quantize_network``).
        """
        from .format_v3 import DENSE_SCALE, INT8_LIMIT, OUTPUT_DIVISOR, TRANSFORMER_SCALE
        dense = {}
        for name in ("fc0", "fc1", "fc2"):
            layer = getattr(self, name)
            dense[name] = (torch.clamp(ste_round_scaled(layer.weight, DENSE_SCALE),
                                       -INT8_LIMIT, INT8_LIMIT),
                           ste_round_scaled(layer.bias, OUTPUT_DIVISOR))
        return (ste_round_scaled(self.transformer.weight, TRANSFORMER_SCALE),
                ste_round_scaled(self.bias, TRANSFORMER_SCALE), dense)

    def _forward_quantized(self, white_indices, black_indices, offsets, side_to_move, buckets):
        """Exact section 5 integer inference with straight-through gradients.

        Every tensor below holds integers in float32. Sums stay below 2^24 in
        magnitude (accumulators <= 32767 by the export bound, fc0 sums <=
        126 * 127 * L + |bias| < 2^24 for L <= 1024 while |fc0 bias| < 48
        in float units, fc1/fc2 sums far smaller), so they are exact in any summation
        order on any device. The one larger value, ``min(max(h, 0), 8128)^2``
        (up to 2^26), is floored exactly by splitting ``h = 64 q + r``.
        """
        from .format_v3 import OUTPUT_DIVISOR
        ft_weight, ft_bias, dense = self._quantized_parameters()
        half = self.accumulator_size // 2

        def pairwise(indices):
            acc = nn.functional.embedding_bag(indices, ft_weight, offsets, mode="sum") + ft_bias
            first = torch.clamp(acc[:, :half], 0.0, 127.0)
            second = torch.clamp(acc[:, half:], 0.0, 127.0)
            return ste_floor(first * second / 128.0)  # (a * b) >> 7

        white, black = pairwise(white_indices), pairwise(black_indices)
        white_first = side_to_move.reshape(-1, 1)
        x = torch.cat((torch.where(white_first, white, black),
                       torch.where(white_first, black, white)), dim=1)
        rows = x.shape[0]
        if buckets is None:
            buckets = torch.zeros(rows, dtype=torch.long, device=x.device)
        buckets = buckets.to(device=x.device, dtype=torch.long).reshape(-1)
        index = torch.arange(rows, device=x.device)
        h = nn.functional.linear(x, *dense["fc0"]).reshape(
            rows, self.output_buckets, FC0_OUTPUTS)[index, buckets]
        skip = h[:, FC0_OUTPUTS - 1:]
        h = h[:, :FC0_OUTPUTS - 1]
        squared = exact_square_shift(torch.clamp(h, 0.0, float(OUTPUT_DIVISOR)))
        clipped = torch.clamp(ste_floor(h / 64.0), 0.0, 127.0)  # clamp(h >> 6, 0, 127)
        z = torch.cat((squared, clipped), dim=1)
        g = torch.clamp(ste_floor(nn.functional.linear(z, *dense["fc1"]).reshape(
            rows, self.output_buckets, FC1_OUTPUTS)[index, buckets] / 64.0), 0.0, 127.0)
        out = nn.functional.linear(g, *dense["fc2"]).gather(1, buckets.reshape(-1, 1)) + skip
        return out / float(OUTPUT_DIVISOR)

    def forward_bags(self, white_indices, black_indices, offsets, side_to_move, buckets=None):
        """Batched forward; same signature as ``NnueModel.forward_bags``.

        ``side_to_move`` is a boolean tensor (True = white). Without
        ``buckets`` each row's bucket comes from its bag size. In
        quantization-aware mode the result is the integer network's ``out / 8128``.
        """
        if buckets is None and self.output_buckets > 1:
            ends = torch.cat((offsets[1:], torch.tensor([white_indices.numel()],
                                                        dtype=offsets.dtype,
                                                        device=offsets.device)))
            buckets = self.buckets_from_counts(ends - offsets)
        if self.quantization_aware:
            return self._forward_quantized(white_indices, black_indices, offsets,
                                           side_to_move, buckets)
        white = self.pairwise(self.accumulate(white_indices, offsets))
        black = self.pairwise(self.accumulate(black_indices, offsets))
        white_first = side_to_move.reshape(-1, 1)
        values = torch.cat((torch.where(white_first, white, black),
                            torch.where(white_first, black, white)), dim=1)
        return self.dense(values, buckets)

    @torch.no_grad()
    def clamp_weights(self) -> None:
        """Clamp to the trainable ranges of the spec (after every optimizer step)."""
        self.transformer.weight.clamp_(-self.transformer_clamp, self.transformer_clamp)
        self.bias.clamp_(-TRANSFORMER_CLAMP, TRANSFORMER_CLAMP)
        if self.factor_transformer is not None:
            self.factor_transformer.weight.clamp_(-TRANSFORMER_CLAMP, TRANSFORMER_CLAMP)
        for layer in (self.fc0, self.fc1, self.fc2):
            layer.weight.clamp_(-DENSE_WEIGHT_CLAMP, DENSE_WEIGHT_CLAMP)


def round_half_away(values):
    """Torch twin of ``format_v3.round_half_away`` (halves away from zero, float64)."""
    work = values.double()
    return (torch.sign(work) * torch.floor(torch.abs(work) + 0.5)).to(values.dtype)


def round_half_away_scaled_float32(values, scale: float):
    """``round_half_away(float64(values) * scale)`` exactly, in float32 arithmetic only.

    For mps, which has no float64. ``scale`` must have at most 8 significant
    bits (127, 64 and 8128 do). ``values = hi + lo`` with ``hi`` keeping 12
    significant bits makes ``hi * scale`` and ``lo * scale`` exact; the float32
    candidate ``floor(|p| + 0.5)`` (at most one off) is then corrected with
    the exactly computed signs of ``|p| - (n -/+ 0.5)``.
    """
    values = values.to(torch.float32)
    hi = (values.view(torch.int32) & -4096).view(torch.float32)
    a = torch.abs(hi * scale)
    b = torch.abs((values - hi) * scale)
    n = torch.floor(a + b + 0.5)
    n = n - ((a - (n - 0.5)) + b < 0).to(n.dtype)
    n = n + ((a - (n + 0.5)) + b >= 0).to(n.dtype)
    return torch.sign(values) * n


def _straight_through(exact, surrogate):
    """Forward ``exact`` bit for bit; backward the gradient of ``surrogate``."""
    return exact.detach() + (surrogate - surrogate.detach())


def ste_round_scaled(values, scale: float):
    """``round_half_away(values * scale)`` with the exporter's float64 product, identity gradient.

    Off mps the product and rounding are float64, as in ``format_v3``; on mps
    ``round_half_away_scaled_float32`` gives the same integers.
    """
    detached = values.detach()
    if values.device.type == "mps":
        exact = round_half_away_scaled_float32(detached, scale)
    else:
        exact = round_half_away(detached.double() * scale)
    return _straight_through(exact.to(values.dtype), values * scale)


def ste_floor(values):
    """``floor(values)`` with identity gradient."""
    return _straight_through(torch.floor(values.detach()), values)


def exact_square_shift(m):
    """``(m * m) >> 19`` for integer-valued float32 ``m`` in [0, 8128], exact.

    ``m = 64 q + r`` gives ``floor(m^2 / 128) = 32 q^2 + q r + floor(r^2 / 128)``
    (below 2^20, so exact in float32), and ``floor(m^2 / 2^19)`` is that
    divided by 4096 and floored. The gradient is that of ``m^2 / 2^19``.
    """
    exact = m.detach()
    q = torch.floor(exact / 64.0)
    r = exact - 64.0 * q
    floor_128 = 32.0 * q * q + q * r + torch.floor(r * r / 128.0)
    return _straight_through(torch.floor(floor_128 / 4096.0), m * m / float(1 << 19))


def model_v3_from_config(config) -> NnueModelV3:
    if config.get("architecture") != V3_ARCHITECTURE:
        raise ValueError("config does not describe a halfka_v3 network")
    if int(config["feature_count"]) != HALFKA_FEATURE_COUNT:
        raise ValueError("halfka_v3 feature_count must be 22528")
    if int(config["hidden_size"]) != FC1_OUTPUTS:
        raise ValueError("halfka_v3 hidden_size must be 32")
    model = NnueModelV3(int(config["accumulator_size"]),
                        output_buckets=int(config.get("output_buckets", 1)),
                        factorizer=bool(config.get("factorizer", False)))
    if config.get("factorizer_folded"):
        model.transformer_clamp = FOLDED_TRANSFORMER_CLAMP
    if config.get("quantization_aware"):
        model.set_quantization_aware(True)
    return model


def fold_factorizer(state):
    """Return a v3 state with factorizer rows added to every king bucket."""
    folded = dict(state)
    factor = folded.pop("factor_transformer.weight", None)
    if factor is None:
        return folded
    factor = torch.as_tensor(factor, dtype=torch.float32)
    weight = torch.as_tensor(folded["transformer.weight"], dtype=torch.float32)
    folded["transformer.weight"] = weight + factor.repeat(HALFKA_KING_BUCKETS, 1)
    return folded


__all__ = ["DENSE_WEIGHT_CLAMP", "FC0_OUTPUTS", "FC1_INPUTS", "FC1_OUTPUTS",
           "FOLDED_TRANSFORMER_CLAMP", "NnueModelV3", "PRODUCT_SCALE", "exact_square_shift",
           "round_half_away", "round_half_away_scaled_float32", "ste_floor", "ste_round_scaled", "STATE_KEYS", "TRANSFORMER_CLAMP", "V3_ARCHITECTURE",
           "fold_factorizer", "model_v3_from_config", "validate_v3_accumulator"]
