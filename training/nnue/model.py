"""Small PyTorch reference model for the HalfKP feature layout."""

from __future__ import annotations

try:
    import torch
    from torch import nn
except ModuleNotFoundError:  # pragma: no cover - exercised by dependency checks
    torch = None
    nn = None

from .spec import (ACCUMULATOR_SIZE, FEATURE_COUNT, FEATURES_PER_KING, HIDDEN_SIZE,
                   MAX_ACCUMULATOR_SIZE, MAX_HIDDEN_SIZE, SUPPORTED_ARCHITECTURES,
                   describe_architectures, validate_output_buckets)


_ModuleBase = nn.Module if nn is not None else object


def validate_training_architecture(
    accumulator_size: int, hidden_size: int, *, allow_fixture: bool = False
) -> bool:
    """Validate supported trainer widths and return whether they are fixture-only."""
    if (isinstance(accumulator_size, bool) or not isinstance(accumulator_size, int)
            or isinstance(hidden_size, bool) or not isinstance(hidden_size, int)):
        raise ValueError("model dimensions must be integers")
    if not isinstance(allow_fixture, bool):
        raise ValueError("allow_fixture must be a boolean")
    if not 1 <= accumulator_size <= MAX_ACCUMULATOR_SIZE or not 1 <= hidden_size <= MAX_HIDDEN_SIZE:
        raise ValueError("model dimensions exceed the NNUE v1 bounds")
    if (accumulator_size, hidden_size) in SUPPORTED_ARCHITECTURES:
        return False
    if allow_fixture and accumulator_size < 64 and hidden_size < 16:
        return True
    raise ValueError(
        f"supported architecture pairs are {describe_architectures()}; smaller "
        "fixture architectures require allow_fixture=True"
    )


class NnueModel(_ModuleBase):
    """Reference HalfKP network with a deterministic side-to-move convention.

    ``white_features`` and ``black_features`` always retain their perspective
    names. ``side_to_move`` selects which accumulator is presented first to
    the dense stack, so the scalar output is from that side's perspective.

    With ``output_buckets = N > 1`` the dense stack is replicated N times:
    ``linear1`` maps to ``N * hidden`` outputs, ``linear2`` to ``N * hidden``
    and ``output`` to ``N``, bucket-major, which is exactly the v2 payload
    layout. Each row uses only the stack of its bucket
    (``spec.output_bucket`` of its non-king piece count). ``N = 1`` builds the
    original modules, so initial weights and state dicts are unchanged.
    """

    def __init__(
        self,
        feature_count: int = FEATURE_COUNT,
        accumulator_size: int = ACCUMULATOR_SIZE,
        hidden_size: int = HIDDEN_SIZE,
        *,
        tied_perspectives: bool = False,
        factorizer: bool = False,
        output_buckets: int = 1,
    ) -> None:
        if torch is None or nn is None:
            raise RuntimeError("NnueModel requires PyTorch")
        if feature_count < 1 or accumulator_size < 1 or hidden_size < 1:
            raise ValueError("model dimensions must be positive")
        validate_output_buckets(output_buckets)
        super().__init__()
        self.hidden_size = hidden_size
        self.output_buckets = output_buckets
        # The untied path keeps the original construction order so default
        # RNG consumption and initial weights are unchanged.
        self.white_transformer = nn.Embedding(feature_count, accumulator_size)
        if tied_perspectives:
            # HalfKP indices are already perspective-relative, so one table
            # serves both sides and cannot encode the side-to-move color.
            self.black_transformer = self.white_transformer
        else:
            self.black_transformer = nn.Embedding(feature_count, accumulator_size)
        self.white_bias = nn.Parameter(torch.full((accumulator_size,), 0.5))
        self.black_bias = (self.white_bias if tied_perspectives
                           else nn.Parameter(torch.full((accumulator_size,), 0.5)))
        self.linear1 = nn.Linear(accumulator_size * 2, hidden_size * output_buckets)
        self.linear2 = nn.Linear(hidden_size, hidden_size * output_buckets)
        self.output = nn.Linear(hidden_size, output_buckets)
        # About 30 active piece features must sum inside the clipped range.
        nn.init.uniform_(self.white_transformer.weight, -0.01, 0.01)
        if not tied_perspectives:
            nn.init.uniform_(self.black_transformer.weight, -0.01, 0.01)
        self.factor_transformer = None
        if factorizer:
            # Training-only shared piece-square rows; fold_factorizer adds them
            # into every king bucket at export, so the v1 format is unchanged.
            self.factor_transformer = nn.Embedding(FEATURES_PER_KING, accumulator_size)
            nn.init.zeros_(self.factor_transformer.weight)

    @staticmethod
    def _feature_batch(features: object) -> list[list[int]]:
        if torch is not None and isinstance(features, torch.Tensor):
            if features.is_sparse:
                if features.ndim != 2:
                    raise ValueError("sparse features must have two dimensions")
                sparse = features.coalesce()
                batch = [[] for _ in range(features.shape[0])]
                rows, columns = sparse.indices()
                for row, column in zip(rows.tolist(), columns.tolist()):
                    batch[row].append(int(column))
                return batch
            if features.ndim == 1:
                return [features.to(dtype=torch.long).tolist()]
            if features.ndim == 2:
                return [row.to(dtype=torch.long).tolist() for row in features]
            raise ValueError("features must be a one- or two-dimensional tensor")

        values = list(features)  # type: ignore[arg-type]
        if not values:
            return [[]]
        if isinstance(values[0], int):
            return [[int(value) for value in values]]
        return [[int(value) for value in row] for row in values]

    @staticmethod
    def _clipped_relu(values):
        return torch.clamp(values, min=0.0, max=1.0)

    def _accumulate(self, transformer, bias, features: object):
        batches = self._feature_batch(features)
        for active in batches:
            if any(index < 0 or index >= transformer.num_embeddings for index in active):
                raise ValueError("feature index is outside the configured layout")
        flat = [index for active in batches for index in active]
        offsets = []
        offset = 0
        for active in batches:
            offsets.append(offset)
            offset += len(active)
        indices = torch.tensor(flat, dtype=torch.long, device=transformer.weight.device)
        offsets = torch.tensor(offsets, dtype=torch.long, device=transformer.weight.device)
        return self._accumulate_bags(transformer, bias, indices, offsets)

    def _accumulate_bags(self, transformer, bias, indices, offsets):
        accumulated = torch.nn.functional.embedding_bag(
            indices, transformer.weight, offsets, mode="sum", include_last_offset=False
        )
        if self.factor_transformer is not None:
            accumulated = accumulated + torch.nn.functional.embedding_bag(
                indices % FEATURES_PER_KING, self.factor_transformer.weight, offsets,
                mode="sum", include_last_offset=False)
        return self._clipped_relu(accumulated + bias)

    def forward(
        self,
        white_features: object,
        black_features: object,
        side_to_move: bool = True,
    ):
        white = self._accumulate(
            self.white_transformer, self.white_bias, white_features
        )
        black = self._accumulate(
            self.black_transformer, self.black_bias, black_features
        )
        first, second = (white, black) if side_to_move else (black, white)
        buckets = None
        if self.output_buckets > 1:
            counts = torch.tensor([len(row) for row in self._feature_batch(white_features)],
                                  dtype=torch.long)
            buckets = self.buckets_from_counts(counts)
        return self._dense(first, second, buckets)

    def buckets_from_counts(self, counts):
        """Per-row bucket from non-king piece counts (``spec.output_bucket``)."""
        return torch.clamp((counts.to(torch.long) + 1) * self.output_buckets // 32,
                           max=self.output_buckets - 1)

    def _dense(self, first, second, buckets=None):
        values = torch.cat((first, second), dim=1)
        if self.output_buckets == 1:
            values = self._clipped_relu(self.linear1(values))
            values = self._clipped_relu(self.linear2(values))
            return self.output(values)
        # All stacks are computed and each row keeps its own bucket's slice.
        rows = torch.arange(values.shape[0], device=values.device)
        buckets = buckets.to(device=values.device, dtype=torch.long).reshape(-1)
        shape = (values.shape[0], self.output_buckets, self.hidden_size)
        values = self._clipped_relu(self.linear1(values).reshape(shape)[rows, buckets])
        values = self._clipped_relu(self.linear2(values).reshape(shape)[rows, buckets])
        return self.output(values).gather(1, buckets.reshape(-1, 1))

    def forward_bags(self, white_indices, black_indices, offsets, side_to_move,
                     buckets=None):
        """Batched forward over precomputed ``embedding_bag`` inputs.

        Both perspectives share ``offsets`` because they see the same pieces.
        ``side_to_move`` is a boolean tensor (True = white), so one call can
        mix sides; the result matches ``forward`` row for row. With output
        buckets, ``buckets`` gives each row's bucket; when omitted it is
        derived from the bag sizes (the non-king piece counts).
        """
        white = self._accumulate_bags(self.white_transformer, self.white_bias,
                                      white_indices, offsets)
        black = self._accumulate_bags(self.black_transformer, self.black_bias,
                                      black_indices, offsets)
        white_first = side_to_move.reshape(-1, 1)
        if self.output_buckets > 1 and buckets is None:
            ends = torch.cat((offsets[1:], torch.tensor([white_indices.numel()],
                                                        dtype=offsets.dtype,
                                                        device=offsets.device)))
            buckets = self.buckets_from_counts(ends - offsets)
        return self._dense(torch.where(white_first, white, black),
                           torch.where(white_first, black, white), buckets)


def model_from_config(config) -> "NnueModel":
    """Build the model a training config describes; absent options mean off.

    ``"architecture": "halfka_v3"`` builds ``model_v3.NnueModelV3``; an absent
    key means the HalfKP v1/v2 network.
    """
    architecture = config.get("architecture")
    if architecture is not None:
        from .model_v3 import V3_ARCHITECTURE, model_v3_from_config
        if architecture != V3_ARCHITECTURE:
            raise ValueError(f"unsupported architecture {architecture!r}")
        return model_v3_from_config(config)
    return NnueModel(
        int(config["feature_count"]), int(config["accumulator_size"]),
        int(config["hidden_size"]),
        tied_perspectives=bool(config.get("tied_perspectives", False)),
        factorizer=bool(config.get("factorizer", False)),
        output_buckets=int(config.get("output_buckets", 1)),
    )


def fold_factorizer(state):
    """Return a plain HalfKP state with factorizer rows added to every king bucket."""
    folded = dict(state)
    factor = folded.pop("factor_transformer.weight", None)
    if factor is None:
        return folded
    factor = torch.as_tensor(factor, dtype=torch.float32)
    for key in ("white_transformer.weight", "black_transformer.weight"):
        weight = torch.as_tensor(folded[key], dtype=torch.float32)
        rows = torch.arange(weight.shape[0]) % FEATURES_PER_KING
        folded[key] = weight + factor[rows]
    return folded
