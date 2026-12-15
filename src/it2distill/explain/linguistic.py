"""Maps raw values to linguistic terms per input dimension, using quantiles of the TRAIN data
(so terms mean the same thing for every rule: 'pole angle is positive' = upper part of its range)."""
from __future__ import annotations

import numpy as np

from .names import BINARY, SIGNED, ExplainNames

_TERMS = {
    (SIGNED, 3): ["negative", "near zero", "positive"],
    (SIGNED, 5): ["strongly negative", "negative", "near zero", "positive", "strongly positive"],
    ("ordinal", 3): ["low", "medium", "high"],
    ("ordinal", 5): ["very low", "low", "medium", "high", "very high"],
}
_BINARY_TERMS = ["not in contact", "in contact"]


class LinguisticLabeler:
    def __init__(self, names: ExplainNames, x_train: np.ndarray, n_terms: int = 5) -> None:
        if n_terms not in (3, 5):
            raise ValueError("n_terms must be 3 or 5")
        if x_train.shape[1] != len(names.features):
            raise ValueError("x_train columns must match the number of feature names")
        self.names, self.n_terms = names, n_terms
        self.edges = np.quantile(x_train, np.linspace(0, 1, n_terms + 1)[1:-1], axis=0)  # (n_terms-1, D)

    def n_bins(self, dim: int) -> int:
        return 2 if self.names.styles[dim] == BINARY else self.n_terms

    def bin_index(self, dim: int, value: float) -> int:
        if self.names.styles[dim] == BINARY:
            return int(value > 0.5)
        return int(np.searchsorted(self.edges[:, dim], value))

    def term(self, dim: int, idx: int) -> str:
        style = self.names.styles[dim]
        return _BINARY_TERMS[idx] if style == BINARY else _TERMS[(style, self.n_terms)][idx]

    def label(self, dim: int, value: float) -> str:
        return self.term(dim, self.bin_index(dim, value))
