"""Membership functions. Every MF returns LOG-memberships (log_lower, log_upper).

Log domain on purpose: far from a rule's centre exp(-z^2/2) underflows to 0, which would make the
rule base numerically blind exactly in the noisy / out-of-distribution regime we care about. All
downstream maths (t-norm, type reduction, softmax normalisation) stays in the log domain.

T1 MFs return log_lower == log_upper, so downstream code is type-agnostic (Liskov).
Shapes: x (B, D) -> (B, R, D) where R = rules, D = inputs. Rule-wise MFs mean the rule count is
chosen directly (no K^D grid explosion) and each rule stays individually readable.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from it2distill.core.registry import Registry

MF_REGISTRY: Registry["MembershipFunction"] = Registry("membership")


@dataclass
class MembershipOutput:
    log_lower: torch.Tensor
    log_upper: torch.Tensor

    @property
    def lower(self) -> torch.Tensor:   # linear-domain views (for plots / tests only)
        return self.log_lower.exp()

    @property
    def upper(self) -> torch.Tensor:
        return self.log_upper.exp()


class MembershipFunction(nn.Module, ABC):
    def __init__(self, n_rules: int, n_inputs: int) -> None:
        super().__init__()
        self.n_rules, self.n_inputs = n_rules, n_inputs
        self.max_sigma = 0.0   # >0: smooth upper bound on sigma (standardised units); 0 = unbounded

    def _sigma(self) -> torch.Tensor:
        """Sigma, optionally soft-capped: m*tanh(s/m). Stops near-flat (uninformative) MFs."""
        s = self.log_sigma.exp()
        return self.max_sigma * torch.tanh(s / self.max_sigma) if self.max_sigma > 0 else s

    @property
    @abstractmethod
    def is_interval(self) -> bool: ...

    @abstractmethod
    def forward(self, x: torch.Tensor) -> MembershipOutput: ...

    @abstractmethod
    def center_and_width(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(R, D) centers and nominal sigmas, used for rule extraction / linguistic labels."""

    def fou_width(self) -> torch.Tensor:
        """Mean relative FOU width (0 for T1). Used by the FOU regulariser."""
        return torch.zeros((), device=self.center_and_width()[0].device)

    def initialize(self, centers: torch.Tensor, sigmas: torch.Tensor) -> None:
        with torch.no_grad():
            self.centers.copy_(centers)
            self.log_sigma.copy_(sigmas.clamp_min(1e-3).log())


def _log_gauss(x, c, s):
    return -0.5 * ((x - c) / s) ** 2


@MF_REGISTRY.register("gaussian")
class GaussianMF(MembershipFunction):
    """Type-1 Gaussian."""

    def __init__(self, n_rules: int, n_inputs: int, **_) -> None:
        super().__init__(n_rules, n_inputs)
        self.centers = nn.Parameter(torch.randn(n_rules, n_inputs))
        self.log_sigma = nn.Parameter(torch.zeros(n_rules, n_inputs))

    is_interval = property(lambda self: False)

    def forward(self, x):
        log_mu = _log_gauss(x[:, None, :], self.centers[None], self._sigma()[None])
        return MembershipOutput(log_mu, log_mu)

    def center_and_width(self):
        return self.centers.detach(), self._sigma().detach()


@MF_REGISTRY.register("it2_uncertain_sigma")
class IT2GaussianUncertainSigma(MembershipFunction):
    """Fixed mean, sigma in [sigma, sigma*(1+softplus(rho))]  ->  lower <= upper by construction."""

    def __init__(self, n_rules: int, n_inputs: int, fou_init: float = 0.3,
                 fou_learnable: bool = True, **_) -> None:
        super().__init__(n_rules, n_inputs)
        self.centers = nn.Parameter(torch.randn(n_rules, n_inputs))
        self.log_sigma = nn.Parameter(torch.zeros(n_rules, n_inputs))
        # inverse softplus so that softplus(rho) == fou_init at start
        rho0 = math.log(math.expm1(fou_init))
        self.rho = nn.Parameter(torch.full((n_rules, n_inputs), rho0), requires_grad=fou_learnable)

    is_interval = property(lambda self: True)

    def _ratio(self):
        return F.softplus(self.rho)

    def forward(self, x):
        s_lo = self._sigma()[None]
        s_up = s_lo * (1.0 + self._ratio()[None])
        xx, c = x[:, None, :], self.centers[None]
        return MembershipOutput(log_lower=_log_gauss(xx, c, s_lo), log_upper=_log_gauss(xx, c, s_up))

    def center_and_width(self):
        return self.centers.detach(), self._sigma().detach()

    def fou_width(self):
        return self._ratio().mean()


@MF_REGISTRY.register("it2_uncertain_mean")
class IT2GaussianUncertainMean(MembershipFunction):
    """Fixed sigma, mean in [c-h, c+h]. Upper MF has a flat top of width 2h."""

    def __init__(self, n_rules: int, n_inputs: int, fou_init: float = 0.3,
                 fou_learnable: bool = True, **_) -> None:
        super().__init__(n_rules, n_inputs)
        self.centers = nn.Parameter(torch.randn(n_rules, n_inputs))
        self.log_sigma = nn.Parameter(torch.zeros(n_rules, n_inputs))
        rho0 = math.log(math.expm1(fou_init))
        self.rho = nn.Parameter(torch.full((n_rules, n_inputs), rho0), requires_grad=fou_learnable)

    is_interval = property(lambda self: True)

    def _half_width(self):  # h = sigma * softplus(rho): FOU scale-free w.r.t. input units
        return self._sigma() * F.softplus(self.rho)

    def forward(self, x):
        xx, c, s, h = x[:, None, :], self.centers[None], self._sigma()[None], self._half_width()[None]
        d = (xx - c).abs()
        log_upper = -0.5 * (F.relu(d - h) / s) ** 2
        log_lower = -0.5 * ((d + h) / s) ** 2
        return MembershipOutput(log_lower, log_upper)

    def center_and_width(self):
        return self.centers.detach(), self._sigma().detach()

    def fou_width(self):
        return F.softplus(self.rho).mean()


class HybridMF(MembershipFunction):
    """Wraps a continuous MF; `binary_dims` use a sigmoid gate  mu = sigmoid(a * (x - t))  instead.

    A Gaussian on a 0/1 signal degenerates (needle at 0 or 1, or flat); the gate is monotone, has no
    width to collapse, and its sign says directly 'in contact' (a>0) or 'not in contact' (a<0). Type-1
    in these dims (lower == upper): a 0/1 sensor has no linguistic uncertainty to model."""

    def __init__(self, base: MembershipFunction, binary_dims) -> None:
        super().__init__(base.n_rules, base.n_inputs)
        self.base = base
        self.binary_dims = tuple(int(d) for d in binary_dims)
        if any(not 0 <= d < base.n_inputs for d in self.binary_dims):
            raise ValueError("binary_dims out of range")
        nb = len(self.binary_dims)
        self.gate_a = nn.Parameter(torch.full((base.n_rules, nb), 4.0))
        self.gate_t = nn.Parameter(torch.zeros(base.n_rules, nb))

    is_interval = property(lambda self: self.base.is_interval)

    def init_binary(self, centers_std: torch.Tensor, threshold_std: torch.Tensor, strength: float = 4.0) -> None:
        """Sign of a from the rule's k-means centre on that dim; threshold at the 0/1 midpoint."""
        idx = list(self.binary_dims)
        with torch.no_grad():
            self.gate_t.copy_(threshold_std[None, :].expand_as(self.gate_t))
            self.gate_a.copy_(torch.where(centers_std[:, idx] > threshold_std[None, :], strength, -strength))

    def forward(self, x):
        out = self.base(x)
        lo, up = out.log_lower.clone(), out.log_upper.clone()
        idx = list(self.binary_dims)
        if idx:
            g = F.logsigmoid(self.gate_a[None] * (x[:, None, idx] - self.gate_t[None]))
            lo[:, :, idx], up[:, :, idx] = g, g
        return MembershipOutput(lo, up)

    def center_and_width(self):
        return self.base.center_and_width()

    def fou_width(self):
        return self.base.fou_width()

    def initialize(self, centers, sigmas):
        self.base.initialize(centers, sigmas)

    def gate_direction(self) -> torch.Tensor:
        """(R, n_binary) True where the rule requires the flag to be ON."""
        return (self.gate_a > 0).detach()
