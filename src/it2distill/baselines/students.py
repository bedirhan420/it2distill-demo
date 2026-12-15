"""Competing students sharing the same distillation data & evaluation harness."""
from __future__ import annotations

import numpy as np
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text


class DecisionTreeStudent:
    """Interpretable baseline: plain CART on teacher data (NOT VIPER: no DAgger resampling, no Q-value weighting).
    Rule count = number of leaves."""

    def __init__(self, discrete: bool, max_leaf_nodes: int, seed: int = 0) -> None:
        cls = DecisionTreeClassifier if discrete else DecisionTreeRegressor
        self.tree = cls(max_leaf_nodes=max_leaf_nodes, random_state=seed)
        self.discrete = discrete

    def fit(self, x: np.ndarray, y: np.ndarray) -> "DecisionTreeStudent":
        self.tree.fit(x, y)
        return self

    def act_batch(self, obs: np.ndarray) -> np.ndarray:
        pred = self.tree.predict(obs)
        # sklearn squeezes single-output regressors to (N,); keep (N, action_dim) like every other policy
        return pred if self.discrete else np.asarray(pred).reshape(len(obs), -1)

    def act(self, obs: np.ndarray):
        a = self.act_batch(obs[None])[0]
        return int(a) if self.discrete else a

    def n_rules(self) -> int:
        return int(self.tree.get_n_leaves())

    def complexity(self) -> dict:
        """Same readability proxies as for fuzzy rules: a leaf = one rule, its depth = #conditions."""
        t = self.tree.tree_
        depths, stack = [], [(0, 0)]
        while stack:
            node, depth = stack.pop()
            if t.children_left[node] == t.children_right[node]:      # leaf
                depths.append(depth)
            else:
                stack += [(t.children_left[node], depth + 1), (t.children_right[node], depth + 1)]
        return {"n_rules": len(depths), "avg_antecedent_len": float(np.mean(depths)),
                "total_conditions": int(np.sum(depths))}

    def as_text(self, names) -> str:
        return export_text(self.tree, feature_names=list(names))


def make_mlp_student(n_inputs: int, out_dim: int, hidden: int, depth: int = 2):
    """Parameter-matched black-box student (upper bound on fidelity; shows cost of interpretability)."""
    import torch.nn as nn
    layers, d = [], n_inputs
    for _ in range(depth):
        layers += [nn.Linear(d, hidden), nn.Tanh()]
        d = hidden
    return nn.Sequential(*layers, nn.Linear(d, out_dim))


class MLPStudent:
    """Black-box reference student (upper bound on fidelity; shows the price of interpretability).
    Same standardisation, same train/val split and same early stopping as the fuzzy students."""

    def __init__(self, n_inputs: int, action, hidden: int = 64, depth: int = 2, seed: int = 0) -> None:
        import torch
        torch.manual_seed(seed)
        self.action = action
        self.discrete = action.kind == "discrete"
        out_dim = action.dim
        self.net = make_mlp_student(n_inputs, out_dim, hidden, depth)
        self.mean = np.zeros(n_inputs, dtype=np.float32)
        self.std = np.ones(n_inputs, dtype=np.float32)

    def n_parameters(self) -> int:
        return sum(p.numel() for p in self.net.parameters())

    def fit(self, train, val, epochs: int = 200, lr: float = 3e-3, batch_size: int = 512,
            patience: int = 20) -> "MLPStudent":
        import copy
        import torch
        import torch.nn.functional as F
        self.mean, self.std = train.obs.mean(0), np.maximum(train.obs.std(0), 1e-6)
        prep = lambda d: (torch.as_tensor((d.obs - self.mean) / self.std, dtype=torch.float32),   # noqa: E731
                          torch.as_tensor(d.actions, dtype=torch.long if self.discrete else torch.float32))
        (xt, yt), (xv, yv) = prep(train), prep(val)
        loss_fn = F.cross_entropy if self.discrete else F.mse_loss
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        best, best_state, bad = float("inf"), copy.deepcopy(self.net.state_dict()), 0
        for _ in range(epochs):
            self.net.train()
            perm = torch.randperm(len(xt))
            for i in range(0, len(xt), batch_size):
                idx = perm[i:i + batch_size]
                opt.zero_grad()
                loss_fn(self.net(xt[idx]), yt[idx]).backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                v = float(loss_fn(self.net(xv), yv))
            if v < best - 1e-6:
                best, best_state, bad = v, copy.deepcopy(self.net.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    break
        self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    def act_batch(self, obs: np.ndarray) -> np.ndarray:
        import torch
        with torch.no_grad():
            out = self.net(torch.as_tensor((obs - self.mean) / self.std, dtype=torch.float32))
        if self.discrete:
            return out.argmax(-1).numpy()
        arr = out.numpy()
        if self.action.low is not None:
            arr = np.clip(arr, np.asarray(self.action.low), np.asarray(self.action.high))
        return arr

    def act(self, obs: np.ndarray):
        a = self.act_batch(obs[None])[0]
        return int(a) if self.discrete else a
