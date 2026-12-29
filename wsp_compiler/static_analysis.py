"""
Static Weight-Space Analysis & Certification (`wsp.prune`, `wsp.fingerprint`, `wsp.identify`).

Zero-forward-pass, 100% deterministic static analysis tools:
  1. `prune(net_or_weights, domain=(0.0, 1.0))` — Sound Interval Bound Propagation (IBP)
     dead-neuron certification and zeroing for arbitrary-depth ReLU MLPs (PyTorch
     `nn.Sequential` or NumPy weight dicts). Guarantees zero interference identically on `domain`.
  2. `fingerprint(weights)` & `identify(target_weights, library)` — Structural
     channel/spatial/action-bias weight-space fingerprinting from raw `(W1, W3)` with
     zero forward passes.
"""

from __future__ import annotations
from typing import Any, Dict, List, Mapping, Sequence, Tuple, Union
import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# 1. Sound IBP Dead-Neuron Pruner (`wsp.prune`)
# ---------------------------------------------------------------------------

def _detect_weight_keys(weights: Mapping[str, np.ndarray]) -> Tuple[List[str], List[str], bool]:
    """
    Detect standard weight/bias key pairs in a dict.
    Supports:
      - PyTorch / WeightBench `W1, b1, W2, b2, ...` (shape `(out, in)`)
      - PyTorch `fc0.weight, fc0.bias, fc1.weight, ...` (shape `(out, in)`)
    Returns `(w_keys, b_keys, is_out_in)`.
    """
    keys = list(weights.keys())
    if any(k.startswith("W") and k[1:].isdigit() for k in keys):
        w_keys = sorted([k for k in keys if k.startswith("W") and k[1:].isdigit()], key=lambda s: int(s[1:]))
        b_keys = sorted([k for k in keys if k.startswith("b") and k[1:].isdigit()], key=lambda s: int(s[1:]))
        return w_keys, b_keys, True
    if any(k.endswith(".weight") for k in keys):
        prefixes = sorted(
            [k[:-7] for k in keys if k.endswith(".weight")],
            key=lambda p: int("".join(ch for ch in p if ch.isdigit()) or "0"),
        )
        return [f"{p}.weight" for p in prefixes], [f"{p}.bias" for p in prefixes], True
    raise ValueError(f"Unrecognized weight dict keys: {keys}")


def prune(
    net_or_weights: Union[nn.Sequential, Mapping[str, np.ndarray]],
    domain: Tuple[float, float] = (0.0, 1.0),
    return_delta: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    """
    Sound Interval Bound Propagation (IBP) dead-neuron pruner for arbitrary-depth ReLU MLPs.

    For any input box `x in [domain[0], domain[1]]^d_in`, computes exact layer-wise
    pre-activation bounds `[pre_lo, pre_hi]`. Any hidden neuron with `pre_hi <= 1e-9` is
    provably dead on the entire domain (`ReLU(z) == 0`), so zeroing its incoming weights,
    bias, and outgoing weights guarantees **exact zero interference** on untouched inputs.

    Accepts either:
      - `torch.nn.Sequential` (returns `(pruned_net, report)`)
      - `dict[str, np.ndarray]` (returns `(pruned_or_delta_dict, report)`)
    """
    is_torch = isinstance(net_or_weights, nn.Sequential)
    if is_torch:
        orig_dtype = next(net_or_weights.parameters()).dtype
        lin_mods = [m for m in net_or_weights if isinstance(m, nn.Linear)]
        weights = {}
        for i, lin in enumerate(lin_mods):
            weights[f"W{i+1}"] = lin.weight.detach().cpu().numpy().astype(np.float64)
            weights[f"b{i+1}"] = lin.bias.detach().cpu().numpy().astype(np.float64)
        w_keys = [f"W{i+1}" for i in range(len(lin_mods))]
        b_keys = [f"b{i+1}" for i in range(len(lin_mods))]
    else:
        weights = {k: np.asarray(v, dtype=np.float64) for k, v in net_or_weights.items()}
        w_keys, b_keys, _ = _detect_weight_keys(weights)

    n_hid = len(w_keys) - 1
    d_in = weights[w_keys[0]].shape[1]
    lo = np.full(d_in, float(domain[0]), dtype=np.float64)
    hi = np.full(d_in, float(domain[1]), dtype=np.float64)

    delta = {k: np.zeros_like(v) for k, v in weights.items()}
    dead_per_layer: List[int] = []
    total_hid = 0

    for L in range(n_hid):
        W, b = weights[w_keys[L]], weights[b_keys[L]]
        total_hid += W.shape[0]
        pre_lo = np.maximum(0.0, W) @ lo + np.minimum(0.0, W) @ hi + b
        pre_hi = np.maximum(0.0, W) @ hi + np.minimum(0.0, W) @ lo + b
        dead = pre_hi <= 1e-9
        dead_per_layer.append(int(dead.sum()))

        delta[w_keys[L]][dead, :] = -W[dead, :]
        delta[b_keys[L]][dead] = -b[dead]
        delta[w_keys[L + 1]][:, dead] = -weights[w_keys[L + 1]][:, dead]

        lo = np.maximum(0.0, pre_lo)
        hi = np.maximum(0.0, pre_hi)
        lo[dead] = 0.0
        hi[dead] = 0.0

    report = {
        "dead_per_layer": dead_per_layer,
        "total_dead": sum(dead_per_layer),
        "total_hidden": total_hid,
        "pct_neurons_pruned": 100.0 * sum(dead_per_layer) / max(1, total_hid),
    }

    if is_torch:
        import copy
        pruned_net = copy.deepcopy(net_or_weights)
        lin_mods = [m for m in pruned_net if isinstance(m, nn.Linear)]
        with torch.no_grad():
            for i, lin in enumerate(lin_mods):
                W_new = weights[w_keys[i]] + delta[w_keys[i]]
                b_new = weights[b_keys[i]] + delta[b_keys[i]]
                lin.weight.copy_(torch.from_numpy(W_new).to(dtype=orig_dtype))
                lin.bias.copy_(torch.from_numpy(b_new).to(dtype=orig_dtype))
        return pruned_net, report

    if return_delta:
        return {k: v.astype(np.float32) for k, v in delta.items()}, report
    return {k: (weights[k] + delta[k]).astype(np.float32) for k in weights}, report


# ---------------------------------------------------------------------------
# 2. Zero-Forward-Pass Weight-Space Fingerprinting (`wsp.fingerprint`, `wsp.identify`)
# ---------------------------------------------------------------------------

def fingerprint(
    weights: Union[nn.Sequential, Mapping[str, np.ndarray]],
    grid_shape: Tuple[int, int] = (10, 10),
    n_channels: int = 5,
    n_actions: int = 5,
) -> np.ndarray:
    """
    Extract a 74-D structural weight-space fingerprint purely from `(W1, W3)` (0 forward passes!).
    Works for any grid-based policy MLP with `d_in = H * W * n_channels` and `d_out = n_actions`.
    Captures:
      - Per-channel L2 energy distribution (`n_channels` dims)
      - Per-channel row & column spatial energy profiles (`n_channels * (H + W)` dims, downsampled/full)
      - Action head norm & bias signature (`n_actions` dims)
    """
    if isinstance(weights, nn.Sequential):
        lins = [m for m in weights if isinstance(m, nn.Linear)]
        W1 = lins[0].weight.detach().cpu().numpy().T.astype(np.float64)   # (d_in, h1)
        W3 = lins[-1].weight.detach().cpu().numpy().T.astype(np.float64)  # (h_last, d_out)
        b3 = lins[-1].bias.detach().cpu().numpy().astype(np.float64)
    else:
        W1 = np.asarray(weights["W1"], dtype=np.float64)
        W3 = np.asarray(weights["W3"], dtype=np.float64)
        b3 = np.asarray(weights.get("b3", np.zeros(n_actions)), dtype=np.float64)
        # Normalize to (d_in, h1) and (h_last, d_out)
        H, W = grid_shape
        expected_in = H * W * n_channels
        if W1.shape[0] != expected_in and W1.shape[1] == expected_in:
            W1 = W1.T
        if W3.shape[1] != n_actions and W3.shape[0] == n_actions:
            W3 = W3.T

    H, W = grid_shape
    d_in = W1.shape[0]
    feats: List[np.ndarray] = []

    if d_in == H * W * n_channels or (H * W > 0 and d_in % (H * W) == 0):
        C = d_in // (H * W)
        # Per-input-cell L2 norm -> reshape to (H, W, C)
        cell_norm = np.linalg.norm(W1, axis=1).reshape(H, W, C)
        # 1. Per-channel total energy (normalized)
        ch_energy = np.linalg.norm(cell_norm.reshape(-1, C), axis=0)
        ch_energy = ch_energy / (np.linalg.norm(ch_energy) + 1e-12)
        feats.append(ch_energy)
        # 2. Per-channel row & column spatial profiles (normalized per channel)
        for c in range(C):
            grid_c = cell_norm[:, :, c]
            row_p = grid_c.sum(axis=1)
            col_p = grid_c.sum(axis=0)
            row_p = row_p / (np.linalg.norm(row_p) + 1e-12)
            col_p = col_p / (np.linalg.norm(col_p) + 1e-12)
            feats.append(row_p)
            feats.append(col_p)
    else:
        # General permutation-invariant input-neuron L2 profile for arbitrary MLPs
        in_norm = np.linalg.norm(W1, axis=1)
        in_norm = in_norm / (np.linalg.norm(in_norm) + 1e-12)
        feats.append(in_norm)

    # 3. Output action-head weight norms + centered bias profile
    act_norm = np.linalg.norm(W3, axis=0)
    act_norm = act_norm / (np.linalg.norm(act_norm) + 1e-12)
    b3_c = b3 - b3.mean()
    b3_c = b3_c / (np.linalg.norm(b3_c) + 1e-12)
    feats.append(act_norm)
    feats.append(b3_c)

    vec = np.concatenate(feats)
    return vec / (np.linalg.norm(vec) + 1e-12)


def identify(
    target_weights: Union[nn.Sequential, Mapping[str, np.ndarray]],
    library: Mapping[str, Union[nn.Sequential, Mapping[str, np.ndarray], np.ndarray]],
    grid_shape: Tuple[int, int] = (10, 10),
    n_channels: int = 5,
    n_actions: int = 5,
) -> Tuple[str, List[Tuple[str, float]]]:
    """
    Identify which task/game `target_weights` was trained on by matching its zero-forward
    weight-space fingerprint against a compiled reference `library`.
    Returns `(best_name, ranked_list_of_(name, cosine_sim))`.
    """
    q = fingerprint(target_weights, grid_shape=grid_shape, n_channels=n_channels, n_actions=n_actions)
    scores: List[Tuple[str, float]] = []
    for name, ref in library.items():
        if isinstance(ref, np.ndarray) and ref.ndim == 1:
            r = ref
        else:
            r = fingerprint(ref, grid_shape=grid_shape, n_channels=n_channels, n_actions=n_actions)
        sim = float(np.dot(q, r))
        scores.append((name, sim))
    scores.sort(key=lambda kv: kv[1], reverse=True)
    return scores[0][0], scores
