"""
Symbolic Weight Decompiler (Takehi et al. "Reading Weights" side of WSP).

Inspects the raw numerical weight matrices (W_Q, W_K, W_V, W_O, W1, b1, W2, b2, W_out, b_out)
of a `CompiledTransformer` and reconstructs a clean, human-readable symbolic program!
"""

from __future__ import annotations
from typing import List
import numpy as np

from .compiler import CompiledTransformer


def decompile_weights(ct: CompiledTransformer) -> str:
    """
    Reconstruct human-readable symbolic rules directly from the raw weight matrices
    of a `CompiledTransformer`.
    """
    lines: List[str] = []
    slots = ct.idx_to_slot
    lines.append(f"=== Symbolic Decompilation of '{ct.name}' ===")
    lines.append(
        f"Architecture: geometry={ct.geometry}, d_model={ct.d_model}, "
        f"n_heads={ct.n_heads}, d_k={ct.d_k}, d_v={ct.d_v}, d_mlp={ct.d_mlp} "
        f"(total={ct.total_params():,}, block={ct.block_params():,}, nonzero={ct.nonzero_params():,})"
    )

    # 1. Reconstruct Attention Heads from W_V, W_O
    lines.append("\n[1] Attention Heads (reconstructed from W_V & W_O):")
    for h in range(ct.n_heads):
        copies = []
        for j in range(ct.d_v):
            src_idx = np.where(np.abs(ct.W_V[h, :, j]) > 1e-6)[0]
            dst_idx = np.where(np.abs(ct.W_O[h, j, :]) > 1e-6)[0]
            if len(src_idx) > 0 and len(dst_idx) > 0:
                s_name = slots[src_idx[0]]
                d_name = slots[dst_idx[0]]
                copies.append(f"{d_name} <- {s_name}")
        if copies:
            lines.append(f"  Head {h:2d}: " + ", ".join(copies))

    # 2. Reconstruct MLP Snapping Gates directly from W1, b1, W2
    n_pairs = ct.stats["unique_gates_after_cse"]
    lines.append(f"\n[2] MLP Logic Rules ({n_pairs} snapping pairs, reconstructed from W1, b1, W2):")
    i_null = ct.slot_to_idx["__is_null"]

    # Map each target slot -> list of signed gate expressions
    reg_updates = {}
    for p in range(n_pairs):
        n_pos = 2 * p
        w_col = ct.W1[:, n_pos]
        b_val = ct.b1[n_pos]
        # Recall: W1 = 2 * w_i, b1 = -2 * min_sum + 1.5
        min_sum = int(round((1.5 - b_val) / 2.0))
        terms = []
        for si in range(ct.d_model):
            if si == i_null:
                continue
            if abs(w_col[si]) > 1e-6:
                wi = int(round(w_col[si] / 2.0))
                if wi == 1:
                    terms.append(f"+{slots[si]}")
                elif wi == -1:
                    terms.append(f"-{slots[si]}")
                else:
                    terms.append(f"{wi:+d}*{slots[si]}")
        lhs = " ".join(terms).lstrip("+")
        gate_str = f"I[{lhs} >= {min_sum}]"

        # Find all output slots written by this snapping pair via W2
        w2_pos = ct.W2[n_pos, :]
        for ti in np.where(np.abs(w2_pos) > 1e-6)[0]:
            coeff = int(round(w2_pos[ti]))
            reg_updates.setdefault(slots[ti], []).append((coeff, gate_str))

    for reg, items in reg_updates.items():
        rhs_parts = []
        for coeff, gstr in items:
            if coeff == 1:
                rhs_parts.append(f"+ {gstr}")
            elif coeff == -1:
                rhs_parts.append(f"- {gstr}")
            else:
                rhs_parts.append(f"{coeff:+d} * {gstr}")
        rhs = " ".join(rhs_parts).lstrip("+ ")
        lines.append(f"  Δ({reg}) = {rhs}")

    # 3. Reconstruct Readout from W_out, b_out
    lines.append("\n[3] Readout Rules (reconstructed from W_out, b_out):")
    for cid, ch in enumerate(ct.vocab):
        terms = [f"{ct.b_out[cid]:.1f}"] if abs(ct.b_out[cid]) > 1e-6 else []
        for si in np.where(np.abs(ct.W_out[:, cid]) > 1e-6)[0]:
            w = ct.W_out[si, cid]
            terms.append(f"{w:+.1f}*{slots[si]}")
        lines.append(f"  logit[{ch!r}] = " + (" ".join(terms) if terms else "0"))

    return "\n".join(lines)
