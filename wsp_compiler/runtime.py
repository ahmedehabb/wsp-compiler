"""
Standard Looped Transformer Runtime + Automated Formal/Empirical Verifier.

Executes a 1-layer or multi-layer `CompiledTransformer` using 100% standard
transformer operations (Q/K/V/O softmax + ReLU MLP + residual connections).
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .compiler import CompiledLayer, CompiledTransformer


@dataclass
class VerificationReport:
    n_examples: int
    loops_checked: Tuple[int, int, int]
    fixed_point_reached_all: bool
    max_final_delta: float
    min_snap_margin: float
    invariant_R_2R_4R: bool
    first_fixed_loop_median: float
    total_params: int
    block_params: int
    nonzero_params: int

    def summary(self) -> str:
        return (
            f"VerificationReport(n={self.n_examples}, loops={self.loops_checked})\n"
            f"  Fixed-point reached (all): {self.fixed_point_reached_all} "
            f"(max |dh| at R = {self.max_final_delta:.2e}, median converge loop = {self.first_fixed_loop_median:.1f})\n"
            f"  R / 2R / 4R invariance:    {self.invariant_R_2R_4R}\n"
            f"  Min snapping margin:       {self.min_snap_margin:.4f} (safe >= 0.50)\n"
            f"  Params: total={self.total_params:,} | block={self.block_params:,} | nonzero={self.nonzero_params:,}"
        )


class _TransformerLayerRuntime(nn.Module):
    """One standard (Multi-Head Attention + 1-Layer ReLU MLP) layer."""

    def __init__(self, cl: CompiledLayer, d_model: int, dtype: torch.dtype):
        super().__init__()
        self.d_model = d_model
        self.n_heads = cl.n_heads
        self.d_k = cl.d_k
        self.d_v = cl.d_v
        self.d_mlp = cl.d_mlp
        self.unique_gates = cl.unique_gates_after_cse
        self.inv_sqrt_dk = 1.0 / math.sqrt(self.d_k)

        self.register_buffer("W_Q", torch.tensor(cl.W_Q, dtype=dtype))
        self.register_buffer("W_K", torch.tensor(cl.W_K, dtype=dtype))
        self.register_buffer("W_V", torch.tensor(cl.W_V, dtype=dtype))
        self.register_buffer("W_O", torch.tensor(cl.W_O, dtype=dtype))
        self.register_buffer("W1", torch.tensor(cl.W1, dtype=dtype))
        self.register_buffer("b1", torch.tensor(cl.b1, dtype=dtype))
        self.register_buffer("W2", torch.tensor(cl.W2, dtype=dtype))
        self.register_buffer("b2", torch.tensor(cl.b2, dtype=dtype))

    def forward(self, h: torch.Tensor, return_preact: bool = False):
        B, T, D = h.shape
        H = self.n_heads
        Q = (h @ self.W_Q.permute(1, 0, 2).reshape(D, H * self.d_k)).view(B, T, H, self.d_k).transpose(1, 2)
        K = (h @ self.W_K.permute(1, 0, 2).reshape(D, H * self.d_k)).view(B, T, H, self.d_k).transpose(1, 2)
        V = (h @ self.W_V.permute(1, 0, 2).reshape(D, H * self.d_v)).view(B, T, H, self.d_v).transpose(1, 2)
        scores = (Q @ K.transpose(-2, -1)) * self.inv_sqrt_dk
        attn = F.softmax(scores, dim=-1)
        out = (attn @ V).transpose(1, 2).reshape(B, T, H * self.d_v)
        h_mid = h + out @ self.W_O.reshape(H * self.d_v, D)

        pre = h_mid @ self.W1 + self.b1
        h_next = h_mid + F.relu(pre) @ self.W2 + self.b2
        if return_preact:
            return h_next, pre
        return h_next


class LoopedTransformerRuntime(nn.Module):
    """
    100% standard PyTorch Looped Transformer executing a 1- or multi-layer `CompiledTransformer`.
    """

    def __init__(self, compiled: CompiledTransformer, dtype: torch.dtype = torch.float64):
        super().__init__()
        self.compiled = compiled
        self.dtype = dtype
        self.d_model = compiled.d_model

        self.register_buffer("emb_char", torch.tensor(compiled.emb_char, dtype=dtype))
        self.register_buffer("null_token", torch.tensor(compiled.null_token, dtype=dtype))
        if compiled.geometry == "2d":
            self.register_buffer("emb_row", torch.tensor(compiled.emb_row, dtype=dtype))
            self.register_buffer("emb_col", torch.tensor(compiled.emb_col, dtype=dtype))
            self.emb_pos = None
        else:
            self.register_buffer("emb_pos", torch.tensor(compiled.emb_pos, dtype=dtype))
            self.emb_row = None
            self.emb_col = None

        self.layers = nn.ModuleList(
            [_TransformerLayerRuntime(cl, compiled.d_model, dtype) for cl in compiled.layers]
        )
        self.register_buffer("W_out", torch.tensor(compiled.W_out, dtype=dtype))
        self.register_buffer("b_out", torch.tensor(compiled.b_out, dtype=dtype))

    def embed_2d(self, grid_ids: torch.Tensor) -> torch.Tensor:
        if grid_ids.ndim != 3:
            raise ValueError(
                f"2D compiled programs expect input shape (batch, height, width), got {tuple(grid_ids.shape)}"
            )
        B, H, W = grid_ids.shape
        if H > self.compiled.max_grid_size or W > self.compiled.max_grid_size:
            raise ValueError(
                f"grid shape {(H, W)} exceeds the compiled "
                f"{self.compiled.max_grid_size}x{self.compiled.max_grid_size} capacity"
            )
        self._validate_token_ids(grid_ids)
        device = grid_ids.device
        flat = grid_ids.reshape(B, H * W)
        rows = torch.arange(H, device=device).repeat_interleave(W)
        cols = torch.arange(W, device=device).repeat(H)
        tok = self.emb_char[flat] + self.emb_row[rows].unsqueeze(0) + self.emb_col[cols].unsqueeze(0)
        null = self.null_token.view(1, 1, self.d_model).expand(B, 1, self.d_model)
        return torch.cat([null, tok], dim=1)

    def embed_1d(self, seq_ids: torch.Tensor) -> torch.Tensor:
        if seq_ids.ndim != 2:
            raise ValueError(
                f"1D compiled programs expect input shape (batch, length), got {tuple(seq_ids.shape)}"
            )
        B, L = seq_ids.shape
        if L > self.compiled.max_grid_size:
            raise ValueError(
                f"sequence length {L} exceeds the compiled max_grid_size="
                f"{self.compiled.max_grid_size}"
            )
        self._validate_token_ids(seq_ids)
        pos = torch.arange(L, device=seq_ids.device)
        tok = self.emb_char[seq_ids] + self.emb_pos[pos].unsqueeze(0)
        null = self.null_token.view(1, 1, self.d_model).expand(B, 1, self.d_model)
        return torch.cat([null, tok], dim=1)

    def _validate_token_ids(self, token_ids: torch.Tensor) -> None:
        if token_ids.dtype not in (
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            raise ValueError(f"input token IDs must be integers, got {token_ids.dtype}")
        if token_ids.numel() and (
            bool((token_ids < 0).any().item())
            or bool((token_ids >= len(self.compiled.vocab)).any().item())
        ):
            raise ValueError(
                f"input token IDs must be in range 0..{len(self.compiled.vocab) - 1}"
            )

    def step(self, h: torch.Tensor, return_preact: bool = False):
        preacts: List[torch.Tensor] = []
        for layer in self.layers:
            if return_preact:
                h, pre = layer(h, return_preact=True)
                preacts.append(pre)
            else:
                h = layer(h, return_preact=False)
        if return_preact:
            return h, preacts
        return h

    def readout(self, h: torch.Tensor) -> torch.Tensor:
        return h[:, 1:, :] @ self.W_out + self.b_out

    @torch.no_grad()
    def forward(
        self,
        inputs: torch.Tensor,
        num_loops: int,
        early_stop_tol: Optional[float] = None,
    ) -> torch.Tensor:
        h = self.embed_2d(inputs) if self.compiled.geometry == "2d" else self.embed_1d(inputs)
        for _ in range(num_loops):
            h_next = self.step(h)
            if early_stop_tol is not None:
                if (h_next - h).abs().max().item() <= early_stop_tol:
                    h = h_next
                    break
            h = h_next
        return self.readout(h)

    @torch.no_grad()
    def verify(
        self,
        inputs: torch.Tensor,
        R: int,
        check_4R: bool = True,
    ) -> VerificationReport:
        h = self.embed_2d(inputs) if self.compiled.geometry == "2d" else self.embed_1d(inputs)
        B = h.shape[0]
        first_fixed = torch.full((B,), -1, dtype=torch.long, device=h.device)
        min_margin = float("inf")

        max_loops = 4 * R if check_4R else 2 * R
        pred_R = pred_2R = pred_4R = None
        max_delta_at_R = 0.0

        for t in range(1, max_loops + 1):
            h_next, preacts = self.step(h, return_preact=True)
            diff = (h_next - h).abs().amax(dim=(1, 2))

            if t <= R:
                for layer, pre in zip(self.layers, preacts):
                    n_snap_pairs = layer.unique_gates
                    if n_snap_pairs > 0:
                        z_real = pre[:, 1:, 0 : 2 * n_snap_pairs : 2]
                        m = torch.where(z_real <= 0.5, -z_real, z_real - 1.0).min().item()
                        if m < min_margin:
                            min_margin = m

            just_fixed = (first_fixed < 0) & (diff <= 1e-9)
            first_fixed[just_fixed] = t

            if t == R:
                max_delta_at_R = diff.max().item()
                pred_R = self.readout(h_next).argmax(dim=-1)
            elif t == 2 * R:
                pred_2R = self.readout(h_next).argmax(dim=-1)
            elif t == 4 * R:
                pred_4R = self.readout(h_next).argmax(dim=-1)

            h = h_next
            if t >= R and (diff <= 1e-12).all():
                if pred_2R is None:
                    pred_2R = self.readout(h).argmax(dim=-1)
                if check_4R and pred_4R is None:
                    pred_4R = self.readout(h).argmax(dim=-1)
                break

        inv = bool((pred_R == pred_2R).all().item())
        if check_4R and pred_4R is not None:
            inv = inv and bool((pred_R == pred_4R).all().item())

        converged_all = bool((first_fixed > 0).all().item() and max_delta_at_R <= 1e-9)
        med = float(first_fixed[first_fixed > 0].float().median().item()) if (first_fixed > 0).any() else -1.0

        return VerificationReport(
            n_examples=B,
            loops_checked=(R, 2 * R, 4 * R if check_4R else 2 * R),
            fixed_point_reached_all=converged_all,
            max_final_delta=max_delta_at_R,
            min_snap_margin=min_margin if min_margin < float("inf") else 0.0,
            invariant_R_2R_4R=inv,
            first_fixed_loop_median=med,
            total_params=self.compiled.total_params(),
            block_params=self.compiled.block_params(),
            nonzero_params=self.compiled.nonzero_params(),
        )
