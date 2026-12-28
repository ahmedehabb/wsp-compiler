"""
Level 5: Neuro-Symbolic Hybrid Weight-Space Programming!

Combines the best of BOTH worlds inside one unified PyTorch `nn.Module`:
  1. LEARNED Perception Front-End (Gradient Descent / AdamW):
     Reads noisy 32-D continuous visual observations of each maze cell (NO symbolic
     tokens given!) and learns to classify (wall, open, Start, Goal) in ~2 seconds.
  2. COMPILED Algorithmic Reasoning Back-End (wsp_compiler, 11,367 params):
     Our deterministically compiled exact BFS Looped Transformer runs on the perceived
     grid and computes the exact shortest path with zero drift!

Evaluated on 100 unseen noisy 30x30 Maze-Hard official `test.csv` mazes!
"""

import os
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import compile_program, LoopedTransformerRuntime
from examples.maze_bfs import build_maze_bfs_program, load_maze_hard_csv


class NoisyVisualMazeEncoder:
    """Simulates a noisy 32-D continuous visual sensor over maze cells (no symbolic tokens!)."""

    def __init__(self, d_obs: int = 32, noise_std: float = 0.25, seed: int = 42):
        g = torch.Generator().manual_seed(seed)
        # 4 random unit-norm visual prototypes for {#, ' ', S, G}
        protos = torch.randn(4, d_obs, generator=g)
        self.protos = F.normalize(protos, dim=-1) * 2.5
        self.noise_std = noise_std

    def observe(self, grid_ids: torch.Tensor, seed: int = 0) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed)
        clean = self.protos[grid_ids]  # (B, H, W, d_obs)
        noise = torch.randn(clean.shape, generator=g) * self.noise_std
        return clean + noise


class NeuroSymbolicMazeSolver(nn.Module):
    """
    Unified Neuro-Symbolic PyTorch Module:
      - `perception`: GD-trained MLP mapping 32-D noisy continuous observations -> 4 cell types
      - `reasoner`:   Deterministically compiled 11,367-param BFS Looped Transformer (frozen!)
    """

    def __init__(self, d_obs: int = 32):
        super().__init__()
        self.perception = nn.Sequential(
            nn.Linear(d_obs, 64),
            nn.ReLU(),
            nn.Linear(64, 4),
        )
        compiled = compile_program(build_maze_bfs_program())
        self.reasoner = LoopedTransformerRuntime(compiled, dtype=torch.float32)
        for p in self.reasoner.parameters():
            p.requires_grad_(False)

    def perceive(self, x_obs: torch.Tensor) -> torch.Tensor:
        return self.perception(x_obs)  # (B, H, W, 4)

    @torch.no_grad()
    def solve(self, x_obs: torch.Tensor, num_loops: int = 350) -> torch.Tensor:
        cell_ids = self.perceive(x_obs).argmax(dim=-1)  # (B, H, W)
        return self.reasoner(cell_ids, num_loops=num_loops, early_stop_tol=1e-5).argmax(dim=-1)


def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    sensor = NoisyVisualMazeEncoder(d_obs=32, noise_std=0.25, seed=42)

    X_train, _ = load_maze_hard_csv("/Users/ahmedehab/Desktop/SideProjects/LoopedWSP/data/maze-hard/train.csv")
    X_test, Y_test = load_maze_hard_csv("/Users/ahmedehab/Desktop/SideProjects/LoopedWSP/data/maze-hard/test.csv")

    model = NeuroSymbolicMazeSolver(d_obs=32).to(device)
    n_learned = sum(p.numel() for p in model.perception.parameters())
    n_compiled = model.reasoner.compiled.total_params()
    print("=" * 72)
    print("Level 5: Neuro-Symbolic Hybrid WSP (GD Perception + Compiled BFS Core)")
    print(f"  Learned perception MLP:   {n_learned:,} params (trained by AdamW on 50 noisy mazes)")
    print(f"  Compiled BFS Transformer: {n_compiled:,} params (synthesized in < 1 ms, frozen)")
    print("=" * 72)

    # Train ONLY the perception front-end on 50 noisy training mazes (2 seconds!)
    t0 = time.time()
    opt = torch.optim.AdamW(model.perception.parameters(), lr=3e-3, weight_decay=1e-4)
    X_tr_sub = X_train[:50].to(device)
    for step in range(1, 201):
        obs = sensor.observe(X_train[:50], seed=step).to(device)
        logits = model.perceive(obs)
        loss = F.cross_entropy(logits.reshape(-1, 4), X_tr_sub.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    train_s = time.time() - t0
    print(f"  Trained perception front-end in {train_s:.2f}s (final CE = {loss.item():.5f})")

    # Evaluate end-to-end on 100 UNSEEN noisy continuous 30x30 Maze-Hard test mazes!
    t1 = time.time()
    N_eval = 100
    obs_test = sensor.observe(X_test[:N_eval], seed=9999).to(device)
    Y_eval = Y_test[:N_eval].to(device)

    perc_acc = (model.perceive(obs_test).argmax(dim=-1) == X_test[:N_eval].to(device)).float().mean().item() * 100.0
    exact = 0
    cell_ok = 0
    for i in range(0, N_eval, 25):
        preds = model.solve(obs_test[i : i + 25], num_loops=350)
        yb = Y_eval[i : i + 25]
        exact += int((preds == yb).all(dim=-1).sum().item())
        cell_ok += int((preds == yb).sum().item())

    print(f"  Unseen Noisy 30x30 Maze-Hard Test ({N_eval} mazes, {time.time()-t1:.1f}s):")
    print(f"    Perception accuracy on noisy 32-D pixels: {perc_acc:.4f}%")
    print(f"    End-to-End Exact Shortest-Path Solved:    {exact}/{N_eval} ({100.0*exact/N_eval:.1f}%)")
    print(f"    End-to-End Cell Accuracy:                 {100.0*cell_ok/(N_eval*900):.4f}%")


if __name__ == "__main__":
    main()
