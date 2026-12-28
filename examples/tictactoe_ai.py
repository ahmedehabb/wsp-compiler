"""
Unbeatable Tic-Tac-Toe AI compiled deterministically into a standard 2-layer PyTorch ReLU MLP!

Zero training, zero search at inference time — a single forward pass of `nn.Sequential(Linear, ReLU, Linear)`
maps the 18-dim binary board state (x0..x8, o0..o8) -> 9 move logits.
Verified by EXHAUSTIVE minimax game-tree check against ALL possible human play sequences (0 losses!).
"""

import os
import sys
import time
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wsp_compiler import FeedforwardPolicy

LINES = [
    (0, 1, 2), (3, 4, 5), (6, 7, 8),  # rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),  # cols
    (0, 4, 8), (2, 4, 6),             # diagonals
]


def build_unbeatable_tictactoe_mlp():
    """Compiles an unbeatable O-player (AI) against any X-player (human) into a standard ReLU MLP."""
    pol = FeedforwardPolicy(name="unbeatable_tictactoe", actions=[f"m{i}" for i in range(9)], sharpness=50.0)
    x = [pol.input(f"x{i}") for i in range(9)]
    o = [pol.input(f"o{i}") for i in range(9)]

    # Base positional preference: center (4) > corners (0,2,6,8) > edges (1,3,5,7)
    pol.default_action("m4", bias=6.0)
    for c in (0, 2, 6, 8):
        pol.default_action(f"m{c}", bias=3.0)
    for e in (1, 3, 5, 7):
        pol.default_action(f"m{e}", bias=1.0)

    # 1. Hard mask occupied squares (-1000)
    for i in range(9):
        pol.add_rule((x[i] + o[i]) >= 0.5, action=f"m{i}", score=-1000.0)

    # 2. Immediate Win (+100) and Immediate Block (+40)
    for a, b, c in LINES:
        for target, p, q in ((a, b, c), (b, a, c), (c, a, b)):
            pol.add_rule((o[p] + o[q]) >= 1.5, action=f"m{target}", score=100.0)
            pol.add_rule((x[p] + x[q]) >= 1.5, action=f"m{target}", score=40.0)

    # 3. Anti-fork defenses (makes O 100% unbeatable against optimal X!):
    # 3a. Opposite corners fork (X at 0&8 or 2&6 while O holds center 4) -> play an edge!
    for c1, c2 in ((0, 8), (2, 6)):
        pol.add_rule((x[c1] + x[c2] + o[4]) >= 2.5, action="m1", score=12.0)
        pol.add_rule((x[c1] + x[c2] + o[4]) >= 2.5, action="m3", score=12.0)

    # 3b. Corner + opposite edge fork (e.g. X at 0 & 5 -> play corner 2 or 8; X at 1 & 3 -> play corner 0)
    fork_defenses = [
        ((1, 3), 0), ((1, 5), 2), ((3, 7), 6), ((5, 7), 8),
        ((0, 5), 2), ((0, 7), 6), ((2, 3), 0), ((2, 7), 8),
        ((6, 1), 0), ((6, 5), 8), ((8, 1), 2), ((8, 3), 6),
    ]
    for (p, q), target in fork_defenses:
        pol.add_rule((x[p] + x[q]) >= 1.5, action=f"m{target}", score=10.0)

    return pol, pol.compile(dtype=torch.float32)


def check_winner(board):
    for a, b, c in LINES:
        if board[a] != 0 and board[a] == board[b] == board[c]:
            return board[a]
    if all(v != 0 for v in board):
        return 0  # draw
    return None  # ongoing


def encode_board(board):
    feat = [1.0 if v == 1 else 0.0 for v in board] + [1.0 if v == 2 else 0.0 for v in board]
    return torch.tensor([feat], dtype=torch.float32)


def exhaustive_verify_unbeatable(mlp):
    """Exhaustively test EVERY possible sequence of human (X=1) moves against compiled MLP (O=2)!"""
    stats = {"ai_wins": 0, "draws": 0, "ai_losses": 0}

    def dfs_human_turn(board):
        w = check_winner(board)
        if w is not None:
            if w == 2: stats["ai_wins"] += 1
            elif w == 0: stats["draws"] += 1
            else: stats["ai_losses"] += 1
            return
        for i in range(9):
            if board[i] == 0:
                b2 = list(board)
                b2[i] = 1  # Human plays X
                w2 = check_winner(b2)
                if w2 is not None:
                    if w2 == 2: stats["ai_wins"] += 1
                    elif w2 == 0: stats["draws"] += 1
                    else: stats["ai_losses"] += 1
                    continue
                # AI plays O via 1 forward pass of our compiled MLP!
                with torch.no_grad():
                    mv = int(mlp(encode_board(b2)).argmax(dim=-1).item())
                assert b2[mv] == 0, f"Illegal move {mv} on {b2}!"
                b2[mv] = 2
                dfs_human_turn(b2)

    dfs_human_turn([0] * 9)
    return stats


def main():
    t0 = time.time()
    pol, mlp = build_unbeatable_tictactoe_mlp()
    ms = (time.time() - t0) * 1000.0
    n_params = sum(p.numel() for p in mlp.parameters())
    print("=" * 72)
    print(f"Compiled '{pol.name}' in {ms:.2f} ms -> standard nn.Sequential(Linear(18, {mlp[0].out_features}), ReLU, Linear({mlp[0].out_features}, 9))")
    print(f"  Total params: {n_params:,}")
    print("=" * 72)

    stats = exhaustive_verify_unbeatable(mlp)
    total_games = stats["ai_wins"] + stats["draws"] + stats["ai_losses"]
    print(f"  Exhaustive Minimax Proof over ALL {total_games:,} possible human games:")
    print(f"    AI Wins: {stats['ai_wins']:,} | Draws: {stats['draws']:,} | AI Losses: {stats['ai_losses']} (UNBEATABLE!)")
    assert stats["ai_losses"] == 0, f"AI lost {stats['ai_losses']} games!"


if __name__ == "__main__":
    main()
