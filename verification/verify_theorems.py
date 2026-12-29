"""Numerical verification of Appendix A theorems & propositions.

Run directly:
    python3 verification/verify_theorems.py

Stress-tests the exact inequalities, snap margins, 1-bit detour A* arrival
times, monotone unary gradients, polarization spline bounds, and SwiGLU LoRA
overwrites from Appendix A on randomized inputs. Complements (does not replace)
the formal proofs in the paper.
"""

from collections import deque
import math
import numpy as np
import torch
import torch.nn.functional as F


def verify_theorem_a1():
    """Theorem A.1: exact additive split, perturbation bound, and tanh pass-through."""
    rng = np.random.default_rng(42)
    for _ in range(50):
        d_in, H1, H2, d_out = 4, 8, 8, 3
        K1, K2 = 2, 2
        W1 = rng.normal(0, 0.5, (H1, d_in))
        b1 = rng.normal(0, 0.2, H1)
        W2 = rng.normal(0, 0.5, (H2, H1))
        b2 = rng.normal(0, 0.2, H2)
        W3 = rng.normal(0, 0.5, (d_out, H2))
        b3 = rng.normal(0, 0.2, d_out)

        S1 = np.argsort(np.sum(np.abs(W2), axis=0))[:K1]
        S2 = np.argsort(np.sum(np.abs(W3), axis=0))[:K2]
        S1c = np.setdiff1d(np.arange(H1), S1)
        S2c = np.setdiff1d(np.arange(H2), S2)

        Wp1 = rng.normal(0, 0.5, (K1, d_in))
        bp1 = rng.normal(0, 0.2, K1)
        Wp_out = rng.normal(0, 0.5, (d_out, K2))
        bp_out = rng.normal(0, 0.2, d_out)

        Ws1, bs1 = W1.copy(), b1.copy()
        Ws2, bs2 = W2.copy(), b2.copy()
        Ws3, bs3 = W3.copy(), b3.copy()
        Ws1[S1], bs1[S1] = Wp1, bp1
        Ws2[np.ix_(S2, S1c)] = 0.0
        Ws2[np.ix_(S2c, S1)] = 0.0
        Ws2[np.ix_(S2, S1)] = np.eye(K1)
        bs2[S2] = 0.0
        Ws3[:, S2] = Wp_out
        bs3 = b3 + bp_out

        x = rng.normal(0, 1.0, d_in)
        h1 = np.maximum(0.0, W1 @ x + b1)
        h2 = np.maximum(0.0, W2 @ h1 + b2)
        f_base = W3 @ h2 + b3
        f_patch = Wp_out @ np.maximum(0.0, Wp1 @ x + bp1) + bp_out

        hs1 = np.maximum(0.0, Ws1 @ x + bs1)
        hs2 = np.maximum(0.0, Ws2 @ hs1 + bs2)
        f_spliced = Ws3 @ hs2 + bs3
        err = np.max(np.abs((f_spliced - f_patch) - f_base))

        op_W3 = np.max(np.sum(np.abs(W3), axis=1))
        bound = (
            op_W3 * sum(np.max(np.abs(W2[:, i])) * abs(h1[i]) for i in S1)
            + sum(np.max(np.abs(W3[:, i])) * abs(h2[i]) for i in S2)
        )
        assert err <= bound + 1e-12

    for s in (2.0, 3.0, 5.0):
        a = 1.0
        for _ in range(20):
            a = math.tanh(s * a)
            assert 0.0 <= 1.0 - a <= 2.0 * math.exp(-s) + 1e-15


def verify_theorem_a2():
    """Theorem A.2: 2-ReLU snap margin 0.500 absorbs bounded softmax leakage."""
    rng = np.random.default_rng(7)
    for _ in range(50):
        N = int(rng.integers(5, 100))
        ds = float(rng.uniform(0.5, 2.0))
        W_max = float(rng.uniform(2.0, 20.0))
        beta = math.log(W_max * N / 0.25) / ds

        logits = np.full(N, -beta * ds)
        logits[0] = 0.0
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        leak = float(probs[1:].sum())
        assert leak <= N * math.exp(-beta * ds) + 1e-15

        for is_true in (True, False):
            z0 = 1.5 if is_true else -0.5
            z_pert = z0 + float(rng.uniform(-W_max * leak, W_max * leak))
            phi = max(0.0, z_pert) - max(0.0, z_pert - 1.0)
            assert phi == (1.0 if is_true else 0.0)


def verify_theorem_a3():
    """Theorem A.3: 1-bit detour delay yields exact shortest-path arrival times."""
    rng = np.random.default_rng(123)
    for _ in range(20):
        H, W = 10, 10
        walls = rng.random((H, W)) < 0.25
        S, T = (0, 0), (H - 1, W - 1)
        walls[S] = False
        walls[T] = False

        dist = {S: 0}
        q = deque([S])
        while q:
            r, c = q.popleft()
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W and not walls[nr, nc] and (nr, nc) not in dist:
                    dist[(nr, nc)] = dist[(r, c)] + 1
                    q.append((nr, nc))
        if T not in dist:
            continue

        h = lambda u: abs(u[0] - T[0]) + abs(u[1] - T[1])
        arr = {S: 0}
        frontier = [(0, S)]
        for t in range(4 * H * W):
            for u in [node for tt, node in frontier if tt == t]:
                r, c = u
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    v = (r + dr, c + dc)
                    if 0 <= v[0] < H and 0 <= v[1] < W and not walls[v]:
                        dt = 1 if h(v) < h(u) else 2
                        if v not in arr or t + dt < arr[v]:
                            arr[v] = t + dt
                            frontier.append((t + dt, v))

        for u, g_star in dist.items():
            assert arr[u] == (3 * g_star + h(u) - h(S)) // 2


def verify_theorem_a4():
    """Theorem A.4: unary monotone Dijkstra has sign-consistent terrain gradients."""
    torch.manual_seed(0)
    p_road = torch.rand(4, 4, requires_grad=True)
    p_mud = torch.rand(4, 4, requires_grad=True)
    K = 6
    d = torch.zeros(K + 1, 4, 4)
    d[:, 3, 3] = 1.0

    for _ in range(5):
        d_new = [d[0]]
        for k in range(1, K + 1):
            nbr1 = F.pad(d[k - 1], (1, 1, 1, 1))
            s1 = nbr1[:-2, 1:-1] + nbr1[2:, 1:-1] + nbr1[1:-1, :-2] + nbr1[1:-1, 2:]
            s3 = torch.zeros_like(s1)
            if k >= 3:
                nbr3 = F.pad(d[k - 3], (1, 1, 1, 1))
                s3 = nbr3[:-2, 1:-1] + nbr3[2:, 1:-1] + nbr3[1:-1, :-2] + nbr3[1:-1, 2:]
            z = 1.0 * d[k] + 0.5 * p_road + 0.3 * p_mud + 0.8 * s1 + 0.4 * s3 - 1.2
            d_new.append(torch.sigmoid((z - 0.5) / 0.25))
        d = torch.stack(d_new)

    soft_dist = (K + 1) - d[:, 0, 0].sum()
    soft_dist.backward()
    assert (p_road.grad <= 1e-12).all()
    assert (p_mud.grad <= 1e-12).all()


def verify_proposition_a5():
    """Proposition A.5: square spline <= B^2/(4K^2) and polarization <= B^2/(16K^2)."""
    rng = np.random.default_rng(99)
    B = 4.0
    for K in (8, 16, 32, 64):
        delta = B / K
        ks = np.arange(K)
        cs = np.where(ks == 0, delta, 2.0 * delta)

        def q_hat(s):
            return sum(
                c * (np.maximum(0.0, s - k * delta) + np.maximum(0.0, -s - k * delta))
                for k, c in zip(ks, cs)
            )

        s_grid = np.linspace(-B, B, 2001)
        assert np.max(np.abs(q_hat(s_grid) - s_grid ** 2)) <= B ** 2 / (4 * K ** 2) + 1e-12

        u = rng.uniform(-B / 2, B / 2, 2000)
        v = rng.uniform(-B / 2, B / 2, 2000)
        mask = np.abs(u) + np.abs(v) <= B
        u, v = u[mask], v[mask]
        mul_err = np.max(np.abs(0.25 * (q_hat(u + v) - q_hat(u - v)) - u * v))
        assert mul_err <= B ** 2 / (16 * K ** 2) + 1e-12


def verify_proposition_a6():
    """Proposition A.6: surgical rank-r SwiGLU overwrite and SiLU tail bound."""
    rng = np.random.default_rng(11)
    d_in, d_ff, r = 16, 64, 4
    W_gate = rng.normal(0, 0.3, (d_ff, d_in))
    S = rng.choice(d_ff, size=r, replace=False)
    U = rng.normal(0, 0.3, (r, d_in))

    B_g = np.zeros((d_ff, r))
    A_g = np.zeros((r, d_in))
    for k, j in enumerate(S):
        B_g[j, k] = 1.0
        A_g[k, :] = U[k] - W_gate[j]
    W_merged = W_gate + B_g @ A_g

    for j in range(d_ff):
        if j in S:
            k = int(np.where(S == j)[0][0])
            assert np.allclose(W_merged[j], U[k])
        else:
            assert np.allclose(W_merged[j], W_gate[j])

    for tau in (1.5, 5.0, 15.0, 25.0):
        zs = np.linspace(-50.0, -tau, 500)
        silu = zs / (1.0 + np.exp(-zs))
        assert np.all(np.abs(silu) < tau * np.exp(-tau))


CHECKS = [
    ("Theorem A.1     | Parallel Splicing & Perturbation Bound", verify_theorem_a1),
    ("Theorem A.2     | 2-ReLU Snap Margin & Softmax Leakage", verify_theorem_a2),
    ("Theorem A.3     | 1-Bit Detour-Bucket Exact Manhattan A*", verify_theorem_a3),
    ("Theorem A.4     | Monotone Differentiability (Unary Dijkstra)", verify_theorem_a4),
    ("Proposition A.5 | Masked Uniform Attn & Polarization Spline", verify_proposition_a5),
    ("Proposition A.6 | ZeroGrad-LoRA SwiGLU Overwrite & SiLU Tail", verify_proposition_a6),
]


if __name__ == "__main__":
    print("Verifying Appendix A theorems & propositions...\n")
    for name, fn in CHECKS:
        fn()
        print(f"  [PASS] {name}")
    print(f"\nAll {len(CHECKS)}/{len(CHECKS)} Appendix A numerical checks passed.")
