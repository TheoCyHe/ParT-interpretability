"""RQ3 pilot edits: SAE switch-off, LEACE / span erasure, size matching, residual targets."""

import numpy as np
import torch

from jetsae.ablation import edit_intervention
from jetsae.rq3 import (
    affine_delta,
    haar_basis,
    matched_delta,
    percentile_of,
    residual_cross,
    ridge_r2,
    sae_delta,
    spearman_with_ranks,
    whitened_random_eraser,
)
from jetsae.rq3_inputs import leace_matrix
from jetsae.sae import TopKSAE


def toy(n=20000, d=6, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.normal(size=n)                       # "mass"
    t = 0.6 * m + 0.8 * rng.normal(size=n)       # "tau32", correlated with mass
    A = rng.normal(size=(d, d))
    x = (rng.normal(size=(n, d)) @ A + np.outer(t, [2.0, -1.0, 0.5, 0, 0, 0])
         + np.outer(m, [0, 1.0, 0, 1.5, 0, 0]) + 3.0)
    return x, t, m


def stats(x, ys):
    n = len(x)
    mu, S = x.mean(0), np.cov(x, rowvar=False, bias=True)
    cross = {k: (x - mu).T @ ((y - y.mean()) / y.std()) / n for k, y in ys.items()}
    return mu, S, cross


def cov_with(x, y):
    return (x - x.mean(0)).T @ (y - y.mean()) / len(x)


def test_residual_target_erasure_keeps_mass():
    x, t, m = toy()
    mu, S, cross = stats(x, {"tau32": t, "mass": m})
    arrays = {f"top__{k}__z__particle_cross": v for k, v in cross.items()}
    r = np.corrcoef(t, m)[0, 1]
    corr = np.array([[1.0, r], [r, 1.0]])
    c = residual_cross(arrays, "top", "tau32", ["mass"], corr)
    P = leace_matrix(S, c)
    xe = x - (x - mu) @ P.T
    tz, mz = (t - t.mean()) / t.std(), (m - m.mean()) / m.std()
    resid = tz - r * mz
    assert np.abs(cov_with(xe, resid)).max() < 1e-8          # residual erased
    # mass stays linearly readable (its covariance is not removed)
    assert np.abs(cov_with(xe, mz)).max() > 0.1
    # plain tau32 erasure removes tau32 itself
    P2 = leace_matrix(S, cross["tau32"])
    assert np.abs(cov_with(x - (x - mu) @ P2.T, tz)).max() < 1e-8


def test_affine_delta_per_class_and_pooled():
    x, t, m = toy(n=4000)
    X = torch.tensor(x, dtype=torch.float32)
    cls = torch.tensor(np.arange(len(x)) % 2)
    jet = torch.arange(len(x)) // 4
    P = np.eye(6)[:, :1] @ np.eye(6)[:1]                     # remove coordinate 0
    mu0, mu1 = np.full(6, 1.0), np.full(6, -1.0)
    D = affine_delta({0: (P, mu0), 1: (P, mu1)}, "cpu")(X, cls, jet, len(x) // 4)
    Xe = (X + D).numpy()
    assert np.allclose(Xe[cls.numpy() == 0, 0], 1.0, atol=1e-5)
    assert np.allclose(Xe[cls.numpy() == 1, 0], -1.0, atol=1e-5)
    assert np.allclose(Xe[:, 1:], x[:, 1:], atol=1e-5)
    Dp = affine_delta({None: (P, mu0)}, "cpu")(X, cls, jet, len(x) // 4)
    assert np.allclose((X + Dp).numpy()[:, 0], 1.0, atol=1e-5)


def test_matched_delta_sizes_per_jet():
    rng = np.random.default_rng(1)
    x, _, _ = toy(n=600)
    X = torch.tensor(x, dtype=torch.float32)
    jet = torch.tensor(np.sort(rng.integers(0, 50, len(x))))
    cls = torch.zeros(len(x), dtype=torch.long)
    S = np.cov(x, rowvar=False)
    tgt = affine_delta({None: (leace_matrix(S, rng.normal(size=6)), x.mean(0))}, "cpu")
    rnd = affine_delta({None: (whitened_random_eraser(S, np.eye(6)[2]), x.mean(0))}, "cpu")
    dt, dm = tgt(X, cls, jet, 50), matched_delta(tgt, rnd)(X, cls, jet, 50)
    nt = torch.zeros(50).index_add_(0, jet, (dt ** 2).sum(1))
    nm = torch.zeros(50).index_add_(0, jet, (dm ** 2).sum(1))
    assert torch.allclose(nt, nm, rtol=1e-4, atol=1e-6)
    # the direction is the random one, not the target's
    v = dm.numpy()[np.abs(dm.numpy()).sum(1) > 0]
    assert np.linalg.matrix_rank(v, tol=1e-4 * np.abs(v).max()) == 1


def test_whitened_random_eraser_is_rank_one_projection():
    x, _, _ = toy()
    S = np.cov(x, rowvar=False)
    P = whitened_random_eraser(S, haar_basis(6, 1, np.random.default_rng(3))[:, 0])
    assert np.allclose(P @ P, P, atol=1e-8)
    assert np.linalg.matrix_rank(P, tol=1e-8) == 1


def test_sae_delta_matches_ablation_edit():
    torch.manual_seed(0)
    sae = TopKSAE(d=8, n_latents=32, k=3, scale=0.7)
    act = torch.randn(2, 5, 8)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    ref = edit_intervention(sae, [3, 7], "zero")(act, mask)
    X = act[mask]
    jet = torch.tensor([0, 0, 0, 1, 1, 1, 1, 1])
    D = sae_delta(sae, [3, 7])(X, torch.zeros(8, dtype=torch.long), jet, 2)
    assert torch.allclose(ref[mask], X + D, atol=1e-6)


def test_small_helpers():
    rng = np.random.default_rng(0)
    B = haar_basis(10, 3, rng)
    assert np.allclose(B.T @ B, np.eye(3), atol=1e-10)
    assert abs(percentile_of(5.0, np.arange(10.0)) - 55.0) < 1e-9
    y = rng.normal(size=500)
    assert abs(spearman_with_ranks(2 * y + 1, np.argsort(np.argsort(y)) + 1.0) - 1) < 1e-12
    X = rng.normal(size=(2000, 4))
    yy = X @ [1.0, 0, 0, 0] + 0.1 * rng.normal(size=2000)
    assert ridge_r2(X[:1000], yy[:1000], X[1000:], yy[1000:]) > 0.98
