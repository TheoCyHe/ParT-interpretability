"""B2 / B4 machinery: gradients (finite differences), attribution additivity, moment accumulation,
natural-scale directions, the span-part decomposition, the half-A draw."""

import numpy as np
import torch

from jetsae.active_subspace import (
    MomentAccumulator,
    directions,
    head_gradients,
    n_directions,
    principal_cosines,
    share_of_spread,
)
from jetsae.attribution import site_gradients, span_part_delta, token_attribution
from jetsae.bottomup import half_a_rows, split_rows
from jetsae.model import ParT, top_logit
from jetsae.rq3 import affine_delta, sae_delta
from jetsae.sae import TopKSAE


def tiny_model():
    torch.manual_seed(0)
    return ParT(input_dim=7, pair_input_dim=4, embed_dims=[16, 32, 16], pair_embed_dims=[8],
                num_heads=2, num_layers=2, num_cls_layers=1, ffn_ratio=2, dropout=0.0).eval()


def tiny_batch(n=6, P=8, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    mask = torch.arange(P)[None] < torch.randint(3, P + 1, (n, 1), generator=g)
    p3 = torch.randn(n, P, 3, generator=g) * 20
    vec = torch.cat([p3, p3.norm(dim=-1, keepdim=True) + 0.1], -1) * mask[..., None]
    feats = torch.randn(n, P, 7, generator=g) * mask[..., None]
    return feats.to(dtype), vec.to(dtype), mask


def test_head_gradient_matches_finite_difference():
    m = tiny_model()
    feats, vec, mask = tiny_batch(dtype=torch.float32)
    _, acts = m(feats, vec, mask, capture=["L2"])
    x = acts["L2"]
    g, s = head_gradients(m, x, mask)
    assert torch.allclose(s, top_logit(m(feats, vec, mask)))
    eps = 1e-3
    for (j, p, k) in [(0, 0, 3), (1, 2, 7), (3, 1, 0)]:
        if not mask[j, p]:
            continue
        xp, xm = x.clone(), x.clone()
        xp[j, p, k] += eps
        xm[j, p, k] -= eps
        fd = (top_logit(m.head(xp, mask))[j] - top_logit(m.head(xm, mask))[j]) / (2 * eps)
        assert abs(float(fd - g[j, p, k])) < 2e-3
    assert float(g[~mask].abs().max()) == 0.0


def test_site_gradients_match_head_and_finite_difference():
    m = tiny_model()
    feats, vec, mask = tiny_batch(dtype=torch.float32, seed=3)
    acts, grads, score = site_gradients(m, feats, vec, mask, sites=("L0", "L1", "L2"))
    g_head, _ = head_gradients(m, acts["L2"], mask)
    assert torch.allclose(grads["L2"], g_head, atol=1e-6)
    eps = 1e-3
    j, p, k = 0, 1, 2

    def bump(e):
        def fn(a, mk):
            a = a.clone()
            a[j, p, k] += e
            return a
        return top_logit(m(feats, vec, mask, interventions={"L0": fn}))[j]

    fd = (bump(eps) - bump(-eps)) / (2 * eps)
    assert abs(float(fd - grads["L0"][j, p, k])) < 2e-3


def toy_sae(d=8, L=24, k=3, seed=0):
    torch.manual_seed(seed)
    sae = TopKSAE(d, L, k, scale=1.7, b_dec_init=torch.randn(d) * 0.3)
    torch.nn.init.normal_(sae.W_enc)
    torch.nn.init.normal_(sae.W_dec)
    return sae.eval()


def test_attribution_terms_add_up_and_predict_switch_off_to_first_order():
    sae = toy_sae()
    X = torch.randn(50, 8)
    G = torch.randn(50, 8)
    t = token_attribution(sae, X, G)
    assert t["additivity"] < 1e-5
    # linear score s = Σ_tokens g·x: switching off latent i changes it by exactly −a_i
    i = int(t["A"].abs().sum(0).argmax())
    D = sae_delta(sae, [i])(X, None, None, 1)
    assert abs(float((G * D).sum().detach() + t["A"][:, i].sum())) < 1e-4


def test_moment_accumulator_full_data_matches_direct():
    rng = np.random.default_rng(0)
    d, n_j = 5, 7
    counts = rng.integers(1, 6, n_j)
    jet = torch.as_tensor(np.repeat(np.arange(n_j), counts))
    jet_cls = torch.as_tensor(rng.integers(0, 2, n_j))
    cls = jet_cls[jet]
    g = torch.randn(len(jet), d)
    x = torch.randn(len(jet), d) + 2
    acc = MomentAccumulator(d, n_boot=3, device="cpu", seed=0)
    acc.add(g, x, jet, cls, n_j, jet_cls)
    M = acc.matrices("top")
    tm = (cls == 1).numpy()
    gn, xn, jn = g.numpy().astype(float), x.numpy().astype(float), jet.numpy()
    assert np.allclose(M["Cp"][0], gn[tm].T @ gn[tm] / tm.sum(), atol=1e-6)
    assert np.allclose(M["Sigma"][0], np.cov(xn[tm], rowvar=False, bias=True), atol=1e-5)
    top_j = np.flatnonzero(jet_cls.numpy() == 1)
    Gs = np.stack([gn[jn == j].sum(0) for j in top_j])
    assert np.allclose(M["Cjs"][0], Gs.T @ Gs / len(top_j), atol=1e-5)
    Ce = sum(gn[jn == j].T @ gn[jn == j] / (jn == j).sum() for j in top_j) / len(top_j)
    assert np.allclose(M["Cjeq"][0], Ce, atol=1e-6)
    assert not np.allclose(M["Cp"][1], M["Cp"][0])          # bootstraps differ


def test_natural_scale_direction_is_pattern_style():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(6, 6))
    S = A @ A.T + np.eye(6)
    a = rng.normal(size=6)
    lam, V = directions(np.outer(a, a), S)             # constant gradient a
    v = S @ a / np.linalg.norm(S @ a)
    assert abs(abs(V[:, 0] @ v) - 1) < 1e-8 and lam[1] < 1e-8 * lam[0]
    lam_r, V_r = directions(np.outer(a, a), None)
    assert abs(abs(V_r[:, 0] @ a) / np.linalg.norm(a) - 1) < 1e-8


def test_n_directions_and_angles():
    assert n_directions(np.array([5, 3, 1, 0.5, 0.5])) == 3      # 9/10 = 0.9
    assert n_directions(np.ones(20)) == 8
    assert n_directions(np.array([1.0, 0, 0])) == 1
    E = np.eye(5)
    assert np.allclose(principal_cosines(E[:, :2], E[:, [1, 0]]), 1)
    assert np.allclose(principal_cosines(E[:, :2], E[:, 2:4]), 0)
    S = np.diag([4.0, 1, 1, 1, 1])
    assert abs(share_of_spread(E[:, :1], S) - 0.5) < 1e-12


def test_span_parts_add_up_to_full_removal():
    sae = toy_sae(seed=2)
    X = torch.randn(200, 8) * 2 + 1
    group = [1, 4, 7, 9]
    B = torch.linalg.qr(sae.W_dec[:, group].detach())[0]
    P = B @ B.T
    mu = X.mean(0)
    full = affine_delta({None: (P.numpy(), mu.numpy())}, "cpu")(X, None, None, 1)
    parts = span_part_delta(sae, group, "group", P, None).parts(X)
    means = {k: v.mean(0) for k, v in parts.items()}
    bias = sae.b_dec.detach() / sae.scale
    total = sum(span_part_delta(sae, group, k, P, means[k])(X, None, None, 1)
                for k in ("group", "others", "error"))
    const = -((means["group"] + means["others"] + means["error"] + bias - mu) @ P.T)
    assert torch.allclose(total + const, full, atol=1e-4)
    assert float(const.abs().max()) < 1e-4          # μ = the same particles' mean
    # uncentered group part = the switch-off (the group's contribution lies in S)
    off = sae_delta(sae, group)(X, None, None, 1)
    unc = span_part_delta(sae, group, "group", P, None)(X, None, None, 1)
    assert torch.allclose(off, unc, atol=1e-4)
    non = span_part_delta(sae, group, "nongroup", P, means["others"] + means["error"])
    assert torch.allclose(non(X, None, None, 1),
                          sum(span_part_delta(sae, group, k, P, means[k])(X, None, None, 1)
                              for k in ("others", "error")), atol=1e-4)


def test_half_a_draw_and_split():
    label = np.r_[np.zeros(300, int), np.ones(250, int)]
    a1, a2 = half_a_rows(label, 0, 100), half_a_rows(label, 0, 100)
    assert np.array_equal(a1, a2) and (label[a1] == 1).sum() == 100
    tr, te = split_rows(label, 5)
    assert len(np.intersect1d(tr, te)) == 0 and len(tr) + len(te) == len(label)


def test_observable_list_matches_observables_module():
    import pytest

    from jetsae.bottomup import OBSERVABLES
    try:
        from jetsae.observables import TARGETS
    except Exception as e:      # numba import problems on some laptops
        pytest.skip(f"jetsae.observables not importable: {e}")
    assert OBSERVABLES == list(TARGETS)


def test_matched_groups_sequential_distinct_and_matched():
    from jetsae.bottomup import matched_groups_sequential

    rng = np.random.default_rng(0)
    rate = np.r_[np.geomspace(1e-4, 0.5, 200), 0.0]
    grp = list(range(180, 200))                       # the 20 most frequent: neighbours overlap
    G = matched_groups_sequential(rate, grp, 50, 20, rng)
    assert G.shape == (50, 20)
    assert all(len(set(g)) == 20 and not set(g) & set(grp) and 200 not in g for g in G)
    # member 0's control is among the 20 non-group latents nearest to it in rate (160-179)
    assert set(G[:, 0].tolist()) <= set(range(160, 180))


def test_switch_off_size_from_gram_matches_direct():
    from jetsae.bottomup import decoder_family, switch_off_size_sq

    sae = toy_sae(seed=4)
    X = torch.randn(300, 8)
    z = sae.encode(X).detach().double()
    W = sae.W_dec.detach().double()
    s = float(sae.scale)
    M = ((z.T @ z) * (W.T @ W) / s ** 2).numpy()
    groups = np.array([[1, 5, 7], [2, 3, 9]])
    direct = [float((sae_delta(sae, list(g))(X, None, None, 1).double() ** 2).sum())
              for g in groups]
    assert np.allclose(switch_off_size_sq(M, groups), direct, rtol=1e-4)
    assert np.allclose(switch_off_size_sq(M, [list(g) for g in groups]), direct, rtol=1e-4)
    Wn = W.numpy()
    fam = decoder_family(Wn, 3, 0.3, np.ones(W.shape[1], bool))
    Wu = Wn / np.linalg.norm(Wn, axis=0)
    assert 3 in fam and all(Wu[:, 3] @ Wu[:, j] >= 0.3 - 1e-12 for j in fam)
