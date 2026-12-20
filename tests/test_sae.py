"""TopK SAE port, splice intervention, and the planted-signal test (clean passes, broken fail)."""

import numpy as np
import pytest
import torch

from jetsae.model import ParT
from jetsae.planted import run_planted
from jetsae.sae import SAEConfig, TopKSAE, eval_sae, geometric_median, load_sae, save_sae, train_sae
from jetsae.splice import sae_intervention, splice_metrics
from jetsae.train import Tensors


def test_geometric_median_known_cases():
    pts = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], float)
    np.testing.assert_allclose(geometric_median(pts)[0], [0.5, 0.5], atol=1e-5)
    robust = np.vstack([np.zeros((50, 2)), [[1000.0, 1000.0]]])   # one huge outlier
    assert np.abs(geometric_median(robust)[0]).max() < 1e-3      # the mean would be ~20


def test_topk_shapes_and_exact_k():
    torch.manual_seed(0)
    sae = TopKSAE(16, 64, k=4, scale=2.0)
    x = torch.randn(100, 16)
    z = sae.encode(x)
    assert z.shape == (100, 64) and ((z > 0).sum(1) <= 4).all()
    assert torch.allclose(sae.W_dec.norm(dim=0), torch.ones(64), atol=1e-6)
    torch.testing.assert_close(sae.reconstruct(x), sae.decode(sae.encode(x)))


def test_raw_scale_interface_is_scale_equivariant():
    """An SAE with scale s on x behaves exactly like one with scale s/c on c·x."""
    torch.manual_seed(0)
    a = TopKSAE(8, 32, k=3, scale=2.0)
    b = TopKSAE(8, 32, k=3, scale=0.5)
    b.load_state_dict({**a.state_dict(), "scale": torch.tensor(0.5)})
    x = torch.randn(50, 8)
    torch.testing.assert_close(b.encode(4 * x), a.encode(x))
    torch.testing.assert_close(b.reconstruct(4 * x), 4 * a.reconstruct(x))


def test_decoder_grad_projection_and_auxk():
    torch.manual_seed(0)
    sae = TopKSAE(8, 16, k=2)
    xs = torch.randn(32, 8)
    x_hat, z, pre = sae(xs)
    ((x_hat - xs) ** 2).mean().backward()
    sae.project_decoder_grad()
    par = (sae.W_dec * sae.W_dec.grad).sum(0)
    assert par.abs().max() < 1e-6                      # no component along each column
    none_dead = torch.zeros(16, dtype=torch.bool)
    assert sae.auxk_loss(xs - x_hat.detach(), pre.detach(), none_dead, 4) is None
    some = none_dead.clone()
    some[:5] = True
    assert sae.auxk_loss(xs - x_hat.detach(), pre.detach(), some, 4) > 0


def test_training_reduces_fvu_and_keeps_unit_decoder():
    rng = np.random.default_rng(0)
    X = torch.from_numpy((rng.normal(size=(4000, 8)) @ rng.normal(size=(8, 8))).astype(np.float32))
    cfg = SAEConfig(d=8, n_latents=32, k=4, lr=3e-3, batch_size=256, n_steps=600,
                    dead_rows_threshold=5000)
    scale = float(np.sqrt(8 / (X.numpy() ** 2).sum(1).mean()))
    untrained = TopKSAE(8, 32, 4, scale, geometric_median(X.numpy() * scale)[0])
    model, summary = train_sae(cfg, X, scale, geometric_median(X.numpy() * scale)[0],
                               log=lambda *_: None)
    assert eval_sae(model, X)["fvu"] < 0.5 * eval_sae(untrained, X)["fvu"]
    assert torch.allclose(model.W_dec.norm(dim=0), torch.ones(32), atol=1e-5)
    assert summary["steps"] == 600


def test_batchtopk_variable_l0_and_threshold():
    torch.manual_seed(0)
    sae = TopKSAE(8, 32, k=3, arch="batchtopk")
    xs = torch.randn(64, 8)
    sae.train()
    z = sae.gate(sae.encode_pre(xs))
    assert int((z > 0).sum()) <= 3 * 64                 # k·B kept across the batch
    sae.eval()
    with pytest.raises(RuntimeError):
        sae.encode(xs)                                  # threshold not set yet
    sae.theta.fill_(0.1)
    z = sae.encode(xs)
    assert ((z == 0) | (z > 0.1)).all()


def test_save_load_round_trip(tmp_path):
    torch.manual_seed(0)
    cfg = SAEConfig(d=8, n_latents=16, k=2)
    sae = TopKSAE(8, 16, 2, scale=3.0, b_dec_init=np.ones(8))
    save_sae(sae, cfg, tmp_path / "sae.pt")
    back, cfg2 = load_sae(tmp_path / "sae.pt")
    x = torch.randn(10, 8)
    torch.testing.assert_close(back.reconstruct(x), sae.reconstruct(x))
    assert cfg2 == cfg and float(back.scale) == 3.0


# ── splicing ──────────────────────────────────────────────────────────────────────────


class _Const:
    def reconstruct(self, x):
        return torch.full_like(x, 7.0)


class _Identity:
    def reconstruct(self, x):
        return x


def test_intervention_touches_real_tokens_only():
    act = torch.randn(2, 4, 3)
    mask = torch.tensor([[1, 1, 0, 0], [1, 1, 1, 0]], dtype=torch.bool)
    out = sae_intervention(_Const(), "L2")(act, mask)
    assert (out[mask] == 7).all() and torch.equal(out[~mask], act[~mask])
    cls = sae_intervention(_Const(), "Cls0")(act[:, 0], None)
    assert (cls == 7).all()


def test_identity_splice_changes_nothing():
    torch.manual_seed(0)
    model = ParT(input_dim=7, pair_input_dim=4, embed_dims=[16, 32, 16], pair_embed_dims=[8],
                 num_heads=2, num_layers=2, num_cls_layers=1, ffn_ratio=2, dropout=0.0).eval()
    n, P = 64, 10
    mask = torch.arange(P)[None] < torch.randint(3, P + 1, (n, 1))
    p3 = torch.randn(n, P, 3) * 20
    vec = torch.cat([p3, p3.norm(dim=-1, keepdim=True) + 0.1], -1) * mask[..., None]
    data = Tensors(torch.randn(n, P, 7) * mask[..., None], vec, mask,
                   torch.arange(n) % 2, torch.arange(n))
    from jetsae.forward import predict_logits
    base = predict_logits(model, data, 16)
    for site in ("L1", "Cls0"):
        m = splice_metrics(model, data, site, _Identity(), base, batch_size=16)
        assert m["d_auc"] == 0 and m["mean_abs_dlogit"] < 1e-5 and abs(m["d_ce"]) < 1e-6
        bad = splice_metrics(model, data, site, _Const(), base, batch_size=16)
        assert bad["mean_abs_dlogit"] > 1e-3


# ── planted signal ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("arch", ["topk", "batchtopk"])
def test_planted_signal_recovered(arch):
    r = run_planted(arch=arch)
    assert r["passed"], r


@pytest.mark.parametrize("broken", ["frozen_decoder", "shuffled_latents"])
def test_broken_sae_fails_planted_signal(broken):
    r = run_planted(broken=broken)
    assert not r["passed"], r


# ── controls and baselines ────────────────────────────────────────────────────────────


def test_l1_penalty_lowers_l0():
    rng = np.random.default_rng(0)
    X = torch.from_numpy(rng.normal(size=(4000, 8)).astype(np.float32))
    scale = float(np.sqrt(8 / (X.numpy() ** 2).sum(1).mean()))
    b0 = geometric_median(X.numpy() * scale)[0]
    l0 = []
    for lam in (0.0, 1.0):
        cfg = SAEConfig(d=8, n_latents=32, k=4, arch="relu_l1", l1_coef=lam, lr=3e-3,
                        batch_size=256, n_steps=400)
        model, _ = train_sae(cfg, X, scale, b0, log=lambda *_: None)
        l0.append(eval_sae(model, X)["l0"])
    assert l0[1] < 0.5 * l0[0]


def test_interpolate_lambda():
    from jetsae.sae_runs import interpolate_lambda
    table = [{"l1_coef": lam, "heldout_l0": 100 * lam ** -0.5} for lam in (1e-3, 1e-2, 1e-1)]
    lam = interpolate_lambda(table, target_l0=8.0)          # 100 λ^-1/2 = 8 → λ = 156.25
    assert lam == pytest.approx((100 / 8) ** 2, rel=1e-9)
    assert interpolate_lambda(table, 1000.0) == pytest.approx(1e-2, rel=1e-9)


def test_decoder_match():
    from jetsae.sae import decoder_match
    rng = np.random.default_rng(0)
    W = rng.normal(size=(16, 40))
    perm = W[:, rng.permutation(40)] * 3.0                   # same latents, other order/scale
    assert decoder_match(W, perm)["frac_matched"] == 1.0
    assert decoder_match(W, rng.normal(size=(16, 40)))["frac_matched"] < 0.1
    alive = np.arange(40) < 10
    assert decoder_match(W, perm, alive, None)["n_a"] == 10


def test_fill_batchnorm_sets_statistics():
    from jetsae.forward import fill_batchnorm
    torch.manual_seed(0)
    model = ParT(input_dim=7, pair_input_dim=4, embed_dims=[16, 32, 16], pair_embed_dims=[8],
                 num_heads=2, num_layers=2, num_cls_layers=1, ffn_ratio=2, dropout=0.1)
    n, P = 64, 10
    mask = torch.arange(P)[None] < torch.randint(3, P + 1, (n, 1))
    p3 = torch.randn(n, P, 3) * 20
    vec = torch.cat([p3, p3.norm(dim=-1, keepdim=True) + 0.1], -1) * mask[..., None]
    feats = (torch.randn(n, P, 7) * 3 + 5) * mask[..., None]
    data = Tensors(feats, vec, mask, torch.arange(n) % 2, torch.arange(n))
    assert fill_batchnorm(model, data, 16) == 3   # particle input, pair input, pair hidden
    bn = model.embed.input_bn
    # momentum=None: cumulative average of per-batch means over real particles
    want = torch.stack([feats[i:i + 16][mask[i:i + 16]].mean(0) for i in range(0, n, 16)])
    np.testing.assert_allclose(bn.running_mean.numpy(), want.mean(0).numpy(), rtol=1e-4,
                               atol=1e-4)
    assert not model.training


def test_decode_codes_matches_reconstruct():
    from jetsae.sae import decode_codes
    torch.manual_seed(0)
    sae = TopKSAE(8, 32, k=3, scale=2.0, b_dec_init=np.ones(8))
    x = torch.randn(50, 8)
    z = sae.encode(x)
    top = torch.topk(z, 3, dim=-1)
    idx = top.indices.numpy().astype(np.uint16)
    val = top.values.detach().numpy()
    idx[val <= 0] = 65535
    np.testing.assert_allclose(decode_codes(sae, idx, val), sae.reconstruct(x).detach().numpy(),
                               rtol=1e-5, atol=1e-5)
