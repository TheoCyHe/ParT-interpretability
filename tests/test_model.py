import math

import pytest
import torch

from jetsae.model import SITES, ParT, n_params, pairwise_features, top_logit

CFG = dict(input_dim=7, pair_input_dim=4, embed_dims=[128, 512, 128],
           pair_embed_dims=[64, 64, 64], num_heads=4, num_layers=4, num_cls_layers=2,
           ffn_ratio=4, num_classes=2)


def toy_batch(n_part, P, seed=0):
    """Random jets with physical four-vectors; n_part real particles each, padded to P."""
    g = torch.Generator().manual_seed(seed)
    B = len(n_part)
    mask = torch.arange(P)[None, :] < torch.tensor(n_part)[:, None]
    feats = torch.randn(B, P, 7, generator=g)
    p3 = torch.randn(B, P, 3, generator=g) * 20
    m = torch.rand(B, P, 1, generator=g)
    e = torch.sqrt((p3**2).sum(-1, keepdim=True) + m**2)
    vec = torch.cat([p3, e], -1)
    return feats * mask[..., None], vec * mask[..., None], mask


def pad_more(feats, vec, mask, extra):
    z = lambda t: torch.cat([t, t.new_zeros(t.shape[0], extra, *t.shape[2:])], 1)  # noqa: E731
    return z(feats), z(vec), z(mask)


@pytest.fixture
def model():
    torch.manual_seed(0)
    m = ParT(**CFG, dropout=0.1)
    m.train()
    feats, vec, mask = toy_batch([5, 12, 3, 9], 16, seed=1)
    for _ in range(3):  # populate BatchNorm running stats
        m(feats, vec, mask)
    return m.eval()


def test_param_count():
    n = n_params(ParT(**CFG))
    print("parameters:", n)
    assert 1.25e6 < n < 1.40e6


def test_pairwise_features_hand_checked():
    # i: pT 1 along x (rapidity 0, phi 0); j: pT 2 along y (rapidity 0, phi pi/2); massless
    v = torch.tensor([[[1.0, 0.0, 0.0, 1.0], [0.0, 2.0, 0.0, 2.0]]])
    f = pairwise_features(v)[0, 0, 1]
    delta = math.pi / 2
    assert f[0].item() == pytest.approx(math.log(1 * delta), rel=1e-5)   # ln kT = ln(min pT · Δ)
    assert f[1].item() == pytest.approx(math.log(1 / 3), rel=1e-5)       # ln z = ln(1 / (1 + 2))
    assert f[2].item() == pytest.approx(math.log(delta), rel=1e-5)       # ln Δ
    assert f[3].item() == pytest.approx(math.log(9 - 5), rel=1e-5)       # ln m², m² = 3² − 5
    assert torch.allclose(pairwise_features(v)[0, 1, 0], f)              # symmetric


def test_identity_replacement_is_exact(model):
    feats, vec, mask = toy_batch([7, 2, 11], 12)
    with torch.no_grad():
        ref = model(feats, vec, mask)
        same = {s: (lambda a, m: a.clone()) for s in SITES}
        out, acts = model(feats, vec, mask, interventions=same, capture=SITES)
    assert torch.equal(ref, out)
    for s in SITES:
        assert acts[s].shape == ((3, 12, 128) if s.startswith("L") else (3, 128))


def test_extra_padding_leaves_logits_unchanged(model):
    feats, vec, mask = toy_batch([7, 2, 11], 12)
    with torch.no_grad():
        a = model(feats, vec, mask)
        b = model(*pad_more(feats, vec, mask, 9))
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


def test_extra_padding_in_train_mode():
    """BatchNorm statistics use real particles only, so padding does not change training."""
    torch.manual_seed(0)
    m = ParT(**CFG, dropout=0.0).train()
    feats, vec, mask = toy_batch([7, 2, 11, 5], 12)
    a = m(feats, vec, mask)
    b = m(*pad_more(feats, vec, mask, 9))
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


def test_padded_positions_do_not_leak(model):
    feats, vec, mask = toy_batch([7, 2, 11], 12)

    def scramble(act, m):
        return torch.where(m[..., None], act, torch.randn_like(act) * 100)

    with torch.no_grad():
        ref = model(feats, vec, mask)
        out = model(feats, vec, mask, interventions={f"L{i}": scramble for i in range(5)})
    torch.testing.assert_close(ref, out, rtol=1e-5, atol=1e-5)


def test_replacement_takes_effect(model):
    feats, vec, mask = toy_batch([7, 2, 11], 12)
    const = torch.randn(128)
    with torch.no_grad():
        ref = model(feats, vec, mask)
        zeroed = model(feats, vec, mask, interventions={"L2": lambda a, m: torch.zeros_like(a)})
        fixed = model(feats, vec, mask,
                      interventions={"Cls1": lambda a, m: const.expand_as(a).clone()})
    assert not torch.allclose(ref, zeroed)
    assert torch.allclose(fixed, fixed[:1].expand_as(fixed))  # same class token -> same logits
    assert top_logit(fixed).shape == (3,)


def test_bad_site_and_shape(model):
    feats, vec, mask = toy_batch([3], 4)
    with pytest.raises(KeyError):
        model(feats, vec, mask, capture=["L9"])
    with pytest.raises(ValueError):
        model(feats, vec, mask, interventions={"L1": lambda a, m: a[:, :2]})


def test_autocast_forward_backward():
    """Mixed precision (bf16 on CPU, the same code path as fp16 autocast on GPU)."""
    torch.manual_seed(0)
    m = ParT(**CFG, dropout=0.1).train()
    feats, vec, mask = toy_batch([7, 2, 11, 5], 12)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = m(feats, vec, mask)
    loss = torch.nn.functional.cross_entropy(logits.float(), torch.tensor([0, 1, 0, 1]))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_head_from_L4_equals_forward(model):
    feats, vec, mask = toy_batch([7, 2, 11], 12)
    with torch.no_grad():
        ref, acts = model(feats, vec, mask, capture=("L4",))
        assert torch.equal(model.head(acts["L4"], mask), ref)
        # padding content is ignored by the head
        junk = acts["L4"].clone()
        junk[~mask] = 123.0
        assert torch.allclose(model.head(junk, mask), ref, atol=1e-6)
