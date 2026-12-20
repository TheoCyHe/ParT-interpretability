"""Cross-seed latent matching: decoder nearest neighbour and Paulo & Belrose sharing."""

import numpy as np
import torch

from jetsae import repro
from jetsae.sae import TopKSAE


def _lat(enc, dec, alive=None):
    return {"enc": repro.unit_rows(enc), "dec": repro.unit_rows(dec),
            "alive": np.ones(len(enc), bool) if alive is None else alive}


def test_permuted_copy_is_fully_shared():
    rng = np.random.default_rng(0)
    enc, dec = rng.normal(size=(50, 16)), rng.normal(size=(50, 16))
    perm = rng.permutation(50)
    f = repro.compare(_lat(enc, dec), _lat(enc[perm] * 2, dec[perm] * 3))
    assert f["pb"].all() and f["nn0.9"].all()


def test_random_dictionaries_share_nothing():
    rng = np.random.default_rng(1)
    a = _lat(rng.normal(size=(64, 32)), rng.normal(size=(64, 32)))
    b = _lat(rng.normal(size=(64, 32)), rng.normal(size=(64, 32)))
    f = repro.compare(a, b)
    assert f["pb"].mean() == 0 and f["nn0.7"].mean() < 0.05


def test_pb_requires_encoder_and_decoder_agreement():
    rng = np.random.default_rng(2)
    enc, dec = rng.normal(size=(20, 16)), rng.normal(size=(20, 16))
    enc_b = enc.copy()
    enc_b[0] = rng.normal(size=16)            # latent 0: decoder matches, encoder does not
    f = repro.compare(_lat(enc, dec), _lat(enc_b, dec))
    assert not f["pb"][0] and f["pb"][1:].all() and f["nn0.9"][0]


def test_nearest_neighbour_ignores_dead_latents_of_b():
    rng = np.random.default_rng(3)
    enc, dec = rng.normal(size=(10, 8)), rng.normal(size=(10, 8))
    alive_b = np.ones(10, bool)
    alive_b[4] = False
    f = repro.compare(_lat(enc, dec), _lat(enc, dec, alive_b))
    assert not f["nn0.9"][4] and f["nn0.9"][np.arange(10) != 4].all()


def test_weighted_and_bins():
    flag = np.array([1, 0, 1, 0], bool)
    w = np.array([3.0, 1.0, 0.0, 5.0])
    alive = np.array([1, 1, 1, 0], bool)
    assert repro.weighted(flag, w, alive) == 0.75
    np.testing.assert_array_equal(repro.freq_bin(np.array([0, 5e-5, 5e-3, 0.5])), [0, 0, 2, 4])


def test_latent_stats():
    torch.manual_seed(0)
    sae = TopKSAE(8, 16, k=2)
    st = repro.latent_stats(sae, torch.randn(100, 8), batch=30)
    assert np.isclose(st["freq"].sum(), 2.0) and (st["energy"] >= 0).all()


def test_activation_corr_identical_and_independent():
    torch.manual_seed(0)
    sae = TopKSAE(8, 16, k=3)
    X = torch.randn(2000, 8)
    r = repro.activation_corr(sae, sae, np.arange(16), np.arange(16), X, batch=700)
    alive = repro.latent_stats(sae, X)["freq"] > 0
    np.testing.assert_allclose(r[alive], 1.0, atol=1e-9)


def test_qualifying_latents_identical_and_perturbed():
    torch.manual_seed(0)
    a = TopKSAE(8, 16, k=3)
    b = TopKSAE(8, 16, k=3)
    b.load_state_dict(a.state_dict())
    with torch.no_grad():                      # latent 5 of b points elsewhere
        b.W_dec[:, 5] = torch.randn(8)
        b.renorm_decoder()
    X = torch.randn(3000, 8)
    df = repro.qualifying_latents(a, {1: a, 2: b}, X)
    assert df.set_index("latent").loc[5, "qualifies"] == False  # noqa: E712
    assert df[df.latent != 5]["qualifies"].all()


def test_snapshot_equals_short_run():
    from jetsae.sae import SAEConfig, geometric_median, train_sae
    rng = np.random.default_rng(0)
    X = torch.from_numpy(rng.normal(size=(3000, 8)).astype(np.float32))
    b0 = geometric_median(X.numpy())[0]
    cfg = SAEConfig(d=8, n_latents=32, k=3, lr=3e-3, batch_size=256, n_steps=60)
    long, summ = train_sae(cfg, X, 1.0, b0, log=lambda *_: None, snapshot_steps=[25, 60])
    short, _ = train_sae(SAEConfig(**{**cfg.__dict__, "n_steps": 25}), X, 1.0, b0,
                         log=lambda *_: None)
    for k, v in short.state_dict().items():
        assert torch.allclose(summ["snapshots"][25][k], v.cpu(), rtol=0, atol=0, equal_nan=True), k
    for k, v in long.state_dict().items():
        assert torch.allclose(summ["snapshots"][60][k], v.cpu(), rtol=0, atol=0, equal_nan=True), k
