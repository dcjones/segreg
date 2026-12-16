"""`observed`: cells left out of the likelihood, still mixing into neighbours."""

import numpy as np
from scipy.sparse import csr_matrix

from test_mixing_range import _fit, make_data


def _corrupt(ad, seed=1):
    """Give a tenth of the cells, chosen among high-exposure ones, ten times
    their g0..g2 counts: a spurious exposure effect carried by those cells
    alone, like doublets clustered in one niche."""
    rng = np.random.default_rng(seed)
    X = ad.X.toarray()
    exposure = ad.obs["exposure"].to_numpy()
    hi = np.flatnonzero(exposure > np.quantile(exposure, 0.7))
    bad = rng.choice(hi, len(exposure) // 10, replace=False)
    X[np.ix_(bad, [0, 1, 2])] *= 10
    ad = ad.copy()
    ad.X = csr_matrix(X)
    ad.obs["clean"] = True
    ad.obs.loc[ad.obs.index[bad], "clean"] = False
    return ad


def test_an_all_true_mask_changes_nothing():
    ad, _ = make_data()
    ad.obs["clean"] = True
    _, a = _fit(ad, nepochs=200)
    _, b = _fit(ad, nepochs=200, observed="clean")
    np.testing.assert_allclose(a[["Mean", "Lower", "Upper"]], b[["Mean", "Lower", "Upper"]], atol=1e-5)


def test_masking_the_corrupted_cells_removes_their_effect():
    ad, beta = make_data()
    ad = _corrupt(ad)
    genes = ["g0", "g1", "g2"]
    null = [g for g in genes if beta[int(g[1:])] == 0]
    assert null, "make_data planted an effect on all of g0..g2; pick other genes"
    for kw in ({}, {"mixing_scale": 1.0, "mixing_range": (0.0, 2.0)}):
        _, full = _fit(ad, **kw)
        _, masked = _fit(ad, observed="clean", **kw)
        assert (full.loc[null, "Lower"] > 0).all(), kw
        assert not (masked.loc[null, "Lower"] > 0).any(), kw
        # and the planted effects elsewhere survive
        planted = [g for j, g in enumerate(ad.var_names) if beta[j] != 0 and g not in genes]
        called = (masked.loc[planted, "Lower"] > 0) | (masked.loc[planted, "Upper"] < 0)
        assert called.mean() >= 0.75, kw
