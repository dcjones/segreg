"""segreg.risk: per-cell flip and mixture scores against proseg's mixing."""

import warnings

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.sparse import csr_matrix, diags

from segreg.risk import cell_risk, cluster_reliability, label_summary

NGENES = 60
NGROUPS = 3
DECISIVE = 10.83


def _profiles(rng):
    """Three groups, each with 10 genes of its own on a shared background."""
    P = np.full((NGROUPS, NGENES), 1.0)
    for k in range(NGROUPS):
        P[k, 10 * k : 10 * (k + 1)] = 20.0
    P *= rng.uniform(0.5, 1.5, size=P.shape)
    return P / P.sum(axis=1, keepdims=True)


def _table(X, A=None):
    """A proseg-like table: counts, and transitions that keep every transcript
    in place unless A (row-stochastic) says otherwise."""
    n = X.shape[0]
    T = diags(100.0 * X.sum(axis=1))
    if A is not None:
        T = T @ csr_matrix(A)
    ad = AnnData(
        X=csr_matrix(X),
        obs=pd.DataFrame({"to_bg_trans_count": np.zeros(n)}, index=[f"c{i}" for i in range(n)]),
    )
    ad.obsp["state_transitions"] = csr_matrix(T)
    return ad


def _cells(rng, P, per_group=200, depth=300):
    labels = np.repeat(np.arange(NGROUPS), per_group)
    X = np.vstack([rng.multinomial(depth, P[k]) for k in labels]).astype(float)
    return X, labels


def test_mislabelled_cells_flip():
    rng = np.random.default_rng(1)
    X, labels = _cells(rng, _profiles(rng))
    wrong = rng.choice(np.flatnonzero(labels == 0), 10, replace=False)
    labels[wrong] = 1
    r = cell_risk(_table(X), labels, n_genes=10)

    assert (r["flip_llr"].iloc[wrong] > DECISIVE).all()
    assert (r["rival"].iloc[wrong] == 0).all()
    right = np.setdiff1d(np.arange(len(labels)), wrong)
    assert (r["flip_llr"].iloc[right] < 0).mean() > 0.98


def test_two_group_cells_get_their_share():
    rng = np.random.default_rng(2)
    P = _profiles(rng)
    X, labels = _cells(rng, P)
    mixed = np.flatnonzero(labels == 0)[:10]
    X[mixed] = [rng.multinomial(300, 0.6 * P[0] + 0.4 * P[2]) for _ in mixed]
    r = cell_risk(_table(X), labels, n_genes=10)

    assert (r["partner"].iloc[mixed] == 2).all()
    assert np.abs(r["mix_weight"].iloc[mixed] - 0.4).max() < 0.1
    assert (r["mix_llr"].iloc[mixed] > DECISIVE).all()
    pure = np.flatnonzero(labels != 0)
    assert (r["mix_weight"].iloc[pure] < 0.1).mean() > 0.95


def _neighbours(rng, share):
    """Ten group-0 cells each holding `share` of a group-2 neighbour's
    transcripts, and transitions that say so."""
    P = _profiles(rng)
    X, labels = _cells(rng, P)
    receivers = np.flatnonzero(labels == 0)[:10]
    senders = np.flatnonzero(labels == 2)[:10]
    X[receivers] = [rng.multinomial(300, (1 - share) * P[0] + share * P[2]) for _ in receivers]
    A = np.eye(len(X))
    A[receivers, receivers] = 1 - share
    A[receivers, senders] = share
    return X, labels, A, receivers


def test_mixing_proseg_predicts_is_not_flagged():
    rng = np.random.default_rng(3)
    X, labels, A, receivers = _neighbours(rng, 0.4)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = cell_risk(_table(X, A), labels, n_genes=10)
    raw = cell_risk(_table(X, A), labels, n_genes=10, mixing=False)

    np.testing.assert_allclose(r["self_share"].iloc[receivers], 0.6)
    assert (r["mix_llr"].iloc[receivers] < DECISIVE).all()
    assert (raw["mix_llr"].iloc[receivers] > DECISIVE).all()
    assert np.abs(raw["mix_weight"].iloc[receivers] - 0.4).max() < 0.1


def test_mixing_beyond_proseg_is_flagged_for_the_excess():
    """Proseg says 20% came from the neighbour; the counts say 50%."""
    rng = np.random.default_rng(4)
    X, labels, A, receivers = _neighbours(rng, 0.5)
    others = np.flatnonzero(labels == 2)[:10]
    A[receivers, receivers] = 0.8
    A[receivers, others] = 0.2
    r = cell_risk(_table(X, A), labels, n_genes=10)
    assert (r["partner"].iloc[receivers] == 2).all()
    assert (r["mix_llr"].iloc[receivers] > DECISIVE).all()
    # (1 - w) (0.8 P0 + 0.2 P2) + w P2 = 0.5 P0 + 0.5 P2 at w = 3/8
    assert np.abs(r["mix_weight"].iloc[receivers] - 0.375).max() < 0.1


def test_flip_is_scored_on_the_cells_own_share():
    """A group-0 cell holding a large share of a group-1 neighbour's transcripts
    is not mislabelled once the mixing is accounted for; scored on its counts as
    they are, it looks like group 1."""
    rng = np.random.default_rng(5)
    P = _profiles(rng)
    X, labels = _cells(rng, P, per_group=50)
    i = 0
    j = int(np.flatnonzero(labels == 1)[0])
    X[i] = rng.multinomial(300, 0.3 * P[0] + 0.7 * P[1])
    A = np.eye(len(X))
    A[i, i], A[i, j] = 0.3, 0.7
    r = cell_risk(_table(X, A), labels, n_genes=10)
    raw = cell_risk(_table(X, A), labels, n_genes=10, mixing=False)
    assert raw["flip_llr"].iloc[i] > DECISIVE
    assert r["flip_llr"].iloc[i] < 0


def test_label_summary_flags_a_mixed_cluster():
    """A cluster of 50 group-0 and 30 group-2 cells, labelled 0 by majority
    vote: scored on the coarse labels, it stands out by cluster."""
    rng = np.random.default_rng(6)
    P = _profiles(rng)
    X, groups = _cells(rng, P)
    clusters = groups.astype(str)
    impure = np.concatenate([np.flatnonzero(groups == 0)[:50], np.flatnonzero(groups == 2)[:30]])
    clusters[impure] = "0b"
    labels = groups.copy()
    labels[impure] = 0
    summary = label_summary(cell_risk(_table(X), labels, n_genes=10), by=clusters)
    assert summary.index[0] == "0b"
    assert abs(summary.loc["0b", "flipped_share"] - 30 / 80) < 0.05
    assert summary.loc["0b", "main_rival"] == 2
    assert summary["flipped_share"].iloc[1:].max() < 0.02


def _shallow_clusters(rng, depth):
    """Deep reference cells of every group, plus two clusters of 150 shallow
    cells labelled 0: "pure" of group 0, "wrong" of group 1."""
    P = _profiles(rng)
    X, labels = _cells(rng, P)
    pure = np.vstack([rng.multinomial(depth, P[0]) for _ in range(150)])
    wrong = np.vstack([rng.multinomial(depth, P[1]) for _ in range(150)])
    X = np.vstack([X, pure, wrong]).astype(float)
    clusters = np.concatenate([labels.astype(str), np.repeat(["pure", "wrong"], 150)])
    labels = np.concatenate([labels, np.zeros(300, dtype=int)])
    return X, labels, clusters


def test_cluster_reliability_pools_shallow_cells():
    """Three transcripts a cell are too few for a per-cell test to flag a
    mislabelled cell, but enough, pooled over a cluster, to tell a pure
    cluster from a mislabelled one, and each cell inherits its cluster's
    verdict."""
    rng = np.random.default_rng(7)
    X, labels, clusters = _shallow_clusters(rng, depth=3)
    ad = _table(X)
    cells, summary = cluster_reliability(ad, labels, clusters, n_genes=10, n_boot=20)

    assert summary.loc["pure", "reliability"] > 0.9
    assert summary.loc["wrong", "reliability"] < 0.1
    assert summary.loc["wrong", "other"] == "1"
    shallow = cells["cluster"].to_numpy()
    assert (cells["posterior"][shallow == "pure"] > 0.5).mean() > 0.9
    assert (cells["posterior"][shallow == "wrong"] < 0.5).mean() > 0.9
    flip = cell_risk(ad, labels, n_genes=10)["flip_llr"].to_numpy()
    assert (flip[shallow == "wrong"] < DECISIVE).mean() > 0.9


def test_cluster_reliability_estimates_the_share():
    """A cluster of 60% group-0 and 40% group-2 cells, labelled 0."""
    rng = np.random.default_rng(8)
    P = _profiles(rng)
    X, labels = _cells(rng, P)
    clusters = labels.astype(str)
    impure = np.concatenate([np.flatnonzero(labels == 0)[:60], np.flatnonzero(labels == 2)[:40]])
    clusters[impure] = "0b"
    labels = labels.copy()
    labels[impure] = 0
    _, summary = cluster_reliability(_table(X), labels, clusters, n_genes=10, n_boot=50)

    row = summary.loc["0b"]
    assert abs(row["reliability"] - 0.6) < 0.07
    assert row["lo"] < 0.6 < row["hi"]
    assert row["other"] == "2"
    assert summary.index[0] == "0b"
    assert summary["reliability"].drop("0b").min() > 0.95
