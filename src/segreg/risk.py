"""Per-cell diagnostics of how far a cell's counts, and the labels put on them,
can be trusted given segmentation error. Optional preprocessing for a
regression: a cell flagged here can be left out of the likelihood with
`Regression(..., observed=...)`, where it still sends transcripts to its
neighbours through the mixing matrix.

Segmentation uncertainty is read from the same channel the regression uses:
proseg's sampled transitions, as the mixing matrix A
(`regression.mixing_matrix`), in the same forward direction. A[i, j] is the
share of the transcripts assigned to cell i whose home was cell j, so given
labels and group expression profiles P, cell i's expected composition is

    q_i = Σ_j A[i, j] P[label(j)] + bg_i P_bg

(no cell sizes: A's rows are already shares of cell i's own transcripts).
Labels are whatever grouping a design conditions on (unsupervised clusters, or
cell types where they exist); profiles are pooled from the counts themselves.

Two scores per cell, both asking whether its counts fit q_i:

  flip      Would the counts be decisively better explained with the cell's
            own share A[i, i] given another group's profile? For a
            mislabelled cell, e.g. one swept into a cluster by a majority
            vote.
  mixture   Do the counts carry a share w of another group's profile beyond
            q_i? For what proseg is confident about but wrong on: doublets,
            cells over or under a missed neighbour, and leak beyond proseg's
            reach.

Both are scored on the conditional multinomial of group-specific genes. Over a
whole panel any rival profile fits some of a heterogeneous group's cells better
than the group's pooled mean does; on the genes that tell groups apart it
rarely does. Both report a log likelihood ratio, so one evidence threshold
(e.g. 10.83, χ²₁ at 0.001) serves for both.

`cluster_reliability` pools a cluster's cells to estimate how far they are the
type they are labelled, which a per-cell test cannot do for shallow cells.
"""

import numpy as np
import numpy.typing as npt
import pandas as pd
from anndata import AnnData
from scipy.sparse import csr_matrix, diags

from .regression import mixing_matrix


def group_profiles(
    counts: csr_matrix, labels: npt.ArrayLike, pseudocount: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    """(names, P): the sorted label values and each group's pooled expression
    profile over genes, rows summing to 1."""
    names, idx = np.unique(np.asarray(labels), return_inverse=True)
    counts = csr_matrix(counts, dtype=np.float64)
    sums = np.vstack(
        [np.asarray(counts[idx == k].sum(axis=0)).ravel() for k in range(len(names))]
    )
    P = sums + pseudocount
    return names, P / P.sum(axis=1, keepdims=True)


def specific_genes(P: np.ndarray, n: int = 50, min_fc: float = 4.0) -> np.ndarray:
    """Union over groups of each group's top-n genes by fold change over the
    highest other group, among those with fold change >= min_fc."""
    keep: set[int] = set()
    for k in range(P.shape[0]):
        fc = P[k] / np.delete(P, k, axis=0).max(axis=0)
        top = np.argsort(-fc)[:n]
        keep.update(top[fc[top] >= min_fc].tolist())
    return np.array(sorted(keep), dtype=np.int64)


def source_weights(
    A: csr_matrix, label_idx: np.ndarray, ngroups: int
) -> tuple[np.ndarray, np.ndarray]:
    """(W, self_share): W[i, k] is the share of cell i's transcripts whose home
    was a cell labelled k, counting cell i itself, and self_share[i] = A[i, i].
    Cells with no recorded transitions are taken to keep all their transcripts."""
    A = csr_matrix(A, dtype=np.float64)
    n = A.shape[0]
    onehot = csr_matrix((np.ones(n), (np.arange(n), label_idx)), shape=(n, ngroups))
    W = np.asarray((A @ onehot).todense())
    self_share = A.diagonal().astype(np.float64)
    empty = np.asarray(A.sum(axis=1)).ravel() == 0
    W[empty, label_idx[empty]] = 1.0
    self_share[empty] = 1.0
    return W, self_share


def _expected(W, Pg, bg, P_bg, genes, s, e):
    q = W[s:e] @ Pg
    if bg is not None and P_bg is not None:
        q += bg[s:e, None] * P_bg[None, genes]
    return q


def flip_scores(
    counts: csr_matrix,
    label_idx: np.ndarray,
    W: np.ndarray,
    self_share: np.ndarray,
    P: np.ndarray,
    genes: np.ndarray,
    bg: np.ndarray | None = None,
    P_bg: np.ndarray | None = None,
    chunk: int = 5000,
) -> pd.DataFrame:
    """For each cell, the other group r whose profile, given the cell's own
    share A[i, i] in place of its label's, best explains its counts, with
    neighbours' contributions held fixed; llr is that fit's log likelihood
    gain over the label's (positive: the counts favour r).

    Returns columns rival (index into P), llr.
    """
    counts = csr_matrix(counts, dtype=np.float64)
    Pg = P[:, genes]
    n = W.shape[0]
    rival = np.zeros(n, dtype=np.int64)
    llr = np.zeros(n)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        rows = np.arange(e - s)
        x = counts[s:e][:, genes].toarray()
        q = _expected(W, Pg, bg, P_bg, genes, s, e)
        a = label_idx[s:e]
        # [cells, K, genes]: q with the cell's own share moved from its label to k.
        qk = q[:, None, :] + self_share[s:e, None, None] * (Pg[None, :, :] - Pg[a][:, None, :])
        qk = np.clip(qk, 1e-300, None)
        ll = np.einsum("ng,nkg->nk", x, np.log(qk / qk.sum(axis=2, keepdims=True)))
        gain = ll - ll[rows, a][:, None]
        gain[rows, a] = -np.inf
        rival[s:e] = gain.argmax(axis=1)
        llr[s:e] = gain[rows, rival[s:e]]
    return pd.DataFrame({"rival": rival, "llr": llr})


def _mixture_share(x: np.ndarray, qt: np.ndarray, pt: np.ndarray, iters: int) -> np.ndarray:
    """argmax over v in [0, 1] of Σ_g x_g log((1 - v) qt_g + v pt_g), row-wise
    (qt and pt each sum to 1 over genes): concave in v, so bisect its slope."""

    def slope(v):
        return (x * (pt - qt) / ((1 - v[:, None]) * qt + v[:, None] * pt)).sum(axis=1)

    lo = np.zeros(len(x))
    hi = np.ones(len(x))
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        up = slope(mid) > 0
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
    v = 0.5 * (lo + hi)
    v[slope(np.zeros(len(x))) <= 0] = 0.0
    return v


def mixture_scores(
    counts: csr_matrix,
    label_idx: np.ndarray,
    W: np.ndarray,
    P: np.ndarray,
    genes: np.ndarray,
    bg: np.ndarray | None = None,
    P_bg: np.ndarray | None = None,
    iters: int = 30,
    chunk: int = 20000,
) -> pd.DataFrame:
    """For each cell, the other group j and share w for which (1 - w) q_i + w P_j
    best explains its counts on the conditional multinomial of `genes`, and the
    log likelihood ratio of that fit against w = 0. w is the share of the cell's
    whole profile: on the selected genes the mixture is (1 - v) q̃ + v P̃_j with
    v = w R / ((1 - w) Q + w R), Q and R the two profiles' mass on the genes.

    Returns columns partner (index into P), weight (w), llr.
    """
    counts = csr_matrix(counts, dtype=np.float64)
    Pg = P[:, genes]
    n, K = W.shape
    partner = np.zeros(n, dtype=np.int64)
    weight = np.zeros(n)
    llr = np.zeros(n)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        x = counts[s:e][:, genes].toarray()
        q = _expected(W, Pg, bg, P_bg, genes, s, e)
        Q = q.sum(axis=1)
        qt = q / Q[:, None]
        base = (x * np.log(np.clip(qt, 1e-300, None))).sum(axis=1)
        best = np.full(e - s, -np.inf)
        for j in range(K):
            R = Pg[j].sum()
            pt = np.broadcast_to(Pg[j] / R, qt.shape)
            v = _mixture_share(x, qt, pt, iters)
            fit = (1 - v[:, None]) * qt + v[:, None] * pt
            gain = (x * np.log(np.clip(fit, 1e-300, None))).sum(axis=1) - base
            gain[label_idx[s:e] == j] = -np.inf
            w = v * Q / (v * Q + (1 - v) * R)
            better = gain > best
            best = np.where(better, gain, best)
            partner[s:e] = np.where(better, j, partner[s:e])
            weight[s:e] = np.where(better, w, weight[s:e])
        llr[s:e] = np.maximum(best, 0.0)
    return pd.DataFrame({"partner": partner, "weight": weight, "llr": llr})


def background_profile(adata: AnnData) -> np.ndarray | None:
    """Proseg's background expression profile (the sum of its `lambda_bg_*`
    var columns, normalized), or None if the table has none."""
    cols = [c for c in adata.var.columns if c.startswith("lambda_bg_")]
    if not cols:
        return None
    p = adata.var[cols].to_numpy(dtype=np.float64).sum(axis=1)
    return p / p.sum()


def cell_risk(
    adata: AnnData,
    labels: npt.ArrayLike,
    n_genes: int = 50,
    min_fc: float = 4.0,
    mixing: bool = True,
) -> pd.DataFrame:
    """Flip and mixture scores for every cell of a proseg table, given the
    labels a design conditions on. One row per cell, in the table's order:

      label, n_specific     the cell's label; its count on the group-specific
                            genes (the evidence behind both scores)
      self_share            A[i, i], the share of its transcripts proseg says
                            are its own
      rival, flip_llr       see `flip_scores`
      partner, mix_weight,  see `mixture_scores`
      mix_llr

    With mixing=False, A is taken to be the identity (scores on the counts as
    they are, for comparison).

    To leave risky cells out of a regression, threshold the scores into a
    boolean obs column and pass it as `observed`; e.g. flip_llr >= 10.83 drops
    cells whose counts decisively favour another group, and mix_weight >= 0.25
    with mix_llr >= 10.83 drops cells that carry a quarter or more of another
    group's profile beyond what proseg's mixing explains. Score on the coarse
    groups that matter for a flip, and summarise by finer clusters with
    `label_summary`: a cluster scored against its own pooled profile explains
    its own mixture.
    """
    labels = np.asarray(labels)
    if len(labels) != adata.n_obs:
        raise ValueError(f"{len(labels)} labels for {adata.n_obs} cells")
    X = csr_matrix(adata.X, dtype=np.float64)
    names, P = group_profiles(X, labels)
    if len(names) < 2:
        raise ValueError("need at least two groups")
    label_idx = np.searchsorted(names, labels)
    genes = specific_genes(P, n_genes, min_fc)
    if len(genes) == 0:
        raise ValueError(f"no gene is {min_fc}-fold specific to any group")

    if mixing:
        A, bg = mixing_matrix(adata)
        P_bg = background_profile(adata)
        if P_bg is None:
            bg = None
    else:
        A, bg, P_bg = diags(np.ones(adata.n_obs)).tocsr(), None, None
    W, self_share = source_weights(A, label_idx, len(names))

    flip = flip_scores(X, label_idx, W, self_share, P, genes, bg, P_bg)
    mix = mixture_scores(X, label_idx, W, P, genes, bg, P_bg)
    return pd.DataFrame(
        {
            "label": labels,
            "n_specific": np.asarray(X[:, genes].sum(axis=1)).ravel(),
            "self_share": self_share,
            "rival": names[flip["rival"].to_numpy()],
            "flip_llr": flip["llr"].to_numpy(),
            "partner": names[mix["partner"].to_numpy()],
            "mix_weight": mix["weight"].to_numpy(),
            "mix_llr": mix["llr"].to_numpy(),
        },
        index=adata.obs_names,
    )


def label_summary(
    risk: pd.DataFrame, by: npt.ArrayLike | None = None, min_llr: float = 10.83
) -> pd.DataFrame:
    """Per label (or per value of `by`, e.g. the fine clusters a coarse label
    was assigned from): cell count, the share of cells whose counts decisively
    favour another group than their label (flip_llr >= min_llr), and the rival
    most of those favour. A cluster where that share is large is less a set of
    unreliable cells than an unreliable label, better re-clustered or split
    than masked.

    Score `risk` on the coarse labels, not the clusters: a cluster scored
    against its own pooled profile explains its own mixture."""
    key = risk["label"] if by is None else pd.Series(np.asarray(by), index=risk.index)
    flipped = risk["flip_llr"] >= min_llr
    df = pd.DataFrame({"key": key, "flipped": flipped, "rival": risk["rival"]})
    out = df.groupby("key").agg(n_cells=("flipped", "size"), flipped_share=("flipped", "mean"))
    out["main_rival"] = df[flipped].groupby("key")["rival"].agg(lambda r: r.value_counts().index[0])
    out.index.name = "label" if by is None else "by"
    return out.sort_values("flipped_share", ascending=False)


# Cluster reliability
#
# A per-cell test against a label lacks power where cells are shallow, and
# passes a cell with no evidence either way. Pooling a cluster's cells instead
# estimates its composition: the share π_c[k] of its cells whose own share of
# transcripts is type k's, by EM over the per-cell likelihoods. Deep cells pin
# π_c down, many shallow ones still add up, and each cell's posterior over its
# own type then takes π_c as its prior: a shallow cell in a pure cluster is
# trusted, one in a mislabelled cluster is not.


def type_loglik(
    counts: csr_matrix,
    label_idx: np.ndarray,
    W: np.ndarray,
    self_share: np.ndarray,
    P: np.ndarray,
    genes: np.ndarray,
    bg: np.ndarray | None = None,
    P_bg: np.ndarray | None = None,
    slack: float = 0.25,
    iters: int = 20,
    chunk: int = 4000,
) -> np.ndarray:
    """[cells, K] log likelihood of each cell's counts on `genes` (conditional
    multinomial) with its own share A[i, i] given type k's profile and its
    neighbours at their labels, as in `flip_scores`.

    With slack > 0, every hypothesis may also carry up to that share of one
    other type's profile beyond the forward prediction (maximised over the
    partner and share). Cells' foreign content varies more than a multinomial
    allows, and without it a few stray transcripts make the type they are
    specific to the best explanation of a whole cell."""
    counts = csr_matrix(counts, dtype=np.float64)
    Pg = P[:, genes]
    R = Pg.sum(axis=1)
    n, K = W.shape
    ll = np.zeros((n, K))
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        x = counts[s:e][:, genes].toarray()
        q = _expected(W, Pg, bg, P_bg, genes, s, e)
        a = label_idx[s:e]
        for k in range(K):
            qk = np.clip(q + self_share[s:e, None] * (Pg[k] - Pg[a]), 1e-300, None)
            Q = qk.sum(axis=1)
            qt = qk / Q[:, None]
            best = (x * np.log(qt)).sum(axis=1)
            if slack > 0:
                for j in range(K):
                    if j == k:
                        continue
                    pt = np.broadcast_to(Pg[j] / R[j], qt.shape)
                    # A share w of the whole profile is v on the selected genes.
                    vmax = slack * R[j] / ((1 - slack) * Q + slack * R[j])
                    v = np.minimum(_mixture_share(x, qt, pt, iters), vmax)
                    fit = (1 - v[:, None]) * qt + v[:, None] * pt
                    best = np.maximum(best, (x * np.log(np.clip(fit, 1e-300, None))).sum(axis=1))
            ll[s:e, k] = best
    return ll


def _composition(ll: np.ndarray, iters: int = 500, tol: float = 1e-8) -> np.ndarray:
    """EM estimate of mixing proportions π over the columns of a [cells, K] log
    likelihood matrix."""
    L = np.exp(ll - ll.max(axis=1, keepdims=True))
    pi = np.full(ll.shape[1], 1.0 / ll.shape[1])
    for _ in range(iters):
        r = L * pi
        r /= r.sum(axis=1, keepdims=True)
        new = r.mean(axis=0)
        if np.abs(new - pi).max() < tol:
            return new
        pi = new
    return pi


def _posterior(ll: np.ndarray, pi: np.ndarray) -> np.ndarray:
    r = np.exp(ll - ll.max(axis=1, keepdims=True)) * pi
    return r / r.sum(axis=1, keepdims=True)


def cluster_reliability(
    adata: AnnData,
    labels: npt.ArrayLike,
    clusters: npt.ArrayLike | None = None,
    n_genes: int = 50,
    min_fc: float = 4.0,
    slack: float = 0.25,
    min_support: float = 3.0,
    n_boot: int = 100,
    level: float = 0.9,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """How far each cluster's cells are the type they are labelled, pooling
    their evidence, under proseg's mixing.

    `labels` are the types a design conditions on (coarse: a label scored
    against its own pooled profile explains its own impurity); `clusters` are
    the groups to pool over, e.g. the fine clusters the labels were assigned
    from (default: the labels). Profiles are pooled from cells whose counts
    favour their own label by at least `min_support` nats, so that impure
    clusters do not blur them. See `type_loglik` for `slack`.

    Returns (cells, clusters):

      cells     one row per cell, in the table's order: label, cluster,
                posterior (probability that the cell's own content is its
                label's type, with its cluster's composition as the prior),
                best (the most probable type) and best_posterior.
      clusters  per cluster: n_cells, label (the most common), reliability
                (mean posterior of the cells' labels; with one label per
                cluster, the share π of the cluster that is that type),
                lo / hi (bootstrap interval over cells at `level`), other and
                other_share (the largest other type in π).

    Thresholding `posterior` gives a mask for `Regression(observed=...)` that
    accounts for depth: a shallow cell is kept or dropped by its cluster's
    evidence.

    A caveat from thinning tests: below ~50 transcripts per cell, a type that
    is a minority of its cluster is under-estimated (a 40% share reads as
    20-30%, a 10% share as ~0), so the error runs toward calling a cluster less
    reliable than it is; pure and majority-label clusters are unbiased.
    """
    labels = np.asarray(labels).astype(str)
    if len(labels) != adata.n_obs:
        raise ValueError(f"{len(labels)} labels for {adata.n_obs} cells")
    clusters = labels if clusters is None else np.asarray(clusters).astype(str)
    if len(clusters) != adata.n_obs:
        raise ValueError(f"{len(clusters)} clusters for {adata.n_obs} cells")

    X = csr_matrix(adata.X, dtype=np.float64)
    names, P = group_profiles(X, labels)
    if len(names) < 2:
        raise ValueError("need at least two groups")
    label_idx = np.searchsorted(names, labels)
    A, bg = mixing_matrix(adata)
    P_bg = background_profile(adata)
    if P_bg is None:
        bg = None
    W, self_share = source_weights(A, label_idx, len(names))

    # Profiles from the cells that support their label.
    genes = specific_genes(P, n_genes, min_fc)
    ll = type_loglik(X, label_idx, W, self_share, P, genes, bg, P_bg, slack=0.0)
    rows = np.arange(len(labels))
    own = ll[rows, label_idx]
    ll[rows, label_idx] = -np.inf
    support = own - ll.max(axis=1) >= min_support
    for k in range(len(names)):
        if not (support & (label_idx == k)).any():
            support |= label_idx == k  # no supported cells: fall back to all
    _, P = group_profiles(X[support], labels[support])
    genes = specific_genes(P, n_genes, min_fc)
    if len(genes) == 0:
        raise ValueError(f"no gene is {min_fc}-fold specific to any group")
    ll = type_loglik(X, label_idx, W, self_share, P, genes, bg, P_bg, slack=slack)

    rng = np.random.default_rng(seed)
    posterior = np.zeros(len(labels))
    best = np.zeros(len(labels), dtype=np.int64)
    best_post = np.zeros(len(labels))
    out = []
    a = (1 - level) / 2
    for c in np.unique(clusters):
        m = np.flatnonzero(clusters == c)
        llc, lab = ll[m], label_idx[m]
        pi = _composition(llc)
        r = _posterior(llc, pi)
        posterior[m] = r[np.arange(len(m)), lab]
        best[m] = r.argmax(axis=1)
        best_post[m] = r.max(axis=1)
        boots = []
        for _ in range(n_boot):
            b = rng.integers(0, len(m), len(m))
            rb = _posterior(llc[b], _composition(llc[b]))
            boots.append(rb[np.arange(len(b)), lab[b]].mean())
        main = np.bincount(lab, minlength=len(names)).argmax()
        others = np.argsort(-pi)
        other = others[0] if others[0] != main else others[1]
        out.append({
            "cluster": c,
            "n_cells": len(m),
            "label": names[main],
            "reliability": posterior[m].mean(),
            "lo": np.quantile(boots, a) if n_boot else np.nan,
            "hi": np.quantile(boots, 1 - a) if n_boot else np.nan,
            "other": names[other],
            "other_share": pi[other],
        })

    cells = pd.DataFrame(
        {
            "label": labels,
            "cluster": clusters,
            "posterior": posterior,
            "best": names[best],
            "best_posterior": best_post,
        },
        index=adata.obs_names,
    )
    summary = pd.DataFrame(out).set_index("cluster").sort_values("reliability")
    return cells, summary
