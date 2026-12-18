# SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
from importlib.metadata import version as package_version

import cupy as cp
import cupyx.scipy.sparse as cp_sp
import numba
import numpy as np
import pytest
import scipy.sparse as sp
from packaging.version import Version
from umap.umap_ import find_ab_params
from umap.umap_ import fuzzy_simplicial_set as ref_fuzzy_simplicial_set
from umap.umap_ import simplicial_set_embedding as ref_simplicial_set_embedding

from cuml.datasets import make_blobs
from cuml.manifold.umap import fuzzy_simplicial_set as cu_fuzzy_simplicial_set
from cuml.manifold.umap import (
    simplicial_set_embedding as cu_simplicial_set_embedding,
)
from cuml.metrics import trustworthiness
from cuml.neighbors import NearestNeighbors


def correctness_dense(a, b, rtol=0.1, threshold=0.95):
    n_elms = a.size
    n_correct = (cp.abs(a - b) <= (rtol * cp.abs(b))).sum()
    correctness = n_correct / n_elms
    return correctness >= threshold


def correctness_sparse(a, b, atol=0.1, rtol=0.2, threshold=0.95):
    n_ref_zeros = (a == 0).sum()
    n_ref_non_zero_elms = a.size - n_ref_zeros
    n_correct = (cp.abs(a - b) <= (atol + rtol * cp.abs(b))).sum()
    correctness = (n_correct - n_ref_zeros) / n_ref_non_zero_elms
    return correctness >= threshold


UMAP_VERSION = Version(package_version("umap-learn"))
UMAP_NUMBA_REGRESSION = Version(numba.__version__) >= Version(
    "0.62.0"
) and UMAP_VERSION < Version("0.5.12")

umap_numba_regression = pytest.mark.xfail(
    UMAP_NUMBA_REGRESSION,
    reason="Upstream regression in umap<0.5.12 with numba >= 0.62.0",
    strict=True,
)


@pytest.mark.parametrize(
    "n_rows", [pytest.param(800, marks=[umap_numba_regression]), 5000]
)
@pytest.mark.parametrize("n_features", [8, 32])
@pytest.mark.parametrize("n_neighbors", [8, 16])
@pytest.mark.parametrize("precomputed_nearest_neighbors", [False, True])
def test_fuzzy_simplicial_set(
    n_rows, n_features, n_neighbors, precomputed_nearest_neighbors
):
    # TODO: remove once upstream `numba` issues are sorted out
    if UMAP_NUMBA_REGRESSION:
        if (
            n_rows == 5000
            and n_features == 32
            and n_neighbors == 8
            and not precomputed_nearest_neighbors
        ):
            pytest.xfail(
                "Upstream regression in umap<0.5.12 with numba >= 0.62.0"
            )

    n_clusters = 30
    random_state = 42
    metric = "euclidean"

    X, _ = make_blobs(
        n_samples=n_rows,
        centers=n_clusters,
        n_features=n_features,
        random_state=random_state,
    )

    if precomputed_nearest_neighbors:
        nn = NearestNeighbors(n_neighbors=n_neighbors, metric=metric)
        nn.fit(X)
        knn_dists, knn_indices = nn.kneighbors(
            X, n_neighbors=n_neighbors, return_distance=True
        )
        cu_fss_graph = cu_fuzzy_simplicial_set(
            X,
            n_neighbors=n_neighbors,
            random_state=random_state,
            metric=metric,
            knn_indices=knn_indices,
            knn_dists=knn_dists,
        )

        knn_indices = knn_indices.get()
        knn_dists = knn_dists.get()
        # umap-learn assumes exact self-distances and a self entry in column 0.
        # Normalize its inputs without changing the arrays passed to cuML.
        self_neighbors = knn_indices == np.arange(n_rows)[:, None]
        knn_dists[self_neighbors] = 0.0
        order = np.argsort(
            np.where(self_neighbors, -1.0, knn_dists), axis=1, kind="stable"
        )
        knn_indices = np.take_along_axis(knn_indices, order, axis=1)
        knn_dists = np.take_along_axis(knn_dists, order, axis=1)
        ref_fss_graph = ref_fuzzy_simplicial_set(
            X.get(),
            n_neighbors=n_neighbors,
            random_state=random_state,
            metric=metric,
            knn_indices=knn_indices,
            knn_dists=knn_dists,
        )[0]
    else:
        cu_fss_graph = cu_fuzzy_simplicial_set(
            X,
            n_neighbors=n_neighbors,
            random_state=random_state,
            metric=metric,
        )

        ref_fss_graph = ref_fuzzy_simplicial_set(
            X.get(),
            n_neighbors=n_neighbors,
            random_state=random_state,
            metric=metric,
        )[0]

    cu_fss_graph = cu_fss_graph.todense()
    ref_fss_graph = cp.array(ref_fss_graph.todense())
    assert correctness_sparse(
        ref_fss_graph, cu_fss_graph, atol=0.1, rtol=0.2, threshold=0.95
    )


@pytest.mark.parametrize("self_distance", [1e-5, 0.02])
@pytest.mark.parametrize("local_connectivity", [0.0, 0.5, 1.0, 1.5, 8.5])
def test_fuzzy_simplicial_set_nonzero_self_distances(
    self_distance, local_connectivity
):
    n_rows = n_neighbors = 8
    X = cp.zeros((n_rows, 1), dtype=cp.float32)
    indices = (
        cp.arange(n_rows)[:, None] + cp.arange(n_neighbors)[None, :]
    ) % n_rows
    distances = cp.tile(
        cp.array(
            [0.0, 1e-4, 1e-3, 0.01, 0.03, 0.05, 0.08, 0.1],
            dtype=cp.float32,
        ),
        (n_rows, 1),
    )
    # Include an all-zero neighborhood alongside small positive distances.
    distances[0] = 0.0
    expected = cu_fuzzy_simplicial_set(
        X,
        n_neighbors,
        knn_indices=indices,
        knn_dists=distances,
        local_connectivity=local_connectivity,
    )

    rounded_distances = distances.copy()
    rounded_distances[:, 0] = self_distance
    order = cp.argsort(rounded_distances, axis=1)
    rounded_indices = cp.take_along_axis(indices, order, axis=1)
    rounded_distances = cp.take_along_axis(rounded_distances, order, axis=1)
    indices_before = rounded_indices.copy()
    distances_before = rounded_distances.copy()
    actual = cu_fuzzy_simplicial_set(
        X,
        n_neighbors,
        knn_indices=rounded_indices,
        knn_dists=rounded_distances,
        local_connectivity=local_connectivity,
    )

    cp.testing.assert_allclose(
        actual.toarray(), expected.toarray(), rtol=1e-5, atol=1e-6
    )
    cp.testing.assert_array_equal(rounded_indices, indices_before)
    cp.testing.assert_array_equal(rounded_distances, distances_before)


@pytest.mark.parametrize("n_rows", [800, 5000])
@pytest.mark.parametrize("n_features", [8, 32])
@pytest.mark.parametrize("n_neighbors", [8, 16])
@pytest.mark.parametrize("n_components", [2, 5])
def test_simplicial_set_embedding(
    n_rows, n_features, n_neighbors, n_components
):
    n_clusters = 30
    random_state = 42
    metric = "euclidean"
    initial_alpha = 1.0
    a, b = find_ab_params(1.0, 0.1)
    gamma = 1.0
    negative_sample_rate = 5
    n_epochs = 500
    init = "random"
    metric = "euclidean"
    metric_kwds = {}
    densmap = False
    densmap_kwds = {}
    output_dens = False
    output_metric = "euclidean"
    output_metric_kwds = {}

    X, _ = make_blobs(
        n_samples=n_rows,
        centers=n_clusters,
        n_features=n_features,
        random_state=random_state,
    )
    X = X.get()

    ref_fss_graph = ref_fuzzy_simplicial_set(
        X, n_neighbors=n_neighbors, random_state=random_state, metric=metric
    )[0]
    ref_embedding = ref_simplicial_set_embedding(
        X,
        graph=ref_fss_graph,
        n_components=n_components,
        initial_alpha=initial_alpha,
        a=a,
        b=b,
        gamma=gamma,
        negative_sample_rate=negative_sample_rate,
        n_epochs=n_epochs,
        init=init,
        random_state=np.random.RandomState(random_state),
        metric=metric,
        metric_kwds=metric_kwds,
        densmap=densmap,
        densmap_kwds=densmap_kwds,
        output_dens=output_dens,
        output_metric=output_metric,
        output_metric_kwds=output_metric_kwds,
    )[0]

    cu_fss_graph = cu_fuzzy_simplicial_set(
        X, n_neighbors=n_neighbors, random_state=random_state, metric=metric
    )
    cu_embedding = cu_simplicial_set_embedding(
        X,
        graph=cu_fss_graph,
        n_components=n_components,
        initial_alpha=initial_alpha,
        a=a,
        b=b,
        gamma=gamma,
        negative_sample_rate=negative_sample_rate,
        n_epochs=n_epochs,
        init=init,
        random_state=random_state,
        metric=metric,
        metric_kwds=metric_kwds,
        output_metric=output_metric,
        output_metric_kwds=output_metric_kwds,
    )

    assert isinstance(cu_embedding, type(X))

    ref_t_score = trustworthiness(X, ref_embedding, n_neighbors=n_neighbors)
    t_score = trustworthiness(X, cu_embedding, n_neighbors=n_neighbors)
    abs_tol = 0.05
    assert t_score >= ref_t_score - abs_tol


@pytest.mark.parametrize("sparse", [sp, cp_sp], ids=["scipy", "cupy"])
@pytest.mark.parametrize("fmt", ["csr", "csc", "coo"])
@pytest.mark.parametrize("kind", ["matrix", "array"])
@pytest.mark.parametrize("serial", [True, False])
def test_simplicial_set_embedding_sparse_graph(sparse, fmt, kind, serial):
    constructor = getattr(sparse, f"{fmt}_{kind}", None)
    if constructor is None:
        pytest.skip("This CuPy version does not support sparse arrays")

    # Asymmetric weights expose a transposed CSC. Include a weak edge that
    # gets pruned, plus an isolated vertex at the end.
    n = 64
    rows = np.arange(n - 1, dtype=np.int64)
    weights = np.zeros((n, n))
    for offset, weight in enumerate([1.0, 0.5, 0.001], start=1):
        weights[rows, (rows + offset) % (n - 1)] = weight

    X = np.eye(n, 3, dtype=np.float32)
    kwargs = {
        "init": "random",
        "n_epochs": 12,
        "random_state": 42,
        "force_serial_epochs": serial,
    }
    expected = cu_simplicial_set_embedding(X, sp.csr_matrix(weights), **kwargs)

    xp = np if sparse is sp else cp
    supplied = constructor(xp.asarray(weights))
    data = constructor(xp.asarray(X))
    actual = cu_simplicial_set_embedding(data, supplied, **kwargs)
    assert isinstance(actual, xp.ndarray)
    xp.testing.assert_array_equal(actual, xp.asarray(expected))
    xp.testing.assert_array_equal(supplied.toarray(), xp.asarray(weights))


@pytest.mark.parametrize("sparse", [sp, cp_sp], ids=["scipy", "cupy"])
@pytest.mark.parametrize("fmt", ["csr", "csc", "coo"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_simplicial_set_embedding_duplicates(sparse, fmt, dtype):
    xp = np if sparse is sp else cp
    vals = xp.array([1, 0.75, 0.25, 1, 1, 1, 1], dtype=dtype)
    indices = xp.array([2, 1, 1, 2, 0, 1, 0], dtype=xp.int32)
    if fmt == "coo":
        row = xp.array([0, 0, 0, 1, 1, 2, 2], dtype=xp.int32)
        graph = sparse.coo_matrix((vals, (row, indices)), shape=(3, 3))
        attrs = ["row", "col", "data"]
    else:
        indptr = xp.array([0, 3, 5, 7], dtype=xp.int32)
        graph = getattr(sparse, f"{fmt}_matrix")(
            (vals, indices, indptr), shape=(3, 3)
        )
        attrs = ["indptr", "indices", "data"]
    before = graph.copy()
    X = np.arange(6, dtype=np.float32).reshape(3, 2)
    reference = sp.csr_matrix(1 - np.eye(3))
    kwargs = {"n_epochs": 10, "random_state": 42}
    expected = cu_simplicial_set_embedding(
        X, reference, init=X.copy(), **kwargs
    )
    actual = cu_simplicial_set_embedding(X, graph, init=X.copy(), **kwargs)
    np.testing.assert_array_equal(actual, expected)
    for attr in attrs:
        xp.testing.assert_array_equal(
            getattr(graph, attr), getattr(before, attr)
        )


def test_simplicial_set_embedding_graph_validation():
    X = np.ones((5, 2))
    with pytest.raises(ValueError, match="shape"):
        cu_simplicial_set_embedding(X, sp.csr_matrix((5, 6)))
    with pytest.raises(ValueError, match="at least one edge"):
        cu_simplicial_set_embedding(X, sp.csr_array((5, 5)))


@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("invalid", [-1, 4, 2**32 + 1])
def test_simplicial_set_embedding_invalid_indices(fmt, invalid):
    # The raw constructor accepts out-of-bounds indices, including values
    # that would wrap to a valid vertex if cast to int32 before checking.
    X = np.ones((4, 2), dtype=np.float32)
    graph = getattr(sp, f"{fmt}_matrix")(
        (np.ones(1), np.array([invalid]), np.array([0, 1, 1, 1, 1])),
        shape=(4, 4),
    )
    assert graph.has_canonical_format
    with pytest.raises(ValueError, match="graph.*indices"):
        cu_simplicial_set_embedding(X, graph, init="random", n_epochs=3)

    if graph.indices.dtype == np.int32:
        device_graph = getattr(cp_sp, f"{fmt}_matrix")(graph)
        with pytest.raises(ValueError, match="graph.*indices"):
            cu_simplicial_set_embedding(
                X, device_graph, init="random", n_epochs=3
            )


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_simplicial_set_embedding_csr_hub(dtype):
    # Place a row spanning many warps between empty rows.
    n = 4099
    X = np.ones((n, 2), dtype=np.float32)
    cols = np.arange(2, n, dtype=dtype)
    indptr = np.full(n + 1, cols.size, dtype=dtype)
    indptr[:2] = 0
    graph = sp.csr_array(
        (np.ones(cols.size, dtype=np.float32), cols, indptr), shape=(n, n)
    )
    kwargs = {"init": "random", "n_epochs": 5, "random_state": 42}
    expected = cu_simplicial_set_embedding(X, graph.tocoo(), **kwargs)
    actual = cu_simplicial_set_embedding(X, graph, **kwargs)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("fmt", ["csr", "csc", "coo", "cupy-csr"])
def test_simplicial_set_embedding_no_graph_staging(fmt):
    n = 4096
    X = np.ones((n, 64), dtype=np.float32)
    graph = sp.diags(
        np.ones((16, n), dtype=np.float32),
        offsets=[*range(-8, 0), *range(1, 9)],
        shape=(n, n),
        format="csr",
    )
    if fmt == "coo":
        # Like fuzzy_simplicial_set, return sorted GPU coordinates without
        # an explicit canonical-format flag.
        graph = cp_sp.coo_matrix(graph.tocoo())
    elif fmt == "csc":
        graph = graph.tocsc()
    elif fmt == "cupy-csr":
        graph = cp_sp.csr_matrix(graph)

    allocate = cp.cuda.get_allocator()
    sizes = []

    def track(size):
        sizes.append(size)
        return allocate(size)

    with cp.cuda.using_allocator(track):
        cu_simplicial_set_embedding(
            X, graph, init="random", n_epochs=3, random_state=42
        )

    # RAFT owns the optimizer's buffers. CuPy should never need to stage
    # even one full coordinate array or upload the larger feature matrix.
    assert max(sizes, default=0) < graph.nnz * np.dtype("int32").itemsize


def test_fuzzy_simplicial_set_precomputed_sparse_data():
    n, k = 32, 4
    indices = (np.arange(n)[:, None] + np.arange(k)) % n
    distances = np.tile(np.arange(k, dtype=np.float32), (n, 1))
    kwargs = {"n_neighbors": k, "knn_indices": indices, "knn_dists": distances}
    expected = cu_fuzzy_simplicial_set(np.zeros((n, 1)), **kwargs)
    # No feature values are needed when the neighbors are supplied.
    X = sp.csr_array((n, 1_000_000), dtype=np.float32)
    actual = cu_fuzzy_simplicial_set(X, **kwargs)
    cp.testing.assert_array_equal(actual.toarray(), expected.toarray())


@pytest.mark.parametrize(
    "dtype, invalid, error",
    [(object, np.nan, "NaN"), ("U8", "invalid", "could not convert")],
)
def test_precomputed_graph_host_validation(dtype, invalid, error):
    n, k = 16, 3
    X = np.full((n, 1), "1", dtype=dtype)
    kwargs = {
        "n_neighbors": k,
        "knn_indices": (np.arange(n)[:, None] + np.arange(k)) % n,
        "knn_dists": np.tile(np.arange(k, dtype=np.float32), (n, 1)),
    }
    # Numeric strings were accepted by the original float32 conversion.
    graph = cu_fuzzy_simplicial_set(X, **kwargs)
    cu_simplicial_set_embedding(X, graph, init="random", n_epochs=3)

    X[0, 0] = invalid
    with pytest.raises(ValueError, match=error):
        cu_fuzzy_simplicial_set(X, **kwargs)
    with pytest.raises(ValueError, match=error):
        cu_simplicial_set_embedding(X, graph, init="random", n_epochs=3)
